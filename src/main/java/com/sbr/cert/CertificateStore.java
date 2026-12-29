package com.sbr.cert;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sbr.core.KeyDictionary;

import java.io.IOException;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Append-only local store for compact canonical binary Repair Certificates (.sbrc)
 * and the separate atomic head anchor file (latest.sha256).
 * Includes explicit crash recovery and on-demand human-readable JSON export.
 */
public final class CertificateStore {

    public static final String ANCHOR_FILE = "latest.sha256";
    private static final Pattern CERT_PATTERN = Pattern.compile("^cert-(\\d+)\\.sbrc$");

    public static final class HeadAnchor {
        public final long sequenceNumber;
        public final String latestHash;

        @JsonCreator
        public HeadAnchor(@JsonProperty("sequenceNumber") long sequenceNumber,
                          @JsonProperty("latestHash") String latestHash) {
            this.sequenceNumber = sequenceNumber;
            this.latestHash = latestHash;
        }
    }

    public static final class RecoveryResult {
        public final boolean recovered;
        public final long fromSequence;
        public final long toSequence;
        public final String reason;

        public RecoveryResult(boolean recovered, long fromSequence, long toSequence, String reason) {
            this.recovered = recovered;
            this.fromSequence = fromSequence;
            this.toSequence = toSequence;
            this.reason = reason;
        }
    }

    private final Path dir;
    private final ObjectMapper mapper = new ObjectMapper();
    private long lastSequence = 0L;
    private byte[] lastHashBytes = Arrays.copyOf(BinaryCertFormat.GENESIS_BYTES, BinaryCertFormat.HASH_SIZE);
    private String lastHashHex = RepairCertificate.GENESIS_HASH;
    private long lastWriteBytes = 0L;
    private long lastWriteNanos = 0L;
    private long lastFileWriteNanos = 0L;
    private long lastAnchorWriteNanos = 0L;

    public CertificateStore(Path dir) throws IOException {
        this.dir = dir;
        Files.createDirectories(dir);
        HeadAnchor anchor = readAnchor();
        if (anchor != null) {
            this.lastSequence = anchor.sequenceNumber;
            this.lastHashHex = anchor.latestHash;
            this.lastHashBytes = BinaryCertFormat.fromHex(anchor.latestHash);
        }
    }

    public synchronized Path dir() {
        return dir;
    }

    public synchronized long nextSequence() {
        return lastSequence + 1L;
    }

    public synchronized byte[] lastHashBytes() {
        return lastHashBytes;
    }

    public synchronized String lastHash() {
        return lastHashHex;
    }

    public synchronized long lastSequence() {
        return lastSequence;
    }

    public synchronized long lastWriteBytes() {
        return lastWriteBytes;
    }

    public synchronized long lastWriteNanos() {
        return lastWriteNanos;
    }

    public synchronized long lastFileWriteNanos() {
        return lastFileWriteNanos;
    }

    public synchronized long lastAnchorWriteNanos() {
        return lastAnchorWriteNanos;
    }

    /** Writes a signed compact binary certificate and atomically advances latest.sha256. */
    public synchronized Path appendBinary(long seq, byte[] certBytes, byte[] certHash32) throws IOException {
        long t0 = System.nanoTime();
        Path target = writeCertBytesOnly(seq, certBytes);
        long t1 = System.nanoTime();
        String hex = BinaryCertFormat.toHex(certHash32);
        writeAnchor(new HeadAnchor(seq, hex));
        long t2 = System.nanoTime();

        lastSequence = seq;
        lastHashHex = hex;
        System.arraycopy(certHash32, 0, lastHashBytes, 0, BinaryCertFormat.HASH_SIZE);
        lastWriteBytes = certBytes.length;
        lastFileWriteNanos = t1 - t0;
        lastAnchorWriteNanos = t2 - t1;
        lastWriteNanos = t2 - t0;
        return target;
    }

    /** Writes cert-<seq>.sbrc without updating latest.sha256 (used to test crash recovery). */
    public synchronized Path writeCertBytesOnly(long seq, byte[] certBytes) throws IOException {
        lastWriteBytes = certBytes.length;
        Path target = dir.resolve("cert-" + seq + ".sbrc");
        Path tmp = dir.resolve("cert-" + seq + ".sbrc.tmp");
        Files.write(tmp, certBytes);
        moveAtomic(tmp, target);
        return target;
    }

    public synchronized void writeAnchor(HeadAnchor anchor) throws IOException {
        byte[] bytes = mapper.writeValueAsBytes(anchor);
        Path target = dir.resolve(ANCHOR_FILE);
        Path tmp = dir.resolve(ANCHOR_FILE + ".tmp");
        Files.write(tmp, bytes);
        moveAtomic(tmp, target);
    }

    public synchronized HeadAnchor readAnchor() throws IOException {
        Path f = dir.resolve(ANCHOR_FILE);
        if (!Files.exists(f)) {
            return null;
        }
        return mapper.readValue(f.toFile(), HeadAnchor.class);
    }

    public List<Path> listCertificateFiles() throws IOException {
        if (!Files.exists(dir)) {
            return List.of();
        }
        List<Path> files = new ArrayList<>();
        try (Stream<Path> s = Files.list(dir)) {
            s.forEach(p -> {
                if (CERT_PATTERN.matcher(p.getFileName().toString()).matches()) {
                    files.add(p);
                }
            });
        }
        files.sort(Comparator.comparingLong(CertificateStore::extractSeq));
        return files;
    }

    public byte[] readBinary(Path file) throws IOException {
        return Files.readAllBytes(file);
    }

    public String exportHumanJson(long seq, KeyDictionary dict) throws Exception {
        Path f = dir.resolve("cert-" + seq + ".sbrc");
        if (!Files.exists(f)) {
            throw new IOException("Certificate not found: " + f);
        }
        return BinaryCertFormat.exportHumanJson(Files.readAllBytes(f), dict);
    }

    /**
     * Explicit crash recovery: advances latest.sha256 ONLY if orphaned .sbrc certificate(s)
     * strictly beyond the current anchor pass full binary validation, have contiguous
     * sequence numbers, and chain legitimately from the current anchor hash.
     */
    public synchronized RecoveryResult recoverAnchor() throws IOException {
        HeadAnchor anchor = readAnchor();
        long anchorSeq = anchor == null ? 0L : anchor.sequenceNumber;
        byte[] runningPrev = anchor == null
                ? Arrays.copyOf(BinaryCertFormat.GENESIS_BYTES, BinaryCertFormat.HASH_SIZE)
                : BinaryCertFormat.fromHex(anchor.latestHash);

        List<Path> files = listCertificateFiles();
        List<Path> orphans = new ArrayList<>();
        for (Path f : files) {
            if (extractSeq(f) > anchorSeq) {
                orphans.add(f);
            }
        }
        if (orphans.isEmpty()) {
            return new RecoveryResult(false, anchorSeq, anchorSeq, "NO_ORPHAN_CERTIFICATES");
        }

        var sha = BinaryCertFormat.newSha256();
        BinaryCertFormat.HeaderInfo info = new BinaryCertFormat.HeaderInfo();
        long expectedSeq = anchorSeq + 1L;
        for (Path f : orphans) {
            byte[] data = Files.readAllBytes(f);
            String err = BinaryCertFormat.parseAndValidate(data, info, sha);
            if (err != null) {
                return new RecoveryResult(false, anchorSeq, anchorSeq, "RECOVERY_FAILED_" + err);
            }
            if (info.sequenceNumber != expectedSeq) {
                return new RecoveryResult(false, anchorSeq, anchorSeq,
                        "RECOVERY_FAILED_SEQ_GAP: expected " + expectedSeq + " got " + info.sequenceNumber);
            }
            if (!Arrays.equals(runningPrev, info.prevHash)) {
                return new RecoveryResult(false, anchorSeq, anchorSeq,
                        "RECOVERY_FAILED_CHAIN_LINK at seq " + info.sequenceNumber);
            }
            expectedSeq++;
            runningPrev = Arrays.copyOf(info.certHash, BinaryCertFormat.HASH_SIZE);
        }

        long finalSeq = expectedSeq - 1L;
        String finalHex = BinaryCertFormat.toHex(runningPrev);
        writeAnchor(new HeadAnchor(finalSeq, finalHex));
        this.lastSequence = finalSeq;
        this.lastHashHex = finalHex;
        this.lastHashBytes = runningPrev;
        return new RecoveryResult(true, anchorSeq, finalSeq, "RECOVERED_TO_SEQ_" + finalSeq);
    }

    public synchronized void clear() throws IOException {
        for (Path f : listCertificateFiles()) {
            Files.deleteIfExists(f);
        }
        Files.deleteIfExists(dir.resolve(ANCHOR_FILE));
        this.lastSequence = 0L;
        this.lastHashHex = RepairCertificate.GENESIS_HASH;
        this.lastHashBytes = Arrays.copyOf(BinaryCertFormat.GENESIS_BYTES, BinaryCertFormat.HASH_SIZE);
        this.lastWriteBytes = 0L;
        this.lastWriteNanos = 0L;
        this.lastFileWriteNanos = 0L;
        this.lastAnchorWriteNanos = 0L;
    }

    public static long extractSeq(Path file) {
        Matcher m = CERT_PATTERN.matcher(file.getFileName().toString());
        if (!m.matches()) return -1L;
        return Long.parseLong(m.group(1));
    }

    private static void moveAtomic(Path src, Path dst) throws IOException {
        try {
            Files.move(src, dst, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (AtomicMoveNotSupportedException e) {
            Files.move(src, dst, StandardCopyOption.REPLACE_EXISTING);
        }
    }
}
