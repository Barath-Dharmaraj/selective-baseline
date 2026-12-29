package com.sbr.dist;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sbr.cert.BinaryCertFormat;
import com.sbr.cert.CertificateStore;
import com.sbr.cert.CertificateVerifier;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Consumer;

/**
 * Local distributed partition node communicating with its peer over a TCP socket.
 * Uses virtual threads for blocking socket I/O only.
 * Enforces idempotency and per-source sequence ordering for incoming CorrectionMessages.
 */
public final class DistributedNode implements AutoCloseable {

    public static final class NodeStatus {
        public String nodeId;
        public int partitionId;
        public int totalPartitions;
        public int listenPort;
        public String peerHost;
        public int peerPort;
        public long snapshotId;
        public long correctionsApplied;
        public long correctionsSent;
        public long duplicatesIgnored;
        public long checksumFailures;
        public long certificatesRejected;
        public String lastRejectionReason;
        public Map<String, String> peerAnchorHashes;
        public int outOfOrderBuffered;
        public long bytesSent;
        public long bytesReceived;
        public boolean peerReachable;
        public Map<String, Long> sourceWatermarks;
        public List<String> recentCorrections;
    }

    private final String nodeId;
    private final int partitionId;
    private final int totalPartitions;
    private final int listenPort;
    private final String peerHost;
    private final int peerPort;
    private final SnapshotManifestStore manifestStore;
    private final List<String> dataFiles;
    private final ObjectMapper mapper = new ObjectMapper();

    private final ServerSocket serverSocket;
    private final AtomicBoolean running = new AtomicBoolean(true);
    private final AtomicLong snapshotId = new AtomicLong(1L);
    private final AtomicLong outgoingSeq = new AtomicLong(1L);
    private final AtomicLong correctionsApplied = new AtomicLong(0L);
    private final AtomicLong correctionsSent = new AtomicLong(0L);
    private final AtomicLong duplicatesIgnored = new AtomicLong(0L);
    private final AtomicLong checksumFailures = new AtomicLong(0L);
    private final AtomicLong certificatesRejected = new AtomicLong(0L);
    private volatile String lastRejectionReason = "";
    private final AtomicLong bytesSent = new AtomicLong(0L);
    private final AtomicLong bytesReceived = new AtomicLong(0L);
    private final AtomicBoolean peerReachable = new AtomicBoolean(false);

    // Optional certificate enforcement (enabled whenever both model hashes are configured)
    private volatile byte[] expectedTreesHash;
    private volatile byte[] expectedOnnxHash;
    private final Path peerAnchorsFile;
    private final Map<String, CertificateStore.HeadAnchor> peerAnchors = new HashMap<>();

    // Ordering and idempotency state (guarded by lock)
    private final Object orderLock = new Object();
    private final Set<String> seenKeys = new HashSet<>();
    private final Map<String, Long> nextExpectedSeq = new HashMap<>();
    private final Map<String, TreeMap<Long, CorrectionMessage>> pendingBySource = new HashMap<>();
    private final List<CorrectionMessage> appliedLog = new CopyOnWriteArrayList<>();
    private final Consumer<CorrectionMessage> onApply;

    public DistributedNode(String nodeId,
                           int partitionId,
                           int totalPartitions,
                           int listenPort,
                           String peerHost,
                           int peerPort,
                           Path manifestDir,
                           List<String> dataFiles,
                           Consumer<CorrectionMessage> onApply) throws IOException {
        this.nodeId = nodeId;
        this.partitionId = partitionId;
        this.totalPartitions = totalPartitions;
        this.peerHost = peerHost;
        this.peerPort = peerPort;
        this.manifestStore = new SnapshotManifestStore(manifestDir);
        this.peerAnchorsFile = manifestDir.resolve("peer-anchors.json");
        loadPeerAnchors();
        this.dataFiles = new ArrayList<>(dataFiles);
        this.onApply = onApply != null ? onApply : msg -> {};
        this.serverSocket = new ServerSocket();
        this.serverSocket.bind(new InetSocketAddress("127.0.0.1", listenPort));
        this.listenPort = serverSocket.getLocalPort();

        // Commit initial snapshot manifest
        commitManifest();

        // Virtual thread for accept loop (I/O only)
        Thread.ofVirtual().name("node-accept-" + nodeId).start(this::acceptLoop);
    }

    public int listenPort() {
        return listenPort;
    }

    public String nodeId() {
        return nodeId;
    }

    public int partitionId() {
        return partitionId;
    }

    public boolean ownsKey(int keyId) {
        return Math.floorMod(keyId, totalPartitions) == partitionId;
    }

    public long currentSnapshotId() {
        return snapshotId.get();
    }

    public long allocateOutgoingSequence() {
        return outgoingSeq.getAndIncrement();
    }

    public boolean sendCorrectionToPeer(CorrectionMessage msg) {
        try (Socket sock = new Socket()) {
            sock.connect(new InetSocketAddress(peerHost, peerPort), 1000);
            sock.setSoTimeout(2000);
            String json = mapper.writeValueAsString(msg);
            byte[] payload = (json + "\n").getBytes(StandardCharsets.UTF_8);
            BufferedWriter w = new BufferedWriter(new OutputStreamWriter(sock.getOutputStream(), StandardCharsets.UTF_8));
            w.write(json);
            w.newLine();
            w.flush();
            bytesSent.addAndGet(payload.length);
            correctionsSent.incrementAndGet();

            BufferedReader r = new BufferedReader(new InputStreamReader(sock.getInputStream(), StandardCharsets.UTF_8));
            String ack = r.readLine();
            boolean ok = ack != null && ack.startsWith("OK");
            peerReachable.set(ok);
            return ok;
        } catch (IOException e) {
            peerReachable.set(false);
            return false;
        }
    }

    public void applyLocalCorrection(String compositeKey, long nB, double[] meanB, double[] m2B) {
        applyLocalCorrection(compositeKey, nB, meanB, m2B, null);
    }

    public void applyLocalCorrection(String compositeKey, long nB, double[] meanB, double[] m2B, byte[] certBytes) {
        long seq = allocateOutgoingSequence();
        long snap = snapshotId.get();
        CorrectionMessage msg = CorrectionMessage.createWithCertificate(snap, seq, nodeId, partitionId, -1, compositeKey, nB, meanB, m2B, certBytes);
        snapshotId.incrementAndGet();
        correctionsApplied.incrementAndGet();
        appliedLog.add(msg);
        onApply.accept(msg);
        try {
            commitManifest();
        } catch (IOException ignored) {
        }
    }

    public void enableCertificateVerification(Path treesPath, Path onnxPath) throws IOException {
        this.expectedTreesHash = CertificateVerifier.hashFileBytes(treesPath);
        this.expectedOnnxHash = CertificateVerifier.hashFileBytes(onnxPath);
    }

    public void enableCertificateVerification(byte[] treesHash, byte[] onnxHash) {
        this.expectedTreesHash = treesHash;
        this.expectedOnnxHash = onnxHash;
    }

    private void loadPeerAnchors() {
        try {
            if (Files.exists(peerAnchorsFile)) {
                Map<String, CertificateStore.HeadAnchor> loaded = mapper.readValue(
                        peerAnchorsFile.toFile(),
                        new TypeReference<Map<String, CertificateStore.HeadAnchor>>() {});
                synchronized (orderLock) {
                    peerAnchors.putAll(loaded);
                }
            }
        } catch (IOException ignored) {
        }
    }

    private void savePeerAnchors() {
        try {
            Path tmp = peerAnchorsFile.resolveSibling("peer-anchors.json.tmp");
            mapper.writeValue(tmp.toFile(), peerAnchors);
            Files.move(tmp, peerAnchorsFile,
                    java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException ignored) {
        }
    }

    public CertificateStore.HeadAnchor peerAnchorFor(String sourceNodeId) {
        synchronized (orderLock) {
            return peerAnchors.get(sourceNodeId);
        }
    }

    public String ingestCorrection(CorrectionMessage msg) {
        if (!msg.verifyChecksum()) {
            checksumFailures.incrementAndGet();
            lastRejectionReason = "ERR_CHECKSUM";
            return "ERR_CHECKSUM";
        }
        // Peer certificate verification (internal consistency + cross-node anchor, never raw events).
        if (expectedTreesHash != null && expectedOnnxHash != null) {
            CertificateStore.HeadAnchor anchor;
            synchronized (orderLock) {
                anchor = peerAnchors.get(msg.sourceNodeId);
            }
            long prevSeq = anchor == null ? 0L : anchor.sequenceNumber;
            byte[] prevHash = anchor == null
                    ? BinaryCertFormat.GENESIS_BYTES
                    : BinaryCertFormat.fromHex(anchor.latestHash);
            String certErr = CertificateVerifier.verifySingleBinaryForPeer(
                    msg.certificateBinary, expectedTreesHash, expectedOnnxHash,
                    prevSeq, prevHash,
                    msg.keyId, msg.nB, msg.meanB, msg.m2B);
            if (certErr != null) {
                certificatesRejected.incrementAndGet();
                lastRejectionReason = certErr;
                return certErr;
            }
            BinaryCertFormat.HeaderInfo h = new BinaryCertFormat.HeaderInfo();
            BinaryCertFormat.parseAndValidate(msg.certificateBinary, h, BinaryCertFormat.newSha256());
            synchronized (orderLock) {
                peerAnchors.put(msg.sourceNodeId,
                        new CertificateStore.HeadAnchor(h.sequenceNumber, BinaryCertFormat.toHex(h.certHash)));
                savePeerAnchors();
            }
        }
        List<CorrectionMessage> toApply = new ArrayList<>();
        synchronized (orderLock) {
            String idem = msg.idempotencyKey();
            if (seenKeys.contains(idem)) {
                duplicatesIgnored.incrementAndGet();
                return "OK_DUP";
            }
            long expected = nextExpectedSeq.getOrDefault(msg.sourceNodeId, 1L);
            if (msg.sequenceNumber < expected) {
                duplicatesIgnored.incrementAndGet();
                return "OK_DUP";
            }
            if (msg.sequenceNumber > expected) {
                pendingBySource.computeIfAbsent(msg.sourceNodeId, k -> new TreeMap<>())
                        .put(msg.sequenceNumber, msg);
                return "OK_BUFFERED";
            }

            // Exact expected sequence: apply and drain contiguous buffered messages
            seenKeys.add(idem);
            toApply.add(msg);
            nextExpectedSeq.put(msg.sourceNodeId, expected + 1L);

            TreeMap<Long, CorrectionMessage> pending = pendingBySource.get(msg.sourceNodeId);
            if (pending != null) {
                long cursor = expected + 1L;
                while (pending.containsKey(cursor)) {
                    CorrectionMessage next = pending.remove(cursor);
                    seenKeys.add(next.idempotencyKey());
                    toApply.add(next);
                    cursor++;
                }
                nextExpectedSeq.put(msg.sourceNodeId, cursor);
            }
        }

        for (CorrectionMessage m : toApply) {
            snapshotId.incrementAndGet();
            correctionsApplied.incrementAndGet();
            appliedLog.add(m);
            onApply.accept(m);
        }
        try {
            commitManifest();
        } catch (IOException ignored) {
        }
        return "OK_APPLIED:" + toApply.size();
    }

    private void commitManifest() throws IOException {
        SnapshotManifestStore.SnapshotManifest m = new SnapshotManifestStore.SnapshotManifest();
        long s = snapshotId.get();
        m.snapshotId = s;
        m.parentSnapshotId = Math.max(0L, s - 1L);
        m.timestampMs = System.currentTimeMillis();
        m.nodeId = nodeId;
        m.partitionId = partitionId;
        m.dataFiles = new ArrayList<>(dataFiles);
        m.correctionsApplied = correctionsApplied.get();
        synchronized (orderLock) {
            Map<String, Long> watermarks = new HashMap<>();
            for (var e : nextExpectedSeq.entrySet()) {
                watermarks.put(e.getKey(), e.getValue() - 1L);
            }
            m.sourceWatermarks = watermarks;
        }
        manifestStore.commit(m);
    }

    private void acceptLoop() {
        while (running.get()) {
            try {
                Socket client = serverSocket.accept();
                Thread.ofVirtual().name("node-conn-" + nodeId).start(() -> handleClient(client));
            } catch (IOException e) {
                if (running.get()) {
                    break;
                }
            }
        }
    }

    private void handleClient(Socket client) {
        try (client;
             BufferedReader r = new BufferedReader(new InputStreamReader(client.getInputStream(), StandardCharsets.UTF_8));
             BufferedWriter w = new BufferedWriter(new OutputStreamWriter(client.getOutputStream(), StandardCharsets.UTF_8))) {
            String line = r.readLine();
            if (line == null) {
                return;
            }
            bytesReceived.addAndGet(line.getBytes(StandardCharsets.UTF_8).length + 1L);
            CorrectionMessage msg = mapper.readValue(line, CorrectionMessage.class);
            String res = ingestCorrection(msg);
            peerReachable.set(true);
            w.write(res);
            w.newLine();
            w.flush();
        } catch (IOException ignored) {
        }
    }

    public List<CorrectionMessage> appliedMessages() {
        return List.copyOf(appliedLog);
    }

    public NodeStatus status() {
        NodeStatus st = new NodeStatus();
        st.nodeId = nodeId;
        st.partitionId = partitionId;
        st.totalPartitions = totalPartitions;
        st.listenPort = listenPort;
        st.peerHost = peerHost;
        st.peerPort = peerPort;
        st.snapshotId = snapshotId.get();
        st.correctionsApplied = correctionsApplied.get();
        st.correctionsSent = correctionsSent.get();
        st.duplicatesIgnored = duplicatesIgnored.get();
        st.checksumFailures = checksumFailures.get();
        st.certificatesRejected = certificatesRejected.get();
        st.lastRejectionReason = lastRejectionReason;
        st.bytesSent = bytesSent.get();
        st.bytesReceived = bytesReceived.get();
        st.peerReachable = peerReachable.get();
        synchronized (orderLock) {
            Map<String, String> anchors = new HashMap<>();
            for (var ae : peerAnchors.entrySet()) {
                anchors.put(ae.getKey(), "seq " + ae.getValue().sequenceNumber + " · "
                        + ae.getValue().latestHash.substring(0, Math.min(12, ae.getValue().latestHash.length())));
            }
            st.peerAnchorHashes = anchors;
            int buffered = 0;
            for (TreeMap<Long, CorrectionMessage> tm : pendingBySource.values()) {
                buffered += tm.size();
            }
            st.outOfOrderBuffered = buffered;
            Map<String, Long> watermarks = new HashMap<>();
            for (var e : nextExpectedSeq.entrySet()) {
                watermarks.put(e.getKey(), e.getValue() - 1L);
            }
            st.sourceWatermarks = watermarks;
        }
        int start = Math.max(0, appliedLog.size() - 12);
        List<String> recent = new ArrayList<>();
        for (int i = appliedLog.size() - 1; i >= start; i--) {
            CorrectionMessage m = appliedLog.get(i);
            recent.add(m.sourceNodeId + "#" + m.sequenceNumber + " " + m.compositeKey + " nB=" + m.nB);
        }
        st.recentCorrections = recent;
        return st;
    }

    @Override
    public void close() {
        running.set(false);
        try {
            serverSocket.close();
        } catch (IOException ignored) {
        }
    }
}
