package com.sbr.cert;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonProperty;

import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.List;

/**
 * Immutable Repair Certificate capturing one repair step with full before/after
 * baseline statistics, per-(batch, key) safe-range proof records, score hashes,
 * both model hashes, and SHA-256 chain link. Contains aggregate stats only — never raw events.
 */
public final class RepairCertificate {

    public static final String GENESIS_HASH = "GENESIS";
    public static final String DECISION_SKIPPED = "SKIPPED_SAFE_RANGE";
    public static final String DECISION_RESCORED = "RESCORED";

    public static final class KeyCorrection {
        public final int keyId;
        public final String keyName;
        public final long countBefore;
        public final String[] meanBefore;
        public final String[] m2Before;
        public final long nB;
        public final String[] meanB;
        public final String[] m2B;
        public final long countAfter;
        public final String[] meanAfter;
        public final String[] m2After;

        @JsonCreator
        public KeyCorrection(
                @JsonProperty("keyId") int keyId,
                @JsonProperty("keyName") String keyName,
                @JsonProperty("countBefore") long countBefore,
                @JsonProperty("meanBefore") String[] meanBefore,
                @JsonProperty("m2Before") String[] m2Before,
                @JsonProperty("nB") long nB,
                @JsonProperty("meanB") String[] meanB,
                @JsonProperty("m2B") String[] m2B,
                @JsonProperty("countAfter") long countAfter,
                @JsonProperty("meanAfter") String[] meanAfter,
                @JsonProperty("m2After") String[] m2After) {
            this.keyId = keyId;
            this.keyName = keyName;
            this.countBefore = countBefore;
            this.meanBefore = meanBefore;
            this.m2Before = m2Before;
            this.nB = nB;
            this.meanB = meanB;
            this.m2B = m2B;
            this.countAfter = countAfter;
            this.meanAfter = meanAfter;
            this.m2After = m2After;
        }
    }

    public static final class Entry {
        public final long batchId;
        public final int keyId;
        public final String keyName;
        public final int rowCount;
        public final String[] m;
        public final String[] zMax;
        public final String[] meanOld;
        public final String[] stdOld;
        public final String[] meanNew;
        public final String[] stdNew;
        public final String[] guard;
        public final String decision;
        public final String scoresHash;

        @JsonCreator
        public Entry(
                @JsonProperty("batchId") long batchId,
                @JsonProperty("keyId") int keyId,
                @JsonProperty("keyName") String keyName,
                @JsonProperty("rowCount") int rowCount,
                @JsonProperty("m") String[] m,
                @JsonProperty("zMax") String[] zMax,
                @JsonProperty("meanOld") String[] meanOld,
                @JsonProperty("stdOld") String[] stdOld,
                @JsonProperty("meanNew") String[] meanNew,
                @JsonProperty("stdNew") String[] stdNew,
                @JsonProperty("guard") String[] guard,
                @JsonProperty("decision") String decision,
                @JsonProperty("scoresHash") String scoresHash) {
            this.batchId = batchId;
            this.keyId = keyId;
            this.keyName = keyName;
            this.rowCount = rowCount;
            this.m = m;
            this.zMax = zMax;
            this.meanOld = meanOld;
            this.stdOld = stdOld;
            this.meanNew = meanNew;
            this.stdNew = stdNew;
            this.guard = guard;
            this.decision = decision;
            this.scoresHash = scoresHash;
        }
    }

    public final long sequenceNumber;
    public final String prevCertificateHash;
    public final long timestampMs;
    public final String treesModelHash;
    public final String onnxModelHash;
    public final String strategy;
    public final long oldBaselineVersion;
    public final long newBaselineVersion;
    public final List<KeyCorrection> corrections;
    public final List<Entry> entries;
    public final String certificateHash;

    @JsonCreator
    public RepairCertificate(
            @JsonProperty("sequenceNumber") long sequenceNumber,
            @JsonProperty("prevCertificateHash") String prevCertificateHash,
            @JsonProperty("timestampMs") long timestampMs,
            @JsonProperty("treesModelHash") String treesModelHash,
            @JsonProperty("onnxModelHash") String onnxModelHash,
            @JsonProperty("strategy") String strategy,
            @JsonProperty("oldBaselineVersion") long oldBaselineVersion,
            @JsonProperty("newBaselineVersion") long newBaselineVersion,
            @JsonProperty("corrections") List<KeyCorrection> corrections,
            @JsonProperty("entries") List<Entry> entries,
            @JsonProperty("certificateHash") String certificateHash) {
        this.sequenceNumber = sequenceNumber;
        this.prevCertificateHash = prevCertificateHash;
        this.timestampMs = timestampMs;
        this.treesModelHash = treesModelHash;
        this.onnxModelHash = onnxModelHash;
        this.strategy = strategy;
        this.oldBaselineVersion = oldBaselineVersion;
        this.newBaselineVersion = newBaselineVersion;
        this.corrections = corrections;
        this.entries = entries;
        this.certificateHash = certificateHash;
    }

    public static String encodeDouble(double v) {
        return Double.toString(v);
    }

    public static String[] encodeDoubles(double[] arr) {
        String[] out = new String[arr.length];
        for (int i = 0; i < arr.length; i++) {
            out[i] = Double.toString(arr[i]);
        }
        return out;
    }

    public static double decodeDouble(String s) {
        if ("Infinity".equals(s)) return Double.POSITIVE_INFINITY;
        if ("-Infinity".equals(s)) return Double.NEGATIVE_INFINITY;
        if ("NaN".equals(s)) return Double.NaN;
        return Double.parseDouble(s);
    }

    public static String sha256Hex(byte[] bytes) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest(bytes);
            StringBuilder sb = new StringBuilder(digest.length * 2);
            for (byte b : digest) {
                sb.append(Character.forDigit((b >> 4) & 0xF, 16));
                sb.append(Character.forDigit(b & 0xF, 16));
            }
            return sb.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    public static String hashScoresAndFlags(double[] scores, boolean[] flags, int[] rowIndices, int start, int count) {
        ByteBuffer buf = ByteBuffer.allocate(count * (8 + 1));
        for (int i = 0; i < count; i++) {
            int idx = rowIndices[start + i];
            buf.putDouble(scores[idx]);
            buf.put((byte) (flags[idx] ? 1 : 0));
        }
        return sha256Hex(buf.array());
    }

    public static String computeCanonicalHash(
            long sequenceNumber,
            String prevCertificateHash,
            long timestampMs,
            String treesModelHash,
            String onnxModelHash,
            String strategy,
            long oldBaselineVersion,
            long newBaselineVersion,
            List<KeyCorrection> corrections,
            List<Entry> entries) {
        StringBuilder sb = new StringBuilder(4096);
        sb.append("v1|")
                .append(sequenceNumber).append('|')
                .append(prevCertificateHash).append('|')
                .append(timestampMs).append('|')
                .append(treesModelHash).append('|')
                .append(onnxModelHash).append('|')
                .append(strategy).append('|')
                .append(oldBaselineVersion).append('|')
                .append(newBaselineVersion).append('\n');
        for (KeyCorrection c : corrections) {
            sb.append("C|").append(c.keyId).append('|').append(c.keyName).append('|')
                    .append(c.countBefore).append('|').append(join(c.meanBefore)).append('|').append(join(c.m2Before)).append('|')
                    .append(c.nB).append('|').append(join(c.meanB)).append('|').append(join(c.m2B)).append('|')
                    .append(c.countAfter).append('|').append(join(c.meanAfter)).append('|').append(join(c.m2After)).append('\n');
        }
        for (Entry e : entries) {
            sb.append("E|").append(e.batchId).append('|').append(e.keyId).append('|').append(e.keyName).append('|')
                    .append(e.rowCount).append('|')
                    .append(join(e.m)).append('|').append(join(e.zMax)).append('|')
                    .append(join(e.meanOld)).append('|').append(join(e.stdOld)).append('|')
                    .append(join(e.meanNew)).append('|').append(join(e.stdNew)).append('|')
                    .append(join(e.guard)).append('|')
                    .append(e.decision).append('|').append(e.scoresHash).append('\n');
        }
        return sha256Hex(sb.toString().getBytes(StandardCharsets.UTF_8));
    }

    public String recomputeHash() {
        return computeCanonicalHash(
                sequenceNumber, prevCertificateHash, timestampMs,
                treesModelHash, onnxModelHash, strategy,
                oldBaselineVersion, newBaselineVersion,
                corrections, entries);
    }

    private static String join(String[] arr) {
        if (arr == null) return "";
        return String.join(",", arr);
    }

    public static RepairCertificate sign(
            long sequenceNumber,
            String prevCertificateHash,
            long timestampMs,
            String treesModelHash,
            String onnxModelHash,
            String strategy,
            long oldBaselineVersion,
            long newBaselineVersion,
            List<KeyCorrection> corrections,
            List<Entry> entries) {
        String h = computeCanonicalHash(
                sequenceNumber, prevCertificateHash, timestampMs,
                treesModelHash, onnxModelHash, strategy,
                oldBaselineVersion, newBaselineVersion,
                corrections, entries);
        return new RepairCertificate(
                sequenceNumber, prevCertificateHash, timestampMs,
                treesModelHash, onnxModelHash, strategy,
                oldBaselineVersion, newBaselineVersion,
                corrections, entries, h);
    }
}
