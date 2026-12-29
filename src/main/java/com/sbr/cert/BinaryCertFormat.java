package com.sbr.cert;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.sbr.core.KeyDictionary;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Compact, versioned, canonical binary format (.sbrc) for Repair Certificates.
 *
 * Layout (big-endian):
 *   Header (149 B):
 *     magic (4 B: "SBRC" = 0x53425243)
 *     version (4 B: 1)
 *     sequenceNumber (8 B)
 *     prevCertificateHash (32 B; all zeros for GENESIS)
 *     timestampMs (8 B)
 *     treesModelHash (32 B)
 *     onnxModelHash (32 B)
 *     strategyCode (1 B: 0=SAFE_RANGE, 1=MATCHING_KEYS, 2=FULL_REPLAY)
 *     oldBaselineVersion (8 B)
 *     newBaselineVersion (8 B)
 *     correctionCount (4 B)
 *     batchDigestCount (4 B)
 *     entryCount (4 B)
 *   Correction records (correctionCount * 172 B):
 *     keyId (4 B), countBefore (8 B), meanBefore[3] (24 B), m2Before[3] (24 B),
 *     nB (8 B), meanB[3] (24 B), m2B[3] (24 B),
 *     countAfter (8 B), meanAfter[3] (24 B), m2After[3] (24 B)
 *   Batch digest records (batchDigestCount * 40 B):
 *     batchId (8 B), scoresHash (32 B)
 *   Entry records (entryCount * 185 B):
 *     batchId (8 B), keyId (4 B), rowCount (4 B),
 *     m[3] (24 B), zMax[3] (24 B), meanOld[3] (24 B), stdOld[3] (24 B),
 *     meanNew[3] (24 B), stdNew[3] (24 B), guard[3] (24 B),
 *     decisionCode (1 B: 0=SKIPPED_SAFE_RANGE, 1=RESCORED)
 *   Footer (32 B):
 *     certificateHash (32 B SHA-256 over all preceding bytes)
 */
public final class BinaryCertFormat {

    public static final int MAGIC = 0x53425243; // "SBRC"
    public static final int VERSION = 1;
    public static final int HASH_SIZE = 32;
    public static final int HEADER_SIZE = 4 + 4 + 8 + 32 + 8 + 32 + 32 + 1 + 8 + 8 + 4 + 4 + 4; // 149
    public static final int CORR_SIZE = 4 + 8 + 24 + 24 + 8 + 24 + 24 + 8 + 24 + 24; // 172
    public static final int BATCH_DIGEST_SIZE = 8 + 32; // 40
    public static final int ENTRY_SIZE = 8 + 4 + 4 + 24 * 7 + 1; // 185

    public static final byte STRATEGY_SAFE_RANGE = 0;
    public static final byte STRATEGY_MATCHING_KEYS = 1;
    public static final byte STRATEGY_FULL_REPLAY = 2;

    public static final byte DECISION_SKIPPED = 0;
    public static final byte DECISION_RESCORED = 1;

    public static final byte[] GENESIS_BYTES = new byte[HASH_SIZE];

    public static final class HeaderInfo {
        public int version;
        public long sequenceNumber;
        public byte[] prevHash = new byte[HASH_SIZE];
        public long timestampMs;
        public byte[] treesHash = new byte[HASH_SIZE];
        public byte[] onnxHash = new byte[HASH_SIZE];
        public byte strategyCode;
        public long oldBaselineVersion;
        public long newBaselineVersion;
        public int correctionCount;
        public int batchDigestCount;
        public int entryCount;
        public byte[] certHash = new byte[HASH_SIZE];
        public int correctionsOffset;
        public int batchDigestsOffset;
        public int entriesOffset;
        public int payloadLength;

        public String strategyName() {
            return switch (strategyCode) {
                case STRATEGY_SAFE_RANGE -> "SAFE_RANGE";
                case STRATEGY_MATCHING_KEYS -> "MATCHING_KEYS";
                case STRATEGY_FULL_REPLAY -> "FULL_REPLAY";
                default -> "UNKNOWN";
            };
        }
    }

    private BinaryCertFormat() {
    }

    public static MessageDigest newSha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    public static byte strategyCode(String strategy) {
        return switch (strategy) {
            case "SAFE_RANGE" -> STRATEGY_SAFE_RANGE;
            case "MATCHING_KEYS" -> STRATEGY_MATCHING_KEYS;
            case "FULL_REPLAY" -> STRATEGY_FULL_REPLAY;
            default -> throw new IllegalArgumentException("Unknown strategy: " + strategy);
        };
    }

    public static byte[] hashBatchScoresBulk(double[] scores, boolean[] flags, int size, byte[] scratch, MessageDigest sha) {
        int needed = size * 9;
        byte[] buf = scratch.length >= needed ? scratch : new byte[needed];
        int p = 0;
        for (int i = 0; i < size; i++) {
            long bits = Double.doubleToRawLongBits(scores[i]);
            buf[p++] = (byte) (bits >>> 56);
            buf[p++] = (byte) (bits >>> 48);
            buf[p++] = (byte) (bits >>> 40);
            buf[p++] = (byte) (bits >>> 32);
            buf[p++] = (byte) (bits >>> 24);
            buf[p++] = (byte) (bits >>> 16);
            buf[p++] = (byte) (bits >>> 8);
            buf[p++] = (byte) bits;
            buf[p++] = (byte) (flags[i] ? 1 : 0);
        }
        sha.reset();
        sha.update(buf, 0, needed);
        return sha.digest();
    }

    /**
     * Strictly parses and validates a binary certificate buffer (magic, version, counts,
     * exact length without truncation or trailing bytes, enum codes, and trailing SHA-256).
     * Returns null error string if valid, otherwise an explicit ERR_* reason.
     */
    public static String parseAndValidate(byte[] data, HeaderInfo out, MessageDigest sha) {
        if (data == null || data.length < HEADER_SIZE + HASH_SIZE) {
            return "ERR_BINARY_TRUNCATED_HEADER";
        }
        ByteBuffer bb = ByteBuffer.wrap(data).order(ByteOrder.BIG_ENDIAN);
        int magic = bb.getInt();
        if (magic != MAGIC) {
            return "ERR_BINARY_BAD_MAGIC";
        }
        int ver = bb.getInt();
        if (ver != VERSION) {
            return "ERR_BINARY_BAD_VERSION: " + ver;
        }
        out.version = ver;
        out.sequenceNumber = bb.getLong();
        bb.get(out.prevHash);
        out.timestampMs = bb.getLong();
        bb.get(out.treesHash);
        bb.get(out.onnxHash);
        out.strategyCode = bb.get();
        if (out.strategyCode < 0 || out.strategyCode > 2) {
            return "ERR_BINARY_INVALID_STRATEGY: " + out.strategyCode;
        }
        out.oldBaselineVersion = bb.getLong();
        out.newBaselineVersion = bb.getLong();
        out.correctionCount = bb.getInt();
        out.batchDigestCount = bb.getInt();
        out.entryCount = bb.getInt();
        if (out.correctionCount < 0 || out.batchDigestCount < 0 || out.entryCount < 0) {
            return "ERR_BINARY_CORRUPT_COUNTS";
        }

        long expectedPayload = (long) HEADER_SIZE
                + (long) out.correctionCount * CORR_SIZE
                + (long) out.batchDigestCount * BATCH_DIGEST_SIZE
                + (long) out.entryCount * ENTRY_SIZE;
        long expectedTotal = expectedPayload + HASH_SIZE;
        if (expectedTotal < 0 || expectedTotal > Integer.MAX_VALUE) {
            return "ERR_BINARY_CORRUPT_COUNTS";
        }
        if (data.length < expectedTotal) {
            return "ERR_BINARY_TRUNCATED_PAYLOAD: expected " + expectedTotal + " got " + data.length;
        }
        if (data.length > expectedTotal) {
            return "ERR_BINARY_TRAILING_BYTES: expected " + expectedTotal + " got " + data.length;
        }

        out.correctionsOffset = HEADER_SIZE;
        out.batchDigestsOffset = out.correctionsOffset + out.correctionCount * CORR_SIZE;
        out.entriesOffset = out.batchDigestsOffset + out.batchDigestCount * BATCH_DIGEST_SIZE;
        out.payloadLength = (int) expectedPayload;

        // Validate every entry decision byte before accepting
        int ep = out.entriesOffset;
        for (int i = 0; i < out.entryCount; i++) {
            byte dc = data[ep + ENTRY_SIZE - 1];
            if (dc != DECISION_SKIPPED && dc != DECISION_RESCORED) {
                return "ERR_BINARY_INVALID_DECISION: " + dc + " at entry " + i;
            }
            ep += ENTRY_SIZE;
        }

        System.arraycopy(data, out.payloadLength, out.certHash, 0, HASH_SIZE);
        sha.reset();
        sha.update(data, 0, out.payloadLength);
        byte[] computed = sha.digest();
        if (!Arrays.equals(computed, out.certHash)) {
            return "ERR_CERT_HASH_MISMATCH";
        }
        return null;
    }

    /** Re-signs a mutated binary certificate in-place (for tamper tests only). */
    public static byte[] resign(byte[] payloadPlusHash) {
        int payloadLen = payloadPlusHash.length - HASH_SIZE;
        MessageDigest sha = newSha256();
        sha.update(payloadPlusHash, 0, payloadLen);
        byte[] h = sha.digest();
        System.arraycopy(h, 0, payloadPlusHash, payloadLen, HASH_SIZE);
        return payloadPlusHash;
    }

    public static String toHex(byte[] bytes) {
        StringBuilder sb = new StringBuilder(bytes.length * 2);
        for (byte b : bytes) {
            sb.append(Character.forDigit((b >> 4) & 0xF, 16));
            sb.append(Character.forDigit(b & 0xF, 16));
        }
        return sb.toString();
    }

    public static byte[] fromHex(String hex) {
        if (hex == null || RepairCertificate.GENESIS_HASH.equals(hex)) {
            return Arrays.copyOf(GENESIS_BYTES, HASH_SIZE);
        }
        int len = hex.length();
        byte[] out = new byte[len / 2];
        for (int i = 0; i < len; i += 2) {
            out[i / 2] = (byte) ((Character.digit(hex.charAt(i), 16) << 4)
                    + Character.digit(hex.charAt(i + 1), 16));
        }
        return out;
    }

    /** Human-readable JSON export from compact binary certificate (off the hot path). */
    public static String exportHumanJson(byte[] binaryCert, KeyDictionary dict) throws Exception {
        HeaderInfo h = new HeaderInfo();
        String err = parseAndValidate(binaryCert, h, newSha256());
        if (err != null) {
            throw new IllegalArgumentException("Invalid binary certificate: " + err);
        }
        ByteBuffer bb = ByteBuffer.wrap(binaryCert).order(ByteOrder.BIG_ENDIAN);

        Map<String, Object> root = new LinkedHashMap<>();
        root.put("format", "SBRC-v" + h.version);
        root.put("sequenceNumber", h.sequenceNumber);
        root.put("prevCertificateHash", Arrays.equals(h.prevHash, GENESIS_BYTES) ? "GENESIS" : toHex(h.prevHash));
        root.put("timestampMs", h.timestampMs);
        root.put("treesModelHash", toHex(h.treesHash));
        root.put("onnxModelHash", toHex(h.onnxHash));
        root.put("strategy", h.strategyName());
        root.put("oldBaselineVersion", h.oldBaselineVersion);
        root.put("newBaselineVersion", h.newBaselineVersion);
        root.put("certificateHash", toHex(h.certHash));

        bb.position(h.correctionsOffset);
        List<Map<String, Object>> corrs = new ArrayList<>(h.correctionCount);
        for (int i = 0; i < h.correctionCount; i++) {
            int k = bb.getInt();
            Map<String, Object> cm = new LinkedHashMap<>();
            cm.put("keyId", k);
            cm.put("keyName", dict != null && k >= 0 && k < dict.size() ? dict.nameOf(k) : "key-" + k);
            cm.put("countBefore", bb.getLong());
            cm.put("meanBefore", read3(bb));
            cm.put("m2Before", read3(bb));
            cm.put("nB", bb.getLong());
            cm.put("meanB", read3(bb));
            cm.put("m2B", read3(bb));
            cm.put("countAfter", bb.getLong());
            cm.put("meanAfter", read3(bb));
            cm.put("m2After", read3(bb));
            corrs.add(cm);
        }
        root.put("corrections", corrs);

        bb.position(h.batchDigestsOffset);
        List<Map<String, Object>> bds = new ArrayList<>(h.batchDigestCount);
        byte[] tmpHash = new byte[HASH_SIZE];
        for (int i = 0; i < h.batchDigestCount; i++) {
            long bid = bb.getLong();
            bb.get(tmpHash);
            bds.add(Map.of("batchId", bid, "scoresHash", toHex(tmpHash)));
        }
        root.put("batchDigests", bds);

        bb.position(h.entriesOffset);
        List<Map<String, Object>> entries = new ArrayList<>(h.entryCount);
        for (int i = 0; i < h.entryCount; i++) {
            long bid = bb.getLong();
            int k = bb.getInt();
            int rc = bb.getInt();
            Map<String, Object> em = new LinkedHashMap<>();
            em.put("batchId", bid);
            em.put("keyId", k);
            em.put("keyName", dict != null && k >= 0 && k < dict.size() ? dict.nameOf(k) : "key-" + k);
            em.put("rowCount", rc);
            em.put("m", read3(bb));
            em.put("zMax", read3(bb));
            em.put("meanOld", read3(bb));
            em.put("stdOld", read3(bb));
            em.put("meanNew", read3(bb));
            em.put("stdNew", read3(bb));
            em.put("guard", read3(bb));
            em.put("decision", bb.get() == DECISION_SKIPPED ? "SKIPPED_SAFE_RANGE" : "RESCORED");
            entries.add(em);
        }
        root.put("entries", entries);

        return new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT).writeValueAsString(root);
    }

    private static List<String> read3(ByteBuffer bb) {
        return List.of(Double.toString(bb.getDouble()), Double.toString(bb.getDouble()), Double.toString(bb.getDouble()));
    }
}
