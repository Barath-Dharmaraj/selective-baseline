package com.sbr.cert;

import java.security.MessageDigest;
import java.util.Arrays;

/**
 * Zero-allocation binary certificate writer using a single reusable backing array.
 * Records corrections, per-batch bulk digests, and per-(batch, key) entries directly
 * into primitive bytes with no per-entry Java objects or strings on the hot path.
 */
public final class BinaryCertWriter {

    private byte[] header = new byte[BinaryCertFormat.HEADER_SIZE];
    private byte[] corrBuf = new byte[256 * BinaryCertFormat.CORR_SIZE];
    private byte[] batchBuf = new byte[64 * BinaryCertFormat.BATCH_DIGEST_SIZE];
    private byte[] entryBuf = new byte[4096 * BinaryCertFormat.ENTRY_SIZE];
    private int corrPos = 0, corrCount = 0;
    private int batchPos = 0, batchCount = 0;
    private int entryPos = 0, entryCount = 0;
    private final MessageDigest sha = BinaryCertFormat.newSha256();
    private final byte[] lastHash = new byte[BinaryCertFormat.HASH_SIZE];

    public void begin(long seq,
                      byte[] prevHash,
                      long timestampMs,
                      byte[] treesHash,
                      byte[] onnxHash,
                      byte strategyCode,
                      long oldBaselineVersion,
                      long newBaselineVersion) {
        corrPos = 0; corrCount = 0;
        batchPos = 0; batchCount = 0;
        entryPos = 0; entryCount = 0;

        int p = 0;
        p = putInt(header, p, BinaryCertFormat.MAGIC);
        p = putInt(header, p, BinaryCertFormat.VERSION);
        p = putLong(header, p, seq);
        System.arraycopy(prevHash, 0, header, p, BinaryCertFormat.HASH_SIZE); p += 32;
        p = putLong(header, p, timestampMs);
        System.arraycopy(treesHash, 0, header, p, BinaryCertFormat.HASH_SIZE); p += 32;
        System.arraycopy(onnxHash, 0, header, p, BinaryCertFormat.HASH_SIZE); p += 32;
        header[p++] = strategyCode;
        p = putLong(header, p, oldBaselineVersion);
        putLong(header, p, newBaselineVersion);
    }

    public void addCorrection(int keyId,
                              long countBefore,
                              double mA0, double mA1, double mA2,
                              double m2A0, double m2A1, double m2A2,
                              long nB,
                              double mB0, double mB1, double mB2,
                              double m2B0, double m2B1, double m2B2,
                              long countAfter,
                              double mR0, double mR1, double mR2,
                              double m2R0, double m2R1, double m2R2) {
        ensureCorr(BinaryCertFormat.CORR_SIZE);
        int p = corrPos;
        p = putInt(corrBuf, p, keyId);
        p = putLong(corrBuf, p, countBefore);
        p = putDouble(corrBuf, p, mA0); p = putDouble(corrBuf, p, mA1); p = putDouble(corrBuf, p, mA2);
        p = putDouble(corrBuf, p, m2A0); p = putDouble(corrBuf, p, m2A1); p = putDouble(corrBuf, p, m2A2);
        p = putLong(corrBuf, p, nB);
        p = putDouble(corrBuf, p, mB0); p = putDouble(corrBuf, p, mB1); p = putDouble(corrBuf, p, mB2);
        p = putDouble(corrBuf, p, m2B0); p = putDouble(corrBuf, p, m2B1); p = putDouble(corrBuf, p, m2B2);
        p = putLong(corrBuf, p, countAfter);
        p = putDouble(corrBuf, p, mR0); p = putDouble(corrBuf, p, mR1); p = putDouble(corrBuf, p, mR2);
        p = putDouble(corrBuf, p, m2R0); p = putDouble(corrBuf, p, m2R1); p = putDouble(corrBuf, p, m2R2);
        corrPos = p;
        corrCount++;
    }

    public void addBatchDigest(long batchId, byte[] digest32) {
        ensureBatch(BinaryCertFormat.BATCH_DIGEST_SIZE);
        int p = batchPos;
        p = putLong(batchBuf, p, batchId);
        System.arraycopy(digest32, 0, batchBuf, p, BinaryCertFormat.HASH_SIZE);
        batchPos = p + BinaryCertFormat.HASH_SIZE;
        batchCount++;
    }

    public void addEntry(long batchId,
                         int keyId,
                         int rowCount,
                         double m0, double m1, double m2,
                         double z0, double z1, double z2,
                         double muO0, double muO1, double muO2,
                         double sdO0, double sdO1, double sdO2,
                         double muN0, double muN1, double muN2,
                         double sdN0, double sdN1, double sdN2,
                         double g0, double g1, double g2,
                         byte decisionCode) {
        ensureEntry(BinaryCertFormat.ENTRY_SIZE);
        int p = entryPos;
        p = putLong(entryBuf, p, batchId);
        p = putInt(entryBuf, p, keyId);
        p = putInt(entryBuf, p, rowCount);
        p = putDouble(entryBuf, p, m0); p = putDouble(entryBuf, p, m1); p = putDouble(entryBuf, p, m2);
        p = putDouble(entryBuf, p, z0); p = putDouble(entryBuf, p, z1); p = putDouble(entryBuf, p, z2);
        p = putDouble(entryBuf, p, muO0); p = putDouble(entryBuf, p, muO1); p = putDouble(entryBuf, p, muO2);
        p = putDouble(entryBuf, p, sdO0); p = putDouble(entryBuf, p, sdO1); p = putDouble(entryBuf, p, sdO2);
        p = putDouble(entryBuf, p, muN0); p = putDouble(entryBuf, p, muN1); p = putDouble(entryBuf, p, muN2);
        p = putDouble(entryBuf, p, sdN0); p = putDouble(entryBuf, p, sdN1); p = putDouble(entryBuf, p, sdN2);
        p = putDouble(entryBuf, p, g0); p = putDouble(entryBuf, p, g1); p = putDouble(entryBuf, p, g2);
        entryBuf[p++] = decisionCode;
        entryPos = p;
        entryCount++;
    }

    public byte[] finish() {
        int countOff = BinaryCertFormat.HEADER_SIZE - 12;
        putInt(header, countOff, corrCount);
        putInt(header, countOff + 4, batchCount);
        putInt(header, countOff + 8, entryCount);

        int payloadLen = BinaryCertFormat.HEADER_SIZE + corrPos + batchPos + entryPos;
        byte[] out = new byte[payloadLen + BinaryCertFormat.HASH_SIZE];
        int p = 0;
        System.arraycopy(header, 0, out, p, BinaryCertFormat.HEADER_SIZE); p += BinaryCertFormat.HEADER_SIZE;
        System.arraycopy(corrBuf, 0, out, p, corrPos); p += corrPos;
        System.arraycopy(batchBuf, 0, out, p, batchPos); p += batchPos;
        System.arraycopy(entryBuf, 0, out, p, entryPos);

        sha.reset();
        sha.update(out, 0, payloadLen);
        byte[] h = sha.digest();
        System.arraycopy(h, 0, out, payloadLen, BinaryCertFormat.HASH_SIZE);
        System.arraycopy(h, 0, lastHash, 0, BinaryCertFormat.HASH_SIZE);
        return out;
    }

    public byte[] lastHashBytes() {
        return lastHash;
    }

    public int entryCount() {
        return entryCount;
    }

    private void ensureCorr(int add) {
        if (corrPos + add > corrBuf.length) {
            corrBuf = Arrays.copyOf(corrBuf, Math.max(corrBuf.length * 2, corrPos + add));
        }
    }

    private void ensureBatch(int add) {
        if (batchPos + add > batchBuf.length) {
            batchBuf = Arrays.copyOf(batchBuf, Math.max(batchBuf.length * 2, batchPos + add));
        }
    }

    private void ensureEntry(int add) {
        if (entryPos + add > entryBuf.length) {
            entryBuf = Arrays.copyOf(entryBuf, Math.max(entryBuf.length * 2, entryPos + add));
        }
    }

    private static int putInt(byte[] b, int p, int v) {
        b[p] = (byte) (v >>> 24);
        b[p + 1] = (byte) (v >>> 16);
        b[p + 2] = (byte) (v >>> 8);
        b[p + 3] = (byte) v;
        return p + 4;
    }

    private static int putLong(byte[] b, int p, long v) {
        b[p] = (byte) (v >>> 56);
        b[p + 1] = (byte) (v >>> 48);
        b[p + 2] = (byte) (v >>> 40);
        b[p + 3] = (byte) (v >>> 32);
        b[p + 4] = (byte) (v >>> 24);
        b[p + 5] = (byte) (v >>> 16);
        b[p + 6] = (byte) (v >>> 8);
        b[p + 7] = (byte) v;
        return p + 8;
    }

    private static int putDouble(byte[] b, int p, double d) {
        return putLong(b, p, Double.doubleToRawLongBits(d));
    }
}
