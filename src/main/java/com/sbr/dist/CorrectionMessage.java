package com.sbr.dist;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonProperty;

import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.zip.CRC32;

/**
 * Compact per-key correction statistics exchanged between nodes over TCP sockets.
 * Contains ONLY aggregate delta statistics, lineage metadata, and an optional
 * compact binary RepairCertificate (.sbrc bytes) — never raw events.
 */
public final class CorrectionMessage {
    public final long snapshotId;
    public final long sequenceNumber;
    public final String sourceNodeId;
    public final int partitionId;
    public final int keyId;
    public final String compositeKey;
    public final long nB;
    public final double[] meanB;
    public final double[] m2B;
    public final long checksum;
    public final byte[] certificateBinary;

    @JsonCreator
    public CorrectionMessage(
            @JsonProperty("snapshotId") long snapshotId,
            @JsonProperty("sequenceNumber") long sequenceNumber,
            @JsonProperty("sourceNodeId") String sourceNodeId,
            @JsonProperty("partitionId") int partitionId,
            @JsonProperty("keyId") int keyId,
            @JsonProperty("compositeKey") String compositeKey,
            @JsonProperty("nB") long nB,
            @JsonProperty("meanB") double[] meanB,
            @JsonProperty("m2B") double[] m2B,
            @JsonProperty("checksum") long checksum,
            @JsonProperty("certificateBinary") byte[] certificateBinary) {
        this.snapshotId = snapshotId;
        this.sequenceNumber = sequenceNumber;
        this.sourceNodeId = sourceNodeId;
        this.partitionId = partitionId;
        this.keyId = keyId;
        this.compositeKey = compositeKey;
        this.nB = nB;
        this.meanB = meanB;
        this.m2B = m2B;
        this.checksum = checksum;
        this.certificateBinary = certificateBinary;
    }

    public CorrectionMessage(long snapshotId,
                             long sequenceNumber,
                             String sourceNodeId,
                             int partitionId,
                             String compositeKey,
                             long nB,
                             double[] meanB,
                             double[] m2B,
                             long checksum) {
        this(snapshotId, sequenceNumber, sourceNodeId, partitionId, -1, compositeKey, nB, meanB, m2B, checksum, null);
    }

    public static CorrectionMessage create(long snapshotId,
                                           long sequenceNumber,
                                           String sourceNodeId,
                                           int partitionId,
                                           String compositeKey,
                                           long nB,
                                           double[] meanB,
                                           double[] m2B) {
        return createWithCertificate(snapshotId, sequenceNumber, sourceNodeId, partitionId,
                -1, compositeKey, nB, meanB, m2B, null);
    }

    public static CorrectionMessage createWithCertificate(long snapshotId,
                                                          long sequenceNumber,
                                                          String sourceNodeId,
                                                          int partitionId,
                                                          int keyId,
                                                          String compositeKey,
                                                          long nB,
                                                          double[] meanB,
                                                          double[] m2B,
                                                          byte[] certificateBinary) {
        long cs = computeChecksum(snapshotId, sequenceNumber, sourceNodeId, partitionId, compositeKey, nB, meanB, m2B);
        return new CorrectionMessage(snapshotId, sequenceNumber, sourceNodeId, partitionId, keyId,
                compositeKey, nB, meanB, m2B, cs, certificateBinary);
    }

    public boolean verifyChecksum() {
        return checksum == computeChecksum(snapshotId, sequenceNumber, sourceNodeId, partitionId, compositeKey, nB, meanB, m2B);
    }

    public String idempotencyKey() {
        return sourceNodeId + ":" + sequenceNumber;
    }

    private static long computeChecksum(long snapshotId,
                                        long sequenceNumber,
                                        String sourceNodeId,
                                        int partitionId,
                                        String compositeKey,
                                        long nB,
                                        double[] meanB,
                                        double[] m2B) {
        CRC32 crc = new CRC32();
        ByteBuffer buf = ByteBuffer.allocate(8 * 9 + 4);
        buf.putLong(snapshotId);
        buf.putLong(sequenceNumber);
        buf.putInt(partitionId);
        buf.putLong(nB);
        for (int i = 0; i < 3; i++) buf.putDouble(meanB[i]);
        for (int i = 0; i < 3; i++) buf.putDouble(m2B[i]);
        crc.update(buf.array());
        crc.update(sourceNodeId.getBytes(StandardCharsets.UTF_8));
        crc.update(compositeKey.getBytes(StandardCharsets.UTF_8));
        return crc.getValue();
    }
}
