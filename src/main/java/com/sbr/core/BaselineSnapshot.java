package com.sbr.core;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Immutable, reference-counted, off-heap per-key baseline snapshot stored in SoA layout:
 * count, mean[3], M2[3], std[3], invStd[3] indexed by dense keyId.
 * Off-heap MemorySegment is freed only when refCount drops to zero.
 */
public final class BaselineSnapshot implements AutoCloseable {

    public static final int N_CONT = 3; // cpu, mem, latency

    private final long versionId;
    private final long parentVersionId;
    private final int keyCount;
    private final Arena arena;
    private final MemorySegment segment;
    private final long offCounts;
    private final long[] offMean = new long[N_CONT];
    private final long[] offM2 = new long[N_CONT];
    private final long[] offStd = new long[N_CONT];
    private final long[] offInvStd = new long[N_CONT];

    private final AtomicInteger refCount = new AtomicInteger(1);
    private final AtomicBoolean freed = new AtomicBoolean(false);
    private final long createdAtMs = System.currentTimeMillis();

    public static final class KeyStats {
        public final long count;
        public final double meanCpu, meanMem, meanLat;
        public final double m2Cpu, m2Mem, m2Lat;
        public final double stdCpu, stdMem, stdLat;

        public KeyStats(long count,
                        double meanCpu, double meanMem, double meanLat,
                        double m2Cpu, double m2Mem, double m2Lat,
                        double stdCpu, double stdMem, double stdLat) {
            this.count = count;
            this.meanCpu = meanCpu;
            this.meanMem = meanMem;
            this.meanLat = meanLat;
            this.m2Cpu = m2Cpu;
            this.m2Mem = m2Mem;
            this.m2Lat = m2Lat;
            this.stdCpu = stdCpu;
            this.stdMem = stdMem;
            this.stdLat = stdLat;
        }

        public double mean(int feat) {
            return switch (feat) {
                case 0 -> meanCpu;
                case 1 -> meanMem;
                default -> meanLat;
            };
        }

        public double std(int feat) {
            return switch (feat) {
                case 0 -> stdCpu;
                case 1 -> stdMem;
                default -> stdLat;
            };
        }

        public double m2(int feat) {
            return switch (feat) {
                case 0 -> m2Cpu;
                case 1 -> m2Mem;
                default -> m2Lat;
            };
        }
    }

    public static final class DeltaAccumulator {
        public final int keyId;
        public long n;
        public final double[] mean = new double[N_CONT];
        public final double[] m2 = new double[N_CONT];

        public DeltaAccumulator(int keyId) {
            this.keyId = keyId;
        }

        public void add(double cpu, double mem, double lat) {
            n++;
            double d0 = cpu - mean[0];
            mean[0] += d0 / n;
            m2[0] += d0 * (cpu - mean[0]);

            double d1 = mem - mean[1];
            mean[1] += d1 / n;
            m2[1] += d1 * (mem - mean[1]);

            double d2 = lat - mean[2];
            mean[2] += d2 / n;
            m2[2] += d2 * (lat - mean[2]);
        }
    }

    private BaselineSnapshot(long versionId, long parentVersionId, int keyCount) {
        this.versionId = versionId;
        this.parentVersionId = parentVersionId;
        this.keyCount = keyCount;
        this.arena = Arena.ofShared();
        long stride = (long) keyCount * 8L;
        long off = 0;
        this.offCounts = off; off += stride;
        for (int f = 0; f < N_CONT; f++) {
            this.offMean[f] = off; off += stride;
        }
        for (int f = 0; f < N_CONT; f++) {
            this.offM2[f] = off; off += stride;
        }
        for (int f = 0; f < N_CONT; f++) {
            this.offStd[f] = off; off += stride;
        }
        for (int f = 0; f < N_CONT; f++) {
            this.offInvStd[f] = off; off += stride;
        }
        this.segment = arena.allocate(Math.max(8L, off), 64);
    }

    public static BaselineSnapshot fromArrowNormalRows(long versionId, ParquetArrowLoader.LoadedTable table) {
        int keyCount = table.dictionary.size();
        BaselineSnapshot snap = new BaselineSnapshot(versionId, -1L, keyCount);
        long[] counts = new long[keyCount];
        double[][] mean = new double[N_CONT][keyCount];
        double[][] m2 = new double[N_CONT][keyCount];

        // Single-pass Welford over normal historical rows (is_anomaly == 0)
        for (int i = 0; i < table.rowCount; i++) {
            if (table.isAnomaly.get(i) != 0) {
                continue;
            }
            int k = table.keyId.get(i);
            long n = ++counts[k];
            double cpu = table.cpu.get(i);
            double mem = table.mem.get(i);
            double lat = table.latency.get(i);

            double d0 = cpu - mean[0][k];
            mean[0][k] += d0 / n;
            m2[0][k] += d0 * (cpu - mean[0][k]);

            double d1 = mem - mean[1][k];
            mean[1][k] += d1 / n;
            m2[1][k] += d1 * (mem - mean[1][k]);

            double d2 = lat - mean[2][k];
            mean[2][k] += d2 / n;
            m2[2][k] += d2 * (lat - mean[2][k]);
        }

        for (int k = 0; k < keyCount; k++) {
            snap.writeKey(k, counts[k],
                    mean[0][k], mean[1][k], mean[2][k],
                    m2[0][k], m2[1][k], m2[2][k]);
        }
        return snap;
    }

    public static BaselineSnapshot empty(long versionId, int keyCount) {
        return new BaselineSnapshot(versionId, -1L, keyCount);
    }

    public BaselineSnapshot applyAdmit(long newVersionId, Iterable<DeltaAccumulator> deltas) {
        BaselineSnapshot next = new BaselineSnapshot(newVersionId, this.versionId, this.keyCount);
        MemorySegment.copy(this.segment, 0, next.segment, 0, this.segment.byteSize());

        for (DeltaAccumulator b : deltas) {
            if (b.n <= 0) {
                continue;
            }
            int k = b.keyId;
            long nA = next.count(k);
            long nB = b.n;
            long nR = nA + nB;

            double[] meanR = new double[N_CONT];
            double[] m2R = new double[N_CONT];
            for (int f = 0; f < N_CONT; f++) {
                if (nA == 0) {
                    meanR[f] = b.mean[f];
                    m2R[f] = Math.max(0.0, b.m2[f]);
                } else {
                    double meanA = next.mean(k, f);
                    double m2A = next.m2(k, f);
                    double delta = b.mean[f] - meanA;
                    meanR[f] = meanA + delta * ((double) nB / nR);
                    m2R[f] = Math.max(0.0, m2A + b.m2[f] + delta * delta * ((double) nA * nB / nR));
                }
            }
            next.writeKey(k, nR, meanR[0], meanR[1], meanR[2], m2R[0], m2R[1], m2R[2]);
        }
        return next;
    }

    /**
     * Exact reverse Chan removal:
     * nR = nA - nB
     * meanR = (nA * meanA - nB * meanB) / nR
     * M2R = M2A - M2B - (meanB - meanR)^2 * nR * nB / nA
     */
    public BaselineSnapshot applyRemove(long newVersionId, Iterable<DeltaAccumulator> removals) {
        BaselineSnapshot next = new BaselineSnapshot(newVersionId, this.versionId, this.keyCount);
        MemorySegment.copy(this.segment, 0, next.segment, 0, this.segment.byteSize());

        for (DeltaAccumulator b : removals) {
            if (b.n <= 0) {
                continue;
            }
            int k = b.keyId;
            long nA = next.count(k);
            long nB = b.n;
            long nR = nA - nB;
            if (nR <= 0) {
                next.writeKey(k, 0L, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                continue;
            }

            double[] meanR = new double[N_CONT];
            double[] m2R = new double[N_CONT];
            for (int f = 0; f < N_CONT; f++) {
                double meanA = next.mean(k, f);
                double m2A = next.m2(k, f);
                double mr = (nA * meanA - nB * b.mean[f]) / nR;
                meanR[f] = mr;
                if (nR < 2) {
                    m2R[f] = 0.0;
                } else {
                    double d = b.mean[f] - mr;
                    double rawM2 = m2A - b.m2[f] - (d * d) * ((double) nR * nB / nA);
                    m2R[f] = rawM2 <= 0.0 || !Double.isFinite(rawM2) ? 0.0 : rawM2;
                }
            }
            next.writeKey(k, nR, meanR[0], meanR[1], meanR[2], m2R[0], m2R[1], m2R[2]);
        }
        return next;
    }

    private void writeKey(int keyId,
                          long count,
                          double mean0, double mean1, double mean2,
                          double m20, double m21, double m22) {
        long off = (long) keyId * 8L;
        segment.set(ValueLayout.JAVA_LONG, offCounts + off, count);
        segment.set(ValueLayout.JAVA_DOUBLE, offMean[0] + off, mean0);
        segment.set(ValueLayout.JAVA_DOUBLE, offMean[1] + off, mean1);
        segment.set(ValueLayout.JAVA_DOUBLE, offMean[2] + off, mean2);
        segment.set(ValueLayout.JAVA_DOUBLE, offM2[0] + off, m20);
        segment.set(ValueLayout.JAVA_DOUBLE, offM2[1] + off, m21);
        segment.set(ValueLayout.JAVA_DOUBLE, offM2[2] + off, m22);

        double[] m2s = {m20, m21, m22};
        for (int f = 0; f < N_CONT; f++) {
            double std = (count >= 2 && m2s[f] > 0.0) ? Math.sqrt(m2s[f] / (count - 1)) : 0.0;
            double invStd = std > 0.0 ? 1.0 / std : 0.0;
            segment.set(ValueLayout.JAVA_DOUBLE, offStd[f] + off, std);
            segment.set(ValueLayout.JAVA_DOUBLE, offInvStd[f] + off, invStd);
        }
    }

    public long count(int keyId) {
        return segment.get(ValueLayout.JAVA_LONG, offCounts + (long) keyId * 8L);
    }

    public double mean(int keyId, int feat) {
        return segment.get(ValueLayout.JAVA_DOUBLE, offMean[feat] + (long) keyId * 8L);
    }

    public double m2(int keyId, int feat) {
        return segment.get(ValueLayout.JAVA_DOUBLE, offM2[feat] + (long) keyId * 8L);
    }

    public double std(int keyId, int feat) {
        return segment.get(ValueLayout.JAVA_DOUBLE, offStd[feat] + (long) keyId * 8L);
    }

    public double invStd(int keyId, int feat) {
        return segment.get(ValueLayout.JAVA_DOUBLE, offInvStd[feat] + (long) keyId * 8L);
    }

    public KeyStats keyStats(int keyId) {
        return new KeyStats(
                count(keyId),
                mean(keyId, 0), mean(keyId, 1), mean(keyId, 2),
                m2(keyId, 0), m2(keyId, 1), m2(keyId, 2),
                std(keyId, 0), std(keyId, 1), std(keyId, 2)
        );
    }

    public MemorySegment segment() {
        return segment;
    }

    public long offMean(int feat) {
        return offMean[feat];
    }

    public long offStd(int feat) {
        return offStd[feat];
    }

    public long offInvStd(int feat) {
        return offInvStd[feat];
    }

    public long versionId() {
        return versionId;
    }

    public long parentVersionId() {
        return parentVersionId;
    }

    public int keyCount() {
        return keyCount;
    }

    public long offHeapBytes() {
        return freed.get() ? 0L : segment.byteSize();
    }

    public long createdAtMs() {
        return createdAtMs;
    }

    public int refCount() {
        return refCount.get();
    }

    public boolean isFreed() {
        return freed.get();
    }

    public BaselineSnapshot retain() {
        while (true) {
            int cur = refCount.get();
            if (cur <= 0) {
                throw new IllegalStateException("Cannot retain freed baseline version " + versionId);
            }
            if (refCount.compareAndSet(cur, cur + 1)) {
                return this;
            }
        }
    }

    public void release() {
        int remaining = refCount.decrementAndGet();
        if (remaining < 0) {
            throw new IllegalStateException("Baseline version " + versionId + " over-released");
        }
        if (remaining == 0 && freed.compareAndSet(false, true)) {
            arena.close();
        }
    }

    @Override
    public void close() {
        release();
    }
}
