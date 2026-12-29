package com.sbr.engine;

import com.sbr.core.BaselineSnapshot;
import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorSpecies;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.FloatBuffer;

/**
 * Off-heap SIMD join using Java Vector API (jdk.incubator.vector.DoubleVector).
 * Gathers baseline statistics from off-heap MemorySegment into scratch lanes, computes
 * z-scores with SIMD arithmetic, masks zero-variance keys, and writes into direct FloatBuffer.
 */
public final class OffHeapSimdJoin implements JoinStrategy {

    private static final VectorSpecies<Double> SPECIES = DoubleVector.SPECIES_PREFERRED;
    private static final int LANES = SPECIES.length();

    private final BaselineSnapshot snapshot;
    private final double[] meanBuf0 = new double[LANES];
    private final double[] meanBuf1 = new double[LANES];
    private final double[] meanBuf2 = new double[LANES];
    private final double[] invStdBuf0 = new double[LANES];
    private final double[] invStdBuf1 = new double[LANES];
    private final double[] invStdBuf2 = new double[LANES];
    private final double[] outBuf0 = new double[LANES];
    private final double[] outBuf1 = new double[LANES];
    private final double[] outBuf2 = new double[LANES];

    public OffHeapSimdJoin(BaselineSnapshot snapshot) {
        this.snapshot = snapshot;
    }

    @Override
    public String name() {
        return "offheap_simd";
    }

    public static int vectorLanes() {
        return LANES;
    }

    @Override
    public void buildFeatures(int[] keyIds,
                              double[] cpu,
                              double[] mem,
                              double[] latency,
                              int[] statusCode,
                              int count,
                              FloatBuffer outFeatures) {
        MemorySegment seg = snapshot.segment();
        long m0 = snapshot.offMean(0), m1 = snapshot.offMean(1), m2 = snapshot.offMean(2);
        long i0 = snapshot.offInvStd(0), i1 = snapshot.offInvStd(1), i2 = snapshot.offInvStd(2);
        long s0 = snapshot.offStd(0), s1 = snapshot.offStd(1), s2 = snapshot.offStd(2);

        DoubleVector zero = DoubleVector.zero(SPECIES);
        int i = 0;
        int bound = SPECIES.loopBound(count);
        for (; i < bound; i += LANES) {
            for (int lane = 0; lane < LANES; lane++) {
                long off = (long) keyIds[i + lane] * 8L;
                meanBuf0[lane] = seg.get(ValueLayout.JAVA_DOUBLE, m0 + off);
                meanBuf1[lane] = seg.get(ValueLayout.JAVA_DOUBLE, m1 + off);
                meanBuf2[lane] = seg.get(ValueLayout.JAVA_DOUBLE, m2 + off);
                // invStd is 0.0 whenever std <= 0.0, so multiplying gives exact 0.0 cleanly.
                invStdBuf0[lane] = seg.get(ValueLayout.JAVA_DOUBLE, i0 + off);
                invStdBuf1[lane] = seg.get(ValueLayout.JAVA_DOUBLE, i1 + off);
                invStdBuf2[lane] = seg.get(ValueLayout.JAVA_DOUBLE, i2 + off);
            }

            DoubleVector vCpu = DoubleVector.fromArray(SPECIES, cpu, i);
            DoubleVector vMem = DoubleVector.fromArray(SPECIES, mem, i);
            DoubleVector vLat = DoubleVector.fromArray(SPECIES, latency, i);

            DoubleVector vInv0 = DoubleVector.fromArray(SPECIES, invStdBuf0, 0);
            DoubleVector vInv1 = DoubleVector.fromArray(SPECIES, invStdBuf1, 0);
            DoubleVector vInv2 = DoubleVector.fromArray(SPECIES, invStdBuf2, 0);

            VectorMask<Double> valid0 = vInv0.compare(jdk.incubator.vector.VectorOperators.GT, zero);
            VectorMask<Double> valid1 = vInv1.compare(jdk.incubator.vector.VectorOperators.GT, zero);
            VectorMask<Double> valid2 = vInv2.compare(jdk.incubator.vector.VectorOperators.GT, zero);

            DoubleVector z0 = zero.blend(vCpu.sub(DoubleVector.fromArray(SPECIES, meanBuf0, 0)).mul(vInv0), valid0);
            DoubleVector z1 = zero.blend(vMem.sub(DoubleVector.fromArray(SPECIES, meanBuf1, 0)).mul(vInv1), valid1);
            DoubleVector z2 = zero.blend(vLat.sub(DoubleVector.fromArray(SPECIES, meanBuf2, 0)).mul(vInv2), valid2);

            z0.intoArray(outBuf0, 0);
            z1.intoArray(outBuf1, 0);
            z2.intoArray(outBuf2, 0);

            for (int lane = 0; lane < LANES; lane++) {
                int base = (i + lane) * 4;
                outFeatures.put(base, (float) outBuf0[lane]);
                outFeatures.put(base + 1, (float) outBuf1[lane]);
                outFeatures.put(base + 2, (float) outBuf2[lane]);
                outFeatures.put(base + 3, statusCode[i + lane] >= ERROR_STATUS_THRESHOLD ? 1.0f : 0.0f);
            }
        }

        // Scalar tail
        for (; i < count; i++) {
            long off = (long) keyIds[i] * 8L;
            double std0 = seg.get(ValueLayout.JAVA_DOUBLE, s0 + off);
            double std1 = seg.get(ValueLayout.JAVA_DOUBLE, s1 + off);
            double std2 = seg.get(ValueLayout.JAVA_DOUBLE, s2 + off);

            double z0 = std0 > 0.0 ? (cpu[i] - seg.get(ValueLayout.JAVA_DOUBLE, m0 + off)) * seg.get(ValueLayout.JAVA_DOUBLE, i0 + off) : 0.0;
            double z1 = std1 > 0.0 ? (mem[i] - seg.get(ValueLayout.JAVA_DOUBLE, m1 + off)) * seg.get(ValueLayout.JAVA_DOUBLE, i1 + off) : 0.0;
            double z2 = std2 > 0.0 ? (latency[i] - seg.get(ValueLayout.JAVA_DOUBLE, m2 + off)) * seg.get(ValueLayout.JAVA_DOUBLE, i2 + off) : 0.0;

            int base = i * 4;
            outFeatures.put(base, (float) z0);
            outFeatures.put(base + 1, (float) z1);
            outFeatures.put(base + 2, (float) z2);
            outFeatures.put(base + 3, statusCode[i] >= ERROR_STATUS_THRESHOLD ? 1.0f : 0.0f);
        }
    }
}
