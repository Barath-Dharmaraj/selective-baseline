package com.sbr.engine;

import com.sbr.core.BaselineSnapshot;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.FloatBuffer;

/**
 * Off-heap scalar join reading baseline statistics directly from BaselineSnapshot's MemorySegment
 * and writing float32 features directly into a preallocated direct FloatBuffer.
 */
public final class OffHeapScalarJoin implements JoinStrategy {

    private final BaselineSnapshot snapshot;

    public OffHeapScalarJoin(BaselineSnapshot snapshot) {
        this.snapshot = snapshot;
    }

    @Override
    public String name() {
        return "offheap_scalar";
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
        long s0 = snapshot.offStd(0), s1 = snapshot.offStd(1), s2 = snapshot.offStd(2);
        long i0 = snapshot.offInvStd(0), i1 = snapshot.offInvStd(1), i2 = snapshot.offInvStd(2);

        for (int i = 0; i < count; i++) {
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
