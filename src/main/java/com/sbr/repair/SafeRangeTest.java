package com.sbr.repair;

import com.sbr.engine.MicroBatch;

public final class SafeRangeTest {

    public enum Strategy {
        FULL_REPLAY,
        MATCHING_KEYS,
        SAFE_RANGE
    }

    private SafeRangeTest() {
    }

    /**
     * Tests whether every continuous feature (cpu, mem, latency) in a (batch, key) slice
     * is provably unaffected by changing from (meanUsed, stdUsed) to (meanNew, stdNew).
     * Records per-feature diagnostics onto the KeyMarginState for UI inspection.
     */
    public static boolean evaluate(MicroBatch.KeyMarginState state,
                                   double meanNew0, double meanNew1, double meanNew2,
                                   double stdNew0, double stdNew1, double stdNew2) {
        double[] mNew = {meanNew0, meanNew1, meanNew2};
        double[] sNew = {stdNew0, stdNew1, stdNew2};
        boolean allSafe = true;

        for (int f = 0; f < 3; f++) {
            double muOld = state.meanUsed[f];
            double sdOld = state.stdUsed[f];
            double muNew = mNew[f];
            double sdNew = sNew[f];
            double mj = state.m[f];
            double zj = state.zMax[f];

            state.lastMeanNew[f] = muNew;
            state.lastStdNew[f] = sdNew;

            // Explicit zero-variance guard: always rescore.
            if (sdOld <= 0.0 || sdNew <= 0.0 || !Double.isFinite(sdOld) || !Double.isFinite(sdNew)) {
                state.lastLhs[f] = Double.NaN;
                state.lastGuard[f] = 0.0;
                state.lastRhs[f] = 0.0;
                state.lastFeatureSafe[f] = false;
                allSafe = false;
                continue;
            }

            // No tree split on this continuous feature along any path in this slice.
            if (Double.isInfinite(mj)) {
                state.lastLhs[f] = Math.abs(muNew - muOld) + zj * Math.abs(sdNew - sdOld);
                state.lastGuard[f] = 0.0;
                state.lastRhs[f] = Double.POSITIVE_INFINITY;
                state.lastFeatureSafe[f] = true;
                continue;
            }

            if (mj <= 0.0) {
                state.lastLhs[f] = Math.abs(muNew - muOld) + zj * Math.abs(sdNew - sdOld);
                state.lastGuard[f] = 0.0;
                state.lastRhs[f] = 0.0;
                state.lastFeatureSafe[f] = false;
                allSafe = false;
                continue;
            }

            double lhs = Math.abs(muNew - muOld) + zj * Math.abs(sdNew - sdOld);
            double zUpper = Math.max(1.0, zj + Math.min(mj, 1e6));
            double scale = Math.max(1.0, Math.max(Math.max(Math.abs(muOld), Math.abs(muNew)), Math.max(sdOld, sdNew)));
            double guard = 2e-6 * zUpper * sdNew + 1e-9 * scale;
            double rhs = mj * sdNew;
            boolean safe = (lhs + guard) < rhs;

            state.lastLhs[f] = lhs;
            state.lastGuard[f] = guard;
            state.lastRhs[f] = rhs;
            state.lastFeatureSafe[f] = safe;
            if (!safe) {
                allSafe = false;
            }
        }
        return allSafe;
    }
}
