package com.sbr.engine;

import com.sbr.core.BaselineSnapshot;
import com.sbr.core.ParquetArrowLoader;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class Phase4JoinScoringTest {

    @Test
    void allFourJoinStrategiesMatchAndOnnxMatchesTrees() throws Exception {
        try (ParquetArrowLoader.LoadedTable hist = ParquetArrowLoader.load(Path.of("data/historical.parquet"), null);
             ParquetArrowLoader.LoadedTable stream = ParquetArrowLoader.load(Path.of("data/stream.parquet"), hist.dictionary, 513);
             BaselineSnapshot snap = BaselineSnapshot.fromArrowNormalRows(0L, hist);
             BatchScorer scorer = new BatchScorer(Path.of("models/trees.json"), Path.of("models/anomaly_model.onnx"))) {

            // Use 513 rows intentionally to exercise SIMD vector loop + scalar tail!
            int n = stream.rowCount;
            int[] keyIds = new int[n];
            double[] cpu = new double[n];
            double[] mem = new double[n];
            double[] lat = new double[n];
            int[] status = new int[n];
            for (int i = 0; i < n; i++) {
                keyIds[i] = stream.keyId.get(i);
                cpu[i] = stream.cpu.get(i);
                mem[i] = stream.mem.get(i);
                lat[i] = stream.latency.get(i);
                status[i] = stream.statusCode.get(i);
            }

            List<JoinStrategy> strategies = List.of(
                    new JoinStrategy.HashMapJoin(snap, hist.dictionary),
                    new JoinStrategy.PrimitiveArrayJoin(snap),
                    new OffHeapScalarJoin(snap),
                    new OffHeapSimdJoin(snap)
            );

            FloatBuffer refBuf = ByteBuffer.allocateDirect(n * 4 * Float.BYTES)
                    .order(ByteOrder.nativeOrder()).asFloatBuffer();
            strategies.get(0).buildFeatures(keyIds, cpu, mem, lat, status, n, refBuf);

            FloatBuffer testBuf = ByteBuffer.allocateDirect(n * 4 * Float.BYTES)
                    .order(ByteOrder.nativeOrder()).asFloatBuffer();

            for (JoinStrategy s : strategies) {
                testBuf.clear();
                s.buildFeatures(keyIds, cpu, mem, lat, status, n, testBuf);
                for (int i = 0; i < n * 4; i++) {
                    assertEquals(refBuf.get(i), testBuf.get(i), 1e-6f,
                            "Mismatch in strategy " + s.name() + " at index " + i);
                }
            }

            // Score preallocated direct buffer with both ONNX Runtime and flat tree walker
            double[] onnxScores = new double[n];
            boolean[] onnxFlags = new boolean[n];
            scorer.scoreOnnx(refBuf, n, onnxScores, onnxFlags);

            double[] treeScores = new double[n];
            boolean[] treeFlags = new boolean[n];
            scorer.scoreBufferNoMargins(refBuf, n, treeScores, treeFlags);

            for (int i = 0; i < n; i++) {
                assertEquals(onnxScores[i], treeScores[i], 1e-5, "ONNX vs tree mismatch at row " + i);
                assertEquals(onnxFlags[i], treeFlags[i], "Flag mismatch at row " + i);
            }
        }
    }

    @Test
    void simdJoinHandlesZeroVarianceSafely() {
        BaselineSnapshot snap = BaselineSnapshot.empty(0L, 1);
        try (snap) {
            // Count = 0 -> std = 0 for all features
            OffHeapSimdJoin simd = new OffHeapSimdJoin(snap);
            int n = 19; // non-multiple of vector lanes
            int[] keyIds = new int[n];
            double[] cpu = new double[n];
            double[] mem = new double[n];
            double[] lat = new double[n];
            int[] status = new int[n];
            for (int i = 0; i < n; i++) {
                cpu[i] = 55.0 + i;
                mem[i] = 40.0 + i;
                lat[i] = 100.0 + i;
                status[i] = i % 5 == 0 ? 500 : 200;
            }
            FloatBuffer buf = ByteBuffer.allocateDirect(n * 4 * Float.BYTES)
                    .order(ByteOrder.nativeOrder()).asFloatBuffer();
            simd.buildFeatures(keyIds, cpu, mem, lat, status, n, buf);
            for (int i = 0; i < n; i++) {
                assertEquals(0.0f, buf.get(i * 4));
                assertEquals(0.0f, buf.get(i * 4 + 1));
                assertEquals(0.0f, buf.get(i * 4 + 2));
                assertEquals(i % 5 == 0 ? 1.0f : 0.0f, buf.get(i * 4 + 3));
            }
        }
    }
}
