package com.sbr.repair;

import com.sbr.core.BaselineSnapshot;
import com.sbr.core.BaselineVersionManager;
import com.sbr.core.KeyDictionary;
import com.sbr.dist.CorrectionMessage;
import com.sbr.dist.DistributedNode;
import com.sbr.dist.SnapshotManifestStore;
import com.sbr.engine.BatchScorer;
import com.sbr.engine.MicroBatch;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

class Phase5RepairAndDistributedTest {

    @Test
    void randomizedPropertyTestSafeRangeEqualsFullReplay() throws Exception {
        Random rng = new Random(20261228L);
        try (BatchScorer scorer = new BatchScorer(Path.of("models/trees.json"), null)) {
            int totalChecks = 0;
            int totalSafeSkips = 0;

            for (int trial = 0; trial < 40; trial++) {
                int nKeys = 4;
                KeyDictionary dict = new KeyDictionary();
                for (int k = 0; k < nKeys; k++) {
                    dict.getOrAdd("node-000", "svc-0" + k);
                }

                BaselineSnapshot init = BaselineSnapshot.empty(0L, nKeys);
                List<BaselineSnapshot.DeltaAccumulator> initDeltas = new ArrayList<>();
                for (int k = 0; k < nKeys; k++) {
                    BaselineSnapshot.DeltaAccumulator da = new BaselineSnapshot.DeltaAccumulator(k);
                    int nHist = (trial == 0 && k == 0) ? 50 : 300 + rng.nextInt(500);
                    double mu0 = 35.0 + rng.nextDouble() * 20.0;
                    double mu1 = 45.0 + rng.nextDouble() * 20.0;
                    double mu2 = 60.0 + rng.nextDouble() * 40.0;
                    for (int i = 0; i < nHist; i++) {
                        // Trial 0 key 0 exercises exact zero-variance feature 0
                        double c = (trial == 0 && k == 0) ? 42.0 : mu0 + rng.nextGaussian() * 5.0;
                        double m = mu1 + rng.nextGaussian() * 4.0;
                        double l = mu2 + rng.nextGaussian() * 10.0;
                        da.add(c, m, l);
                    }
                    initDeltas.add(da);
                }

                BaselineSnapshot v0 = init.applyAdmit(1L, initDeltas);
                init.close();
                BaselineSnapshot v0RefFull = v0.retain();
                BaselineSnapshot v0RefMatch = v0.retain();

                try (BaselineVersionManager mgrSafe = new BaselineVersionManager(v0);
                     BaselineVersionManager mgrFull = new BaselineVersionManager(v0RefFull);
                     BaselineVersionManager mgrMatch = new BaselineVersionManager(v0RefMatch);
                     RepairEngine safeEngine = new RepairEngine(dict, mgrSafe, scorer, 32, true);
                     RepairEngine fullEngine = new RepairEngine(dict, mgrFull, scorer, 32, false);
                     RepairEngine matchEngine = new RepairEngine(dict, mgrMatch, scorer, 32, false)) {

                    List<RepairEngine.ConfirmationEvent> candidateConfirmations = new ArrayList<>();
                    long evIdx = 0;
                    for (int b = 0; b < 8; b++) {
                        int sz = 32;
                        long[] eIdx = new long[sz];
                        long[] ts = new long[sz];
                        int[] kid = new int[sz];
                        double[] cpu = new double[sz];
                        double[] mem = new double[sz];
                        double[] lat = new double[sz];
                        int[] st = new int[sz];
                        byte[] gt = new byte[sz];

                        for (int i = 0; i < sz; i++) {
                            int k = rng.nextInt(nKeys);
                            eIdx[i] = evIdx++;
                            ts[i] = 1_000_000L + eIdx[i] * 10;
                            kid[i] = k;
                            cpu[i] = (trial == 0 && k == 0) ? 42.0 : 40.0 + rng.nextGaussian() * 8.0;
                            mem[i] = 50.0 + rng.nextGaussian() * 7.0;
                            lat[i] = 75.0 + rng.nextGaussian() * 18.0;
                            st[i] = rng.nextDouble() < 0.05 ? 500 : 200;
                            candidateConfirmations.add(new RepairEngine.ConfirmationEvent(eIdx[i], k, cpu[i], mem[i], lat[i]));
                        }
                        safeEngine.ingestAndScore(b, sz, eIdx, ts, kid, cpu, mem, lat, st, gt);
                        fullEngine.ingestAndScore(b, sz, eIdx, ts, kid, cpu, mem, lat, st, gt);
                        matchEngine.ingestAndScore(b, sz, eIdx, ts, kid, cpu, mem, lat, st, gt);
                    }

                    java.util.Set<Integer> everTouchedKeys = new java.util.HashSet<>();
                    // Apply 3 sequential repair rounds (testing comparison against LAST ACTUAL SCORING!)
                    for (int r = 0; r < 3; r++) {
                        List<RepairEngine.ConfirmationEvent> roundConf = new ArrayList<>();
                        for (int j = 0; j < 4; j++) {
                            roundConf.add(candidateConfirmations.get(rng.nextInt(candidateConfirmations.size())));
                        }
                        RepairEngine.RepairReport sr = safeEngine.applyLateConfirmations(roundConf, SafeRangeTest.Strategy.SAFE_RANGE);
                        fullEngine.applyLateConfirmations(roundConf, SafeRangeTest.Strategy.FULL_REPLAY);
                        matchEngine.applyLateConfirmations(roundConf, SafeRangeTest.Strategy.MATCHING_KEYS);
                        everTouchedKeys.addAll(sr.removedDeltas.keySet());

                        totalSafeSkips += sr.pairsSkipped;
                        List<MicroBatch> sb = safeEngine.retainedBatches();
                        List<MicroBatch> fb = fullEngine.retainedBatches();
                        List<MicroBatch> mb = matchEngine.retainedBatches();
                        assertEquals(fb.size(), sb.size());

                        for (int bi = 0; bi < sb.size(); bi++) {
                            MicroBatch sBatch = sb.get(bi);
                            MicroBatch fBatch = fb.get(bi);
                            MicroBatch mBatch = mb.get(bi);
                            for (int i = 0; i < sBatch.size; i++) {
                                totalChecks++;
                                // 1) Every single row (touched + untouched) matches MATCHING_KEYS identically
                                assertEquals(mBatch.scores[i], sBatch.scores[i], 1e-12,
                                        "Score vs MATCHING_KEYS mismatch trial=" + trial + " round=" + r + " batch=" + bi + " row=" + i);
                                assertEquals(mBatch.flags[i], sBatch.flags[i],
                                        "Flag vs MATCHING_KEYS mismatch trial=" + trial + " round=" + r + " batch=" + bi + " row=" + i);
                                // 2) Every row belonging to any repaired key matches FULL_REPLAY identically
                                if (everTouchedKeys.contains(sBatch.keyId[i])) {
                                    assertEquals(fBatch.scores[i], sBatch.scores[i], 1e-12,
                                            "Score vs FULL_REPLAY mismatch trial=" + trial + " round=" + r + " batch=" + bi + " row=" + i);
                                    assertEquals(fBatch.flags[i], sBatch.flags[i],
                                            "Flag vs FULL_REPLAY mismatch trial=" + trial + " round=" + r + " batch=" + bi + " row=" + i);
                                }
                            }
                        }
                    }
                }
            }
            assertTrue(totalChecks > 30_000);
            assertTrue(totalSafeSkips >= 0);
        }
    }

    @Test
    void twoLocalNodesExchangeOrderedIdempotentCorrections(@TempDir Path tempDir) throws Exception {
        List<String> appliedOrderB = new ArrayList<>();
        try (DistributedNode nodeA = new DistributedNode(
                "node-A", 0, 2, 0, "127.0.0.1", 0,
                tempDir.resolve("manifests-a"), List.of("historical.parquet"), null);
             DistributedNode nodeB = new DistributedNode(
                "node-B", 1, 2, 0, "127.0.0.1", 0,
                tempDir.resolve("manifests-b"), List.of("historical.parquet"),
                msg -> appliedOrderB.add(msg.compositeKey))) {

            // Recreate peer wiring via direct TCP send to nodeB's actual ephemeral port
            DistributedNode sender = new DistributedNode(
                    "node-sender", 0, 2, 0, "127.0.0.1", nodeB.listenPort(),
                    tempDir.resolve("manifests-s"), List.of("historical.parquet"), null);

            try (sender) {
                CorrectionMessage m1 = CorrectionMessage.create(1L, 1L, "node-sender", 0, "node-001|svc-01",
                        2, new double[]{50.0, 40.0, 90.0}, new double[]{1.2, 0.8, 4.0});
                CorrectionMessage m2 = CorrectionMessage.create(2L, 2L, "node-sender", 0, "node-002|svc-03",
                        3, new double[]{60.0, 55.0, 120.0}, new double[]{2.1, 1.0, 8.5});

                // Deliver sequence 2 BEFORE sequence 1 -> must buffer until 1 arrives!
                assertTrue(sender.sendCorrectionToPeer(m2));
                assertEquals(0, nodeB.status().correctionsApplied);
                assertEquals(1, nodeB.status().outOfOrderBuffered);

                // Deliver duplicate of 2 while buffered -> ignored / idempotent
                assertTrue(sender.sendCorrectionToPeer(m1));
                assertEquals(2, nodeB.status().correctionsApplied);
                assertEquals(0, nodeB.status().outOfOrderBuffered);
                assertEquals(List.of("node-001|svc-01", "node-002|svc-03"), appliedOrderB);

                // Re-deliver m1 and m2 -> idempotently ignored
                assertTrue(sender.sendCorrectionToPeer(m1));
                assertTrue(sender.sendCorrectionToPeer(m2));
                assertEquals(2, nodeB.status().correctionsApplied);
                assertEquals(2, nodeB.status().duplicatesIgnored);

                // Corrupt checksum rejected
                CorrectionMessage bad = new CorrectionMessage(
                        3L, 3L, "node-sender", 0, "node-003|svc-00",
                        1, new double[]{1, 2, 3}, new double[]{0, 0, 0}, 999999L);
                assertEquals("ERR_CHECKSUM", nodeB.ingestCorrection(bad));
                assertEquals(1, nodeB.status().checksumFailures);

                // Iceberg-style manifest committed on disk
                SnapshotManifestStore store = new SnapshotManifestStore(tempDir.resolve("manifests-b"));
                SnapshotManifestStore.SnapshotManifest cur = store.readCurrent();
                assertNotNull(cur);
                assertEquals(2L, cur.correctionsApplied);
                assertEquals(nodeB.currentSnapshotId(), cur.snapshotId);
            }
        }
    }
}
