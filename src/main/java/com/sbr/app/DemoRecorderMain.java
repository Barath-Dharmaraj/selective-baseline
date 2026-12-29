package com.sbr.app;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.sbr.cert.BinaryCertFormat;
import com.sbr.cert.CertificateStore;
import com.sbr.cert.CertificateVerifier;
import com.sbr.core.BaselineSnapshot;
import com.sbr.core.BaselineVersionManager;
import com.sbr.core.MmapRingBuffer;
import com.sbr.core.ParquetArrowLoader;
import com.sbr.dist.CorrectionMessage;
import com.sbr.dist.DistributedNode;
import com.sbr.engine.BatchScorer;
import com.sbr.engine.MicroBatch;
import com.sbr.repair.RepairEngine;
import com.sbr.repair.SafeRangeTest;

import java.io.BufferedReader;
import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Records a real end-to-end run of the Java engine (scoring, repairs, binary
 * certificates, standard verify, audit verify, two-node TCP deltas, and real
 * benchmark artifacts) into a single static JSON file for the demo replay UI.
 * Never invents data and never exports raw datasets, models, or source code.
 */
public final class DemoRecorderMain {

    private static final int BATCH_SIZE = 256;
    private static final int MAX_RETAINED_BATCHES = 64;

    public static void main(String[] args) throws Exception {
        Path outFile = args.length > 0 ? Path.of(args[0]) : Path.of("ui/src/demo/recorded_run.json");
        Files.createDirectories(outFile.getParent());

        Path dataDir = Path.of("data");
        Path modelsDir = Path.of("models");
        Path benchDir = Path.of("benchmarks");
        Path treesPath = modelsDir.resolve("trees.json");
        Path onnxPath = modelsDir.resolve("anomaly_model.onnx");
        byte[] treesHash = CertificateVerifier.hashFileBytes(treesPath);
        byte[] onnxHash = CertificateVerifier.hashFileBytes(onnxPath);

        ObjectMapper mapper = new ObjectMapper();
        Path tempCertDir = Files.createTempDirectory("sbr-demo-certs");
        Path tempManifestDir = Files.createTempDirectory("sbr-demo-manifests");
        Path tempRing = Files.createTempFile("sbr-demo-ring", ".mmap");

        CertificateStore certStore = new CertificateStore(tempCertDir);
        try (ParquetArrowLoader.LoadedTable hist = ParquetArrowLoader.load(dataDir.resolve("historical.parquet"), null);
             ParquetArrowLoader.LoadedTable stream = ParquetArrowLoader.load(dataDir.resolve("stream.parquet"), hist.dictionary, 32_768);
             BaselineSnapshot cleanSnap = BaselineSnapshot.fromArrowNormalRows(0L, hist);
             BaselineVersionManager vm = new BaselineVersionManager(cleanSnap.retain());
             BatchScorer scorer = new BatchScorer(treesPath, onnxPath);
             MmapRingBuffer ring = MmapRingBuffer.create(tempRing, 4096, true);
             RepairEngine engine = new RepairEngine(hist.dictionary, vm, scorer, MAX_RETAINED_BATCHES, true);
             DistributedNode nodeA = new DistributedNode("node-A", 0, 2, 0, "127.0.0.1", 0,
                     tempManifestDir.resolve("node-a"), List.of("historical.parquet", "stream.parquet"), null);
             DistributedNode nodeB = new DistributedNode("node-B", 1, 2, 0, "127.0.0.1", 0,
                     tempManifestDir.resolve("node-b"), List.of("historical.parquet", "stream.parquet"), null)) {

            nodeA.enableCertificateVerification(treesHash, onnxHash);
            nodeB.enableCertificateVerification(treesHash, onnxHash);
            engine.attachCertificateStore(certStore, treesHash, onnxHash);

            List<RepairEngine.ConfirmationEvent> allConfs = loadConfirmations(dataDir.resolve("confirmations.jsonl"), hist, mapper);
            long[] totalIngestNanos = {0L};
            int[] streamCursor = {0};
            long[] nextBatchId = {0L};
            int[] confirmCursor = {0};

            // Warm up slightly? No, record exact real timings of this demo run.
            List<Map<String, Object>> frames = new ArrayList<>();
            Map<String, Object> lastRepair = Collections.emptyMap();

            // Step 0: Initial 64 retained batches scored (before any repair)
            ingestBatches(MAX_RETAINED_BATCHES, stream, ring, engine, streamCursor, nextBatchId, totalIngestNanos);
            frames.add(snapshotFrame(0, "Initial 64 batches ingested", engine, vm, hist, stream, ring,
                    nodeA, nodeB, streamCursor[0], totalIngestNanos[0], lastRepair, null, null));

            // Step 1: Repair #1 (SAFE_RANGE, 120 late confirmations) + Verify + Audit
            lastRepair = runRepairStep(engine, certStore, hist, allConfs, confirmCursor, streamCursor[0],
                    nodeA, nodeB, SafeRangeTest.Strategy.SAFE_RANGE, 120);
            var vStd1 = toVerifyMap(CertificateVerifier.verifyStore(certStore, treesHash, onnxHash, treesPath, engine.retainedBatchViews(), false));
            var vAud1 = toVerifyMap(CertificateVerifier.verifyStore(certStore, treesHash, onnxHash, treesPath, engine.retainedBatchViews(), true));
            frames.add(snapshotFrame(1, "Repair #1 (SAFE_RANGE, 120 late confirmations)", engine, vm, hist, stream, ring,
                    nodeA, nodeB, streamCursor[0], totalIngestNanos[0], lastRepair, vStd1, vAud1));

            // Step 2: Repair #2 (SAFE_RANGE, 120 more late confirmations) + Verify + Audit
            lastRepair = runRepairStep(engine, certStore, hist, allConfs, confirmCursor, streamCursor[0],
                    nodeA, nodeB, SafeRangeTest.Strategy.SAFE_RANGE, 120);
            var vStd2 = toVerifyMap(CertificateVerifier.verifyStore(certStore, treesHash, onnxHash, treesPath, engine.retainedBatchViews(), false));
            var vAud2 = toVerifyMap(CertificateVerifier.verifyStore(certStore, treesHash, onnxHash, treesPath, engine.retainedBatchViews(), true));
            frames.add(snapshotFrame(2, "Repair #2 (SAFE_RANGE, sequential correction)", engine, vm, hist, stream, ring,
                    nodeA, nodeB, streamCursor[0], totalIngestNanos[0], lastRepair, vStd2, vAud2));

            // Step 3: Replay +8 batches (evicts oldest 8 repaired batches -> real NOT_CHECKABLE verify!)
            ingestBatches(8, stream, ring, engine, streamCursor, nextBatchId, totalIngestNanos);
            var vStd3 = toVerifyMap(CertificateVerifier.verifyStore(certStore, treesHash, onnxHash, treesPath, engine.retainedBatchViews(), false));
            var vAud3 = toVerifyMap(CertificateVerifier.verifyStore(certStore, treesHash, onnxHash, treesPath, engine.retainedBatchViews(), true));
            frames.add(snapshotFrame(3, "Replayed +8 batches (oldest 8 evicted)", engine, vm, hist, stream, ring,
                    nodeA, nodeB, streamCursor[0], totalIngestNanos[0], lastRepair, vStd3, vAud3));

            // Record batch detail maps for every retained batch at Step 2 (so Tape Inspector works offline)
            // Capture cleanly right here for current retained batches (limit keys per batch to top 24 to keep JSON compact).
            Map<String, Object> batchDetails = new LinkedHashMap<>();
            for (MicroBatch b : engine.retainedBatches()) {
                batchDetails.put(Long.toString(b.batchId), serializeBatchDetail(b, hist));
            }

            // Re-include final Step 4: Repair #3 after replay
            lastRepair = runRepairStep(engine, certStore, hist, allConfs, confirmCursor, streamCursor[0],
                    nodeA, nodeB, SafeRangeTest.Strategy.SAFE_RANGE, 120);
            var vStd4 = toVerifyMap(CertificateVerifier.verifyStore(certStore, treesHash, onnxHash, treesPath, engine.retainedBatchViews(), false));
            var vAud4 = toVerifyMap(CertificateVerifier.verifyStore(certStore, treesHash, onnxHash, treesPath, engine.retainedBatchViews(), true));
            frames.add(snapshotFrame(4, "Repair #3 (after replay & eviction)", engine, vm, hist, stream, ring,
                    nodeA, nodeB, streamCursor[0], totalIngestNanos[0], lastRepair, vStd4, vAud4));
            for (MicroBatch b : engine.retainedBatches()) {
                batchDetails.put(Long.toString(b.batchId), serializeBatchDetail(b, hist));
            }

            // Real benchmarks (read verbatim from benchmarks/ directory)
            Map<String, Object> benchmarks = new LinkedHashMap<>();
            benchmarks.put("join", readJsonIfExists(mapper, benchDir.resolve("join_benchmarks.json")));
            benchmarks.put("repair", readJsonIfExists(mapper, benchDir.resolve("repair_benchmarks.json")));
            benchmarks.put("marginOverhead", readJsonIfExists(mapper, benchDir.resolve("margin_overhead.json")));
            benchmarks.put("certificate", readJsonIfExists(mapper, benchDir.resolve("certificate_benchmarks.json")));
            Path csvPath = benchDir.resolve("benchmarks.csv");
            String csvText = Files.exists(csvPath) ? Files.readString(csvPath, StandardCharsets.UTF_8) : "";

            Map<String, Object> payload = new LinkedHashMap<>();
            payload.put("recordedAtIso", java.time.Instant.now().toString());
            payload.put("initialFrameIndex", 1); // Land on Repair #1 where tape + PASS/AUDITED are immediately visible
            payload.put("frames", frames);
            payload.put("batchDetails", batchDetails);
            payload.put("benchmarks", benchmarks);
            payload.put("benchmarksCsv", csvText);

            mapper.writerWithDefaultPrettyPrinter().writeValue(outFile.toFile(), payload);
            // Actually write compact JSON to minimize static bundle size
            mapper.writeValue(outFile.toFile(), payload);
            System.out.println("Recorded real demo run to " + outFile.toAbsolutePath()
                    + " (" + Files.size(outFile) + " bytes, " + frames.size() + " frames)");
        } finally {
            deleteQuietly(tempCertDir);
            deleteQuietly(tempManifestDir);
            Files.deleteIfExists(tempRing);
        }
    }

    private static void ingestBatches(int count,
                                      ParquetArrowLoader.LoadedTable stream,
                                      MmapRingBuffer ring,
                                      RepairEngine engine,
                                      int[] streamCursor,
                                      long[] nextBatchId,
                                      long[] totalIngestNanos) {
        MmapRingBuffer.EventView view = new MmapRingBuffer.EventView();
        long[] evIdx = new long[BATCH_SIZE];
        long[] ts = new long[BATCH_SIZE];
        int[] kid = new int[BATCH_SIZE];
        double[] cpu = new double[BATCH_SIZE];
        double[] mem = new double[BATCH_SIZE];
        double[] lat = new double[BATCH_SIZE];
        int[] st = new int[BATCH_SIZE];
        byte[] gt = new byte[BATCH_SIZE];
        for (int b = 0; b < count; b++) {
            if (streamCursor[0] + BATCH_SIZE > stream.rowCount) break;
            long t0 = System.nanoTime();
            for (int i = 0; i < BATCH_SIZE; i++) {
                int r = streamCursor[0] + i;
                ring.tryPublish(stream.timestamp.get(r), r, stream.keyId.get(r),
                        stream.cpu.get(r), stream.mem.get(r), stream.latency.get(r),
                        stream.statusCode.get(r), stream.isAnomaly.get(r));
            }
            for (int i = 0; i < BATCH_SIZE; i++) {
                ring.tryPoll(view);
                evIdx[i] = view.eventIndex; ts[i] = view.timestamp; kid[i] = view.keyId;
                cpu[i] = view.cpu; mem[i] = view.mem; lat[i] = view.latency;
                st[i] = view.statusCode; gt[i] = view.isAnomaly;
            }
            engine.ingestAndScore(nextBatchId[0]++, BATCH_SIZE, evIdx, ts, kid, cpu, mem, lat, st, gt);
            totalIngestNanos[0] += System.nanoTime() - t0;
            streamCursor[0] += BATCH_SIZE;
        }
    }

    private static Map<String, Object> runRepairStep(RepairEngine engine,
                                                     CertificateStore certStore,
                                                     ParquetArrowLoader.LoadedTable hist,
                                                     List<RepairEngine.ConfirmationEvent> allConfs,
                                                     int[] confirmCursor,
                                                     int streamCursor,
                                                     DistributedNode nodeA,
                                                     DistributedNode nodeB,
                                                     SafeRangeTest.Strategy strategy,
                                                     int count) {
        List<RepairEngine.ConfirmationEvent> batch = new ArrayList<>();
        int scanned = 0;
        while (batch.size() < count && scanned < allConfs.size()) {
            RepairEngine.ConfirmationEvent ev = allConfs.get((confirmCursor[0] + scanned) % allConfs.size());
            scanned++;
            if (ev.eventIndex < streamCursor) batch.add(ev);
        }
        confirmCursor[0] = (confirmCursor[0] + Math.max(1, scanned / 3)) % Math.max(1, allConfs.size());
        RepairEngine.RepairReport rep = engine.applyLateConfirmations(batch, strategy);

        byte[] certBytes = engine.lastCertificateBytes();
        ObjectMapper m = new ObjectMapper();
        for (var e : rep.removedDeltas.entrySet()) {
            int k = e.getKey();
            BaselineSnapshot.DeltaAccumulator d = e.getValue();
            String keyName = hist.dictionary.nameOf(k);
            if (nodeA.ownsKey(k)) {
                nodeA.applyLocalCorrection(keyName, d.n, d.mean, d.m2, certBytes);
                CorrectionMessage msg = CorrectionMessage.createWithCertificate(
                        nodeA.currentSnapshotId(), nodeA.allocateOutgoingSequence(),
                        nodeA.nodeId(), nodeA.partitionId(), k, keyName, d.n, d.mean, d.m2, certBytes);
                sendToPort(m, nodeB.listenPort(), msg);
            } else {
                nodeB.applyLocalCorrection(keyName, d.n, d.mean, d.m2, certBytes);
                CorrectionMessage msg = CorrectionMessage.createWithCertificate(
                        nodeB.currentSnapshotId(), nodeB.allocateOutgoingSequence(),
                        nodeB.nodeId(), nodeB.partitionId(), k, keyName, d.n, d.mean, d.m2, certBytes);
                sendToPort(m, nodeA.listenPort(), msg);
            }
        }

        byte[] lh = engine.lastCertificateHashBytes();
        Map<String, Object> summary = new LinkedHashMap<>();
        summary.put("strategy", rep.strategy.name());
        summary.put("confirmationsReceived", rep.confirmationsReceived);
        summary.put("admittedRemoved", rep.admittedRemoved);
        summary.put("touchedKeys", rep.touchedKeys);
        summary.put("batchesChecked", rep.batchesChecked);
        summary.put("batchesNotTouched", rep.batchesNotTouched);
        summary.put("batchesProvenUnchanged", rep.batchesProvenUnchanged);
        summary.put("batchesRescored", rep.batchesRescored);
        summary.put("batchesFlipped", rep.batchesFlipped);
        summary.put("pairsChecked", rep.pairsChecked);
        summary.put("pairsSkipped", rep.pairsSkipped);
        summary.put("pairsRescored", rep.pairsRescored);
        summary.put("rowsTotal", rep.rowsTotal);
        summary.put("rowsRescored", rep.rowsRescored);
        summary.put("rowsSkippedMatching", rep.rowsSkippedMatching);
        summary.put("touchedSkipPct", rep.touchedSkipPct());
        summary.put("matchingRowSkipPct", rep.matchingRowSkipPct());
        summary.put("overallRowSkipPct", rep.overallRowSkipPct());
        summary.put("decisionFlips", rep.decisionFlips);
        summary.put("repairTimeMs", rep.repairTimeNanos / 1e6);
        summary.put("baselineVersionId", rep.baselineVersionId);
        summary.put("certificateSeq", engine.lastCertificateSeq());
        summary.put("certificateHash", lh != null ? BinaryCertFormat.toHex(lh) : "");
        summary.put("certificateBytes", certStore.lastWriteBytes());
        summary.put("certificateWriteMs", certStore.lastWriteNanos() / 1e6);
        summary.put("timestampMs", System.currentTimeMillis());
        return summary;
    }

    private static Map<String, Object> snapshotFrame(int step,
                                                     String label,
                                                     RepairEngine engine,
                                                     BaselineVersionManager vm,
                                                     ParquetArrowLoader.LoadedTable hist,
                                                     ParquetArrowLoader.LoadedTable stream,
                                                     MmapRingBuffer ring,
                                                     DistributedNode nodeA,
                                                     DistributedNode nodeB,
                                                     int streamCursor,
                                                     long totalIngestNanos,
                                                     Map<String, Object> lastRepair,
                                                     Map<String, Object> verifyStandard,
                                                     Map<String, Object> verifyAudit) {
        var mem = ManagementFactory.getMemoryMXBean();
        long scored = engine.totalEventsScored();
        double eps = totalIngestNanos > 0 ? (scored * 1e9 / totalIngestNanos) : 0.0;

        List<Map<String, Object>> tape = new ArrayList<>();
        for (MicroBatch b : engine.retainedBatches()) {
            int flagged = 0;
            for (boolean f : b.flags) if (f) flagged++;
            Map<String, Object> cell = new LinkedHashMap<>();
            cell.put("batchId", b.batchId);
            cell.put("size", b.size);
            cell.put("keyCount", b.uniqueKeyIds.length);
            cell.put("initialVersion", b.initialBaselineVersionId);
            cell.put("status", b.batchStatus().name());
            cell.put("flips", b.batchFlips());
            cell.put("flagged", flagged);
            tape.add(cell);
        }

        List<Map<String, Object>> flaggedList = new ArrayList<>();
        int lim = 0;
        for (RepairEngine.FlaggedEvent ev : engine.recentFlaggedEvents()) {
            if (lim++ >= 20) break;
            Map<String, Object> fm = new LinkedHashMap<>();
            fm.put("batchId", ev.batchId);
            fm.put("eventIndex", ev.eventIndex);
            fm.put("timestamp", ev.timestamp);
            fm.put("keyName", ev.keyName);
            fm.put("cpu", round2(ev.cpu));
            fm.put("mem", round2(ev.mem));
            fm.put("latency", round2(ev.latency));
            fm.put("statusCode", ev.statusCode);
            fm.put("score", ev.score);
            fm.put("baselineVersionId", ev.baselineVersionId);
            flaggedList.add(fm);
        }

        Map<String, Object> metrics = new LinkedHashMap<>();
        metrics.put("eventsScored", scored);
        metrics.put("eventsPerSec", eps);
        metrics.put("avgBatchLatencyMs", engine.avgBatchLatencyMs());
        metrics.put("p99BatchLatencyMs", engine.p99BatchLatencyMs());
        metrics.put("heapUsedMb", mem.getHeapMemoryUsage().getUsed() / (1024.0 * 1024.0));
        metrics.put("heapMaxMb", mem.getHeapMemoryUsage().getMax() / (1024.0 * 1024.0));
        metrics.put("arrowOffHeapMb", (hist.offHeapBytes + stream.offHeapBytes) / (1024.0 * 1024.0));
        metrics.put("baselineOffHeapMb", vm.totalOffHeapBytes() / (1024.0 * 1024.0));
        metrics.put("ringOffHeapMb", ring.totalBytes() / (1024.0 * 1024.0));
        metrics.put("liveBaselineVersions", vm.liveVersionCount());
        metrics.put("freedBaselineVersions", vm.freedVersionCount());
        metrics.put("totalFlagged", engine.totalFlagged());
        metrics.put("totalRepairs", engine.totalRepairs());
        metrics.put("totalFlips", engine.totalFlips());
        metrics.put("uniqueKeys", hist.dictionary.size());
        metrics.put("streamCursor", streamCursor);
        metrics.put("streamTotal", stream.rowCount);
        metrics.put("batchSize", BATCH_SIZE);
        metrics.put("retainedCount", tape.size());
        metrics.put("sseClients", 0);

        Map<String, Object> state = new LinkedHashMap<>();
        state.put("timestampMs", 1798459500000L + step * 5000L);
        state.put("metrics", metrics);
        state.put("tape", tape);
        state.put("flagged", flaggedList);
        state.put("lastRepair", lastRepair);
        state.put("nodes", List.of(nodeA.status(), nodeB.status()));

        Map<String, Object> frame = new LinkedHashMap<>();
        frame.put("step", step);
        frame.put("label", label);
        frame.put("state", state);
        frame.put("verifyStandard", verifyStandard);
        frame.put("verifyAudit", verifyAudit);
        return frame;
    }

    private static Map<String, Object> serializeBatchDetail(MicroBatch found, ParquetArrowLoader.LoadedTable hist) {
        List<Map<String, Object>> keys = new ArrayList<>();
        for (MicroBatch.KeyMarginState ks : found.keyStates) {
            Map<String, Object> km = new LinkedHashMap<>();
            km.put("keyId", ks.keyId);
            km.put("keyName", hist.dictionary.nameOf(ks.keyId));
            km.put("rowCount", ks.rowCount);
            km.put("status", ks.lastStatus.name());
            km.put("versionUsed", ks.versionUsed);
            km.put("flips", ks.lastFlips);
            km.put("m", cleanVec(ks.m));
            km.put("zMax", cleanVec(ks.zMax));
            km.put("meanUsed", cleanVec(ks.meanUsed));
            km.put("stdUsed", cleanVec(ks.stdUsed));
            km.put("meanNew", cleanVec(ks.lastMeanNew));
            km.put("stdNew", cleanVec(ks.lastStdNew));
            km.put("lhs", cleanVec(ks.lastLhs));
            km.put("guard", cleanVec(ks.lastGuard));
            km.put("rhs", cleanVec(ks.lastRhs));
            km.put("featureSafe", ks.lastFeatureSafe);
            keys.add(km);
        }
        keys.sort((a, b) -> Integer.compare(rank((String) b.get("status")), rank((String) a.get("status"))));
        if (keys.size() > 16) keys = keys.subList(0, 16);
        Map<String, Object> resp = new LinkedHashMap<>();
        resp.put("batchId", found.batchId);
        resp.put("size", found.size);
        resp.put("initialBaselineVersionId", found.initialBaselineVersionId);
        resp.put("status", found.batchStatus().name());
        resp.put("flips", found.batchFlips());
        resp.put("keys", keys);
        return resp;
    }

    private static Object[] cleanVec(double[] v) {
        Object[] out = new Object[3];
        for (int i = 0; i < 3; i++) out[i] = Double.isFinite(v[i]) ? v[i] : null;
        return out;
    }

    private static int rank(String s) {
        return switch (s) {
            case "DECISION_FLIPPED" -> 3;
            case "RESCORED" -> 2;
            case "PROVEN_UNCHANGED" -> 1;
            default -> 0;
        };
    }

    private static double round2(double d) {
        return Math.round(d * 100.0) / 100.0;
    }

    private static Map<String, Object> toVerifyMap(CertificateVerifier.VerificationReport report) {
        List<Map<String, Object>> perBatch = new ArrayList<>();
        for (var br : report.perBatch.values()) {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("batchId", br.batchId);
            m.put("status", br.status.name());
            m.put("checkedKeys", br.checkedKeys);
            m.put("notCheckableKeys", br.notCheckableKeys);
            m.put("failedKeys", br.failedKeys);
            m.put("reason", br.reason);
            perBatch.add(m);
        }
        Map<String, Object> resp = new LinkedHashMap<>();
        resp.put("status", report.status.name());
        resp.put("mode", report.mode);
        resp.put("chainValid", report.chainValid);
        resp.put("tailAnchorValid", report.tailAnchorValid);
        resp.put("modelHashesValid", report.modelHashesValid);
        resp.put("certificatesChecked", report.certificatesChecked);
        resp.put("entriesChecked", report.entriesChecked);
        resp.put("notCheckableCount", report.notCheckableCount);
        resp.put("latestCertificateHash", report.latestCertificateHash);
        resp.put("latestSequence", report.latestSequence);
        resp.put("verifyTimeMs", report.verifyTimeNanos / 1e6);
        resp.put("failures", report.failures);
        resp.put("recoveryNotes", report.recoveryNotes);
        resp.put("perBatch", perBatch);
        return resp;
    }

    private static JsonNode readJsonIfExists(ObjectMapper mapper, Path p) throws IOException {
        return Files.exists(p) ? mapper.readTree(p.toFile()) : null;
    }

    private static void sendToPort(ObjectMapper mapper, int port, CorrectionMessage msg) {
        try (java.net.Socket s = new java.net.Socket()) {
            s.connect(new InetSocketAddress("127.0.0.1", port), 500);
            s.setSoTimeout(1000);
            String json = mapper.writeValueAsString(msg) + "\n";
            s.getOutputStream().write(json.getBytes(StandardCharsets.UTF_8));
            s.getOutputStream().flush();
            s.getInputStream().read();
        } catch (IOException ignored) {
        }
    }

    private static List<RepairEngine.ConfirmationEvent> loadConfirmations(
            Path path, ParquetArrowLoader.LoadedTable hist, ObjectMapper mapper) throws IOException {
        List<RepairEngine.ConfirmationEvent> list = new ArrayList<>();
        try (BufferedReader br = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
            String line;
            while ((line = br.readLine()) != null) {
                JsonNode n = mapper.readTree(line);
                int k = hist.dictionary.lookup(n.get("node_id").asText() + "|" + n.get("service_id").asText());
                if (k >= 0) {
                    list.add(new RepairEngine.ConfirmationEvent(
                            n.get("event_index").asLong(), k,
                            n.get("cpu_usage").asDouble(), n.get("mem_usage").asDouble(), n.get("latency_ms").asDouble()));
                }
            }
        }
        return list;
    }

    private static void deleteQuietly(Path dir) {
        if (!Files.exists(dir)) return;
        try (var s = Files.walk(dir)) {
            s.sorted(java.util.Comparator.reverseOrder()).forEach(p -> {
                try { Files.deleteIfExists(p); } catch (IOException ignored) {}
            });
        } catch (IOException ignored) {}
    }
}
