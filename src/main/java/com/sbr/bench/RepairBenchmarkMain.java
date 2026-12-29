package com.sbr.bench;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.sbr.core.BaselineSnapshot;
import com.sbr.core.BaselineVersionManager;
import com.sbr.core.ParquetArrowLoader;
import com.sbr.engine.BatchScorer;
import com.sbr.engine.OffHeapSimdJoin;
import com.sbr.repair.RepairEngine;
import com.sbr.repair.SafeRangeTest;
import org.openjdk.jmh.profile.GCProfiler;
import org.openjdk.jmh.results.RunResult;
import org.openjdk.jmh.runner.Runner;
import org.openjdk.jmh.runner.options.Options;
import org.openjdk.jmh.runner.options.OptionsBuilder;

import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

/**
 * Runs reproducible Phase 6 benchmarks:
 * 1) JMH join microbenchmarks (with GCProfiler for allocation/event & GC count)
 * 2) Safe-range recording overhead measurement (recordMargins true vs false)
 * 3) Repair strategy comparison (FULL_REPLAY, MATCHING_KEYS, SAFE_RANGE) across
 *    batch sizes, tree counts, and contamination rates.
 * Outputs real JSON + CSV under benchmarks/.
 */
public final class RepairBenchmarkMain {

    private static long totalGcCount() {
        long sum = 0;
        for (GarbageCollectorMXBean b : ManagementFactory.getGarbageCollectorMXBeans()) {
            if (b.getCollectionCount() > 0) sum += b.getCollectionCount();
        }
        return sum;
    }

    public static void main(String[] args) throws Exception {
        Path outDir = Path.of("benchmarks");
        Files.createDirectories(outDir);
        ObjectMapper mapper = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);

        boolean runJmh = true;
        for (String a : args) {
            if ("--skip-jmh".equals(a)) runJmh = false;
        }

        // 1. JMH Join benchmarks
        List<Map<String, Object>> joinRows = new ArrayList<>();
        if (runJmh) {
            Options opt = new OptionsBuilder()
                    .include(JoinBenchmark.class.getSimpleName())
                    .addProfiler(GCProfiler.class)
                    .forks(1)
                    .warmupIterations(3)
                    .measurementIterations(5)
                    .build();
            Collection<RunResult> results = new Runner(opt).run();
            for (RunResult rr : results) {
                var p = rr.getPrimaryResult();
                var params = rr.getParams();
                int bsz = Integer.parseInt(params.getParam("batchSize"));
                String method = rr.getParams().getBenchmark();
                String strat = method.substring(method.lastIndexOf('.') + 1);
                double avgUs = p.getScore();
                var stats = p.getStatistics();
                double p99Us = stats.getPercentile(99.0);
                double eps = (bsz * 1e6) / Math.max(avgUs, 1e-9);
                double allocBytesPerOp = 0.0;
                double gcCount = 0.0;
                var sec = rr.getSecondaryResults();
                if (sec.containsKey("·gc.alloc.rate.norm")) {
                    allocBytesPerOp = sec.get("·gc.alloc.rate.norm").getScore();
                }
                if (sec.containsKey("·gc.count")) {
                    gcCount = sec.get("·gc.count").getScore();
                }
                Map<String, Object> row = new LinkedHashMap<>();
                row.put("strategy", strat);
                row.put("batchSize", bsz);
                row.put("avgLatencyUs", avgUs);
                row.put("p99LatencyUs", p99Us);
                row.put("avgLatencyMs", avgUs / 1000.0);
                row.put("p99LatencyMs", p99Us / 1000.0);
                row.put("eventsPerSec", eps);
                row.put("allocBytesPerEvent", allocBytesPerOp / bsz);
                row.put("gcCount", gcCount);
                row.put("vectorLanes", OffHeapSimdJoin.vectorLanes());
                joinRows.add(row);
            }
            mapper.writeValue(outDir.resolve("join_benchmarks.json").toFile(), Map.of(
                    "timestampMs", System.currentTimeMillis(),
                    "javaVersion", System.getProperty("java.version"),
                    "os", System.getProperty("os.name") + " " + System.getProperty("os.arch"),
                    "cpus", Runtime.getRuntime().availableProcessors(),
                    "warmupIterations", 3,
                    "measurementIterations", 5,
                    "forks", 1,
                    "vectorLanes", OffHeapSimdJoin.vectorLanes(),
                    "results", joinRows
            ));
        }

        // Load real historical + stream data once into off-heap Arrow buffers
        try (ParquetArrowLoader.LoadedTable hist = ParquetArrowLoader.load(Path.of("data/historical.parquet"), null);
             ParquetArrowLoader.LoadedTable stream = ParquetArrowLoader.load(Path.of("data/stream.parquet"), hist.dictionary, 32_768);
             BaselineSnapshot baseSnap = BaselineSnapshot.fromArrowNormalRows(0L, hist)) {

            long arrowOffHeapBytes = hist.offHeapBytes + stream.offHeapBytes;
            long baselineOffHeapBytes = baseSnap.offHeapBytes();

            // 2. Margin recording overhead measurement (trees.json, 100 trees, 16,384 events)
            Map<String, Object> overheadReport = measureMarginOverhead(hist, stream, baseSnap, Path.of("models/trees.json"));
            mapper.writeValue(outDir.resolve("margin_overhead.json").toFile(), overheadReport);

            // 3. Repair strategy sweeps
            List<Map<String, Object>> repairRows = new ArrayList<>();
            int retainedEvents = 16_384;

            // Sweep A: batch size (64, 256, 1024, 4096) at 100 trees, 2% contamination
            for (int bsz : new int[]{64, 256, 1024, 4096}) {
                repairRows.addAll(runRepairSuite(hist, stream, baseSnap, Path.of("models/trees.json"),
                        100, bsz, retainedEvents, 0.02, "batch_size_sweep"));
            }

            // Sweep B: tree count (25, 50, 100, 200) at batchSize=256, 2% contamination
            for (int nt : new int[]{25, 50, 100, 200}) {
                Path treeFile = nt == 100 ? Path.of("models/trees.json") : Path.of("models/trees_" + nt + ".json");
                if (Files.exists(treeFile)) {
                    repairRows.addAll(runRepairSuite(hist, stream, baseSnap, treeFile,
                            nt, 256, retainedEvents, 0.02, "tree_count_sweep"));
                }
            }

            // Sweep C: contamination rate (0.5%, 2%, 5%) at batchSize=256, 100 trees
            for (double rate : new double[]{0.005, 0.02, 0.05}) {
                repairRows.addAll(runRepairSuite(hist, stream, baseSnap, Path.of("models/trees.json"),
                        100, 256, retainedEvents, rate, "contamination_sweep"));
            }

            Map<String, Object> repairOut = new LinkedHashMap<>();
            repairOut.put("timestampMs", System.currentTimeMillis());
            repairOut.put("javaVersion", System.getProperty("java.version"));
            repairOut.put("os", System.getProperty("os.name") + " " + System.getProperty("os.arch"));
            repairOut.put("cpus", Runtime.getRuntime().availableProcessors());
            repairOut.put("retainedEvents", retainedEvents);
            repairOut.put("uniqueKeys", hist.dictionary.size());
            repairOut.put("arrowOffHeapBytes", arrowOffHeapBytes);
            repairOut.put("baselineOffHeapBytes", baselineOffHeapBytes);
            repairOut.put("results", repairRows);
            mapper.writeValue(outDir.resolve("repair_benchmarks.json").toFile(), repairOut);

            // Export combined CSV
            StringBuilder csv = new StringBuilder();
            csv.append("sweep,strategy,batchSize,nTrees,contaminationRate,repairTimeMs,rowsTotal,rowsRescored,touchedPairs,pairsSkipped,touchedSkipPct,overallRowSkipPct,batchesRescored,batchesTotal,decisionFlips,gcDelta,offHeapBytes\n");
            for (Map<String, Object> r : repairRows) {
                csv.append(String.format(Locale.ROOT,
                        "%s,%s,%d,%d,%.4f,%.4f,%d,%d,%d,%d,%.2f,%.2f,%d,%d,%d,%d,%d%n",
                        r.get("sweep"), r.get("strategy"),
                        r.get("batchSize"), r.get("nTrees"), r.get("contaminationRate"),
                        r.get("repairTimeMs"), r.get("rowsTotal"), r.get("rowsRescored"),
                        r.get("touchedPairs"), r.get("pairsSkipped"),
                        r.get("touchedSkipPct"), r.get("overallRowSkipPct"),
                        r.get("batchesRescored"), r.get("batchesTotal"),
                        r.get("decisionFlips"), r.get("gcDelta"), r.get("offHeapBytes")));
            }
            Files.writeString(outDir.resolve("benchmarks.csv"), csv.toString());

            System.out.println("Wrote benchmarks to " + outDir.toAbsolutePath());
            System.out.println("Margin overhead: " + mapper.writeValueAsString(overheadReport));
            System.out.println("Repair rows: " + repairRows.size() + ", Join rows: " + joinRows.size());
        }
    }

    private static Map<String, Object> measureMarginOverhead(ParquetArrowLoader.LoadedTable hist,
                                                             ParquetArrowLoader.LoadedTable stream,
                                                             BaselineSnapshot baseSnap,
                                                             Path treePath) throws Exception {
        int bsz = 256;
        int nBatches = 64;
        long withoutNs = timeIngest(hist, stream, baseSnap, treePath, bsz, nBatches, false);
        long withNs = timeIngest(hist, stream, baseSnap, treePath, bsz, nBatches, true);
        int events = bsz * nBatches;
        double nsWithout = (double) withoutNs / events;
        double nsWith = (double) withNs / events;
        double overheadPct = nsWithout > 0 ? ((nsWith - nsWithout) / nsWithout) * 100.0 : 0.0;
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("events", events);
        out.put("batchSize", bsz);
        out.put("nTrees", 100);
        out.put("nsPerEventWithoutMargins", nsWithout);
        out.put("nsPerEventWithMargins", nsWith);
        out.put("overheadNsPerEvent", nsWith - nsWithout);
        out.put("overheadPct", overheadPct);
        return out;
    }

    private static long timeIngest(ParquetArrowLoader.LoadedTable hist,
                                   ParquetArrowLoader.LoadedTable stream,
                                   BaselineSnapshot baseSnap,
                                   Path treePath,
                                   int bsz,
                                   int nBatches,
                                   boolean recordMargins) throws Exception {
        try (BatchScorer scorer = new BatchScorer(treePath, null);
             BaselineVersionManager mgr = new BaselineVersionManager(baseSnap.retain());
             RepairEngine engine = new RepairEngine(hist.dictionary, mgr, scorer, nBatches, recordMargins)) {
            // Warmup 8 batches
            for (int b = 0; b < 8; b++) {
                ingestSlice(engine, stream, b, b * bsz, bsz);
            }
            long t0 = System.nanoTime();
            for (int b = 8; b < nBatches; b++) {
                ingestSlice(engine, stream, b, b * bsz, bsz);
            }
            return System.nanoTime() - t0;
        }
    }

    private static List<Map<String, Object>> runRepairSuite(ParquetArrowLoader.LoadedTable hist,
                                                            ParquetArrowLoader.LoadedTable stream,
                                                            BaselineSnapshot baseSnap,
                                                            Path treePath,
                                                            int nTrees,
                                                            int batchSize,
                                                            int retainedEvents,
                                                            double contaminationRate,
                                                            String sweepName) throws Exception {
        int nBatches = retainedEvents / batchSize;
        List<Map<String, Object>> out = new ArrayList<>();

        // Pick deterministic confirmation events scaled by contaminationRate
        Random rng = new Random(42L + (long) (contaminationRate * 10000));
        int targetConf = Math.max(1, (int) Math.round(retainedEvents * contaminationRate));
        List<RepairEngine.ConfirmationEvent> confs = new ArrayList<>(targetConf);
        for (int i = 0; i < targetConf; i++) {
            int row = rng.nextInt(retainedEvents);
            confs.add(new RepairEngine.ConfirmationEvent(
                    row, stream.keyId.get(row), stream.cpu.get(row), stream.mem.get(row), stream.latency.get(row)));
        }

        for (SafeRangeTest.Strategy strat : SafeRangeTest.Strategy.values()) {
            boolean recMargins = strat == SafeRangeTest.Strategy.SAFE_RANGE;
            try (BatchScorer scorer = new BatchScorer(treePath, null);
                 BaselineVersionManager mgr = new BaselineVersionManager(baseSnap.retain());
                 RepairEngine engine = new RepairEngine(hist.dictionary, mgr, scorer, nBatches, recMargins)) {

                for (int b = 0; b < nBatches; b++) {
                    ingestSlice(engine, stream, b, b * batchSize, batchSize);
                }

                long gcBefore = totalGcCount();
                RepairEngine.RepairReport rep = engine.applyLateConfirmations(confs, strat);
                long gcDelta = Math.max(0L, totalGcCount() - gcBefore);

                Map<String, Object> row = new LinkedHashMap<>();
                row.put("sweep", sweepName);
                row.put("strategy", strat.name());
                row.put("batchSize", batchSize);
                row.put("nTrees", nTrees);
                row.put("contaminationRate", contaminationRate);
                row.put("repairTimeMs", rep.repairTimeNanos / 1e6);
                row.put("rowsTotal", rep.rowsTotal);
                row.put("rowsRescored", rep.rowsRescored);
                row.put("rowsSkippedMatching", rep.rowsSkippedMatching);
                row.put("touchedKeys", rep.touchedKeys);
                row.put("admittedRemoved", rep.admittedRemoved);
                row.put("touchedPairs", rep.pairsChecked);
                row.put("pairsSkipped", rep.pairsSkipped);
                row.put("pairsRescored", rep.pairsRescored);
                row.put("touchedSkipPct", rep.touchedSkipPct());
                row.put("matchingRowSkipPct", rep.matchingRowSkipPct());
                row.put("overallRowSkipPct", rep.overallRowSkipPct());
                row.put("batchesTotal", rep.batchesChecked);
                row.put("batchesRescored", rep.batchesRescored);
                row.put("batchesProvenUnchanged", rep.batchesProvenUnchanged);
                row.put("batchesNotTouched", rep.batchesNotTouched);
                row.put("decisionFlips", rep.decisionFlips);
                row.put("gcDelta", gcDelta);
                row.put("offHeapBytes", mgr.totalOffHeapBytes());
                out.add(row);
            }
        }
        return out;
    }

    private static void ingestSlice(RepairEngine engine, ParquetArrowLoader.LoadedTable stream,
                                    long batchId, int offset, int count) {
        long[] evIdx = new long[count];
        long[] ts = new long[count];
        int[] kid = new int[count];
        double[] cpu = new double[count];
        double[] mem = new double[count];
        double[] lat = new double[count];
        int[] st = new int[count];
        byte[] gt = new byte[count];
        for (int i = 0; i < count; i++) {
            int r = offset + i;
            evIdx[i] = r;
            ts[i] = stream.timestamp.get(r);
            kid[i] = stream.keyId.get(r);
            cpu[i] = stream.cpu.get(r);
            mem[i] = stream.mem.get(r);
            lat[i] = stream.latency.get(r);
            st[i] = stream.statusCode.get(r);
            gt[i] = stream.isAnomaly.get(r);
        }
        engine.ingestAndScore(batchId, count, evIdx, ts, kid, cpu, mem, lat, st, gt);
    }
}
