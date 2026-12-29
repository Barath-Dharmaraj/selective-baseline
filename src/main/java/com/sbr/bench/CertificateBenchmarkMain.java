package com.sbr.bench;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.sbr.cert.CertificateStore;
import com.sbr.cert.CertificateVerifier;
import com.sbr.core.BaselineSnapshot;
import com.sbr.core.BaselineVersionManager;
import com.sbr.core.ParquetArrowLoader;
import com.sbr.engine.BatchScorer;
import com.sbr.repair.RepairEngine;
import com.sbr.repair.SafeRangeTest;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * Warmed-up repeated benchmark comparing FULL_REPLAY, SAFE_RANGE without certificates,
 * SAFE_RANGE with compact binary (.sbrc) certificates, standard verify, and audit verify.
 */
public final class CertificateBenchmarkMain {

    private static final int WARMUP = 4;
    private static final int ITERATIONS = 10;

    public static void main(String[] args) throws Exception {
        Path treesPath = Path.of("models/trees.json");
        Path onnxPath = Path.of("models/anomaly_model.onnx");
        byte[] treesHash = CertificateVerifier.hashFileBytes(treesPath);
        byte[] onnxHash = CertificateVerifier.hashFileBytes(onnxPath);

        int bsz = 256;
        int nBatches = 64;
        int totalEvents = bsz * nBatches;
        int targetConf = 328; // ~2% contamination

        try (ParquetArrowLoader.LoadedTable hist = ParquetArrowLoader.load(Path.of("data/historical.parquet"), null);
             ParquetArrowLoader.LoadedTable stream = ParquetArrowLoader.load(Path.of("data/stream.parquet"), hist.dictionary, totalEvents);
             BaselineSnapshot baseSnap = BaselineSnapshot.fromArrowNormalRows(0L, hist);
             BatchScorer scorer = new BatchScorer(treesPath, onnxPath)) {

            Random rng = new Random(42L + 200L);
            List<RepairEngine.ConfirmationEvent> confs = new ArrayList<>();
            for (int i = 0; i < targetConf; i++) {
                int r = rng.nextInt(totalEvents);
                confs.add(new RepairEngine.ConfirmationEvent(
                        r, stream.keyId.get(r), stream.cpu.get(r), stream.mem.get(r), stream.latency.get(r)));
            }

            double[] fullMs = new double[ITERATIONS];
            double[] safeOffMs = new double[ITERATIONS];
            double[] safeOnMs = new double[ITERATIONS];
            double[] scoreHashMs = new double[ITERATIONS];
            double[] certSerHashMs = new double[ITERATIONS];
            double[] fileWriteMs = new double[ITERATIONS];
            double[] anchorMs = new double[ITERATIONS];
            double[] stdVerMs = new double[ITERATIONS];
            double[] auditVerMs = new double[ITERATIONS];
            long certBytes = 0L;
            int certEntries = 0;
            String stdStatus = "", auditStatus = "";

            Path certDir = Path.of("benchmarks/cert-run-bin");
            for (int it = -WARMUP; it < ITERATIONS; it++) {
                long fNs;
                try (BaselineVersionManager mgr = new BaselineVersionManager(baseSnap.retain());
                     RepairEngine engine = new RepairEngine(hist.dictionary, mgr, scorer, nBatches, false)) {
                    ingestAll(engine, stream, nBatches, bsz);
                    fNs = engine.applyLateConfirmations(confs, SafeRangeTest.Strategy.FULL_REPLAY).repairTimeNanos;
                }

                long offNs;
                try (BaselineVersionManager mgr = new BaselineVersionManager(baseSnap.retain());
                     RepairEngine engine = new RepairEngine(hist.dictionary, mgr, scorer, nBatches, true)) {
                    ingestAll(engine, stream, nBatches, bsz);
                    offNs = engine.applyLateConfirmations(confs, SafeRangeTest.Strategy.SAFE_RANGE).repairTimeNanos;
                }

                CertificateStore store = new CertificateStore(certDir);
                store.clear();
                try (BaselineVersionManager mgr = new BaselineVersionManager(baseSnap.retain());
                     RepairEngine engine = new RepairEngine(hist.dictionary, mgr, scorer, nBatches, true)) {
                    engine.attachCertificateStore(store, treesHash, onnxHash);
                    ingestAll(engine, stream, nBatches, bsz);
                    var rr = engine.applyLateConfirmations(confs, SafeRangeTest.Strategy.SAFE_RANGE);
                    var views = engine.retainedBatchViews();
                    var sRep = CertificateVerifier.verifyStore(store, treesHash, onnxHash, treesPath, views, false);
                    var aRep = CertificateVerifier.verifyStore(store, treesHash, onnxHash, treesPath, views, true);

                    if (it >= 0) {
                        fullMs[it] = fNs / 1e6;
                        safeOffMs[it] = offNs / 1e6;
                        safeOnMs[it] = rr.repairTimeNanos / 1e6;
                        scoreHashMs[it] = engine.lastScoreHashNanos() / 1e6;
                        certSerHashMs[it] = engine.lastCertSerializeHashNanos() / 1e6;
                        fileWriteMs[it] = store.lastFileWriteNanos() / 1e6;
                        anchorMs[it] = store.lastAnchorWriteNanos() / 1e6;
                        stdVerMs[it] = sRep.verifyTimeNanos / 1e6;
                        auditVerMs[it] = aRep.verifyTimeNanos / 1e6;
                        certBytes = store.lastWriteBytes();
                        certEntries = rr.pairsChecked;
                        stdStatus = sRep.status.name();
                        auditStatus = aRep.status.name();
                    }
                }
            }

            double fullMed = median(fullMs);
            double safeOffMed = median(safeOffMs);
            double safeOnMed = median(safeOnMs);
            double stdMed = median(stdVerMs);
            double audMed = median(auditVerMs);

            Map<String, Object> out = new LinkedHashMap<>();
            out.put("format", "SBRC-v1-binary");
            out.put("warmupIterations", WARMUP);
            out.put("measuredIterations", ITERATIONS);
            out.put("retainedEvents", totalEvents);
            out.put("batchSize", bsz);
            out.put("batches", nBatches);
            out.put("nTrees", 100);
            out.put("certEntries", certEntries);
            out.put("certificateBytes", certBytes);
            out.put("bytesPerEntry", certEntries > 0 ? (double) certBytes / certEntries : 0.0);
            out.put("fullReplayMedianMs", fullMed);
            out.put("fullReplayMinMs", min(fullMs));
            out.put("fullReplayMaxMs", max(fullMs));
            out.put("safeRangeNoCertMedianMs", safeOffMed);
            out.put("safeRangeWithCertMedianMs", safeOnMed);
            out.put("safeRangeWithCertMinMs", min(safeOnMs));
            out.put("safeRangeWithCertMaxMs", max(safeOnMs));
            out.put("certOverheadMedianMs", safeOnMed - safeOffMed);
            out.put("stageScoreHashMedianMs", median(scoreHashMs));
            out.put("stageCertSerializeHashMedianMs", median(certSerHashMs));
            out.put("stageFileWriteMedianMs", median(fileWriteMs));
            out.put("stageAnchorUpdateMedianMs", median(anchorMs));
            out.put("standardVerifyMedianMs", stdMed);
            out.put("standardVerifyStatus", stdStatus);
            out.put("auditVerifyMedianMs", audMed);
            out.put("auditVerifyStatus", auditStatus);
            out.put("safeRangeWithCertFasterThanFullReplay", safeOnMed < fullMed);
            out.put("standardVerifyFasterThanFullReplay", stdMed < fullMed);
            out.put("auditVerifyFasterThanFullReplay", audMed < fullMed);

            ObjectMapper mapper = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);
            Path outFile = Path.of("benchmarks/certificate_benchmarks.json");
            Files.createDirectories(outFile.getParent());
            mapper.writeValue(outFile.toFile(), out);
            System.out.println(mapper.writeValueAsString(out));
        }
    }

    private static double median(double[] arr) {
        double[] c = Arrays.copyOf(arr, arr.length);
        Arrays.sort(c);
        int m = c.length / 2;
        return c.length % 2 == 0 ? (c[m - 1] + c[m]) / 2.0 : c[m];
    }

    private static double min(double[] arr) {
        double v = Double.POSITIVE_INFINITY;
        for (double d : arr) v = Math.min(v, d);
        return v;
    }

    private static double max(double[] arr) {
        double v = Double.NEGATIVE_INFINITY;
        for (double d : arr) v = Math.max(v, d);
        return v;
    }

    private static void ingestAll(RepairEngine engine, ParquetArrowLoader.LoadedTable stream, int nBatches, int bsz) {
        for (int b = 0; b < nBatches; b++) {
            int offset = b * bsz;
            long[] eIdx = new long[bsz], ts = new long[bsz];
            int[] kid = new int[bsz], st = new int[bsz];
            double[] cpu = new double[bsz], mem = new double[bsz], lat = new double[bsz];
            byte[] gt = new byte[bsz];
            for (int i = 0; i < bsz; i++) {
                int r = offset + i;
                eIdx[i] = r; ts[i] = stream.timestamp.get(r); kid[i] = stream.keyId.get(r);
                cpu[i] = stream.cpu.get(r); mem[i] = stream.mem.get(r); lat[i] = stream.latency.get(r);
                st[i] = stream.statusCode.get(r); gt[i] = stream.isAnomaly.get(r);
            }
            engine.ingestAndScore(b, bsz, eIdx, ts, kid, cpu, mem, lat, st, gt);
        }
    }
}
