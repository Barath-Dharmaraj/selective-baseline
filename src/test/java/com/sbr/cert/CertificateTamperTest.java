package com.sbr.cert;

import com.sbr.core.BaselineSnapshot;
import com.sbr.core.BaselineVersionManager;
import com.sbr.core.ParquetArrowLoader;
import com.sbr.dist.CorrectionMessage;
import com.sbr.dist.DistributedNode;
import com.sbr.engine.BatchScorer;
import com.sbr.engine.MicroBatch;
import com.sbr.repair.RepairEngine;
import com.sbr.repair.SafeRangeTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class CertificateTamperTest {

    private static final Path TREES = Path.of("models/trees.json");
    private static final Path ONNX = Path.of("models/anomaly_model.onnx");

    private static final class Fixture implements AutoCloseable {
        final ParquetArrowLoader.LoadedTable hist;
        final ParquetArrowLoader.LoadedTable stream;
        final BaselineSnapshot baseSnap;
        final BaselineVersionManager mgr;
        final BatchScorer scorer;
        final CertificateStore store;
        final RepairEngine engine;
        final byte[] treesHash;
        final byte[] onnxHash;

        Fixture(Path certDir, int maxRetained, int nBatches, int bsz) throws Exception {
            this.treesHash = CertificateVerifier.hashFileBytes(TREES);
            this.onnxHash = CertificateVerifier.hashFileBytes(ONNX);
            this.hist = ParquetArrowLoader.load(Path.of("data/historical.parquet"), null);
            this.stream = ParquetArrowLoader.load(Path.of("data/stream.parquet"), hist.dictionary, nBatches * bsz);
            this.baseSnap = BaselineSnapshot.fromArrowNormalRows(0L, hist);
            this.mgr = new BaselineVersionManager(baseSnap.retain());
            this.scorer = new BatchScorer(TREES, ONNX);
            this.store = new CertificateStore(certDir);
            this.engine = new RepairEngine(hist.dictionary, mgr, scorer, maxRetained, true);
            this.engine.attachCertificateStore(store, treesHash, onnxHash);

            for (int b = 0; b < nBatches; b++) {
                ingest(b, b * bsz, bsz);
            }
        }

        void ingest(long batchId, int offset, int count) {
            long[] eIdx = new long[count];
            long[] ts = new long[count];
            int[] kid = new int[count];
            double[] cpu = new double[count];
            double[] mem = new double[count];
            double[] lat = new double[count];
            int[] st = new int[count];
            byte[] gt = new byte[count];
            for (int i = 0; i < count; i++) {
                int r = offset + i;
                eIdx[i] = r;
                ts[i] = stream.timestamp.get(r);
                kid[i] = stream.keyId.get(r);
                cpu[i] = stream.cpu.get(r);
                mem[i] = stream.mem.get(r);
                lat[i] = stream.latency.get(r);
                st[i] = stream.statusCode.get(r);
                gt[i] = stream.isAnomaly.get(r);
            }
            engine.ingestAndScore(batchId, count, eIdx, ts, kid, cpu, mem, lat, st, gt);
        }

        List<RepairEngine.ConfirmationEvent> confRange(int start, int count) {
            List<RepairEngine.ConfirmationEvent> out = new ArrayList<>();
            for (int r = start; r < start + count && r < stream.rowCount; r++) {
                out.add(new RepairEngine.ConfirmationEvent(
                        r, stream.keyId.get(r), stream.cpu.get(r), stream.mem.get(r), stream.latency.get(r)));
            }
            return out;
        }

        @Override
        public void close() {
            engine.close();
            mgr.close();
            baseSnap.close();
            scorer.close();
            stream.close();
            hist.close();
        }
    }

    @Test
    void validMultiRepairChainPassesStandardAuditAndJsonExport(@TempDir Path dir) throws Exception {
        try (Fixture fx = new Fixture(dir.resolve("certs"), 16, 12, 64)) {
            fx.engine.applyLateConfirmations(fx.confRange(0, 12), SafeRangeTest.Strategy.SAFE_RANGE);
            fx.engine.applyLateConfirmations(fx.confRange(100, 12), SafeRangeTest.Strategy.SAFE_RANGE);

            CertificateVerifier.VerificationReport std = CertificateVerifier.verifyStore(
                    fx.store, TREES, ONNX, fx.engine.retainedBatchViews(), false);
            assertEquals(CertificateVerifier.OverallStatus.PASS, std.status, "failures=" + std.failures);
            assertTrue(std.chainValid && std.tailAnchorValid && std.modelHashesValid);

            CertificateVerifier.VerificationReport audit = CertificateVerifier.verifyStore(
                    fx.store, TREES, ONNX, fx.engine.retainedBatchViews(), true);
            assertEquals(CertificateVerifier.OverallStatus.AUDITED, audit.status, "failures=" + audit.failures);
            assertTrue(audit.failures.isEmpty());

            // Separate human-readable JSON export works
            String humanJson = fx.store.exportHumanJson(1L, fx.hist.dictionary);
            assertTrue(humanJson.contains("\"format\" : \"SBRC-v1\""));
            assertTrue(humanJson.contains("treesModelHash"));
        }
    }

    @Test
    void evictedBatchReportsNotCheckableNeverPass(@TempDir Path dir) throws Exception {
        try (Fixture fx = new Fixture(dir.resolve("certs"), 8, 8, 64)) {
            fx.engine.applyLateConfirmations(fx.confRange(0, 10), SafeRangeTest.Strategy.SAFE_RANGE);
            for (int b = 8; b < 16; b++) {
                fx.ingest(b, 0, 64);
            }
            CertificateVerifier.VerificationReport rep = CertificateVerifier.verifyStore(
                    fx.store, TREES, ONNX, fx.engine.retainedBatchViews(), false);
            assertEquals(CertificateVerifier.OverallStatus.NOT_CHECKABLE, rep.status);
            assertTrue(rep.notCheckableCount > 0);
        }
    }

    @Test
    void inflatedMarginWithResignedHashPassesStandardButFailsAudit(@TempDir Path dir) throws Exception {
        Path certDir = dir.resolve("certs");
        try (Fixture fx = new Fixture(certDir, 16, 12, 64)) {
            fx.engine.applyLateConfirmations(fx.confRange(0, 15), SafeRangeTest.Strategy.SAFE_RANGE);
            byte[] data = Arrays.copyOf(fx.engine.lastCertificateBytes(), fx.engine.lastCertificateBytes().length);
            BinaryCertFormat.HeaderInfo h = new BinaryCertFormat.HeaderInfo();
            assertNull(BinaryCertFormat.parseAndValidate(data, h, BinaryCertFormat.newSha256()));

            ByteBuffer bb = ByteBuffer.wrap(data).order(ByteOrder.BIG_ENDIAN);
            boolean forged = false;
            int ep = h.entriesOffset;
            for (int i = 0; i < h.entryCount; i++) {
                byte dc = data[ep + BinaryCertFormat.ENTRY_SIZE - 1];
                double sdO0 = bb.getDouble(ep + 16 + 24 * 3);
                double sdN0 = bb.getDouble(ep + 16 + 24 * 5);
                if (!forged && dc == BinaryCertFormat.DECISION_RESCORED && sdO0 > 0 && sdN0 > 0) {
                    double[] z = {bb.getDouble(ep + 16 + 24), bb.getDouble(ep + 16 + 32), bb.getDouble(ep + 16 + 40)};
                    double[] muO = {bb.getDouble(ep + 16 + 48), bb.getDouble(ep + 16 + 56), bb.getDouble(ep + 16 + 64)};
                    double[] sdO = {bb.getDouble(ep + 16 + 72), bb.getDouble(ep + 16 + 80), bb.getDouble(ep + 16 + 88)};
                    double[] muN = {bb.getDouble(ep + 16 + 96), bb.getDouble(ep + 16 + 104), bb.getDouble(ep + 16 + 112)};
                    double[] sdN = {bb.getDouble(ep + 16 + 120), bb.getDouble(ep + 16 + 128), bb.getDouble(ep + 16 + 136)};
                    for (int f = 0; f < 3; f++) {
                        bb.putDouble(ep + 16 + f * 8, 999.0);
                        double zUp = Math.max(1.0, z[f] + Math.min(999.0, 1e6));
                        double sc = Math.max(1.0, Math.max(Math.max(Math.abs(muO[f]), Math.abs(muN[f])), Math.max(sdO[f], sdN[f])));
                        double g = 2e-6 * zUp * sdN[f] + 1e-9 * sc;
                        bb.putDouble(ep + 16 + 24 * 6 + f * 8, g);
                    }
                    data[ep + BinaryCertFormat.ENTRY_SIZE - 1] = BinaryCertFormat.DECISION_SKIPPED;
                    forged = true;
                    break;
                }
                ep += BinaryCertFormat.ENTRY_SIZE;
            }
            assertTrue(forged);
            BinaryCertFormat.resign(data);
            fx.store.writeCertBytesOnly(1L, data);
            fx.store.writeAnchor(new CertificateStore.HeadAnchor(1L,
                    BinaryCertFormat.toHex(Arrays.copyOfRange(data, data.length - 32, data.length))));

            CertificateVerifier.VerificationReport std = CertificateVerifier.verifyStore(
                    fx.store, TREES, ONNX, fx.engine.retainedBatchViews(), false);
            assertEquals(CertificateVerifier.OverallStatus.PASS, std.status);

            CertificateVerifier.VerificationReport audit = CertificateVerifier.verifyStore(
                    fx.store, TREES, ONNX, fx.engine.retainedBatchViews(), true);
            assertEquals(CertificateVerifier.OverallStatus.FAIL, audit.status);
            assertTrue(audit.failures.stream().anyMatch(s -> s.contains("AUDIT_MARGIN_MISMATCH")));
        }
    }

    @Test
    void tamperedDecisionDetectedEvenWhenResigned(@TempDir Path dir) throws Exception {
        try (Fixture fx = new Fixture(dir.resolve("certs"), 16, 12, 64)) {
            fx.engine.applyLateConfirmations(fx.confRange(0, 15), SafeRangeTest.Strategy.SAFE_RANGE);
            byte[] data = Arrays.copyOf(fx.engine.lastCertificateBytes(), fx.engine.lastCertificateBytes().length);
            BinaryCertFormat.HeaderInfo h = new BinaryCertFormat.HeaderInfo();
            BinaryCertFormat.parseAndValidate(data, h, BinaryCertFormat.newSha256());
            int dOff = h.entriesOffset + BinaryCertFormat.ENTRY_SIZE - 1;
            data[dOff] = data[dOff] == BinaryCertFormat.DECISION_SKIPPED
                    ? BinaryCertFormat.DECISION_RESCORED : BinaryCertFormat.DECISION_SKIPPED;
            BinaryCertFormat.resign(data);
            fx.store.writeCertBytesOnly(1L, data);
            fx.store.writeAnchor(new CertificateStore.HeadAnchor(1L,
                    BinaryCertFormat.toHex(Arrays.copyOfRange(data, data.length - 32, data.length))));

            CertificateVerifier.VerificationReport rep = CertificateVerifier.verifyStore(
                    fx.store, TREES, ONNX, fx.engine.retainedBatchViews(), false);
            assertEquals(CertificateVerifier.OverallStatus.FAIL, rep.status);
            assertTrue(rep.failures.stream().anyMatch(s -> s.contains("ERR_CERT_DECISION_MISMATCH")));
        }
    }

    @Test
    void tamperedStoredScoreDetectedByBatchScoreHash(@TempDir Path dir) throws Exception {
        try (Fixture fx = new Fixture(dir.resolve("certs"), 16, 12, 64)) {
            fx.engine.applyLateConfirmations(fx.confRange(0, 15), SafeRangeTest.Strategy.SAFE_RANGE);
            MicroBatch first = fx.engine.retainedBatches().get(0);
            first.scores[0] += 0.001;
            CertificateVerifier.VerificationReport rep = CertificateVerifier.verifyStore(
                    fx.store, TREES, ONNX, fx.engine.retainedBatchViews(), false);
            assertEquals(CertificateVerifier.OverallStatus.FAIL, rep.status);
            assertTrue(rep.failures.stream().anyMatch(s -> s.contains("ERR_SCORE_HASH_MISMATCH")));
        }
    }

    @Test
    void tamperedOrderAndDeletedLastCertDetected(@TempDir Path dir) throws Exception {
        Path certDir = dir.resolve("certs");
        try (Fixture fx = new Fixture(certDir, 16, 12, 64)) {
            fx.engine.applyLateConfirmations(fx.confRange(0, 10), SafeRangeTest.Strategy.SAFE_RANGE);
            fx.engine.applyLateConfirmations(fx.confRange(100, 10), SafeRangeTest.Strategy.SAFE_RANGE);

            Path c2 = certDir.resolve("cert-2.sbrc");
            byte[] c2Bytes = Files.readAllBytes(c2);
            Files.delete(c2);
            CertificateVerifier.VerificationReport delRep = CertificateVerifier.verifyStore(
                    fx.store, TREES, ONNX, fx.engine.retainedBatchViews(), false);
            assertEquals(CertificateVerifier.OverallStatus.FAIL, delRep.status);
            assertFalse(delRep.tailAnchorValid);

            Files.write(c2, c2Bytes);
            Path c1 = certDir.resolve("cert-1.sbrc");
            byte[] c1Bytes = Files.readAllBytes(c1);
            Files.write(c1, c2Bytes);
            Files.write(c2, c1Bytes);
            CertificateVerifier.VerificationReport swapRep = CertificateVerifier.verifyStore(
                    fx.store, TREES, ONNX, fx.engine.retainedBatchViews(), false);
            assertEquals(CertificateVerifier.OverallStatus.FAIL, swapRep.status);
            assertFalse(swapRep.chainValid);
        }
    }

    @Test
    void truncatedAndMalformedBinaryFilesDetected() {
        BinaryCertWriter w = new BinaryCertWriter();
        byte[] th = new byte[32]; th[0] = 1;
        byte[] oh = new byte[32]; oh[0] = 2;
        w.begin(1L, BinaryCertFormat.GENESIS_BYTES, 12345L, th, oh, BinaryCertFormat.STRATEGY_SAFE_RANGE, 1L, 2L);
        w.addEntry(0L, 0, 5, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0, 10, 20, 30, 2, 2, 2, 10, 20, 30, 2, 2, 2, 0, 0, 0, BinaryCertFormat.DECISION_SKIPPED);
        byte[] valid = w.finish();

        BinaryCertFormat.HeaderInfo info = new BinaryCertFormat.HeaderInfo();
        var sha = BinaryCertFormat.newSha256();
        assertNull(BinaryCertFormat.parseAndValidate(valid, info, sha));

        // 1. Truncated header
        assertEquals("ERR_BINARY_TRUNCATED_HEADER", BinaryCertFormat.parseAndValidate(Arrays.copyOf(valid, 40), info, sha));

        // 2. Truncated payload
        assertTrue(BinaryCertFormat.parseAndValidate(Arrays.copyOf(valid, valid.length - 50), info, sha).startsWith("ERR_BINARY_TRUNCATED_PAYLOAD"));

        // 3. Truncated footer hash (1 byte missing)
        assertTrue(BinaryCertFormat.parseAndValidate(Arrays.copyOf(valid, valid.length - 1), info, sha).startsWith("ERR_BINARY_TRUNCATED_PAYLOAD"));

        // 4. Trailing garbage byte
        assertTrue(BinaryCertFormat.parseAndValidate(Arrays.copyOf(valid, valid.length + 1), info, sha).startsWith("ERR_BINARY_TRAILING_BYTES"));

        // 5. Bad magic
        byte[] badMagic = Arrays.copyOf(valid, valid.length);
        badMagic[0] = 'X';
        assertEquals("ERR_BINARY_BAD_MAGIC", BinaryCertFormat.parseAndValidate(badMagic, info, sha));

        // 6. Unsupported version
        byte[] badVer = Arrays.copyOf(valid, valid.length);
        badVer[7] = 99;
        assertTrue(BinaryCertFormat.parseAndValidate(badVer, info, sha).startsWith("ERR_BINARY_BAD_VERSION"));

        // 7. Invalid decision enum byte
        byte[] badDec = Arrays.copyOf(valid, valid.length);
        badDec[valid.length - 33] = 7;
        BinaryCertFormat.resign(badDec);
        assertTrue(BinaryCertFormat.parseAndValidate(badDec, info, sha).startsWith("ERR_BINARY_INVALID_DECISION"));

        // 8. Single flipped payload byte
        byte[] flipped = Arrays.copyOf(valid, valid.length);
        flipped[BinaryCertFormat.HEADER_SIZE + 10] ^= 0x01;
        assertEquals("ERR_CERT_HASH_MISMATCH", BinaryCertFormat.parseAndValidate(flipped, info, sha));
    }

    @Test
    void crashBetweenCertWriteAndAnchorRequiresExplicitRecovery(@TempDir Path dir) throws Exception {
        Path certDir = dir.resolve("certs");
        try (Fixture fx = new Fixture(certDir, 16, 12, 64)) {
            fx.engine.applyLateConfirmations(fx.confRange(0, 10), SafeRangeTest.Strategy.SAFE_RANGE);
            byte[] prevHash = fx.engine.lastCertificateHashBytes();

            BinaryCertWriter w = new BinaryCertWriter();
            w.begin(2L, prevHash, System.currentTimeMillis(), fx.treesHash, fx.onnxHash,
                    BinaryCertFormat.STRATEGY_SAFE_RANGE, 2L, 3L);
            byte[] c2 = w.finish();
            fx.store.writeCertBytesOnly(2L, c2);

            CertificateVerifier.VerificationReport before = CertificateVerifier.verifyStore(
                    fx.store, TREES, ONNX, fx.engine.retainedBatchViews(), false);
            assertEquals(CertificateVerifier.OverallStatus.RECOVERY_NEEDED, before.status);
            assertTrue(before.failures.isEmpty());

            CertificateStore.RecoveryResult rec = fx.store.recoverAnchor();
            assertTrue(rec.recovered);
            assertEquals(2L, rec.toSequence);

            CertificateVerifier.VerificationReport after = CertificateVerifier.verifyStore(
                    fx.store, TREES, ONNX, fx.engine.retainedBatchViews(), false);
            assertEquals(CertificateVerifier.OverallStatus.PASS, after.status);
        }
    }

    @Test
    void peerNodeEnforcesBinaryCertificateChainAndAnchor(@TempDir Path dir) throws Exception {
        try (Fixture fx = new Fixture(dir.resolve("certs"), 16, 12, 64);
             DistributedNode peer = new DistributedNode(
                     "node-B", 1, 2, 0, "127.0.0.1", 0,
                     dir.resolve("manifests-b"), List.of("historical.parquet"), null)) {
            peer.enableCertificateVerification(TREES, ONNX);

            fx.engine.applyLateConfirmations(fx.confRange(0, 10), SafeRangeTest.Strategy.SAFE_RANGE);
            byte[] c1 = fx.engine.lastCertificateBytes();
            BinaryCertFormat.HeaderInfo h = new BinaryCertFormat.HeaderInfo();
            assertNull(BinaryCertFormat.parseAndValidate(c1, h, BinaryCertFormat.newSha256()));
            ByteBuffer bb = ByteBuffer.wrap(c1).order(ByteOrder.BIG_ENDIAN);
            bb.position(h.correctionsOffset);
            int keyId = bb.getInt();
            bb.getLong(); // countBefore
            for (int i = 0; i < 6; i++) bb.getDouble();
            long nB = bb.getLong();
            double[] meanB = {bb.getDouble(), bb.getDouble(), bb.getDouble()};
            double[] m2B = {bb.getDouble(), bb.getDouble(), bb.getDouble()};
            String keyName = fx.hist.dictionary.nameOf(keyId);

            // Missing cert rejected
            assertEquals("ERR_CERT_MISSING", peer.ingestCorrection(
                    CorrectionMessage.create(1L, 1L, "node-A", 0, keyName, nB, meanB, m2B)));

            // Valid binary cert accepted
            assertTrue(peer.ingestCorrection(CorrectionMessage.createWithCertificate(
                    1L, 1L, "node-A", 0, keyId, keyName, nB, meanB, m2B, c1)).startsWith("OK_APPLIED"));

            // Rewritten local history starting from GENESIS again rejected by peer anchor
            byte[] fork = Arrays.copyOf(c1, c1.length);
            ByteBuffer fbb = ByteBuffer.wrap(fork).order(ByteOrder.BIG_ENDIAN);
            fbb.putLong(8, 2L); // seq = 2 while prevHash stays GENESIS
            BinaryCertFormat.resign(fork);
            assertTrue(peer.ingestCorrection(CorrectionMessage.createWithCertificate(
                    2L, 2L, "node-A", 0, keyId, keyName, nB, meanB, m2B, fork)).startsWith("ERR_CERT_ANCHOR_MISMATCH"));
            assertEquals(2L, peer.status().certificatesRejected);
        }
    }
}
