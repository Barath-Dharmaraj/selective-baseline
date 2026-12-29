package com.sbr.core;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

class Phase3StorageTest {

    @Test
    void mmapRingBufferStressAndWraparound(@TempDir Path tempDir) throws Exception {
        int capacity = 256;
        int totalEvents = 500_000; // ~1,953 full wraparounds
        Path ringFile = tempDir.resolve("spsc-ring.mmap");

        try (MmapRingBuffer ring = MmapRingBuffer.create(ringFile, capacity, true)) {
            AtomicReference<Throwable> error = new AtomicReference<>();
            CountDownLatch done = new CountDownLatch(2);

            Thread producer = Thread.ofPlatform().name("ring-producer").start(() -> {
                try {
                    for (int i = 0; i < totalEvents; i++) {
                        while (!ring.tryPublish(1_000_000L + i, i, i & 255, i * 0.25, i * 0.5, i * 1.5, 200, (byte) (i & 1))) {
                            Thread.onSpinWait();
                        }
                    }
                } catch (Throwable t) {
                    error.compareAndSet(null, t);
                } finally {
                    done.countDown();
                }
            });

            Thread consumer = Thread.ofPlatform().name("ring-consumer").start(() -> {
                try {
                    MmapRingBuffer.EventView view = new MmapRingBuffer.EventView();
                    for (int i = 0; i < totalEvents; i++) {
                        while (!ring.tryPoll(view)) {
                            Thread.onSpinWait();
                        }
                        assertEquals(1_000_000L + i, view.timestamp);
                        assertEquals(i, view.eventIndex);
                        assertEquals(i & 255, view.keyId);
                        assertEquals(i * 0.25, view.cpu);
                        assertEquals(i * 0.5, view.mem);
                        assertEquals(i * 1.5, view.latency);
                        assertEquals(200, view.statusCode);
                        assertEquals((byte) (i & 1), view.isAnomaly);
                    }
                } catch (Throwable t) {
                    error.compareAndSet(null, t);
                } finally {
                    done.countDown();
                }
            });

            done.await();
            producer.join();
            consumer.join();
            assertNull(error.get());
            assertEquals(totalEvents, ring.producerSequence());
            assertEquals(totalEvents, ring.consumerSequence());
            assertEquals(0L, ring.size());
        }
    }

    @Test
    void parquetLoadsIntoArrowAndBuildsNormalBaseline() throws Exception {
        Path histPath = Path.of("data/historical.parquet");
        try (ParquetArrowLoader.LoadedTable table = ParquetArrowLoader.load(histPath, null)) {
            assertEquals(1_000_000, table.rowCount);
            assertEquals(400, table.dictionary.size());
            assertTrue(table.offHeapBytes > 0);

            try (BaselineSnapshot snap = BaselineSnapshot.fromArrowNormalRows(0L, table)) {
                long totalCount = 0;
                for (int k = 0; k < table.dictionary.size(); k++) {
                    totalCount += snap.count(k);
                    assertTrue(snap.std(k, 0) > 0.0);
                    assertTrue(snap.std(k, 1) > 0.0);
                    assertTrue(snap.std(k, 2) > 0.0);
                }
                assertEquals(997_026L, totalCount);
            }
        }
    }

    @Test
    void baselineVersioningRefCountingAndExactReverseChan() {
        BaselineSnapshot v0 = BaselineSnapshot.empty(0L, 2);
        try (BaselineVersionManager mgr = new BaselineVersionManager(v0)) {
            Random rng = new Random(7);
            double[][] raw = new double[200][3];
            BaselineSnapshot.DeltaAccumulator all = new BaselineSnapshot.DeltaAccumulator(0);
            for (int i = 0; i < 200; i++) {
                raw[i][0] = 30.0 + rng.nextGaussian() * 5.0;
                raw[i][1] = 50.0 + rng.nextGaussian() * 4.0;
                raw[i][2] = 80.0 + rng.nextGaussian() * 12.0;
                all.add(raw[i][0], raw[i][1], raw[i][2]);
            }

            BaselineSnapshot v1 = mgr.publish(v0.applyAdmit(mgr.allocateVersionId(), List.of(all)));
            BaselineSnapshot pinnedReader = v1.retain();

            // Remove rows 0..29 (30 rows) and compare against direct Welford of rows 30..199
            BaselineSnapshot.DeltaAccumulator rem = new BaselineSnapshot.DeltaAccumulator(0);
            BaselineSnapshot.DeltaAccumulator ref = new BaselineSnapshot.DeltaAccumulator(0);
            for (int i = 0; i < 30; i++) rem.add(raw[i][0], raw[i][1], raw[i][2]);
            for (int i = 30; i < 200; i++) ref.add(raw[i][0], raw[i][1], raw[i][2]);

            BaselineSnapshot v2 = mgr.publish(v1.applyRemove(mgr.allocateVersionId(), List.of(rem)));
            assertFalse(pinnedReader.isFreed(), "Pinned snapshot must not be freed while held");
            assertEquals(2, mgr.liveVersionCount());

            // Check numerical equivalence with fresh Welford
            BaselineSnapshot refSnap = BaselineSnapshot.empty(99L, 2).applyAdmit(100L, List.of(ref));
            try (refSnap) {
                assertEquals(refSnap.count(0), v2.count(0));
                for (int f = 0; f < 3; f++) {
                    assertEquals(refSnap.mean(0, f), v2.mean(0, f), 1e-11);
                    assertEquals(refSnap.m2(0, f), v2.m2(0, f), 1e-9);
                    assertEquals(refSnap.std(0, f), v2.std(0, f), 1e-11);
                }
            }

            // Releasing pinned reader frees v1 immediately
            mgr.releaseSnapshot(pinnedReader);
            assertTrue(pinnedReader.isFreed());
            assertEquals(1, mgr.liveVersionCount());

            // Edge case: removing down to nR = 1 yields zero variance
            BaselineSnapshot.DeltaAccumulator rem169 = new BaselineSnapshot.DeltaAccumulator(0);
            for (int i = 30; i < 199; i++) rem169.add(raw[i][0], raw[i][1], raw[i][2]);
            BaselineSnapshot v3 = mgr.publish(v2.applyRemove(mgr.allocateVersionId(), List.of(rem169)));
            assertEquals(1L, v3.count(0));
            for (int f = 0; f < 3; f++) {
                assertEquals(0.0, v3.std(0, f));
                assertEquals(0.0, v3.m2(0, f));
            }

            // Edge case: removing final row yields nR = 0 cleanly
            BaselineSnapshot.DeltaAccumulator remLast = new BaselineSnapshot.DeltaAccumulator(0);
            remLast.add(raw[199][0], raw[199][1], raw[199][2]);
            BaselineSnapshot v4 = mgr.publish(v3.applyRemove(mgr.allocateVersionId(), List.of(remLast)));
            assertEquals(0L, v4.count(0));
        }
    }
}
