package com.sbr.core;

import java.util.Collection;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Manages immutable baseline snapshots with atomic head swapping and safe ref-counted reclamation.
 */
public final class BaselineVersionManager implements AutoCloseable {

    private final AtomicLong nextVersionId = new AtomicLong(1L);
    private final AtomicReference<BaselineSnapshot> head = new AtomicReference<>();
    private final ConcurrentHashMap<Long, BaselineSnapshot> tracked = new ConcurrentHashMap<>();
    private final AtomicLong freedVersions = new AtomicLong(0L);

    public BaselineVersionManager(BaselineSnapshot initial) {
        head.set(initial);
        tracked.put(initial.versionId(), initial);
    }

    public long allocateVersionId() {
        return nextVersionId.getAndIncrement();
    }

    public BaselineSnapshot currentRetained() {
        while (true) {
            BaselineSnapshot cur = head.get();
            if (cur == null) {
                throw new IllegalStateException("BaselineVersionManager closed");
            }
            try {
                return cur.retain();
            } catch (IllegalStateException racingRelease) {
                // Retry if head swapped and released concurrently.
            }
        }
    }

    public BaselineSnapshot currentUnsafe() {
        return head.get();
    }

    public synchronized BaselineSnapshot publish(BaselineSnapshot next) {
        tracked.put(next.versionId(), next);
        BaselineSnapshot prev = head.getAndSet(next);
        if (prev != null) {
            prev.release();
            if (prev.isFreed()) {
                tracked.remove(prev.versionId());
                freedVersions.incrementAndGet();
            }
        }
        reapFreed();
        return next;
    }

    public void reapFreed() {
        for (var e : tracked.entrySet()) {
            if (e.getValue().isFreed() && tracked.remove(e.getKey(), e.getValue())) {
                freedVersions.incrementAndGet();
            }
        }
    }

    public void releaseSnapshot(BaselineSnapshot snap) {
        if (snap == null) {
            return;
        }
        snap.release();
        if (snap.isFreed() && tracked.remove(snap.versionId()) != null) {
            freedVersions.incrementAndGet();
        }
    }

    public int liveVersionCount() {
        reapFreed();
        return tracked.size();
    }

    public long freedVersionCount() {
        return freedVersions.get();
    }

    public long totalOffHeapBytes() {
        long sum = 0L;
        for (BaselineSnapshot s : tracked.values()) {
            sum += s.offHeapBytes();
        }
        return sum;
    }

    public Collection<BaselineSnapshot> liveSnapshots() {
        reapFreed();
        return tracked.values();
    }

    @Override
    public void close() {
        BaselineSnapshot prev = head.getAndSet(null);
        if (prev != null) {
            releaseSnapshot(prev);
        }
    }
}
