package com.sbr.dist;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;

import java.io.IOException;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.List;
import java.util.Map;

/**
 * Iceberg-style snapshot manifest over local Parquet files.
 * Writes immutable snapshot JSON files and atomically swaps current.json.
 * Limitation: This is an Iceberg-style manifest format, not full Apache Iceberg table integration.
 */
public final class SnapshotManifestStore {

    public static final class SnapshotManifest {
        public long snapshotId;
        public long parentSnapshotId;
        public long timestampMs;
        public String nodeId;
        public int partitionId;
        public List<String> dataFiles;
        public long correctionsApplied;
        public Map<String, Long> sourceWatermarks;
        public String manifestType = "iceberg-style-local-parquet";
    }

    private final Path manifestDir;
    private final ObjectMapper mapper = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);

    public SnapshotManifestStore(Path manifestDir) throws IOException {
        this.manifestDir = manifestDir;
        Files.createDirectories(manifestDir);
    }

    public synchronized Path commit(SnapshotManifest manifest) throws IOException {
        Path snapFile = manifestDir.resolve("snapshot-" + manifest.snapshotId + ".json");
        Path tmpSnap = manifestDir.resolve("snapshot-" + manifest.snapshotId + ".json.tmp");
        mapper.writeValue(tmpSnap.toFile(), manifest);
        moveAtomic(tmpSnap, snapFile);

        Path currentFile = manifestDir.resolve("current.json");
        Path tmpCurrent = manifestDir.resolve("current.json.tmp");
        mapper.writeValue(tmpCurrent.toFile(), manifest);
        moveAtomic(tmpCurrent, currentFile);
        return snapFile;
    }

    public SnapshotManifest readCurrent() throws IOException {
        Path currentFile = manifestDir.resolve("current.json");
        if (!Files.exists(currentFile)) {
            return null;
        }
        return mapper.readValue(currentFile.toFile(), SnapshotManifest.class);
    }

    private static void moveAtomic(Path src, Path dst) throws IOException {
        try {
            Files.move(src, dst, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (AtomicMoveNotSupportedException e) {
            Files.move(src, dst, StandardCopyOption.REPLACE_EXISTING);
        }
    }
}
