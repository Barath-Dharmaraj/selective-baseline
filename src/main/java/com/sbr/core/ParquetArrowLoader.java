package com.sbr.core;

import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.Float8Vector;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.TinyIntVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.parquet.column.page.PageReadStore;
import org.apache.parquet.hadoop.ParquetFileReader;
import org.apache.parquet.io.ColumnIOFactory;
import org.apache.parquet.io.LocalInputFile;
import org.apache.parquet.io.MessageColumnIO;
import org.apache.parquet.io.RecordReader;
import org.apache.parquet.io.api.Binary;
import org.apache.parquet.io.api.Converter;
import org.apache.parquet.io.api.GroupConverter;
import org.apache.parquet.io.api.PrimitiveConverter;
import org.apache.parquet.io.api.RecordMaterializer;
import org.apache.parquet.schema.MessageType;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;

/**
 * Decodes Parquet once directly into off-heap Apache Arrow vectors without
 * intermediate row objects or copies after decoding.
 * Note: This is not zero-copy from Parquet; Parquet pages are decoded once into Arrow memory.
 */
public final class ParquetArrowLoader {

    public static final class LoadedTable implements AutoCloseable {
        public final int rowCount;
        public final KeyDictionary dictionary;
        public final RootAllocator allocator;
        public final BigIntVector timestamp;
        public final IntVector keyId;
        public final VarCharVector nodeId;
        public final VarCharVector serviceId;
        public final Float8Vector cpu;
        public final Float8Vector mem;
        public final Float8Vector latency;
        public final IntVector statusCode;
        public final TinyIntVector isAnomaly;
        public final long offHeapBytes;

        LoadedTable(int rowCount,
                    KeyDictionary dictionary,
                    RootAllocator allocator,
                    BigIntVector timestamp,
                    IntVector keyId,
                    VarCharVector nodeId,
                    VarCharVector serviceId,
                    Float8Vector cpu,
                    Float8Vector mem,
                    Float8Vector latency,
                    IntVector statusCode,
                    TinyIntVector isAnomaly) {
            this.rowCount = rowCount;
            this.dictionary = dictionary;
            this.allocator = allocator;
            this.timestamp = timestamp;
            this.keyId = keyId;
            this.nodeId = nodeId;
            this.serviceId = serviceId;
            this.cpu = cpu;
            this.mem = mem;
            this.latency = latency;
            this.statusCode = statusCode;
            this.isAnomaly = isAnomaly;
            this.offHeapBytes = allocator.getAllocatedMemory();
        }

        @Override
        public void close() {
            timestamp.close();
            keyId.close();
            nodeId.close();
            serviceId.close();
            cpu.close();
            mem.close();
            latency.close();
            statusCode.close();
            isAnomaly.close();
            allocator.close();
        }
    }

    public static LoadedTable load(Path parquetPath, KeyDictionary existingDict) throws IOException {
        return load(parquetPath, existingDict, Integer.MAX_VALUE);
    }

    public static LoadedTable load(Path parquetPath, KeyDictionary existingDict, int maxRows) throws IOException {
        KeyDictionary dict = existingDict != null ? existingDict : new KeyDictionary();
        try (ParquetFileReader reader = ParquetFileReader.open(new LocalInputFile(parquetPath))) {
            MessageType schema = reader.getFooter().getFileMetaData().getSchema();
            long fileRows = reader.getRecordCount();
            int targetRows = (int) Math.min(fileRows, maxRows);

            RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
            BigIntVector timestamp = new BigIntVector("timestamp", allocator);
            IntVector keyId = new IntVector("key_id", allocator);
            VarCharVector nodeId = new VarCharVector("node_id", allocator);
            VarCharVector serviceId = new VarCharVector("service_id", allocator);
            Float8Vector cpu = new Float8Vector("cpu_usage", allocator);
            Float8Vector mem = new Float8Vector("mem_usage", allocator);
            Float8Vector latency = new Float8Vector("latency_ms", allocator);
            IntVector statusCode = new IntVector("status_code", allocator);
            TinyIntVector isAnomaly = new TinyIntVector("is_anomaly", allocator);

            timestamp.allocateNew(targetRows);
            keyId.allocateNew(targetRows);
            nodeId.allocateNew(targetRows * 8L, targetRows);
            serviceId.allocateNew(targetRows * 6L, targetRows);
            cpu.allocateNew(targetRows);
            mem.allocateNew(targetRows);
            latency.allocateNew(targetRows);
            statusCode.allocateNew(targetRows);
            isAnomaly.allocateNew(targetRows);

            int[] cursor = {0};
            DirectArrowMaterializer materializer = new DirectArrowMaterializer(
                    schema, dict, cursor, timestamp, keyId, nodeId, serviceId, cpu, mem, latency, statusCode, isAnomaly);

            MessageColumnIO columnIO = new ColumnIOFactory().getColumnIO(schema);
            PageReadStore pages;
            while (cursor[0] < targetRows && (pages = reader.readNextRowGroup()) != null) {
                long rgRows = pages.getRowCount();
                RecordReader<Void> recordReader = columnIO.getRecordReader(pages, materializer);
                for (long i = 0; i < rgRows && cursor[0] < targetRows; i++) {
                    recordReader.read();
                }
            }

            int n = cursor[0];
            timestamp.setValueCount(n);
            keyId.setValueCount(n);
            nodeId.setValueCount(n);
            serviceId.setValueCount(n);
            cpu.setValueCount(n);
            mem.setValueCount(n);
            latency.setValueCount(n);
            statusCode.setValueCount(n);
            isAnomaly.setValueCount(n);

            return new LoadedTable(n, dict, allocator, timestamp, keyId, nodeId, serviceId, cpu, mem, latency, statusCode, isAnomaly);
        }
    }

    private static final class DirectArrowMaterializer extends RecordMaterializer<Void> {
        private final GroupConverter root;

        DirectArrowMaterializer(MessageType schema,
                                KeyDictionary dict,
                                int[] cursor,
                                BigIntVector timestamp,
                                IntVector keyId,
                                VarCharVector nodeId,
                                VarCharVector serviceId,
                                Float8Vector cpu,
                                Float8Vector mem,
                                Float8Vector latency,
                                IntVector statusCode,
                                TinyIntVector isAnomaly) {
            final String[] curNode = {""};
            final String[] curSvc = {""};
            final Converter[] converters = new Converter[schema.getFieldCount()];

            for (int i = 0; i < schema.getFieldCount(); i++) {
                String name = schema.getFieldName(i);
                converters[i] = switch (name) {
                    case "timestamp" -> new PrimitiveConverter() {
                        @Override
                        public void addLong(long value) {
                            timestamp.set(cursor[0], value);
                        }
                    };
                    case "node_id" -> new PrimitiveConverter() {
                        @Override
                        public void addBinary(Binary value) {
                            byte[] bytes = value.getBytesUnsafe();
                            nodeId.setSafe(cursor[0], bytes);
                            curNode[0] = new String(bytes, StandardCharsets.UTF_8);
                        }
                    };
                    case "service_id" -> new PrimitiveConverter() {
                        @Override
                        public void addBinary(Binary value) {
                            byte[] bytes = value.getBytesUnsafe();
                            serviceId.setSafe(cursor[0], bytes);
                            curSvc[0] = new String(bytes, StandardCharsets.UTF_8);
                        }
                    };
                    case "cpu_usage" -> new PrimitiveConverter() {
                        @Override
                        public void addDouble(double value) {
                            cpu.set(cursor[0], value);
                        }
                    };
                    case "mem_usage" -> new PrimitiveConverter() {
                        @Override
                        public void addDouble(double value) {
                            mem.set(cursor[0], value);
                        }
                    };
                    case "latency_ms" -> new PrimitiveConverter() {
                        @Override
                        public void addDouble(double value) {
                            latency.set(cursor[0], value);
                        }
                    };
                    case "status_code" -> new PrimitiveConverter() {
                        @Override
                        public void addInt(int value) {
                            statusCode.set(cursor[0], value);
                        }
                    };
                    case "is_anomaly" -> new PrimitiveConverter() {
                        @Override
                        public void addInt(int value) {
                            isAnomaly.set(cursor[0], (byte) value);
                        }
                    };
                    default -> new PrimitiveConverter() {
                    };
                };
            }

            this.root = new GroupConverter() {
                @Override
                public Converter getConverter(int fieldIndex) {
                    return converters[fieldIndex];
                }

                @Override
                public void start() {
                    curNode[0] = "";
                    curSvc[0] = "";
                }

                @Override
                public void end() {
                    keyId.set(cursor[0], dict.getOrAdd(curNode[0], curSvc[0]));
                    cursor[0]++;
                }
            };
        }

        @Override
        public Void getCurrentRecord() {
            return null;
        }

        @Override
        public GroupConverter getRootConverter() {
            return root;
        }
    }
}
