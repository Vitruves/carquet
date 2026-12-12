package dev.carquet.bench;

import com.sun.nio.file.ExtendedOpenOption;
import org.apache.hadoop.conf.Configuration;
import org.apache.parquet.conf.ParquetConfiguration;
import org.apache.parquet.hadoop.ParquetFileWriter;
import org.apache.parquet.hadoop.ParquetReader;
import org.apache.parquet.hadoop.ParquetWriter;
import org.apache.parquet.hadoop.api.InitContext;
import org.apache.parquet.hadoop.api.ReadSupport;
import org.apache.parquet.hadoop.api.WriteSupport;
import org.apache.parquet.hadoop.metadata.CompressionCodecName;
import org.apache.parquet.io.LocalInputFile;
import org.apache.parquet.io.LocalOutputFile;
import org.apache.parquet.io.api.Converter;
import org.apache.parquet.io.api.GroupConverter;
import org.apache.parquet.io.api.PrimitiveConverter;
import org.apache.parquet.io.api.RecordConsumer;
import org.apache.parquet.io.api.RecordMaterializer;
import org.apache.parquet.schema.MessageType;
import org.apache.parquet.schema.PrimitiveType;
import org.apache.parquet.schema.Type;
import org.apache.parquet.schema.Types;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.Collections;
import java.util.Map;

public final class BenchmarkParquetJava {
    private static final String PARQUET_VERSION = "1.17.1";
    private static final int WARMUP_ITERATIONS = 3;
    private static final int NULL_PERCENT = 7;

    private static final class Lcg {
        private int state = 42;

        int next() {
            state = state * 1103515245 + 12345;
            return (state >>> 16) & 0x7FFF;
        }

        double normal() {
            double u1 = (next() + 1.0) / 32768.0;
            double u2 = (next() + 1.0) / 32768.0;
            return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * 3.14159265358979 * u2);
        }
    }

    private static boolean benchIsNull(int row, int col) {
        int x = row ^ (0x9E3779B9 * (col + 1));
        x ^= x >>> 16;
        x *= 0x7FEB352D;
        x ^= x >>> 15;
        x *= 0x846CA68B;
        x ^= x >>> 16;
        return Integer.remainderUnsigned(x, 100) < NULL_PERCENT;
    }

    private static int getZstdLevel() {
        String env = System.getenv("CARQUET_BENCH_ZSTD_LEVEL");
        if (env == null || env.trim().isEmpty()) return 1;
        try {
            int lvl = Integer.parseInt(env.trim());
            return Math.max(1, Math.min(lvl, 22));
        } catch (NumberFormatException e) {
            return 1;
        }
    }

    private static String getTempDir() {
        String env = System.getenv("CARQUET_BENCH_TMPDIR");
        return (env != null && !env.trim().isEmpty()) ? env.trim() : "/tmp";
    }

    private static int getIterations(String dataset) {
        String env = System.getenv("CARQUET_BENCH_ITERATIONS");
        if (env != null && !env.trim().isEmpty()) {
            try {
                int n = Integer.parseInt(env.trim());
                if (n > 0) return Math.min(n, 201);
            } catch (NumberFormatException ignored) {}
        }
        String base = dataset.endsWith("_nullable")
                ? dataset.substring(0, dataset.length() - "_nullable".length())
                : dataset;
        return switch (base) {
            case "small" -> 51;
            case "medium" -> 21;
            case "large", "xlarge" -> 11;
            default -> 21;
        };
    }

    private static double trimmedMedian(double[] arr) {
        double[] s = arr.clone();
        Arrays.sort(s);
        int n = s.length;
        if (n <= 2) return s[n / 2];
        int trimmed = n - 2;
        if ((trimmed & 1) == 1) {
            return s[1 + trimmed / 2];
        }
        return (s[1 + trimmed / 2 - 1] + s[1 + trimmed / 2]) / 2.0;
    }

    private static void purgeFileCache(Path path) {
        String os = System.getProperty("os.name", "").toLowerCase();
        if (!os.contains("mac")) {
            return;
        }
        Path tmp = Paths.get(path.toString() + ".nocache");
        try (FileChannel src = FileChannel.open(path, StandardOpenOption.READ, ExtendedOpenOption.DIRECT);
             FileChannel dst = FileChannel.open(tmp,
                     StandardOpenOption.WRITE, StandardOpenOption.CREATE,
                     StandardOpenOption.TRUNCATE_EXISTING, ExtendedOpenOption.DIRECT)) {
            ByteBuffer buf = ByteBuffer.allocateDirect(262_144);
            while (src.read(buf) > 0) {
                buf.flip();
                while (buf.hasRemaining()) {
                    dst.write(buf);
                }
                buf.clear();
            }
            Files.move(tmp, path, StandardCopyOption.REPLACE_EXISTING);
        } catch (Exception ignored) {
            try { Files.deleteIfExists(tmp); } catch (IOException ignored2) {}
        }
    }

    private static final class TestData {
        final long[] ids;
        final double[] values;
        final int[] categories;
        final boolean nullable;
        final boolean[] nullId;
        final boolean[] nullVal;
        final boolean[] nullCat;
        final long[] nullCounts = new long[3];

        TestData(int numRows, boolean nullable) {
            this.ids = new long[numRows];
            this.values = new double[numRows];
            this.categories = new int[numRows];
            this.nullable = nullable;
            Lcg lcg = new Lcg();
            for (int i = 0; i < numRows; i++) {
                ids[i] = 1_000_000L + (lcg.next() % 9_000_000);
                values[i] = Math.abs(100.0 + 50.0 * lcg.normal());
                categories[i] = lcg.next() % 100;
            }
            if (nullable) {
                nullId = new boolean[numRows];
                nullVal = new boolean[numRows];
                nullCat = new boolean[numRows];
                for (int i = 0; i < numRows; i++) {
                    if (benchIsNull(i, 0)) { nullId[i] = true; nullCounts[0]++; }
                    if (benchIsNull(i, 1)) { nullVal[i] = true; nullCounts[1]++; }
                    if (benchIsNull(i, 2)) { nullCat[i] = true; nullCounts[2]++; }
                }
            } else {
                nullId = null;
                nullVal = null;
                nullCat = null;
            }
        }
    }

    /* Mutable reusable row cursor avoids per-row allocations on write. */
    private static final class RowCursor {
        long id;
        double value;
        int category;
        boolean idNull;
        boolean valNull;
        boolean catNull;
    }

    private static final class DirectWriteSupport extends WriteSupport<RowCursor> {
        private final MessageType schema;
        private RecordConsumer consumer;

        DirectWriteSupport(MessageType schema) {
            this.schema = schema;
        }

        @Override
        public WriteContext init(Configuration configuration) {
            return new WriteContext(schema, Collections.emptyMap());
        }

        @Override
        public WriteContext init(ParquetConfiguration configuration) {
            return new WriteContext(schema, Collections.emptyMap());
        }

        @Override
        public void prepareForWrite(RecordConsumer recordConsumer) {
            this.consumer = recordConsumer;
        }

        @Override
        public void write(RowCursor r) {
            consumer.startMessage();
            if (!r.idNull) {
                consumer.startField("id", 0);
                consumer.addLong(r.id);
                consumer.endField("id", 0);
            }
            if (!r.valNull) {
                consumer.startField("value", 1);
                consumer.addDouble(r.value);
                consumer.endField("value", 1);
            }
            if (!r.catNull) {
                consumer.startField("category", 2);
                consumer.addInteger(r.category);
                consumer.endField("category", 2);
            }
            consumer.endMessage();
        }
    }

    private static final class DirectWriterBuilder
            extends ParquetWriter.Builder<RowCursor, DirectWriterBuilder> {
        private final MessageType schema;

        DirectWriterBuilder(LocalOutputFile file, MessageType schema) {
            super(file);
            this.schema = schema;
        }

        @Override
        protected DirectWriterBuilder self() {
            return this;
        }

        @Override
        protected WriteSupport<RowCursor> getWriteSupport(Configuration conf) {
            return new DirectWriteSupport(schema);
        }

        @Override
        protected WriteSupport<RowCursor> getWriteSupport(ParquetConfiguration conf) {
            return new DirectWriteSupport(schema);
        }
    }

    /* Zero-allocation reader accumulator: counts rows, nulls, and checksum directly in converters. */
    private static final class ReadStats {
        long rows;
        final long[] nulls = new long[3];
        double checksum;
        private boolean seenId, seenVal, seenCat;
        private long curId;
        private double curVal;
        private int curCat;
    }

    private static final class DirectReadSupport extends ReadSupport<ReadStats> {
        private final ReadStats stats;

        DirectReadSupport(ReadStats stats) {
            this.stats = stats;
        }

        @Override
        public ReadContext init(InitContext context) {
            return new ReadContext(context.getFileSchema());
        }

        @Override
        public RecordMaterializer<ReadStats> prepareForRead(
                Configuration configuration,
                Map<String, String> keyValueMetaData,
                MessageType fileSchema,
                ReadContext readContext) {
            return createMaterializer();
        }

        @Override
        public RecordMaterializer<ReadStats> prepareForRead(
                ParquetConfiguration configuration,
                Map<String, String> keyValueMetaData,
                MessageType fileSchema,
                ReadContext readContext) {
            return createMaterializer();
        }

        private RecordMaterializer<ReadStats> createMaterializer() {
            final Converter[] converters = new Converter[]{
                    new PrimitiveConverter() {
                        @Override
                        public void addLong(long value) {
                            stats.curId = value;
                            stats.seenId = true;
                        }
                    },
                    new PrimitiveConverter() {
                        @Override
                        public void addDouble(double value) {
                            stats.curVal = value;
                            stats.seenVal = true;
                        }
                    },
                    new PrimitiveConverter() {
                        @Override
                        public void addInt(int value) {
                            stats.curCat = value;
                            stats.seenCat = true;
                        }
                    }
            };

            final GroupConverter root = new GroupConverter() {
                @Override
                public Converter getConverter(int fieldIndex) {
                    return converters[fieldIndex];
                }

                @Override
                public void start() {
                    stats.seenId = false;
                    stats.seenVal = false;
                    stats.seenCat = false;
                }

                @Override
                public void end() {
                    if (stats.rows == 0) {
                        stats.checksum += stats.curId + stats.curVal + stats.curCat;
                    }
                    if (!stats.seenId) stats.nulls[0]++;
                    if (!stats.seenVal) stats.nulls[1]++;
                    if (!stats.seenCat) stats.nulls[2]++;
                    stats.rows++;
                }
            };

            return new RecordMaterializer<>() {
                @Override
                public ReadStats getCurrentRecord() {
                    return stats;
                }

                @Override
                public GroupConverter getRootConverter() {
                    return root;
                }
            };
        }
    }

    private static MessageType buildSchema(boolean nullable) {
        Type.Repetition rep = nullable ? Type.Repetition.OPTIONAL : Type.Repetition.REQUIRED;
        return Types.buildMessage()
                .primitive(PrimitiveType.PrimitiveTypeName.INT64, rep).named("id")
                .primitive(PrimitiveType.PrimitiveTypeName.DOUBLE, rep).named("value")
                .primitive(PrimitiveType.PrimitiveTypeName.INT32, rep).named("category")
                .named("benchmark_schema");
    }

    private static CompressionCodecName codecForName(String name) {
        return switch (name) {
            case "none" -> CompressionCodecName.UNCOMPRESSED;
            case "snappy" -> CompressionCodecName.SNAPPY;
            case "zstd" -> CompressionCodecName.ZSTD;
            case "lz4" -> CompressionCodecName.LZ4_RAW;
            default -> throw new IllegalArgumentException("Unknown compression: " + name);
        };
    }

    private static double benchmarkWrite(
            Path path, TestData td, MessageType schema, CompressionCodecName codec, int rgRows)
            throws IOException {
        Configuration conf = new Configuration(false);
        if (codec == CompressionCodecName.ZSTD) {
            conf.setInt("parquet.compression.codec.zstd.level", getZstdLevel());
        }
        long rgBytes = (long) rgRows * 20L;

        long start = System.nanoTime();
        DirectWriterBuilder builder = new DirectWriterBuilder(new LocalOutputFile(path), schema)
                .withConf(conf)
                .withWriteMode(ParquetFileWriter.Mode.OVERWRITE)
                .withCompressionCodec(codec)
                .withRowGroupSize(rgBytes)
                .withPageSize(1 << 20)
                .withDictionaryEncoding("id", !td.nullable)
                .withDictionaryEncoding("value", false)
                .withDictionaryEncoding("category", true);

        if (codec != CompressionCodecName.UNCOMPRESSED) {
            builder.withByteStreamSplitEncoding("value", true);
        }

        RowCursor cursor = new RowCursor();
        try (ParquetWriter<RowCursor> writer = builder.build()) {
            int n = td.ids.length;
            if (!td.nullable) {
                cursor.idNull = false;
                cursor.valNull = false;
                cursor.catNull = false;
                for (int i = 0; i < n; i++) {
                    cursor.id = td.ids[i];
                    cursor.value = td.values[i];
                    cursor.category = td.categories[i];
                    writer.write(cursor);
                }
            } else {
                for (int i = 0; i < n; i++) {
                    cursor.idNull = td.nullId[i];
                    cursor.valNull = td.nullVal[i];
                    cursor.catNull = td.nullCat[i];
                    cursor.id = td.ids[i];
                    cursor.value = td.values[i];
                    cursor.category = td.categories[i];
                    writer.write(cursor);
                }
            }
        }
        return (System.nanoTime() - start) / 1e6;
    }

    private static final class DirectReaderBuilder extends ParquetReader.Builder<ReadStats> {
        private final ReadStats stats;

        DirectReaderBuilder(LocalInputFile file, ReadStats stats) {
            super(file);
            this.stats = stats;
        }

        @Override
        protected ReadSupport<ReadStats> getReadSupport() {
            return new DirectReadSupport(stats);
        }
    }

    private static double benchmarkRead(Path path, TestData td) throws IOException {
        ReadStats stats = new ReadStats();
        long start = System.nanoTime();
        try (ParquetReader<ReadStats> reader =
                     new DirectReaderBuilder(new LocalInputFile(path), stats).build()) {
            while (reader.read() != null) {
                // Accumulated directly in converters.
            }
        }
        double elapsed = (System.nanoTime() - start) / 1e6;
        if (Double.isNaN(stats.checksum)) {
            throw new IllegalStateException("unexpected NaN");
        }
        if (stats.rows != td.ids.length) {
            throw new IllegalStateException("Row count mismatch: " + stats.rows + " vs " + td.ids.length);
        }
        if (td.nullable && !Arrays.equals(stats.nulls, td.nullCounts)) {
            throw new IllegalStateException(
                    "Null count mismatch: " + Arrays.toString(stats.nulls) + " vs " + Arrays.toString(td.nullCounts));
        }
        return elapsed;
    }

    public static void main(String[] args) throws Exception {
        if (args.length == 1 && "--version".equals(args[0])) {
            System.out.println(PARQUET_VERSION);
            return;
        }
        if (args.length != 2) {
            System.err.println("Usage: BenchmarkParquetJava <dataset> <compression> | --version");
            System.exit(1);
        }

        String dataset = args[0];
        String compression = args[1];
        boolean nullable = dataset.endsWith("_nullable");
        String base = nullable ? dataset.substring(0, dataset.length() - "_nullable".length()) : dataset;
        int numRows = switch (base) {
            case "small" -> 100_000;
            case "medium" -> 1_000_000;
            case "large" -> 10_000_000;
            case "xlarge" -> 100_000_000;
            default -> throw new IllegalArgumentException("Unknown dataset: " + dataset);
        };
        int rgRows = numRows > 1_000_000 ? numRows / 10 : 100_000;
        int iters = getIterations(dataset);
        CompressionCodecName codec = codecForName(compression);
        MessageType schema = buildSchema(nullable);
        Path path = Paths.get(getTempDir(), "benchmark_" + dataset + "_" + compression + "_parquet_java.parquet");

        TestData td = new TestData(numRows, nullable);
        try {
            for (int i = 0; i < WARMUP_ITERATIONS; i++) {
                benchmarkWrite(path, td, schema, codec, rgRows);
            }
            double[] writeTimes = new double[iters];
            for (int i = 0; i < iters; i++) {
                writeTimes[i] = benchmarkWrite(path, td, schema, codec, rgRows);
            }
            long fileBytes = Files.size(path);
            purgeFileCache(path);

            for (int i = 0; i < WARMUP_ITERATIONS; i++) {
                benchmarkRead(path, td);
            }
            double[] readTimes = new double[iters];
            for (int i = 0; i < iters; i++) {
                readTimes[i] = benchmarkRead(path, td);
            }

            System.out.printf("CSV:parquet_java,%s,%s,%d,%.2f,%.2f,%d%n",
                    dataset, compression, numRows,
                    trimmedMedian(writeTimes), trimmedMedian(readTimes), fileBytes);
        } finally {
            Files.deleteIfExists(path);
        }
    }
}
