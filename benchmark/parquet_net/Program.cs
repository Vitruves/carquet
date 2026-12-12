using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Parquet;
using Parquet.Schema;

internal static class Program {
    private const int WarmupIterations = 3;
    private const uint NullPercent = 7;

    private struct Lcg {
        private uint _state;
        public Lcg(uint seed) => _state = seed;

        public uint Next() {
            _state = unchecked(_state * 1103515245u + 12345u);
            return (_state >> 16) & 0x7FFFu;
        }

        public double Normal() {
            double u1 = (Next() + 1.0) / 32768.0;
            double u2 = (Next() + 1.0) / 32768.0;
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * 3.14159265358979 * u2);
        }
    }

    private static bool BenchIsNull(uint row, uint col) {
        uint x = row ^ unchecked(0x9E3779B9u * (col + 1u));
        x ^= x >> 16;
        x = unchecked(x * 0x7FEB352Du);
        x ^= x >> 15;
        x = unchecked(x * 0x846CA68Bu);
        x ^= x >> 16;
        return (x % 100u) < NullPercent;
    }

    private static string GetTempDir() {
        string? env = Environment.GetEnvironmentVariable("CARQUET_BENCH_TMPDIR");
        return !string.IsNullOrWhiteSpace(env) ? env.Trim() : "/tmp";
    }

    private static int GetIterations(string dataset) {
        string? raw = Environment.GetEnvironmentVariable("CARQUET_BENCH_ITERATIONS");
        if (!string.IsNullOrWhiteSpace(raw) && int.TryParse(raw.Trim(), out int n) && n > 0) {
            return Math.Min(n, 201);
        }
        string baseName = dataset.EndsWith("_nullable", StringComparison.Ordinal)
            ? dataset[..^"_nullable".Length]
            : dataset;
        return baseName switch {
            "small" => 51,
            "medium" => 21,
            "large" or "xlarge" => 11,
            _ => 21,
        };
    }

    private static CompressionLevel GetZstdLevel() {
        string? raw = Environment.GetEnvironmentVariable("CARQUET_BENCH_ZSTD_LEVEL");
        int lvl = 1;
        if (!string.IsNullOrWhiteSpace(raw) && int.TryParse(raw.Trim(), out int parsed)) {
            lvl = Math.Clamp(parsed, 1, 22);
        }
        return lvl <= 2 ? CompressionLevel.Fastest
            : lvl <= 6 ? CompressionLevel.Optimal
            : CompressionLevel.SmallestSize;
    }

    private static double TrimmedMedian(double[] arr) {
        double[] s = (double[])arr.Clone();
        Array.Sort(s);
        int n = s.Length;
        if (n <= 2) return s[n / 2];
        int trimmed = n - 2;
        if ((trimmed & 1) == 1) return s[1 + trimmed / 2];
        return (s[1 + trimmed / 2 - 1] + s[1 + trimmed / 2]) / 2.0;
    }

    [DllImport("libSystem.B.dylib", EntryPoint = "__fcntl", SetLastError = true)]
    private static extern int macos_fcntl(int fd, int cmd, nint arg);

    [DllImport("libc", SetLastError = true)]
    private static extern int posix_fadvise(int fd, long offset, long len, int advice);

    private static void PurgeFileCache(string path) {
        if (RuntimeInformation.IsOSPlatform(OSPlatform.OSX)) {
            const int F_NOCACHE = 48;
            string tmp = path + ".nocache";
            try {
                using (var src = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 262144))
                using (var dst = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None, 262144)) {
                    macos_fcntl(src.SafeFileHandle.DangerousGetHandle().ToInt32(), F_NOCACHE, 1);
                    macos_fcntl(dst.SafeFileHandle.DangerousGetHandle().ToInt32(), F_NOCACHE, 1);
                    src.CopyTo(dst, 262144);
                }
                File.Move(tmp, path, overwrite: true);
            } catch {
                if (File.Exists(tmp)) File.Delete(tmp);
            }
        } else if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux)) {
            const int POSIX_FADV_DONTNEED = 4;
            try {
                using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
                posix_fadvise(fs.SafeFileHandle.DangerousGetHandle().ToInt32(), 0, fs.Length, POSIX_FADV_DONTNEED);
            } catch { }
        }
    }

    private static string GetParquetNetVersion() {
        var asm = typeof(ParquetWriter).Assembly;
        var info = asm.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion;
        if (!string.IsNullOrEmpty(info)) {
            int plus = info.IndexOf('+');
            return plus >= 0 ? info[..plus] : info;
        }
        var v = asm.GetName().Version;
        return v is not null ? $"{v.Major}.{v.Minor}.{v.Build}" : "unknown";
    }

    private static CompressionMethod CodecForName(string name) => name switch {
        "none" => CompressionMethod.None,
        "snappy" => CompressionMethod.Snappy,
        "zstd" => CompressionMethod.Zstd,
        "lz4" => CompressionMethod.Lz4Raw,
        _ => throw new ArgumentException($"Unknown compression: {name}"),
    };

    private static ParquetOptions BuildOptions(CompressionMethod codec) {
        ParquetOptions.UseHardwareAcceleration = true;
        var opts = new ParquetOptions {
            CompressionMethod = codec,
        };
        if (codec == CompressionMethod.Zstd) {
            opts.CompressionLevel = GetZstdLevel();
        } else if (codec == CompressionMethod.Lz4Raw) {
            opts.CompressionLevel = CompressionLevel.Fastest;
        }
        return opts;
    }

    private static async Task<double> BenchmarkWriteRequired(
        string path, ParquetSchema schema, DataField idField, DataField valField, DataField catField,
        long[][] rgIds, double[][] rgVals, int[][] rgCats, ParquetOptions options) {
        var sw = Stopwatch.StartNew();
        await using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
        await using var writer = await ParquetWriter.CreateAsync(schema, fs, options);
        for (int g = 0; g < rgIds.Length; g++) {
            using var rgw = writer.CreateRowGroup();
            await rgw.WriteAsync<long>(idField, rgIds[g].AsMemory());
            await rgw.WriteAsync<double>(valField, rgVals[g].AsMemory());
            await rgw.WriteAsync<int>(catField, rgCats[g].AsMemory());
        }
        sw.Stop();
        return sw.Elapsed.TotalMilliseconds;
    }

    private static async Task<double> BenchmarkReadRequired(string path, int expectedRows) {
        var sw = Stopwatch.StartNew();
        await using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
        await using var reader = await ParquetReader.CreateAsync(fs);
        var fields = reader.Schema.GetDataFields();
        long total = 0;
        double checksum = 0;
        long[] idBuf = Array.Empty<long>();
        double[] valBuf = Array.Empty<double>();
        int[] catBuf = Array.Empty<int>();
        for (int g = 0; g < reader.RowGroupCount; g++) {
            using var rgr = reader.OpenRowGroupReader(g);
            int n = checked((int)rgr.RowCount);
            if (idBuf.Length < n) {
                idBuf = new long[n];
                valBuf = new double[n];
                catBuf = new int[n];
            }
            await rgr.ReadAsync<long>(fields[0], idBuf.AsMemory(0, n));
            await rgr.ReadAsync<double>(fields[1], valBuf.AsMemory(0, n));
            await rgr.ReadAsync<int>(fields[2], catBuf.AsMemory(0, n));
            total += n;
            if (n > 0) {
                checksum += idBuf[0] + valBuf[0] + catBuf[0];
            }
        }
        sw.Stop();
        if (double.IsNaN(checksum)) throw new InvalidOperationException("unexpected NaN");
        if (total != expectedRows) throw new InvalidOperationException($"Row count mismatch: {total} vs {expectedRows}");
        return sw.Elapsed.TotalMilliseconds;
    }

    private static async Task<double> BenchmarkWriteNullable(
        string path, ParquetSchema schema, DataField idField, DataField valField, DataField catField,
        long?[][] rgIds, double?[][] rgVals, int?[][] rgCats, ParquetOptions options) {
        var sw = Stopwatch.StartNew();
        await using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
        await using var writer = await ParquetWriter.CreateAsync(schema, fs, options);
        for (int g = 0; g < rgIds.Length; g++) {
            using var rgw = writer.CreateRowGroup();
            await rgw.WriteAsync<long>(idField, (ReadOnlyMemory<long?>)rgIds[g].AsMemory());
            await rgw.WriteAsync<double>(valField, (ReadOnlyMemory<double?>)rgVals[g].AsMemory());
            await rgw.WriteAsync<int>(catField, (ReadOnlyMemory<int?>)rgCats[g].AsMemory());
        }
        sw.Stop();
        return sw.Elapsed.TotalMilliseconds;
    }

    private static async Task<double> BenchmarkReadNullable(string path, int expectedRows, long[] expectedNulls) {
        var sw = Stopwatch.StartNew();
        await using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
        await using var reader = await ParquetReader.CreateAsync(fs);
        var fields = reader.Schema.GetDataFields();
        long total = 0;
        long[] nulls = new long[3];
        long?[] idBuf = Array.Empty<long?>();
        double?[] valBuf = Array.Empty<double?>();
        int?[] catBuf = Array.Empty<int?>();
        for (int g = 0; g < reader.RowGroupCount; g++) {
            using var rgr = reader.OpenRowGroupReader(g);
            int n = checked((int)rgr.RowCount);
            if (idBuf.Length < n) {
                idBuf = new long?[n];
                valBuf = new double?[n];
                catBuf = new int?[n];
            }
            await rgr.ReadAsync<long>(fields[0], idBuf.AsMemory(0, n));
            await rgr.ReadAsync<double>(fields[1], valBuf.AsMemory(0, n));
            await rgr.ReadAsync<int>(fields[2], catBuf.AsMemory(0, n));
            total += n;
            for (int i = 0; i < n; i++) {
                if (!idBuf[i].HasValue) nulls[0]++;
                if (!valBuf[i].HasValue) nulls[1]++;
                if (!catBuf[i].HasValue) nulls[2]++;
            }
        }
        sw.Stop();
        if (total != expectedRows) throw new InvalidOperationException($"Row count mismatch: {total} vs {expectedRows}");
        if (nulls[0] != expectedNulls[0] || nulls[1] != expectedNulls[1] || nulls[2] != expectedNulls[2]) {
            throw new InvalidOperationException(
                $"Null count mismatch: [{nulls[0]},{nulls[1]},{nulls[2]}] vs [{expectedNulls[0]},{expectedNulls[1]},{expectedNulls[2]}]");
        }
        return sw.Elapsed.TotalMilliseconds;
    }

    public static async Task<int> Main(string[] args) {
        if (args.Length == 1 && args[0] == "--version") {
            Console.WriteLine(GetParquetNetVersion());
            return 0;
        }
        if (args.Length != 2) {
            Console.Error.WriteLine("Usage: benchmark_parquet_net <dataset> <compression> | --version");
            return 1;
        }

        string dataset = args[0];
        string compression = args[1];
        bool nullable = dataset.EndsWith("_nullable", StringComparison.Ordinal);
        string baseName = nullable ? dataset[..^"_nullable".Length] : dataset;
        int numRows = baseName switch {
            "small" => 100_000,
            "medium" => 1_000_000,
            "large" => 10_000_000,
            "xlarge" => 100_000_000,
            _ => throw new ArgumentException($"Unknown dataset: {dataset}"),
        };
        int rgRows = numRows > 1_000_000 ? numRows / 10 : 100_000;
        int numRgs = (numRows + rgRows - 1) / rgRows;
        int iters = GetIterations(dataset);
        var codec = CodecForName(compression);
        var options = BuildOptions(codec);
        string path = Path.Combine(GetTempDir(), $"benchmark_{dataset}_{compression}_parquet_net.parquet");

        double[] writeTimes = new double[iters];
        double[] readTimes = new double[iters];
        long fileBytes = 0;

        try {
            var lcg = new Lcg(42);
            if (!nullable) {
                var idField = new DataField<long>("id");
                var valField = new DataField<double>("value");
                var catField = new DataField<int>("category");
                var schema = new ParquetSchema(idField, valField, catField);

                var rgIds = new long[numRgs][];
                var rgVals = new double[numRgs][];
                var rgCats = new int[numRgs][];
                int rem = numRows;
                for (int g = 0; g < numRgs; g++) {
                    int n = Math.Min(rgRows, rem);
                    rem -= n;
                    rgIds[g] = new long[n];
                    rgVals[g] = new double[n];
                    rgCats[g] = new int[n];
                    for (int i = 0; i < n; i++) {
                        rgIds[g][i] = 1_000_000L + (lcg.Next() % 9_000_000u);
                        rgVals[g][i] = Math.Abs(100.0 + 50.0 * lcg.Normal());
                        rgCats[g][i] = (int)(lcg.Next() % 100u);
                    }
                }

                for (int i = 0; i < WarmupIterations; i++) {
                    await BenchmarkWriteRequired(path, schema, idField, valField, catField, rgIds, rgVals, rgCats, options);
                }
                for (int i = 0; i < iters; i++) {
                    writeTimes[i] = await BenchmarkWriteRequired(path, schema, idField, valField, catField, rgIds, rgVals, rgCats, options);
                }
                fileBytes = new FileInfo(path).Length;
                PurgeFileCache(path);

                for (int i = 0; i < WarmupIterations; i++) {
                    await BenchmarkReadRequired(path, numRows);
                }
                for (int i = 0; i < iters; i++) {
                    readTimes[i] = await BenchmarkReadRequired(path, numRows);
                }
            } else {
                var idField = new DataField<long?>("id");
                var valField = new DataField<double?>("value");
                var catField = new DataField<int?>("category");
                var schema = new ParquetSchema(idField, valField, catField);

                var rgIds = new long?[numRgs][];
                var rgVals = new double?[numRgs][];
                var rgCats = new int?[numRgs][];
                long[] expectedNulls = new long[3];
                int rem = numRows;
                uint rowIdx = 0;
                for (int g = 0; g < numRgs; g++) {
                    int n = Math.Min(rgRows, rem);
                    rem -= n;
                    rgIds[g] = new long?[n];
                    rgVals[g] = new double?[n];
                    rgCats[g] = new int?[n];
                    for (int i = 0; i < n; i++, rowIdx++) {
                        long id = 1_000_000L + (lcg.Next() % 9_000_000u);
                        double val = Math.Abs(100.0 + 50.0 * lcg.Normal());
                        int cat = (int)(lcg.Next() % 100u);
                        if (BenchIsNull(rowIdx, 0)) expectedNulls[0]++; else rgIds[g][i] = id;
                        if (BenchIsNull(rowIdx, 1)) expectedNulls[1]++; else rgVals[g][i] = val;
                        if (BenchIsNull(rowIdx, 2)) expectedNulls[2]++; else rgCats[g][i] = cat;
                    }
                }

                for (int i = 0; i < WarmupIterations; i++) {
                    await BenchmarkWriteNullable(path, schema, idField, valField, catField, rgIds, rgVals, rgCats, options);
                }
                for (int i = 0; i < iters; i++) {
                    writeTimes[i] = await BenchmarkWriteNullable(path, schema, idField, valField, catField, rgIds, rgVals, rgCats, options);
                }
                fileBytes = new FileInfo(path).Length;
                PurgeFileCache(path);

                for (int i = 0; i < WarmupIterations; i++) {
                    await BenchmarkReadNullable(path, numRows, expectedNulls);
                }
                for (int i = 0; i < iters; i++) {
                    readTimes[i] = await BenchmarkReadNullable(path, numRows, expectedNulls);
                }
            }

            Console.WriteLine(string.Format(
                CultureInfo.InvariantCulture,
                "CSV:parquet_net,{0},{1},{2},{3:F2},{4:F2},{5}",
                dataset, compression, numRows, TrimmedMedian(writeTimes), TrimmedMedian(readTimes), fileBytes));
            return 0;
        } finally {
            if (File.Exists(path)) {
                File.Delete(path);
            }
        }
    }
}
