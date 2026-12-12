use std::env;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use arrow_array::{Array, Float64Array, Int32Array, Int64Array, RecordBatch};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::properties::WriterProperties;
use parquet::schema::types::ColumnPath;

const PARQUET_VERSION: &str = "60.2.0";
const WARMUP_ITERATIONS: usize = 3;
const NULL_PERCENT: u32 = 7;

struct Lcg(u32);

impl Lcg {
    fn new(seed: u32) -> Self {
        Self(seed)
    }
    #[inline]
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1103515245).wrapping_add(12345);
        (self.0 >> 16) & 0x7FFF
    }
    #[inline]
    fn normal(&mut self) -> f64 {
        let u1 = (self.next() as f64 + 1.0) / 32768.0;
        let u2 = (self.next() as f64 + 1.0) / 32768.0;
        (-2.0 * u1.ln()).sqrt() * (2.0 * 3.14159265358979 * u2).cos()
    }
}

#[inline]
fn bench_is_null(row: u32, col: u32) -> bool {
    let mut x = row ^ 0x9E3779B9u32.wrapping_mul(col + 1);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB352Du32);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846CA68Bu32);
    x ^= x >> 16;
    (x % 100) < NULL_PERCENT
}

fn get_zstd_level() -> i32 {
    env::var("CARQUET_BENCH_ZSTD_LEVEL")
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(1)
        .clamp(1, 22)
}

fn get_temp_dir() -> String {
    env::var("CARQUET_BENCH_TMPDIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "/tmp".to_string())
}

fn get_iterations(dataset: &str) -> usize {
    if let Ok(raw) = env::var("CARQUET_BENCH_ITERATIONS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n > 0 {
                return n.min(201);
            }
        }
    }
    let base = dataset.strip_suffix("_nullable").unwrap_or(dataset);
    match base {
        "small" => 51,
        "medium" => 21,
        "large" | "xlarge" => 11,
        _ => 21,
    }
}

fn trimmed_median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n <= 2 {
        return values[n / 2];
    }
    let trimmed = &values[1..n - 1];
    let m = trimmed.len();
    if m % 2 == 1 {
        trimmed[m / 2]
    } else {
        (trimmed[m / 2 - 1] + trimmed[m / 2]) / 2.0
    }
}

#[cfg(target_os = "macos")]
fn purge_file_cache(path: &str) {
    use std::ffi::CString;
    let tmp = format!("{}.nocache", path);
    let c_src = match CString::new(path) {
        Ok(s) => s,
        Err(_) => return,
    };
    let c_dst = match CString::new(tmp.as_str()) {
        Ok(s) => s,
        Err(_) => return,
    };
    unsafe {
        let src = libc::open(c_src.as_ptr(), libc::O_RDONLY);
        if src < 0 {
            return;
        }
        let dst = libc::open(
            c_dst.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC,
            0o644,
        );
        if dst < 0 {
            libc::close(src);
            return;
        }
        libc::fcntl(src, libc::F_NOCACHE, 1);
        libc::fcntl(dst, libc::F_NOCACHE, 1);
        let mut buf = vec![0u8; 262_144];
        loop {
            let n = libc::read(src, buf.as_mut_ptr() as *mut libc::c_void, buf.len());
            if n <= 0 {
                break;
            }
            let mut off = 0usize;
            let total = n as usize;
            while off < total {
                let w = libc::write(
                    dst,
                    buf[off..].as_ptr() as *const libc::c_void,
                    total - off,
                );
                if w <= 0 {
                    break;
                }
                off += w as usize;
            }
        }
        libc::close(src);
        libc::close(dst);
        libc::unlink(c_src.as_ptr());
        libc::rename(c_dst.as_ptr(), c_src.as_ptr());
    }
}

#[cfg(target_os = "linux")]
fn purge_file_cache(path: &str) {
    use std::ffi::CString;
    if let Ok(c_path) = CString::new(path) {
        unsafe {
            let fd = libc::open(c_path.as_ptr(), libc::O_RDONLY);
            if fd >= 0 {
                let mut st: libc::stat = std::mem::zeroed();
                if libc::fstat(fd, &mut st) == 0 {
                    libc::posix_fadvise(fd, 0, st.st_size, libc::POSIX_FADV_DONTNEED);
                }
                libc::close(fd);
            }
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn purge_file_cache(_path: &str) {}

fn generate_batch(num_rows: usize, nullable: bool) -> (RecordBatch, [usize; 3]) {
    let mut ids = Vec::with_capacity(num_rows);
    let mut values = Vec::with_capacity(num_rows);
    let mut categories = Vec::with_capacity(num_rows);

    let mut lcg = Lcg::new(42);
    for _ in 0..num_rows {
        ids.push(1_000_000i64 + (lcg.next() as i64 % 9_000_000));
        values.push((100.0 + 50.0 * lcg.normal()).abs());
        categories.push((lcg.next() % 100) as i32);
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, nullable),
        Field::new("value", DataType::Float64, nullable),
        Field::new("category", DataType::Int32, nullable),
    ]));

    if !nullable {
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Float64Array::from(values)),
                Arc::new(Int32Array::from(categories)),
            ],
        )
        .expect("RecordBatch::try_new failed");
        return (batch, [0, 0, 0]);
    }

    let mut null_counts = [0usize; 3];
    let make_nulls = |col: u32, count: &mut usize| -> NullBuffer {
        let mut valid = Vec::with_capacity(num_rows);
        for r in 0..num_rows {
            let is_null = bench_is_null(r as u32, col);
            if is_null {
                *count += 1;
            }
            valid.push(!is_null);
        }
        NullBuffer::from(valid)
    };

    let n0 = make_nulls(0, &mut null_counts[0]);
    let n1 = make_nulls(1, &mut null_counts[1]);
    let n2 = make_nulls(2, &mut null_counts[2]);

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::new(ids.into(), Some(n0))),
            Arc::new(Float64Array::new(values.into(), Some(n1))),
            Arc::new(Int32Array::new(categories.into(), Some(n2))),
        ],
    )
    .expect("RecordBatch::try_new failed");

    (batch, null_counts)
}

fn build_writer_props(num_rows: usize, compression: &str, nullable: bool) -> WriterProperties {
    let rg_rows = if num_rows > 1_000_000 {
        num_rows / 10
    } else {
        100_000
    };
    let codec = match compression {
        "none" => Compression::UNCOMPRESSED,
        "snappy" => Compression::SNAPPY,
        "zstd" => Compression::ZSTD(ZstdLevel::try_new(get_zstd_level()).expect("zstd level")),
        "lz4" => Compression::LZ4_RAW,
        other => {
            eprintln!("Unknown compression: {}", other);
            std::process::exit(1);
        }
    };

    let mut builder = WriterProperties::builder()
        .set_compression(codec)
        .set_max_row_group_row_count(Some(rg_rows))
        .set_data_page_row_count_limit(rg_rows)
        .set_data_page_size_limit(1 << 20)
        .set_column_dictionary_enabled(ColumnPath::from("id"), !nullable)
        .set_column_dictionary_enabled(ColumnPath::from("value"), false)
        .set_column_dictionary_enabled(ColumnPath::from("category"), true);

    if compression != "none" {
        builder = builder.set_column_encoding(
            ColumnPath::from("value"),
            Encoding::BYTE_STREAM_SPLIT,
        );
    }

    builder.build()
}

fn benchmark_write(path: &str, batch: &RecordBatch, props: &WriterProperties) -> f64 {
    let start = Instant::now();
    let file = File::create(path).expect("File::create failed");
    let writer_buf = BufWriter::with_capacity(1 << 20, file);
    let mut writer = ArrowWriter::try_new(writer_buf, batch.schema(), Some(props.clone()))
        .expect("ArrowWriter::try_new failed");
    writer.write(batch).expect("ArrowWriter::write failed");
    writer.close().expect("ArrowWriter::close failed");
    start.elapsed().as_secs_f64() * 1000.0
}

fn benchmark_read(
    path: &str,
    expected_rows: usize,
    nullable: bool,
    expected_nulls: [usize; 3],
) -> f64 {
    let start = Instant::now();
    let file = File::open(path).expect("File::open failed");
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("ParquetRecordBatchReaderBuilder failed")
        .with_batch_size(262_144)
        .build()
        .expect("build reader failed");

    let mut total_rows = 0usize;
    let mut nulls = [0usize; 3];
    let mut checksum: f64 = 0.0;

    for batch_res in reader {
        let batch = batch_res.expect("read batch failed");
        let n = batch.num_rows();
        total_rows += n;
        if nullable {
            nulls[0] += batch.column(0).null_count();
            nulls[1] += batch.column(1).null_count();
            nulls[2] += batch.column(2).null_count();
        } else if n > 0 {
            let ids = batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let vals = batch.column(1).as_any().downcast_ref::<Float64Array>().unwrap();
            let cats = batch.column(2).as_any().downcast_ref::<Int32Array>().unwrap();
            checksum += ids.value(0) as f64 + vals.value(0) + cats.value(0) as f64;
        }
    }

    let elapsed = start.elapsed().as_secs_f64() * 1000.0;
    std::hint::black_box(checksum);

    if total_rows != expected_rows {
        eprintln!("Row count mismatch: {} vs {}", total_rows, expected_rows);
        std::process::exit(1);
    }
    if nullable && nulls != expected_nulls {
        eprintln!("Null count mismatch: {:?} vs {:?}", nulls, expected_nulls);
        std::process::exit(1);
    }
    elapsed
}

fn parse_dataset(name: &str) -> (usize, bool) {
    let nullable = name.ends_with("_nullable");
    let base = name.strip_suffix("_nullable").unwrap_or(name);
    let rows = match base {
        "small" => 100_000,
        "medium" => 1_000_000,
        "large" => 10_000_000,
        "xlarge" => 100_000_000,
        _ => {
            eprintln!("Unknown dataset: {}", name);
            std::process::exit(1);
        }
    };
    (rows, nullable)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() == 2 && args[1] == "--version" {
        println!("{}", PARQUET_VERSION);
        return;
    }
    if args.len() != 3 {
        eprintln!("Usage: {} <dataset> <compression> | --version", args[0]);
        std::process::exit(1);
    }

    let dataset = &args[1];
    let compression = &args[2];
    let (num_rows, nullable) = parse_dataset(dataset);
    let iters = get_iterations(dataset);
    let path = format!(
        "{}/benchmark_{}_{}_arrow_rust.parquet",
        get_temp_dir(),
        dataset,
        compression
    );

    let (batch, expected_nulls) = generate_batch(num_rows, nullable);
    let props = build_writer_props(num_rows, compression, nullable);

    for _ in 0..WARMUP_ITERATIONS {
        benchmark_write(&path, &batch, &props);
    }
    let mut write_times = Vec::with_capacity(iters);
    for _ in 0..iters {
        write_times.push(benchmark_write(&path, &batch, &props));
    }

    let file_bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    purge_file_cache(&path);

    for _ in 0..WARMUP_ITERATIONS {
        benchmark_read(&path, num_rows, nullable, expected_nulls);
    }
    let mut read_times = Vec::with_capacity(iters);
    for _ in 0..iters {
        read_times.push(benchmark_read(&path, num_rows, nullable, expected_nulls));
    }

    let write_ms = trimmed_median(&mut write_times);
    let read_ms = trimmed_median(&mut read_times);

    if Path::new(&path).exists() {
        let _ = fs::remove_file(&path);
    }

    println!(
        "CSV:arrow_rust,{},{},{},{:.2},{:.2},{}",
        dataset, compression, num_rows, write_ms, read_ms, file_bytes
    );
}
