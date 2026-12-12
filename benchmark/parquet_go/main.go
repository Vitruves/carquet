package main

import (
	"bufio"
	"fmt"
	"io"
	"math"
	"os"
	"runtime/debug"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/parquet-go/parquet-go"
	"github.com/parquet-go/parquet-go/compress"
	"github.com/parquet-go/parquet-go/compress/lz4"
	"github.com/parquet-go/parquet-go/compress/snappy"
	"github.com/parquet-go/parquet-go/compress/uncompressed"
	"github.com/parquet-go/parquet-go/compress/zstd"
)

const (
	warmupIterations = 3
	nullPercent      = 7
)

type Row struct {
	ID       int64   `parquet:"id"`
	Value    float64 `parquet:"value"`
	Category int32   `parquet:"category"`
}

type NullableRow struct {
	ID       *int64   `parquet:"id,optional"`
	Value    *float64 `parquet:"value,optional"`
	Category *int32   `parquet:"category,optional,dict"`
}

type lcg struct {
	state uint32
}

func (g *lcg) next() uint32 {
	g.state = g.state*1103515245 + 12345
	return (g.state >> 16) & 0x7FFF
}

func (g *lcg) normal() float64 {
	u1 := (float64(g.next()) + 1.0) / 32768.0
	u2 := (float64(g.next()) + 1.0) / 32768.0
	return math.Sqrt(-2.0*math.Log(u1)) * math.Cos(2.0*3.14159265358979*u2)
}

func benchIsNull(row, col uint32) bool {
	x := row ^ (0x9E3779B9 * (col + 1))
	x ^= x >> 16
	x *= 0x7FEB352D
	x ^= x >> 15
	x *= 0x846CA68B
	x ^= x >> 16
	return (x % 100) < nullPercent
}

func getZstdLevel() zstd.Level {
	raw := strings.TrimSpace(os.Getenv("CARQUET_BENCH_ZSTD_LEVEL"))
	lvl, err := strconv.Atoi(raw)
	if err != nil {
		lvl = 1
	}
	if lvl <= 1 {
		return zstd.SpeedFastest
	}
	if lvl <= 3 {
		return zstd.SpeedDefault
	}
	if lvl <= 7 {
		return zstd.SpeedBetterCompression
	}
	return zstd.SpeedBestCompression
}

func getTempDir() string {
	if v := strings.TrimSpace(os.Getenv("CARQUET_BENCH_TMPDIR")); v != "" {
		return v
	}
	return "/tmp"
}

func getIterations(dataset string) int {
	if raw := strings.TrimSpace(os.Getenv("CARQUET_BENCH_ITERATIONS")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			if n > 201 {
				return 201
			}
			return n
		}
	}
	base := strings.TrimSuffix(dataset, "_nullable")
	switch base {
	case "small":
		return 51
	case "medium":
		return 21
	case "large", "xlarge":
		return 11
	default:
		return 21
	}
}

func trimmedMedian(values []float64) float64 {
	s := append([]float64(nil), values...)
	sort.Float64s(s)
	n := len(s)
	if n <= 2 {
		return s[n/2]
	}
	trimmed := s[1 : n-1]
	m := len(trimmed)
	if m%2 == 1 {
		return trimmed[m/2]
	}
	return (trimmed[m/2-1] + trimmed[m/2]) / 2.0
}

func codecForName(name string) compress.Codec {
	switch name {
	case "none":
		return &uncompressed.Codec{}
	case "snappy":
		return &snappy.Codec{}
	case "zstd":
		return &zstd.Codec{Level: getZstdLevel()}
	case "lz4":
		return &lz4.Codec{Level: lz4.Fastest}
	default:
		fmt.Fprintf(os.Stderr, "Unknown compression: %s\n", name)
		os.Exit(1)
		return nil
	}
}

func parquetGoVersion() string {
	if info, ok := debug.ReadBuildInfo(); ok {
		for _, dep := range info.Deps {
			if dep.Path == "github.com/parquet-go/parquet-go" {
				return strings.TrimPrefix(dep.Version, "v")
			}
		}
	}
	return "unknown"
}

func parseDataset(name string) (int, bool) {
	nullable := strings.HasSuffix(name, "_nullable")
	base := strings.TrimSuffix(name, "_nullable")
	switch base {
	case "small":
		return 100_000, nullable
	case "medium":
		return 1_000_000, nullable
	case "large":
		return 10_000_000, nullable
	case "xlarge":
		return 100_000_000, nullable
	default:
		fmt.Fprintf(os.Stderr, "Unknown dataset: %s\n", name)
		os.Exit(1)
		return 0, false
	}
}

func generateRequired(numRows int) []Row {
	rows := make([]Row, numRows)
	g := lcg{state: 42}
	for i := 0; i < numRows; i++ {
		rows[i] = Row{
			ID:       1_000_000 + int64(g.next()%9_000_000),
			Value:    math.Abs(100.0 + 50.0*g.normal()),
			Category: int32(g.next() % 100),
		}
	}
	return rows
}

func generateNullable(numRows int) ([]NullableRow, [3]int64) {
	rows := make([]NullableRow, numRows)
	ids := make([]int64, numRows)
	vals := make([]float64, numRows)
	cats := make([]int32, numRows)
	var nulls [3]int64
	g := lcg{state: 42}
	for i := 0; i < numRows; i++ {
		ids[i] = 1_000_000 + int64(g.next()%9_000_000)
		vals[i] = math.Abs(100.0 + 50.0*g.normal())
		cats[i] = int32(g.next() % 100)
		if benchIsNull(uint32(i), 0) {
			nulls[0]++
		} else {
			rows[i].ID = &ids[i]
		}
		if benchIsNull(uint32(i), 1) {
			nulls[1]++
		} else {
			rows[i].Value = &vals[i]
		}
		if benchIsNull(uint32(i), 2) {
			nulls[2]++
		} else {
			rows[i].Category = &cats[i]
		}
	}
	return rows, nulls
}

func benchWriteRequired(path string, rows []Row, codec compress.Codec, rgRows int) float64 {
	start := time.Now()
	f, err := os.Create(path)
	if err != nil {
		fmt.Fprintf(os.Stderr, "create failed: %v\n", err)
		os.Exit(1)
	}
	bw := bufio.NewWriterSize(f, 1<<20)
	w := parquet.NewGenericWriter[Row](
		bw,
		parquet.Compression(codec),
		parquet.MaxRowsPerRowGroup(int64(rgRows)),
		parquet.PageBufferSize(1<<20),
	)
	for off := 0; off < len(rows); off += rgRows {
		end := off + rgRows
		if end > len(rows) {
			end = len(rows)
		}
		if _, err := w.Write(rows[off:end]); err != nil {
			fmt.Fprintf(os.Stderr, "write failed: %v\n", err)
			os.Exit(1)
		}
		if err := w.Flush(); err != nil {
			fmt.Fprintf(os.Stderr, "flush failed: %v\n", err)
			os.Exit(1)
		}
	}
	if err := w.Close(); err != nil {
		fmt.Fprintf(os.Stderr, "close writer failed: %v\n", err)
		os.Exit(1)
	}
	if err := bw.Flush(); err != nil {
		fmt.Fprintf(os.Stderr, "flush buf failed: %v\n", err)
		os.Exit(1)
	}
	if err := f.Close(); err != nil {
		fmt.Fprintf(os.Stderr, "close file failed: %v\n", err)
		os.Exit(1)
	}
	return float64(time.Since(start).Nanoseconds()) / 1e6
}

func benchReadRequired(path string, expectedRows int) float64 {
	start := time.Now()
	f, err := os.Open(path)
	if err != nil {
		fmt.Fprintf(os.Stderr, "open failed: %v\n", err)
		os.Exit(1)
	}
	r := parquet.NewGenericReader[Row](f)
	buf := make([]Row, 65536)
	total := 0
	var checksum float64
	for {
		n, err := r.Read(buf)
		if n > 0 {
			total += n
			checksum += float64(buf[0].ID) + buf[0].Value + float64(buf[0].Category)
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "read failed: %v\n", err)
			os.Exit(1)
		}
	}
	_ = r.Close()
	_ = f.Close()
	elapsed := float64(time.Since(start).Nanoseconds()) / 1e6
	if math.IsNaN(checksum) {
		fmt.Fprintln(os.Stderr, "unexpected NaN")
	}
	if total != expectedRows {
		fmt.Fprintf(os.Stderr, "row count mismatch: %d vs %d\n", total, expectedRows)
		os.Exit(1)
	}
	return elapsed
}

func benchWriteNullable(path string, rows []NullableRow, codec compress.Codec, rgRows int) float64 {
	start := time.Now()
	f, err := os.Create(path)
	if err != nil {
		fmt.Fprintf(os.Stderr, "create failed: %v\n", err)
		os.Exit(1)
	}
	bw := bufio.NewWriterSize(f, 1<<20)
	w := parquet.NewGenericWriter[NullableRow](
		bw,
		parquet.Compression(codec),
		parquet.MaxRowsPerRowGroup(int64(rgRows)),
		parquet.PageBufferSize(1<<20),
	)
	for off := 0; off < len(rows); off += rgRows {
		end := off + rgRows
		if end > len(rows) {
			end = len(rows)
		}
		if _, err := w.Write(rows[off:end]); err != nil {
			fmt.Fprintf(os.Stderr, "write failed: %v\n", err)
			os.Exit(1)
		}
		if err := w.Flush(); err != nil {
			fmt.Fprintf(os.Stderr, "flush failed: %v\n", err)
			os.Exit(1)
		}
	}
	if err := w.Close(); err != nil {
		fmt.Fprintf(os.Stderr, "close writer failed: %v\n", err)
		os.Exit(1)
	}
	_ = bw.Flush()
	_ = f.Close()
	return float64(time.Since(start).Nanoseconds()) / 1e6
}

func benchReadNullable(path string, expectedRows int, expectedNulls [3]int64) float64 {
	start := time.Now()
	f, err := os.Open(path)
	if err != nil {
		fmt.Fprintf(os.Stderr, "open failed: %v\n", err)
		os.Exit(1)
	}
	r := parquet.NewGenericReader[NullableRow](f)
	buf := make([]NullableRow, 65536)
	total := 0
	var nulls [3]int64
	for {
		n, err := r.Read(buf)
		for i := 0; i < n; i++ {
			if buf[i].ID == nil {
				nulls[0]++
			}
			if buf[i].Value == nil {
				nulls[1]++
			}
			if buf[i].Category == nil {
				nulls[2]++
			}
		}
		total += n
		if err == io.EOF {
			break
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "read failed: %v\n", err)
			os.Exit(1)
		}
	}
	_ = r.Close()
	_ = f.Close()
	elapsed := float64(time.Since(start).Nanoseconds()) / 1e6
	if total != expectedRows {
		fmt.Fprintf(os.Stderr, "row count mismatch: %d vs %d\n", total, expectedRows)
		os.Exit(1)
	}
	if nulls != expectedNulls {
		fmt.Fprintf(os.Stderr, "null count mismatch: %v vs %v\n", nulls, expectedNulls)
		os.Exit(1)
	}
	return elapsed
}

func main() {
	if len(os.Args) == 2 && os.Args[1] == "--version" {
		fmt.Println(parquetGoVersion())
		return
	}
	if len(os.Args) != 3 {
		fmt.Fprintf(os.Stderr, "Usage: %s <dataset> <compression> | --version\n", os.Args[0])
		os.Exit(1)
	}

	dataset := os.Args[1]
	compression := os.Args[2]
	numRows, nullable := parseDataset(dataset)
	iters := getIterations(dataset)
	rgRows := 100_000
	if numRows > 1_000_000 {
		rgRows = numRows / 10
	}
	codec := codecForName(compression)
	path := fmt.Sprintf("%s/benchmark_%s_%s_parquet_go.parquet", getTempDir(), dataset, compression)
	defer os.Remove(path)

	writeTimes := make([]float64, 0, iters)
	readTimes := make([]float64, 0, iters)
	var fileBytes int64

	if !nullable {
		rows := generateRequired(numRows)
		for i := 0; i < warmupIterations; i++ {
			benchWriteRequired(path, rows, codec, rgRows)
		}
		for i := 0; i < iters; i++ {
			writeTimes = append(writeTimes, benchWriteRequired(path, rows, codec, rgRows))
		}
		if st, err := os.Stat(path); err == nil {
			fileBytes = st.Size()
		}
		purgeFileCache(path)
		for i := 0; i < warmupIterations; i++ {
			benchReadRequired(path, numRows)
		}
		for i := 0; i < iters; i++ {
			readTimes = append(readTimes, benchReadRequired(path, numRows))
		}
	} else {
		rows, expectedNulls := generateNullable(numRows)
		for i := 0; i < warmupIterations; i++ {
			benchWriteNullable(path, rows, codec, rgRows)
		}
		for i := 0; i < iters; i++ {
			writeTimes = append(writeTimes, benchWriteNullable(path, rows, codec, rgRows))
		}
		if st, err := os.Stat(path); err == nil {
			fileBytes = st.Size()
		}
		purgeFileCache(path)
		for i := 0; i < warmupIterations; i++ {
			benchReadNullable(path, numRows, expectedNulls)
		}
		for i := 0; i < iters; i++ {
			readTimes = append(readTimes, benchReadNullable(path, numRows, expectedNulls))
		}
	}

	fmt.Printf("CSV:parquet_go,%s,%s,%d,%.2f,%.2f,%d\n",
		dataset, compression, numRows, trimmedMedian(writeTimes), trimmedMedian(readTimes), fileBytes)
}
