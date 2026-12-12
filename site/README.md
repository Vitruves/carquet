# carquet website

Static GitHub Pages site (no build step): `index.html`, `style.css`, `app.js`, `assets/`. Deployed by `.github/workflows/pages.yml` on every push to `main` that touches `site/` (enable once in Settings → Pages → Source: GitHub Actions).

The benchmark charts and headline numbers are computed in the browser from `bench_linux_x86.json` (default, Linux x86-64) and `bench.json` (macOS ARM), unmodified `run_benchmark.py` reports. To refresh them, rerun the benchmark and copy the new report over the corresponding file:

```bash
python3 benchmark/run_benchmark.py --skip-xlarge --fastparquet --polars --duckdb
cp benchmark/bench_<version>_linux_x86_64_<date>.json site/bench_linux_x86.json
cp benchmark/bench_<version>_darwin_arm64_<date>.json site/bench.json
```

Local preview: `python3 -m http.server -d site 8765`, then open http://localhost:8765 (opening `index.html` from disk cannot fetch `bench.json`).
