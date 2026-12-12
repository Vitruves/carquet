// Carquet site: tabs, copy buttons, syntax colouring, and benchmark charts built from
// bench.json (a run_benchmark.py report, copied as-is).
(function () {
  "use strict";

  const LIBS = [
    { id: "carquet", name: "carquet", color: "var(--s-carquet)" },
    { id: "arrow_cpp", name: "Arrow C++", color: "var(--s-arrow)" },
    { id: "pyarrow", name: "PyArrow", color: "var(--s-pyarrow)" },
    { id: "fastparquet", name: "fastparquet", color: "var(--s-fastparquet)" },
    { id: "polars", name: "polars", color: "var(--s-polars)" },
    { id: "duckdb", name: "DuckDB", color: "var(--s-duckdb)" },
    { id: "arrow_rust", name: "Arrow Rust", color: "var(--s-arrow-rust)" },
    { id: "parquet_go", name: "parquet-go", color: "var(--s-parquet-go)" },
    { id: "parquet_java", name: "Parquet Java", color: "var(--s-parquet-java)" },
    { id: "parquet_net", name: "Parquet.Net", color: "var(--s-parquet-net)" },
  ];
  const CODECS = ["none", "snappy", "zstd", "lz4"];
  const $ = (s, el = document) => el.querySelector(s);
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  // ── syntax colouring (tiny, display only) ──────────────────────────────
  const RULES = {
    c: [
      ["c", /\/\*[\s\S]*?\*\/|\/\/[^\n]*/y],
      ["s", /"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'/y],
      ["pp", /#\s*\w+/y],
      ["kw", /\b(?:int|const|void|return|if|else|for|while|do|struct|sizeof|char|double|bool|true|false|NULL|int64_t|int32_t|int16_t|uint8_t|long|unsigned)\b/y],
      ["ty", /\bcarquet_\w+_t\b|\bArrow(?:Schema|Array)\b/y],
      ["mc", /\b(?:CARQUET_[A-Z0-9_]+|TRY)\b/y],
      ["fn", /\b[a-z_]\w*(?=\()/y],
      ["n", /\b\d[\d_.]*u?\b/y],
    ],
    py: [
      ["c", /#[^\n]*/y],
      ["s", /"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'/y],
      ["kw", /\b(?:import|as|with|for|in|from|def|return|print)\b/y],
      ["fn", /\b[a-z_]\w*(?=\()/y],
      ["n", /\b\d[\d_.]*\b/y],
    ],
    sh: [
      ["tp", /^(?:\$|PS>)(?= )/my],
      ["c", /(?<=\s)#[^\n]*/y],
      ["s", /"(?:[^"\\\n]|\\.)*"/y],
    ],
    cmake: [
      ["c", /#[^\n]*/y],
      ["s", /"(?:[^"\\\n]|\\.)*"/y],
      ["fn", /^\w+(?=\()/my],
      ["mc", /\b[A-Z][A-Z0-9_]{2,}\b/y],
    ],
  };
  function highlight(code, lang) {
    const rules = RULES[lang];
    const src = code.textContent;
    let out = "", plain = "", i = 0;
    outer: while (i < src.length) {
      for (const [cls, re] of rules) {
        re.lastIndex = i;
        const m = re.exec(src);
        if (m && m[0].length) {
          out += esc(plain) + `<span class="${cls}">${esc(m[0])}</span>`;
          plain = ""; i += m[0].length;
          continue outer;
        }
      }
      // advance over a whole identifier so rules only match at word starts
      const w = /\w+|[^\w]/y; w.lastIndex = i;
      const t = w.exec(src)[0];
      plain += t; i += t.length;
    }
    code.innerHTML = out + esc(plain);
  }
  document.querySelectorAll("code[class^=lang-]").forEach((c) => highlight(c, c.className.slice(5)));

  // ── SIMD lanes: same work, fewer steps (scalar 16 ticks, 8-wide 2 ticks, 16-wide 1 tick)
  const tick = 3.2 / 16;
  [[".lane.scalar", 1], [".lane.vec", 8], [".lane.wide", 16]].forEach(([sel, w]) => {
    document.querySelectorAll(sel + " i").forEach((c, i) => (c.style.animationDelay = (Math.floor(i / w) * tick).toFixed(2) + "s"));
  });

  // ── copy buttons ───────────────────────────────────────────────────────
  function copy(text, done) {
    if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, () => {});
  }
  document.querySelectorAll(".panel pre").forEach((pre) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "copy-btn"; b.textContent = "Copy";
    b.addEventListener("click", () => {
      const text = pre.querySelector("code").textContent.replace(/^(\$|PS>) /gm, "");
      copy(text, () => { b.textContent = "Copied"; setTimeout(() => (b.textContent = "Copy"), 1400); });
    });
    pre.appendChild(b);
  });

  // ── tabs (each .tabs list drives the panels of its own container) ──────
  document.querySelectorAll(".tabs").forEach((list) => {
    const box = list.parentElement;
    const tabs = list.querySelectorAll("[role=tab]");
    tabs.forEach((t) => t.addEventListener("click", () => {
      tabs.forEach((x) => x.setAttribute("aria-selected", String(x === t)));
      box.querySelectorAll(":scope > .panel").forEach((p) => (p.hidden = p.dataset.panel !== t.dataset.tab));
    }));
  });

  // ── benchmark ──────────────────────────────────────────────────────────
  const fmtMs = (v) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)) + " ms";
  const fmtV = (v) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2));
  const fmtX = (v) => (v >= 10 ? v.toFixed(0) : v.toFixed(1)) + "×";
  const fmtRows = (n) => (n >= 1e6 ? n / 1e6 + "M" : n / 1e3 + "K");
  const fmtMB = (b) => (b / 1e6).toFixed(1) + " MB";

  const PLATFORMS = [
    { id: "linux", file: "bench_linux_x86.json" },
    { id: "macos", file: "bench.json" },
  ];

  Promise.all(PLATFORMS.map((p) =>
    fetch(p.file).then((r) => (r.ok ? r.json() : null)).catch(() => null)
  )).then((loaded) => {
    const datasets = {};
    PLATFORMS.forEach((p, i) => { if (loaded[i]) datasets[p.id] = loaded[i]; });
    const avail = PLATFORMS.map((p) => p.id).filter((id) => datasets[id]);
    if (!avail.length) {
      $("#chart").textContent = "Benchmark data unavailable.";
      return;
    }
    init(datasets, avail);
  });

  function niceTicks(max) {
    const raw = max / 5, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => s >= raw);
    const top = Math.ceil(max / step) * step;
    const ticks = [];
    for (let v = 0; v <= top + step / 2; v += step) ticks.push(+v.toPrecision(6));
    return { top, ticks };
  }

  function logScale(vals) {
    const minV = Math.max(Math.min(...vals), 0.01);
    const maxV = Math.max(...vals);
    const loExp = Math.floor(Math.log10(minV));
    const hiExp = Math.max(loExp + 1, Math.ceil(Math.log10(maxV * 2.4)));
    const span = hiExp - loExp;
    const ticks = [];
    for (let e = loExp; e <= hiExp; e++) {
      ticks.push(+Math.pow(10, e).toPrecision(6));
      if (span <= 2 && e < hiExp) ticks.push(+(3 * Math.pow(10, e)).toPrecision(6));
    }
    const pct = (v) => ((Math.log10(Math.max(v, Math.pow(10, loExp))) - loExp) / span) * 100;
    return { ticks, pct };
  }

  function init(datasets, avail) {
    const state = { plat: avail[0], op: "read_ms", rows: 0, scale: "log" };
    const platSeg = $("#plat-seg");
    const opSeg = $("#op-seg");
    const sizeSeg = $("#size-seg");
    const scaleSeg = $("#scale-seg");

    if (platSeg) {
      platSeg.querySelectorAll("button").forEach((b) => {
        if (!datasets[b.dataset.plat]) b.hidden = true;
      });
    }

    const tip = $("#tip");
    $("#chart").addEventListener("mousemove", (e) => {
      const bar = e.target.closest("[data-tip]");
      if (!bar) { tip.classList.remove("on"); return; }
      tip.innerHTML = bar.dataset.tip;
      tip.classList.add("on");
      const x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
      tip.style.left = x + "px"; tip.style.top = e.clientY + 14 + "px";
    });
    $("#chart").addEventListener("mouseleave", () => tip.classList.remove("on"));

    function current() {
      const data = datasets[state.plat];
      const res = data.results;
      const libs = LIBS.filter((l) => res.some((r) => r.library === l.id));
      const sizes = [...new Set(res.map((r) => r.rows))].sort((a, b) => a - b);
      const get = (lib, rows, codec) => res.find((r) => r.library === lib && r.rows === rows && r.compression === codec);
      const ver = (id) => (id === "carquet" ? data.carquet_version : data[id + "_version"]);
      return { data, libs, sizes, get, ver };
    }

    function syncButtons() {
      sizeSeg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", String(+b.dataset.rows === state.rows)));
      opSeg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.op === state.op)));
      if (platSeg) {
        platSeg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.plat === state.plat)));
      }
      if (scaleSeg) {
        scaleSeg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.scale === state.scale)));
      }
    }

    function renderMeta() {
      const { data, libs, sizes, get, ver } = current();
      if (!sizes.includes(state.rows)) state.rows = sizes[sizes.length - 1];
      sizeSeg.innerHTML = sizes.map((n) => `<button type="button" role="tab" data-rows="${n}">${fmtRows(n)} rows</button>`).join("");
      syncButtons();

      $("#legend").innerHTML = libs.map((l) =>
        `<span><i style="background:${l.color}"></i>${l.name} <span style="color:var(--muted)">${ver(l.id) || ""}</span></span>`).join("");

      // headline stats (largest size, against Arrow C++ when present)
      const big = sizes[sizes.length - 1];
      const rival = libs.find((l) => l.id === "arrow_cpp") || libs.find((l) => l.id !== "carquet");
      const ratio = (op, c) => { const a = get(rival.id, big, c), b = get("carquet", big, c); return a && b ? a[op] / b[op] : NaN; };
      const range = (op) => { const v = ["snappy", "zstd", "lz4"].map((c) => ratio(op, c)).filter(isFinite); return [Math.min(...v), Math.max(...v)]; };
      const [rw0, rw1] = range("write_ms"), [rr0, rr1] = range("read_ms");
      const none = get("carquet", big, "none");
      $("#stats").innerHTML = [
        [`<em>${fmtX(ratio("read_ms", "none"))}</em>`, `faster uncompressed reads than ${rival.name}`],
        [`${fmtX(rr0).slice(0, -1)}–${fmtX(rr1)}`, `faster compressed reads than ${rival.name}`],
        [`${fmtX(rw0).slice(0, -1)}–${fmtX(rw1)}`, `faster compressed writes than ${rival.name}`],
        [fmtMs(none.read_ms), `to read ${fmtRows(big)} rows (mmap zero-copy)`],
      ].map(([b, s]) => `<div class="stat"><b>${b}</b><span>${s}</span></div>`).join("");

      const sys = data.system;
      const hw = sys.ram_gb > 0 ? `${sys.cpu}, ${sys.ram_gb} GB RAM` : sys.cpu;
      $("#bench-sub").textContent =
        `Same data, same machine: ${hw}. INT64 + DOUBLE + INT32 columns, lower is better. Pick a platform, an operation and a size.`;
      const it = data.config.bench_iterations;
      const hasNative = ["arrow_rust", "parquet_go", "parquet_java", "parquet_net"].some((id) => libs.some((l) => l.id === id));
      const extraFlags = hasNative ? " --arrow-rust --parquet-go --parquet-java --parquet-net" : "";
      $("#method").textContent =
        `Trimmed median of ${it.large}–${it.small} runs after ${data.config.warmup_iterations} warm-ups, page cache purged between write and read, ` +
        `measured ${data.timestamp}. Uncompressed reads use carquet's mmap zero-copy path. ` +
        `Reproduce with python3 benchmark/run_benchmark.py --skip-xlarge --fastparquet --polars --duckdb${extraFlags}.`;
    }

    function render() {
      const { libs, get } = current();
      const { op, rows } = state;

      function badge(c) {
        const me = get("carquet", rows, c);
        const others = libs.filter((l) => l.id !== "carquet").map((l) => get(l.id, rows, c)).filter(Boolean);
        if (!me || !others.length) return "";
        const best = others.reduce((a, b) => (a[op] < b[op] ? a : b));
        const x = best[op] / me[op];
        const who = libs.find((l) => l.id === best.library).name;
        if (x >= 1.05) return `<span class="badge">${fmtX(x)}<i> faster</i></span><small>vs ${who}</small>`;
        if (x >= 0.95) return `<span class="badge flat">on par</span><small>with ${who}</small>`;
        return `<span class="badge flat">${fmtX(1 / x)}<i> slower</i></span><small>vs ${who}</small>`;
      }

      const all = CODECS.flatMap((c) => libs.map((l) => get(l.id, rows, c)).filter(Boolean));
      const vals = all.map((r) => r[op]);
      const isLog = state.scale === "log";
      let ticks, pct;
      if (isLog) {
        ({ ticks, pct } = logScale(vals));
      } else {
        const { top, ticks: linTicks } = niceTicks(Math.max(...vals));
        ticks = linTicks;
        pct = (v) => (v / top) * 100;
      }
      const opName = op === "read_ms" ? "read" : "write";
      const denseCls = libs.length > 6 ? " dense" : "";

      const grid = ticks.map((t) =>
        `<div class="gl" style="bottom:${pct(t)}%"><span>${+t.toPrecision(4)}</span></div>`).join("");
      const groups = CODECS.map((c) => {
        const me = get("carquet", rows, c);
        const bars = libs.map((l) => {
          const r = get(l.id, rows, c);
          if (!r) return "";
          const vsMe = me && l.id !== "carquet" ? `<br>carquet is ${fmtX(r[op] / me[op])} faster` : "";
          const t = `<b>${l.name}</b> · ${c} · ${fmtRows(rows)} rows<br>${opName} ${fmtMs(r[op])}` +
            `<span class="m">${vsMe}<br>file ${fmtMB(r.file_bytes)}</span>`;
          return `<div class="col${l.id === "carquet" ? " me" : ""}" data-tip="${t.replace(/"/g, "&quot;")}">
            <div class="vbar" style="height:${Math.max(0.6, pct(r[op]))}%;background:${l.color}"><span>${fmtV(r[op])}</span></div>
          </div>`;
        }).join("");
        return `<div class="grp">${bars}</div>`;
      }).join("");
      const xl = CODECS.map((c) =>
        `<div class="xl"><b>${c === "none" ? "uncompressed" : c}</b>${badge(c)}</div>`).join("");

      $("#chart").innerHTML =
        `<div class="axis-t">${opName} time, ms${isLog ? " · log scale" : ""} · ${fmtRows(rows)} rows · lower is better</div>
         <div class="plot">${grid}<div class="grps${denseCls}">${groups}</div></div>
         <div class="xls${denseCls}">${xl}</div>`;

      const head = `<tr><th>codec</th>${libs.map((l) => `<th>${l.name}</th>`).join("")}</tr>`;
      const body = CODECS.map((c) => `<tr><td>${c}</td>${libs.map((l) => {
        const r = get(l.id, rows, c); return `<td>${r ? fmtMs(r[op]) : "–"}</td>`;
      }).join("")}</tr>`).join("");
      $("#table").innerHTML = `<table><caption style="text-align:left;padding:4px 0;color:var(--muted)">${opName} time, ${fmtRows(rows)} rows</caption>${head}${body}</table>`;
    }

    sizeSeg.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (b) { state.rows = +b.dataset.rows; syncButtons(); render(); }
    });
    opSeg.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (b) { state.op = b.dataset.op; syncButtons(); render(); }
    });
    if (platSeg) {
      platSeg.addEventListener("click", (e) => {
        const b = e.target.closest("button");
        if (b && datasets[b.dataset.plat]) { state.plat = b.dataset.plat; renderMeta(); render(); }
      });
    }
    if (scaleSeg) {
      scaleSeg.addEventListener("click", (e) => {
        const b = e.target.closest("button");
        if (b && b.dataset.scale) { state.scale = b.dataset.scale; syncButtons(); render(); }
      });
    }

    renderMeta();
    render();
  }
})();
