#pragma once

#include <string_view>

namespace llmserve {

// Self-contained zero-CDN Web Studio served at GET / (split into <=12KB literals for MSVC compatibility).
inline constexpr const char kStudioHtml[] =
R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>llmserve — C++20 LLM Inference & Paged KV-Cache Studio</title>
<style>
  :root {
    --bg: #090d16;
    --panel: #101726;
    --panel-alt: #151e31;
    --border: #22304a;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --cyan: #22d3ee;
    --emerald: #10b981;
    --indigo: #6366f1;
    --amber: #f59e0b;
    --rose: #f43f5e;
    --mono: "JetBrains Mono", "Cascadia Code", Consolas, monospace;
    --sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.45;
    min-height: 100vh;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 24px;
    border-bottom: 1px solid var(--border);
    background: linear-gradient(180deg, #0f172a 0%, #090d16 100%);
    flex-wrap: wrap;
    gap: 12px;
  }
  .brand { display: flex; align-items: baseline; gap: 12px; }
  .brand h1 {
    font-family: var(--mono);
    font-size: 20px;
    font-weight: 700;
    letter-spacing: -0.5px;
    color: #fff;
  }
  .brand h1 span { color: var(--cyan); }
  .brand .subtitle { font-size: 13px; color: var(--muted); }
  .hw-pills { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .pill {
    font-family: var(--mono);
    font-size: 11.5px;
    padding: 5px 10px;
    border-radius: 6px;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    color: #cbd5e1;
  }
  .pill strong { color: var(--cyan); font-weight: 600; }
  .backend-group {
    display: inline-flex;
    background: #0b101c;
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow: hidden;
  }
  .backend-group button {
    background: transparent;
    border: none;
    color: var(--muted);
    font-family: var(--mono);
    font-size: 11.5px;
    padding: 5px 10px;
    cursor: pointer;
    transition: all 0.15s;
  }
  .backend-group button.active {
    background: #164e63;
    color: #ecfeff;
    font-weight: 600;
  }
  main {
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 18px;
    padding: 18px 24px;
    max-width: 1640px;
    margin: 0 auto;
  }
  @media (max-width: 1120px) { main { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .card-title {
    font-size: 12.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
  }
  textarea {
    width: 100%;
    min-height: 86px;
    background: #0b101b;
    border: 1px solid var(--border);
    border-radius: 8px;
    color: var(--text);
    font-family: var(--mono);
    font-size: 13px;
    padding: 10px 12px;
    resize: vertical;
    outline: none;
  }
  textarea:focus { border-color: var(--cyan); }
  .preset-row, .action-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .btn {
    border: 1px solid var(--border);
    background: var(--panel-alt);
    color: var(--text);
    padding: 7px 12px;
    border-radius: 7px;
    font-size: 12.5px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.15s;
  }
  .btn:hover { border-color: #3b4f73; background: #1c2840; }
  .btn-primary {
    background: linear-gradient(135deg, #0891b2 0%, #0284c7 100%);
    border-color: #06b6d4;
    color: #fff;
    font-weight: 600;
  }
  .btn-primary:hover { filter: brightness(1.08); }
  .btn-burst {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
    border-color: #818cf8;
    color: #fff;
    font-weight: 600;
  }
  .controls-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }
  .ctrl label {
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    color: var(--muted);
    margin-bottom: 4px;
    font-family: var(--mono);
  }
  .ctrl input[type="range"] { width: 100%; accent-color: var(--cyan); }
  .output-box {
    background: #080c14;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px;
    min-height: 195px;
    font-family: var(--mono);
    font-size: 13.5px;
    line-height: 1.65;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .prompt-echo { color: #64748b; }
  .tok-chip {
    border-radius: 3px;
    padding: 1px 0;
    cursor: pointer;
    transition: background 0.12s;
  }
  .tok-chip:hover { outline: 1px solid var(--cyan); }
  .xray-on .prob-hi { background: rgba(16, 185, 129, 0.22); color: #d1fae5; }
  .xray-on .prob-mid { background: rgba(245, 158, 11, 0.24); color: #fef3c7; }
  .xray-on .prob-lo { background: rgba(244, 63, 94, 0.26); color: #ffe4e6; }
  .burst-grid {
    display: none;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }
  .burst-slot {
    background: #080c14;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    min-height: 130px;
    font-family: var(--mono);
    font-size: 12px;
    line-height: 1.5;
    white-space: pre-wrap;
  }
  .burst-head {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: var(--cyan);
    border-bottom: 1px solid #1b263b;
    padding-bottom: 4px;
    margin-bottom: 6px;
  }
  .inspector {
    background: #0b101b;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-family: var(--mono);
    font-size: 12px;
  }
  .cand-bars { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-top: 8px; }
  .cand {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 8px;
  }
  .cand-piece { color: #fff; font-weight: 600; font-size: 12px; overflow: hidden; text-overflow: ellipsis; }
  .cand-prob { color: var(--cyan); font-size: 11px; }
  .cand-bar-bg { height: 4px; background: #1f2937; border-radius: 2px; margin-top: 4px; }
  .cand-bar-fill { height: 100%; background: var(--cyan); border-radius: 2px; }
  .metrics-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
  }
  .metric-card {
    background: #0b101b;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 11px 12px;
  }
  .metric-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .metric-val { font-family: var(--mono); font-size: 21px; font-weight: 700; color: #fff; margin-top: 3px; }
  .metric-sub { font-family: var(--mono); font-size: 11px; color: var(--cyan); margin-top: 2px; }
  .kv-grid {
    display: grid;
    grid-template-columns: repeat(16, 1fr);
    gap: 5px;
    padding: 10px;
    background: #080c14;
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  .kv-cell {
    aspect-ratio: 1;
    border-radius: 4px;
    border: 1px solid #1e293b;
    background: #0d1320;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: var(--mono);
    font-size: 9.5px;
    color: #475569;
    transition: all 0.16s;
  }
  .kv-cell.active {
    background: rgba(16, 185, 129, 0.30);
    border-color: var(--emerald);
    color: #ecfdf5;
    font-weight: 600;
  }
  .kv-cell.shared {
    background: rgba(34, 211, 238, 0.34);
    border-color: var(--cyan);
    box-shadow: 0 0 8px rgba(34, 211, 238, 0.35);
    color: #fff;
    font-weight: 700;
  }
  .kv-cell.cached {
    background: rgba(99, 102, 241, 0.26);
    border-color: var(--indigo);
    color: #e0e7ff;
  }
  .legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 11.5px; color: var(--muted); }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .dot { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>llm<span>serve</span></h1>
    <div class="subtitle">Pure C++20 Inference Engine • Group-Wise INT8 SIMD • vLLM Paged KV-Cache</div>
  </div>
  <div class="hw-pills">
    <div class="pill">ISA: <strong id="hw-isa">...</strong></div>
    <div class="pill">Threads: <strong id="hw-threads">-</strong></div>
    <div class="pill">Footprint: <strong id="hw-mem">-</strong></div>
    <div class="backend-group" id="backend-btns">
      <button data-b="simd_int8_q8" class="active">SIMD INT8 (Q8_0)</button>
      <button data-b="simd_fp32">SIMD FP32</button>
      <button data-b="scalar_fp32">Scalar FP32</button>
    </div>
  </div>
</header>
)HTML"
R"HTML(
<main>
  <section class="card">
    <div class="card-header">
      <div class="card-title">Streaming Inference & Prefix-Reuse Playground</div>
      <label style="font-size:12px;color:var(--muted);cursor:pointer;display:flex;align-items:center;gap:6px;">
        <input type="checkbox" id="xray-toggle" checked> Token Probability X-Ray
      </label>
    </div>

    <div class="preset-row">
      <button class="btn" id="preset-a">1. Shared Prefix A (Warm Cache)</button>
      <button class="btn" id="preset-b">2. Shared Prefix B (Instant Prefix Hit)</button>
      <button class="btn btn-burst" id="btn-burst">Run 4x Concurrent Batch + Shared Prefix</button>
    </div>

    <textarea id="prompt-input">Once upon a time in a quiet mountain village surrounded by tall pine trees and crystal clear streams, a curious young inventor named Leo discovered an ancient brass compass that</textarea>

    <div class="controls-grid">
      <div class="ctrl">
        <label><span>Max Tokens</span><span id="val-tokens">96</span></label>
        <input type="range" id="rng-tokens" min="16" max="220" value="96">
      </div>
      <div class="ctrl">
        <label><span>Temperature</span><span id="val-temp">0.75</span></label>
        <input type="range" id="rng-temp" min="0" max="140" value="75">
      </div>
      <div class="ctrl">
        <label><span>Top-P</span><span id="val-topp">0.90</span></label>
        <input type="range" id="rng-topp" min="10" max="100" value="90">
      </div>
      <div class="ctrl">
        <label><span>Seed</span><span id="val-seed">42</span></label>
        <input type="range" id="rng-seed" min="1" max="999" value="42">
      </div>
    </div>

    <div class="action-row">
      <button class="btn btn-primary" id="btn-generate">Stream Completion (SSE)</button>
      <span id="run-summary" style="font-family:var(--mono);font-size:12px;color:var(--cyan);">Ready.</span>
    </div>

    <div id="single-output" class="output-box xray-on"></div>
    <div id="burst-output" class="burst-grid">
      <div class="burst-slot"><div class="burst-head"><span>Seq #1</span><span id="bs-0">-</span></div><div id="bt-0"></div></div>
      <div class="burst-slot"><div class="burst-head"><span>Seq #2</span><span id="bs-1">-</span></div><div id="bt-1"></div></div>
      <div class="burst-slot"><div class="burst-head"><span>Seq #3</span><span id="bs-2">-</span></div><div id="bt-2"></div></div>
      <div class="burst-slot"><div class="burst-head"><span>Seq #4</span><span id="bs-3">-</span></div><div id="bt-3"></div></div>
    </div>

    <div class="inspector">
      <div style="display:flex;justify-content:space-between;color:var(--muted);">
        <span id="insp-title">Click or hover any streamed token chip to inspect Top-5 next-token distribution</span>
        <span id="insp-entropy">Entropy: -</span>
      </div>
      <div class="cand-bars" id="insp-bars"></div>
    </div>
  </section>

  <section class="card">
    <div class="card-header">
      <div class="card-title">Real-Time Engine & Paged KV-Cache Telemetry</div>
      <button class="btn" id="btn-clear-kv" style="padding:4px 10px;font-size:11.5px;">Evict Prefix Cache</button>
    </div>

    <div class="metrics-grid">
      <div class="metric-card">
        <div class="metric-label">Decode Speed</div>
        <div class="metric-val" id="m-decode">0.0</div>
        <div class="metric-sub" id="m-peak">tok/s (peak 0.0)</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Last TTFT</div>
        <div class="metric-val" id="m-ttft">0.0 ms</div>
        <div class="metric-sub" id="m-prefill">prefill 0 tok/s</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Prefix Cache Reuse</div>
        <div class="metric-val" id="m-hitrate">0%</div>
        <div class="metric-sub" id="m-hitblocks">0 cached tok</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Active / Queued</div>
        <div class="metric-val" id="m-active">0 / 0</div>
        <div class="metric-sub" id="m-done">0 completed</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Pinned KV Blocks</div>
        <div class="metric-val" id="m-pinned">0 / 128</div>
        <div class="metric-sub" id="m-shared">0 shared (ref>=2)</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">CoW / Evictions</div>
        <div class="metric-val" id="m-cow">0 / 0</div>
        <div class="metric-sub" id="m-kvpool">Pool: - MB</div>
      </div>
    </div>

    <div style="display:flex;justify-content:space-between;align-items:center;">
      <div class="card-title">Physical KV-Cache Block Map (16 Tokens / Page)</div>
      <div style="font-family:var(--mono);font-size:11.5px;color:var(--muted);" id="kv-cap-label">128 pages</div>
    </div>

    <div class="legend">
      <span><i class="dot" style="background:#0d1320;border:1px solid #334155;"></i>Free</span>
      <span><i class="dot" style="background:rgba(16,185,129,0.55);border:1px solid var(--emerald);"></i>Active Sequence (ref=1)</span>
      <span><i class="dot" style="background:rgba(34,211,238,0.65);border:1px solid var(--cyan);"></i>Shared Prefix (ref&ge;2)</span>
      <span><i class="dot" style="background:rgba(99,102,241,0.55);border:1px solid var(--indigo);"></i>Cached Prefix (LRU Idle)</span>
    </div>

    <div class="kv-grid" id="kv-grid"></div>
  </section>
</main>

<script>
const SHARED_PREFIX = "Once upon a time in a quiet mountain village surrounded by tall pine trees and crystal clear streams, a curious young inventor named Leo discovered an ancient brass compass that ";
const el = id => document.getElementById(id);

const rngTokens = el('rng-tokens'), rngTemp = el('rng-temp'), rngTopp = el('rng-topp'), rngSeed = el('rng-seed');
rngTokens.oninput = () => el('val-tokens').textContent = rngTokens.value;
rngTemp.oninput = () => el('val-temp').textContent = (rngTemp.value / 100).toFixed(2);
rngTopp.oninput = () => el('val-topp').textContent = (rngTopp.value / 100).toFixed(2);
rngSeed.oninput = () => el('val-seed').textContent = rngSeed.value;

el('xray-toggle').onchange = e => {
  el('single-output').classList.toggle('xray-on', e.target.checked);
};

el('preset-a').onclick = () => {
  el('prompt-input').value = SHARED_PREFIX + "pointed toward a hidden workshop beneath the snowy peak. Inside, ";
};
el('preset-b').onclick = () => {
  el('prompt-input').value = SHARED_PREFIX + "glowed softly whenever someone spoke a kind word. One morning, ";
};

document.querySelectorAll('#backend-btns button').forEach(btn => {
  btn.onclick = async () => {
    const b = btn.dataset.b;
    await fetch('/v1/control', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({backend: b})
    });
    refreshMetrics();
  };
});

el('btn-clear-kv').onclick = async () => {
  await fetch('/v1/control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({clear_prefix_cache: true})
  });
  refreshMetrics();
};

function renderInspector(step) {
  if (!step || !step.top5) return;
  el('insp-title').textContent = `Selected "${step.piece || ''}" (id=${step.token_id}, p=${(step.prob * 100).toFixed(1)}%)`;
  el('insp-entropy').textContent = `Entropy: ${step.entropy.toFixed(2)} bits`;
  const bars = el('insp-bars');
  bars.innerHTML = '';
  step.top5.forEach(c => {
    const pct = Math.max(0, Math.min(100, c.prob * 100));
    const div = document.createElement('div');
    div.className = 'cand';
    div.innerHTML = `<div class="cand-piece">${c.piece || '(empty)'}</div>
                     <div class="cand-prob">${pct.toFixed(1)}%</div>
                     <div class="cand-bar-bg"><div class="cand-bar-fill" style="width:${pct}%"></div></div>`;
    bars.appendChild(div);
  });
}

async function streamCompletion(prompt, seedOffset, onDelta, onDone) {
  const res = await fetch('/v1/completions', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      prompt,
      max_tokens: parseInt(rngTokens.value, 10),
      temperature: parseInt(rngTemp.value, 10) / 100.0,
      top_p: parseInt(rngTopp.value, 10) / 100.0,
      seed: parseInt(rngSeed.value, 10) + seedOffset,
      stream: true
    })
  });
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  while (true) {
    const {value, done} = await reader.read();
    if (done) break;
    buf += dec.decode(value, {stream: true});
    let idx;
    while ((idx = buf.indexOf('\n\n')) >= 0) {
      const frame = buf.slice(0, idx).trim();
      buf = buf.slice(idx + 2);
      if (!frame.startsWith('data: ')) continue;
      const payload = frame.slice(6);
      if (payload === '[DONE]') break;
      try {
        const obj = JSON.parse(payload);
        if (obj.llmserve_summary && onDone) onDone(obj.llmserve_summary);
        else if (obj.choices && obj.choices[0]) onDelta(obj.choices[0].text || '', obj.llmserve_step);
      } catch (_) {}
    }
  }
}

el('btn-generate').onclick = async () => {
  const prompt = el('prompt-input').value;
  el('burst-output').style.display = 'none';
  const box = el('single-output');
  box.style.display = 'block';
  box.innerHTML = '';
  const echo = document.createElement('span');
  echo.className = 'prompt-echo';
  echo.textContent = prompt;
  box.appendChild(echo);
  el('run-summary').textContent = 'Streaming tokens...';

  let lastStep = null;
  await streamCompletion(prompt, 0, (text, step) => {
    const span = document.createElement('span');
    span.className = 'tok-chip ' + (step && step.prob >= 0.65 ? 'prob-hi' : (step && step.prob >= 0.30 ? 'prob-mid' : 'prob-lo'));
    span.textContent = text;
    if (step) {
      lastStep = step;
      span.onmouseenter = () => renderInspector(step);
      span.onclick = () => renderInspector(step);
    }
    box.appendChild(span);
  }, summary => {
    el('run-summary').textContent =
      `TTFT ${summary.ttft_ms.toFixed(1)} ms | Decode ${summary.decode_tok_per_s.toFixed(1)} tok/s | ` +
      `Prefix reused: ${summary.prefix_cached_tokens}/${summary.prompt_tokens} tok`;
    if (lastStep) renderInspector(lastStep);
    refreshMetrics();
  });
};

el('btn-burst').onclick = async () => {
  el('single-output').style.display = 'none';
  el('burst-output').style.display = 'grid';
  el('run-summary').textContent = 'Running 4 concurrent continuous-batched SSE streams...';
  const tails = [
    "pointed toward a hidden library beneath the waterfall. Inside, ",
    "hummed softly whenever a storm approached the valley. One evening, ",
    "belonged to a legendary clockmaker from centuries ago. Carefully, Leo ",
    "revealed invisible constellations painted across the ceiling. Together, "
  ];
  const t0 = performance.now();
  await Promise.all(tails.map((tail, idx) => {
    el('bt-' + idx).textContent = '';
    el('bs-' + idx).textContent = 'prefilling...';
    return streamCompletion(SHARED_PREFIX + tail, idx * 17, (text) => {
      el('bt-' + idx).textContent += text;
    }, s => {
      el('bs-' + idx).textContent = `TTFT ${s.ttft_ms.toFixed(1)}ms | cached ${s.prefix_cached_tokens}/${s.prompt_tokens}`;
    });
  }));
  const wall = ((performance.now() - t0) / 1000).toFixed(2);
  el('run-summary').textContent = `4 concurrent streams completed in ${wall}s (shared prefix KV pages reused!)`;
  refreshMetrics();
};

async function refreshMetrics() {
  try {
    const r = await fetch('/v1/metrics');
    const m = await r.json();
    el('hw-isa').textContent = m.simd_arch;
    el('hw-threads').textContent = m.worker_threads;
    const fpMB = (m.fp32_weight_bytes / 1048576).toFixed(1);
    const q8MB = (m.int8_weight_bytes / 1048576).toFixed(1);
    el('hw-mem').textContent = m.int8_weight_bytes > 0 ? `${fpMB}MB FP32 / ${q8MB}MB Q8` : `${fpMB}MB FP32`;

    document.querySelectorAll('#backend-btns button').forEach(b => {
      b.classList.toggle('active', b.dataset.b === m.active_backend);
    });

    el('m-decode').textContent = m.last_decode_tok_per_s.toFixed(1);
    el('m-peak').textContent = `tok/s (peak ${m.peak_decode_tok_per_s.toFixed(1)})`;
    el('m-ttft').textContent = `${m.last_ttft_ms.toFixed(1)} ms`;
    el('m-prefill').textContent = `prefill ${m.last_prefill_tok_per_s.toFixed(0)} tok/s`;

    const hitPct = m.total_prompt_tokens > 0
      ? ((m.total_prefix_cached_tokens * 100) / m.total_prompt_tokens).toFixed(0) : '0';
    el('m-hitrate').textContent = `${hitPct}%`;
    el('m-hitblocks').textContent = `${m.total_prefix_cached_tokens} / ${m.total_prompt_tokens} prompt tok`;

    el('m-active').textContent = `${m.active_sequences} / ${m.queued_sequences}`;
    el('m-done').textContent = `${m.requests_completed} completed`;

    const kv = m.kv_cache;
    el('m-pinned').textContent = `${kv.active_pinned_blocks} / ${kv.num_blocks}`;
    el('m-shared').textContent = `${kv.shared_blocks} shared (ref>=2)`;
    el('m-cow').textContent = `${kv.cow_splits} / ${kv.lru_evictions}`;
    el('m-kvpool').textContent = `Pool: ${(kv.pool_memory_bytes / 1048576).toFixed(1)} MB`;
    el('kv-cap-label').textContent = `${kv.num_blocks} pages (${kv.num_blocks * kv.block_tokens} tok cap)`;

    const grid = el('kv-grid');
    if (grid.children.length !== kv.blocks.length) {
      grid.innerHTML = '';
      kv.blocks.forEach(b => {
        const d = document.createElement('div');
        d.className = 'kv-cell';
        grid.appendChild(d);
      });
    }
    kv.blocks.forEach((b, i) => {
      const c = grid.children[i];
      let cls = 'kv-cell';
      let label = b.id;
      if (b.ref >= 2) { cls += ' shared'; label = `r${b.ref}`; }
      else if (b.ref === 1) { cls += ' active'; label = `${b.filled}`; }
      else if (b.cached) { cls += ' cached'; label = 'P'; }
      c.className = cls;
      c.textContent = label;
      c.title = `Block #${b.id} | ref_count=${b.ref} | filled=${b.filled}/${kv.block_tokens} | cached_prefix=${b.cached}`;
    });
  } catch (_) {}
}

refreshMetrics();
setInterval(refreshMetrics, 450);
</script>
</body>
</html>
)HTML";

}  // namespace llmserve
