"""Self-contained timeline report renderer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentserve_profiler.io import load_trace
from agentserve_profiler.rules import analyze_rules
from agentserve_profiler.summary import build_spans, summarize_trace


def build_timeline_report(
    run_dir: str | Path,
    *,
    output: str | Path | None = None,
) -> Path:
    run_dir = Path(run_dir).resolve()
    output_path = Path(output).resolve() if output else run_dir / "analysis" / "timeline.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    events = load_trace(run_dir)
    payload = {
        "summary": summarize_trace(run_dir),
        "findings": analyze_rules(run_dir).get("findings") or [],
        "spans": build_spans(events),
        "events": [
            event.to_dict()
            for event in events
            if event.category in {"scheduler", "kv", "runtime", "failure"}
        ],
    }
    output_path.write_text(_render_html(payload), encoding="utf-8")
    return output_path


def _render_html(data: dict[str, Any]) -> str:
    payload = _json_for_script(data)
    template = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Agent Serving Timeline</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f5f7fa;
      --panel: #ffffff;
      --ink: #202938;
      --muted: #667085;
      --line: #d8dee8;
      --llm: #2f6fed;
      --tool: #1f8f6a;
      --kv: #9a5b13;
      --sched: #6c4fc2;
      --fail: #c2413a;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font: 13px/1.45 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    header {
      background: var(--panel);
      border-bottom: 1px solid var(--line);
      padding: 18px 22px 14px;
    }
    h1 { margin: 0 0 6px; font-size: 22px; }
    h2 { margin: 0 0 10px; font-size: 15px; }
    main { max-width: 1500px; margin: 0 auto; padding: 16px 18px 30px; }
    .subtle { color: var(--muted); }
    .kpis {
      display: grid;
      grid-template-columns: repeat(6, minmax(120px, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      overflow: hidden;
    }
    .kpi .label { color: var(--muted); font-size: 11px; }
    .kpi .value { font-size: 20px; font-weight: 700; margin-top: 2px; }
    .legend { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; }
    .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; margin-right: 5px; }
    .controls {
      display: grid;
      grid-template-columns: minmax(180px, 1fr) 170px 170px;
      gap: 10px;
      margin-bottom: 12px;
    }
    input, select {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 7px 9px;
      font: inherit;
      background: #ffffff;
      color: var(--ink);
    }
    .timeline {
      position: relative;
      overflow-x: auto;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fbfcfe;
    }
    .axis {
      position: sticky;
      top: 0;
      z-index: 3;
      height: 34px;
      border-bottom: 1px solid var(--line);
      background: #fbfcfe;
      min-width: 1040px;
    }
    .axis-label { position: absolute; top: 8px; color: var(--muted); font-size: 11px; }
    .lane {
      display: grid;
      grid-template-columns: 190px 1fr;
      min-width: 1040px;
      border-bottom: 1px solid #edf0f5;
      min-height: 52px;
    }
    .lane-name {
      padding: 12px 10px;
      color: var(--muted);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      border-right: 1px solid var(--line);
      background: #ffffff;
    }
    .lane-track { position: relative; min-height: 52px; }
    .span {
      position: absolute;
      top: 13px;
      height: 22px;
      border-radius: 5px;
      color: #ffffff;
      padding: 3px 6px;
      overflow: hidden;
      white-space: nowrap;
      text-overflow: ellipsis;
      font-size: 11px;
      min-width: 2px;
      cursor: pointer;
    }
    .span.selected { outline: 2px solid #111827; outline-offset: 1px; }
    .span.llm { background: var(--llm); }
    .span.tool { background: var(--tool); }
    .span.agent { background: var(--sched); }
    .span.scheduler { background: var(--sched); }
    .span.kv { background: var(--kv); }
    .span.error { background: var(--fail); }
    .marker {
      position: absolute;
      top: 8px;
      width: 7px;
      height: 34px;
      border-radius: 4px;
      opacity: .85;
      cursor: pointer;
    }
    .marker.kv { background: var(--kv); }
    .marker.scheduler { background: var(--sched); }
    .marker.failure { background: var(--fail); }
    table { width: 100%; border-collapse: collapse; }
    th, td { padding: 7px 8px; border-bottom: 1px solid var(--line); text-align: left; }
    th { color: var(--muted); font-size: 11px; }
    code { background: #eef1f6; padding: 1px 4px; border-radius: 4px; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 14px; }
    pre {
      max-height: 360px;
      overflow: auto;
      background: #101828;
      color: #f2f4f7;
      border-radius: 6px;
      padding: 10px;
      font-size: 12px;
      white-space: pre-wrap;
    }
    @media (max-width: 980px) {
      .kpis, .grid, .controls { grid-template-columns: 1fr; }
      main { padding: 12px; }
    }
  </style>
</head>
<body>
  <header>
    <h1>Agent Serving Timeline</h1>
    <div id="meta" class="subtle"></div>
  </header>
  <main>
    <section id="kpis" class="kpis"></section>
    <section class="panel">
      <h2>Timeline</h2>
      <div class="controls">
        <input id="search" placeholder="Search agent, model, tool, event, request id">
        <select id="agent-filter"></select>
        <select id="category-filter">
          <option value="all">All categories</option>
          <option value="llm">LLM</option>
          <option value="tool">Tool</option>
          <option value="scheduler">Scheduler</option>
          <option value="kv">KV</option>
          <option value="failure">Failure</option>
        </select>
      </div>
      <div class="legend">
        <span><i class="dot" style="background:var(--llm)"></i>LLM request</span>
        <span><i class="dot" style="background:var(--tool)"></i>Tool call</span>
        <span><i class="dot" style="background:var(--sched)"></i>Scheduler</span>
        <span><i class="dot" style="background:var(--kv)"></i>KV</span>
        <span><i class="dot" style="background:var(--fail)"></i>Failure</span>
      </div>
      <div id="timeline" class="timeline"></div>
    </section>
    <section class="grid">
      <div class="panel">
        <h2>Details</h2>
        <div id="detail" class="subtle">Select a span or marker.</div>
      </div>
      <div class="panel">
        <h2>Diagnostics</h2>
        <div id="findings"></div>
      </div>
      <div class="panel">
        <h2>Top Spans</h2>
        <div id="top-spans"></div>
      </div>
    </section>
  </main>
  <script>
    window.__TRACE_DATA__ = __DATA__;
  </script>
  <script>
    const data = window.__TRACE_DATA__;
    const summary = data.summary || {};
    const spans = data.spans || [];
    const events = data.events || [];
    const findings = data.findings || [];
    let selectedKey = "";
    let searchText = "";
    let agentFilter = "all";
    let categoryFilter = "all";
    const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
    const fmt = value => value == null ? "n/a" : Number(value).toLocaleString(undefined, {maximumFractionDigits: 2});
    const fmtPct = value => value == null ? "n/a" : `${(Number(value) * 100).toFixed(1)}%`;
    document.getElementById("meta").innerHTML = `${fmt(summary.event_count)} events · ${fmt(summary.request_count)} LLM requests · ${fmt(summary.agent_count)} agents`;
    renderKpis();
    initControls();
    renderTimeline();
    renderFindings();
    renderTopSpans();

    function initControls() {
      const agents = [...new Set([
        ...spans.map(span => span.agent_id || "global"),
        ...events.map(event => event.agent_id || "global")
      ])].sort();
      document.getElementById("agent-filter").innerHTML =
        `<option value="all">All agents</option>` + agents.map(agent => `<option value="${esc(agent)}">${esc(agent)}</option>`).join("");
      document.getElementById("search").addEventListener("input", event => {
        searchText = event.target.value.toLowerCase();
        renderTimeline();
      });
      document.getElementById("agent-filter").addEventListener("change", event => {
        agentFilter = event.target.value;
        renderTimeline();
      });
      document.getElementById("category-filter").addEventListener("change", event => {
        categoryFilter = event.target.value;
        renderTimeline();
      });
    }

    function renderKpis() {
      const items = [
        ["Cache hit", fmtPct(summary.cache_hit_rate)],
        ["Requests", fmt(summary.request_count)],
        ["Prompt tokens", fmt(summary.prompt_tokens || summary.prompt_token_estimate_sum)],
        ["Cached tokens", fmt(summary.cached_tokens)],
        ["LLM p95", `${fmt(summary.llm_latency_ms?.p95)} ms`],
        ["Tool p95", `${fmt(summary.tool_latency_ms?.p95)} ms`],
      ];
      document.getElementById("kpis").innerHTML = items.map(([label, value]) =>
        `<div class="panel kpi"><div class="label">${esc(label)}</div><div class="value">${esc(value)}</div></div>`
      ).join("");
    }

    function renderTimeline() {
      const root = document.getElementById("timeline");
      const indexedSpans = spans.map((span, index) => ({...span, _index: index})).filter(matchesFilters);
      const indexedEvents = events.map((event, index) => ({...event, _index: index})).filter(matchesFilters);
      if (!indexedSpans.length && !indexedEvents.length) {
        root.innerHTML = `<div class="subtle" style="padding:14px">No timeline spans recorded.</div>`;
        return;
      }
      const times = [
        ...indexedSpans.flatMap(span => [Number(span.started_at), Number(span.ended_at)]),
        ...indexedEvents.map(event => Number(event.timestamp))
      ].filter(Number.isFinite);
      const start = Math.min(...times);
      const end = Math.max(...times);
      const width = 1200;
      const duration = Math.max(0.001, end - start);
      const byAgent = new Map();
      for (const span of indexedSpans) {
        const agent = span.agent_id || "global";
        if (!byAgent.has(agent)) byAgent.set(agent, {spans: [], events: []});
        byAgent.get(agent).spans.push(span);
      }
      for (const event of indexedEvents) {
        const agent = event.agent_id || "global";
        if (!byAgent.has(agent)) byAgent.set(agent, {spans: [], events: []});
        byAgent.get(agent).events.push(event);
      }
      const axisTicks = [0, .25, .5, .75, 1].map(p =>
        `<span class="axis-label" style="left:${190 + p * width}px">${(p * duration).toFixed(1)}s</span>`
      ).join("");
      const lanes = [...byAgent.entries()].sort((a, b) => a[0].localeCompare(b[0])).map(([agent, row]) => {
        const spanHtml = row.spans.map(span => {
          const left = (Number(span.started_at) - start) / duration * width;
          const w = Math.max(3, (Number(span.ended_at) - Number(span.started_at)) / duration * width);
          const category = span.severity === "error" ? "error" : span.category;
          const label = span.category === "tool" ? (span.end_payload?.tool_name || span.start_payload?.tool_name || "tool") : (span.end_payload?.model || span.name);
          const key = `span:${span._index}`;
          const selected = selectedKey === key ? " selected" : "";
          return `<div class="span ${esc(category)}${selected}" style="left:${left}px;width:${w}px" title="${esc(span.name)} ${fmt(span.duration_ms)}ms" onclick="showDetail('${key}')">${esc(label)}</div>`;
        }).join("");
        const eventHtml = row.events.filter(ev => ev.category !== "runtime").slice(0, 300).map(ev => {
          const left = (Number(ev.timestamp) - start) / duration * width;
          const key = `event:${ev._index}`;
          return `<div class="marker ${esc(ev.category)}" style="left:${left}px" title="${esc(ev.name)}" onclick="showDetail('${key}')"></div>`;
        }).join("");
        return `<div class="lane"><div class="lane-name" title="${esc(agent)}">${esc(agent)}</div><div class="lane-track" style="width:${width}px">${spanHtml}${eventHtml}</div></div>`;
      }).join("");
      root.innerHTML = `<div class="axis" style="width:${width + 190}px">${axisTicks}</div>${lanes}`;
    }

    function matchesFilters(item) {
      const agent = item.agent_id || "global";
      const category = item.category || "";
      if (agentFilter !== "all" && agent !== agentFilter) return false;
      if (categoryFilter !== "all" && category !== categoryFilter) return false;
      if (!searchText) return true;
      const haystack = JSON.stringify(item).toLowerCase();
      return haystack.includes(searchText);
    }

    window.showDetail = function(key) {
      selectedKey = key;
      const [kind, rawIndex] = key.split(":");
      const item = kind === "span" ? spans[Number(rawIndex)] : events[Number(rawIndex)];
      if (!item) return;
      document.getElementById("detail").innerHTML =
        `<p><code>${esc(item.name || item.category)}</code></p>` +
        `<p class="subtle">${esc(item.agent_id || "global")} · ${esc(item.request_id || "")}</p>` +
        `<pre>${esc(JSON.stringify(item, null, 2))}</pre>`;
      renderTimeline();
    }

    function renderFindings() {
      const root = document.getElementById("findings");
      if (!findings.length) {
        root.innerHTML = `<div class="subtle">No issues detected.</div>`;
        return;
      }
      root.innerHTML = findings.map(item =>
        `<p><code>${esc(item.id)}</code> <strong>${esc(item.severity)}</strong><br>${esc(item.message)}<br><span class="subtle">${esc(item.recommendation)}</span></p>`
      ).join("");
    }

    function renderTopSpans() {
      const rows = [...spans].sort((a, b) => Number(b.duration_ms || 0) - Number(a.duration_ms || 0)).slice(0, 12);
      if (!rows.length) {
        document.getElementById("top-spans").innerHTML = `<div class="subtle">No spans.</div>`;
        return;
      }
      document.getElementById("top-spans").innerHTML = `<table><thead><tr><th>agent</th><th>kind</th><th>duration</th><th>detail</th></tr></thead><tbody>` +
        rows.map(row => `<tr><td><code>${esc(row.agent_id || "global")}</code></td><td>${esc(row.category)}</td><td>${fmt(row.duration_ms)} ms</td><td>${esc(row.end_payload?.tool_name || row.end_payload?.model || row.name)}</td></tr>`).join("") +
        `</tbody></table>`;
    }
  </script>
</body>
</html>"""
    return template.replace("__DATA__", payload)


def _json_for_script(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
