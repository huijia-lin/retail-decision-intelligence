"use strict";

const results = document.querySelector("#result");
const question = document.querySelector("#question");
const send = document.querySelector("#send");
const nav = document.querySelector("#presets");
let aiEnabled = false;
let activeRequest;
const numberFormat = new Intl.NumberFormat("en", { maximumFractionDigits: 0 });
const moneyFormat = new Intl.NumberFormat("en", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const percentFormat = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 2 });
const counts = new Set(["budget_pct", "orders", "returned_units_delta", "over_return_lines_delta", "total_groups"]);

function node(tag, content, className) {
  const element = document.createElement(tag);
  if (content !== undefined) element.textContent = content;
  if (className) element.className = className;
  return element;
}

async function json(url, options) {
  const response = await fetch(url, options);
  if (!response.ok && !response.headers.get("content-type")?.includes("application/json")) {
    throw new Error("The request could not be completed.");
  }
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "The request could not be completed.");
  return payload;
}

function formatted(value, metric) {
  if (value === null || value === undefined) return "—";
  if (counts.has(metric)) return numberFormat.format(Number(value));
  if (metric === "gross_margin") return percentFormat.format(Number(value));
  if (typeof value === "number" || /^-?\d+(\.\d+)?$/.test(value)) return moneyFormat.format(Number(value));
  return String(value);
}

function metrics(values, columns) {
  const grid = node("div", undefined, "metrics");
  Object.entries(columns).forEach(([key, label]) => {
    const metric = node("div", undefined, "metric");
    metric.append(node("span", label), node("b", formatted(values[key], key)));
    grid.append(metric);
  });
  return grid;
}

function dataTable(evidence) {
  const ranked = evidence.tool === "compare_segments";
  const scale = ranked ? Math.max(...evidence.rows.map(row => Math.abs(Number(row.value)))) || 1 : 1;
  const wrapper = node("div", undefined, "table-scroll");
  wrapper.tabIndex = 0;
  wrapper.setAttribute("aria-label", "Query result table");
  const table = node("table");
  const head = node("thead");
  const headers = node("tr");
  Object.entries(evidence.columns).forEach(([key, label]) => {
    const alignment = key === "value" || key.includes("delta") || key.startsWith("refund") ? "value" : undefined;
    const header = node("th", label, alignment);
    header.scope = "col";
    headers.append(header);
  });
  if (ranked) {
    const barHeader = node("th", "Relative value", "bar-cell");
    barHeader.scope = "col";
    headers.append(barHeader);
  }
  head.append(headers);
  table.append(head);
  const body = node("tbody");
  evidence.rows.forEach(row => {
    const tr = node("tr");
    Object.keys(evidence.columns).forEach((key, index) => {
      const metric = key === "value" ? evidence.metric : key;
      const cell = node(index ? "td" : "th", formatted(row[key], metric));
      if (!index) cell.scope = "row";
      if (key === "value" || key.includes("delta") || key.startsWith("refund")) cell.className = "value";
      tr.append(cell);
    });
    if (ranked) {
      const td = node("td", undefined, "bar-cell");
      const track = node("span", undefined, "track");
      const bar = node("i");
      bar.style.width = (Math.abs(Number(row.value)) / scale * 100) + "%";
      track.setAttribute("aria-hidden", "true");
      track.append(bar);
      td.append(track);
      tr.append(td);
    }
    body.append(tr);
  });
  table.append(body);
  wrapper.append(table);
  return wrapper;
}

function renderEvidence(evidence) {
  const section = node("section", undefined, "evidence");
  const heading = {
    sales_kpis: "Sales metrics", compare_segments: "Segment ranking", refund_impact: "Refund replay evidence",
    planning_budget: "Weekly purchase simulation evidence",
  }[evidence.tool] || "Query evidence";
  section.append(node("h3", heading));
  const { start, end } = evidence.period;
  const scope = [start + " to " + end, evidence.filters.department, evidence.filters.region].filter(Boolean);
  section.append(node("p", scope.join(" · "), "scope"));
  if (evidence.summary && evidence.tool === "refund_impact") {
    section.append(metrics(evidence.summary, {
      total_groups: "Affected sale-day groups", total_refund_delta: "Change in refunds", total_net_sales_delta: "Change in net sales",
    }));
  }
  if (evidence.rows.length) {
    if (evidence.tool === "sales_kpis") section.append(metrics(evidence.rows[0], evidence.columns));
    else section.append(dataTable(evidence));
  }
  if (evidence.batch_ids?.length) section.append(node("p", "Batches: " + evidence.batch_ids.join(", "), "note"));
  const links = node("div", undefined, "sources");
  if (evidence.tool === "planning_budget") {
    links.append(node("span", "Source files"));
    evidence.sources.forEach(source => {
      const file = node("code", source.file + " · " + source.sha256.slice(0, 12));
      file.title = "SHA-256 " + source.sha256;
      links.append(file);
    });
    section.append(node("p", evidence.sku_count + " SKUs per holdout · Dataset revision " + evidence.revision, "note"));
  } else {
    links.append(node("span", "Source tables"));
    evidence.sources.forEach(source => links.append(node("code", source.table + " · " + source.snapshot + " v" + source.version)));
    section.append(node("p", "Amounts are in source currency units.", "note"));
  }
  section.append(links);
  if (evidence.note) section.append(node("p", evidence.note, "note"));
  return section;
}

function show(payload) {
  const header = node("div", undefined, "response-head");
  header.append(node("h2", "Answer"), node("span", payload.mode === "ai" ? "AI analysis" : "Sample answer", "mode-label"));
  results.replaceChildren(header, node("p", payload.question, "question"), node("p", payload.answer, "answer"));
  payload.evidence.forEach(value => results.append(renderEvidence(value)));
}

function showError(error) {
  results.replaceChildren(node("h2", "Could not answer"), node("p", error.message, "error"));
}

async function ask(payload) {
  activeRequest?.abort();
  const current = new AbortController();
  activeRequest = current;
  results.setAttribute("aria-busy", "true");
  send.disabled = true;
  results.replaceChildren(node("p", "Checking the evidence…", "loading"));
  nav.querySelectorAll("button").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.preset === payload.preset));
  });
  try {
    const result = await json("/api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload), signal: current.signal,
    });
    if (activeRequest === current) show(result);
  } catch (error) {
    if (error.name !== "AbortError" && activeRequest === current) showError(error);
  } finally {
    if (activeRequest === current) {
      results.setAttribute("aria-busy", "false");
      send.disabled = !aiEnabled;
    }
  }
}

document.querySelector("#ask-form").addEventListener("submit", event => {
  event.preventDefault();
  if (aiEnabled && question.value.trim()) ask({ question: question.value });
});

async function start() {
  try {
    const meta = await json("/api/config");
    aiEnabled = meta.ai_enabled;
    if (meta.planning_enabled) {
      document.querySelector("#assistant-scope").textContent = "Explore sales, trace late refunds, and compare weekly purchase policies.";
    }
    question.disabled = send.disabled = !aiEnabled;
    document.querySelector("#mode").textContent = aiEnabled ? "AI connected" : "Local sample mode";
    document.querySelector("#data-period").textContent = meta.start + " to " + meta.end;
    document.querySelector("#question-help").textContent = aiEnabled
      ? "Ask in your own words. Every data answer includes its query evidence."
      : "Choose a sample question. Set OPENAI_API_KEY on the server for free-form questions.";
    meta.presets.forEach(preset => {
      const button = node("button", undefined, "preset");
      button.type = "button";
      button.dataset.preset = preset.id;
      button.setAttribute("aria-pressed", "false");
      const arrow = node("span", "›", "arrow");
      arrow.setAttribute("aria-hidden", "true");
      button.append(node("span", preset.category, "category"), node("span", preset.label, "sample-label"), arrow);
      button.addEventListener("click", () => {
        if (aiEnabled) question.value = preset.question;
        ask({ preset: preset.id });
      });
      nav.append(button);
    });
    ask({ preset: meta.presets.find(preset => preset.id === "segments")?.id || meta.presets[0].id });
  } catch (error) {
    showError(error);
    results.setAttribute("aria-busy", "false");
    send.disabled = true;
  }
}

start();
