// Reality or Illusion: live demo front end.
// Uploads two photos (or picks an example), then listens to the server's event stream and renders each
// pipeline step as it arrives. User-provided text is always inserted with textContent; only the server's
// own step summaries (fixed strings with <b>/<i> markup and numbers) are inserted as HTML.

const STAGES = [
  ["inputs", "Inputs"], ["align", "Align"], ["valid", "Comparable area"], ["colour", "Colours"],
  ["parallax", "Parallax"], ["refs", "Extra references"], ["score", "Change score"], ["blobs", "Blob checks"],
  ["verdict", "Verdict"],
];

const files = { reference: null, query: null };
const $ = (sel) => document.querySelector(sel);

function el(tag, attrs = {}, text) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

// ------------------------------------------------------------------ inputs

function setupDrop(zone) {
  const field = zone.dataset.field;
  const input = zone.querySelector("input");
  const preview = zone.querySelector("img");
  const show = (file) => {
    if (!file || !file.type.startsWith("image/")) return showInputError("Please choose an image file.");
    files[field] = file;
    preview.src = URL.createObjectURL(file);
    preview.hidden = false;
    zone.querySelector(".drop-hint").textContent = file.name;
    showInputError("");
    $("#analyze").disabled = !(files.reference && files.query);
  };
  input.addEventListener("change", () => show(input.files[0]));
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("over");
    show(e.dataTransfer.files[0]);
  });
}

function showInputError(message) {
  const box = $("#input-error");
  box.textContent = message;
  box.hidden = !message;
}

async function loadExamples() {
  const list = await (await fetch("/api/examples")).json();
  const box = $("#examples");
  for (const ex of list) {
    const card = el("button", { class: "example", type: "button" });
    const thumbs = el("div", { class: "thumbs" });
    thumbs.append(el("img", { src: `/api/examples/${ex.id}/reference.jpg`, alt: "original" }),
                  el("img", { src: `/api/examples/${ex.id}/query.jpg`, alt: "query" }));
    const text = el("div", { class: "text" });
    text.append(el("div", { class: "title" }, ex.title), el("div", { class: "desc" }, ex.description),
                el("div", { class: "expect" }, `Expected: ${ex.expected}`));
    card.append(thumbs, text);
    card.addEventListener("click", () => startAnalysis(`/api/examples/${ex.id}/analyze`, null));
    box.append(card);
  }
}

async function loadStatus() {
  const pill = $("#pool-status");
  try {
    const s = await (await fetch("/api/status")).json();
    pill.textContent = s.extra_references ? `extra references: ${s.k} per query` : "extra references: off";
  } catch {
    pill.textContent = "server unreachable";
  }
}

// ------------------------------------------------------------------ running an analysis

async function startAnalysis(url, body) {
  showInputError("");
  resetRun();
  setControls(false);
  let job;
  try {
    const res = await fetch(url, { method: "POST", body });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "The server rejected the request.");
    job = data.job;
  } catch (err) {
    showInputError(err.message);
    $("#run").hidden = true;
    setControls(true);
    return;
  }
  listen(job);
}

function resetRun() {
  $("#run").hidden = false;
  $("#steps").replaceChildren();
  $("#verdict").hidden = true;
  const stepper = $("#stepper");
  stepper.replaceChildren(...STAGES.map(([key, label]) => el("li", { "data-key": key }, label)));
  markRunning("inputs");
  $("#run-status").textContent = "Uploading...";
  $("#run").scrollIntoView({ behavior: "smooth", block: "start" });
}

function setControls(enabled) {
  $("#analyze").disabled = !enabled || !(files.reference && files.query);
  document.querySelectorAll(".example").forEach((b) => { b.disabled = !enabled; });
}

function markRunning(key) {
  const item = document.querySelector(`#stepper li[data-key="${key}"]`);
  if (item) item.className = "running";
}

function markDone(key, level) {
  const item = document.querySelector(`#stepper li[data-key="${key}"]`);
  if (item) item.className = level === "warn" ? "warn" : "done";
  const idx = STAGES.findIndex(([k]) => k === key);
  if (idx >= 0 && idx + 1 < STAGES.length) markRunning(STAGES[idx + 1][0]);
}

function listen(job) {
  const source = new EventSource(`/api/stream/${job}`);
  source.onmessage = (msg) => {
    const event = JSON.parse(msg.data);
    if (event.type === "status") $("#run-status").textContent = event.message;
    if (event.type === "step") {
      renderStep(event.step);
      markDone(event.step.key, event.step.level);
      $("#run-status").textContent = event.step.key === "verdict" ? "" : "Working...";
    }
    if (event.type === "error") {
      $("#run-status").textContent = event.message;
      $("#run-status").className = "error";
    }
    if (event.type === "done" || event.type === "error") {
      source.close();
      setControls(true);
    }
  };
  source.onerror = () => {
    source.close();
    setControls(true);
    if ($("#verdict").hidden) $("#run-status").textContent = "Connection to the server was lost.";
  };
}

// ------------------------------------------------------------------ rendering

function renderStep(step) {
  const card = el("section", { class: `card step ${step.level === "warn" ? "warn" : ""}` });
  card.append(el("h2", {}, step.title));
  const summary = el("p", { class: "summary" });
  summary.innerHTML = step.summary;           // server-authored text with <b>/<i> only
  card.append(summary);
  if (step.facts.length) {
    const facts = el("div", { class: "facts" });
    for (const [k, v] of step.facts) {
      const chip = el("span", { class: "fact" });
      chip.append(`${k}: `, el("b", {}, v));
      facts.append(chip);
    }
    card.append(facts);
  }
  if (step.images.length) {
    const grid = el("div", { class: "images" });
    for (const [caption, uri] of step.images) {
      const fig = el("figure");
      const img = el("img", { src: uri, alt: caption, loading: "lazy" });
      img.addEventListener("click", () => openLightbox(uri, caption));
      fig.append(img, el("figcaption", {}, caption));
      grid.append(fig);
    }
    card.append(grid);
  }
  if (step.table && step.table.rows.length) card.append(renderTable(step.table));
  $("#steps").append(card);
  if (step.key === "verdict") renderVerdict(step.extra);
}

function renderTable(table) {
  const t = el("table", { class: "blobs" });
  const head = el("tr");
  table.columns.forEach((c) => head.append(el("th", {}, c)));
  t.append(head);
  for (const row of table.rows) {
    const tr = el("tr");
    row.forEach((cell, i) => {
      const td = el("td", {}, cell);
      if (i === row.length - 1) td.className = cell === "kept" ? "kept" : "rejected";
      tr.append(td);
    });
    t.append(tr);
  }
  return t;
}

function renderVerdict(v) {
  const box = $("#verdict");
  box.className = `verdict ${v.has_change ? "change" : "nochange"}`;
  box.replaceChildren();
  const left = el("div");
  left.append(el("div", { class: "big" }, v.has_change ? "REAL CHANGE DETECTED" : "NO REAL CHANGE"),
              el("div", { class: "sub" }, v.has_change
                ? `${v.regions} changed region(s); score ${v.score.toLocaleString()} (threshold ${v.threshold.toLocaleString()})`
                : `Every difference was explained as an illusion (score ${v.score.toLocaleString()}, threshold ${v.threshold.toLocaleString()}).`));
  box.append(left);
  if (v.correct !== undefined) {
    box.append(el("span", { class: "key" }, v.correct ? "answer key: correct" : "answer key: wrong"));
  }
  const link = el("a", { class: "download", href: v.mask_png, download: "change_mask.png" }, "Download change mask");
  box.append(link);
  box.hidden = false;
  box.scrollIntoView({ behavior: "smooth", block: "start" });
}

function openLightbox(uri, caption) {
  const box = $("#lightbox");
  box.querySelector("img").src = uri;
  box.querySelector("p").textContent = caption;
  box.hidden = false;
}

// ------------------------------------------------------------------ start-up

document.querySelectorAll(".drop").forEach(setupDrop);
$("#analyze").addEventListener("click", () => {
  const body = new FormData();
  body.append("reference", files.reference);
  body.append("query", files.query);
  startAnalysis("/api/analyze", body);
});
$("#lightbox").addEventListener("click", () => { $("#lightbox").hidden = true; });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#lightbox").hidden = true; });
loadStatus();
loadExamples();
