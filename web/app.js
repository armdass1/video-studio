// Builds each feature's form from /api/features and polls /api/jobs for progress.
const $ = (id) => document.getElementById(id);
let features = [], current = null, poll = null;

function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") n.textContent = v; else if (v !== undefined && v !== null && v !== false) n.setAttribute(k, v);
  }
  kids.flat().forEach((k) => k && n.append(k));
  return n;
}

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Something went wrong, please try again.");
  return data;
}

function field(p) {
  const id = `f-${p.name}`;
  const help = p.help ? el("small", { text: p.help }) : null;
  let input;
  if (p.type === "textarea") input = el("textarea", { id, name: p.name, required: p.required }, p.default ?? "");
  else if (p.type === "select") {
    input = el("select", { id, name: p.name });
    for (const o of p.options) {
      const v = typeof o === "object" ? o.value : o, l = typeof o === "object" ? o.label : String(o);
      input.append(el("option", { value: v, selected: String(v) === String(p.default) ? "selected" : null, text: l }));
    }
  } else if (p.type === "checkbox") {
    input = el("input", { id, name: p.name, type: "checkbox", checked: p.default ? "checked" : null });
    return el("label", { class: "check", for: id }, input, p.label);
  } else if (p.type === "file") {
    input = el("input", { id, name: p.name, type: "file", accept: "video/*,audio/*" });
  } else {
    input = el("input", { id, name: p.name, type: p.type === "number" ? "number" : p.type === "url" ? "url" : "text",
      value: p.default ?? "", min: p.min, max: p.max, step: p.step ?? (p.type === "number" ? "any" : null), required: p.required });
  }
  return el("label", { for: id }, p.label + (p.required ? " *" : ""), help, input);
}

function select(f) {
  current = f;
  document.querySelectorAll("#tabs button").forEach((b) => b.setAttribute("aria-selected", b.dataset.id === f.id));
  $("feature-name").textContent = f.name;
  $("feature-desc").textContent = f.description;
  $("form-error").textContent = "";
  const form = $("form");
  form.replaceChildren(...f.params.map(field), el("button", { class: "primary", type: "submit", text: "Make it" }));
  $("estimate").textContent = "";
  updateEstimate();
}

let estTimer = null;
function formValues() {
  const params = {};
  for (const p of current.params) {
    const input = $(`f-${p.name}`);
    if (!input || p.type === "file") continue;
    params[p.name] = p.type === "checkbox" ? input.checked : input.value;
  }
  return params;
}
function updateEstimate() {
  clearTimeout(estTimer);
  estTimer = setTimeout(async () => {
    try {
      const r = await api("/api/estimate", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ feature: current.id, params: formValues() }) });
      $("estimate").textContent = r.text ? `Estimated cost: ${r.text}` : "";
    } catch { $("estimate").textContent = ""; }
  }, 250);
}

async function submit(ev) {
  ev.preventDefault();
  const btn = ev.target.querySelector("button[type=submit]");
  $("form-error").textContent = "";
  btn.disabled = true;
  try {
    const params = {};
    for (const p of current.params) {
      const input = $(`f-${p.name}`);
      if (p.type === "checkbox") params[p.name] = input.checked;
      else if (p.type === "file") {
        if (!input.files.length) continue;
        btn.textContent = "Uploading…";
        const fd = new FormData(); fd.append("file", input.files[0]);
        params[p.name] = (await api("/api/upload", { method: "POST", body: fd })).upload_id;
      } else params[p.name] = input.value;
    }
    btn.textContent = "Starting…";
    await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ feature: current.id, params }) });
    refresh();
  } catch (e) { $("form-error").textContent = e.message; }
  finally { btn.disabled = false; btn.textContent = "Make it"; }
}

function output(o) {
  const url = `/media/${o.path.split("/").map(encodeURIComponent).join("/")}`;
  const media = o.kind === "video" ? el("video", { src: url, controls: "", preload: "metadata", playsinline: "" })
    : o.kind === "image" ? el("img", { src: url, alt: o.label || "" }) : null;
  return el("figure", {}, media, el("figcaption", {}, (o.label || "") + " ", el("a", { href: url, download: "", text: "Download" })));
}

function renderJobs(list) {
  $("empty").hidden = list.length > 0;
  const names = Object.fromEntries(features.map((f) => [f.id, f.name]));
  $("jobs").replaceChildren(...list.map((j) => el("li", { class: "job" },
    el("header", {}, el("strong", { text: `${names[j.feature] || j.feature}: ${j.params.idea || j.params.url || j.params.title || ""}`.slice(0, 90) }),
      el("span", { class: `status-${j.status}`, text: j.status })),
    j.status === "running" || j.status === "queued"
      ? el("div", {}, el("progress", { max: "1", value: j.progress, "aria-label": "Progress" }), el("small", { text: j.message || "" })) : null,
    j.status === "failed" ? el("p", { class: "error", text: j.error }) : null,
    j.outputs.length ? el("div", { class: "outputs" }, j.outputs.map(output)) : null)));
  const busy = list.some((j) => j.status === "running" || j.status === "queued");
  clearTimeout(poll);
  poll = setTimeout(refresh, busy ? 2000 : 10000);
}

async function refresh() {
  try { renderJobs(await api("/api/jobs")); } catch { poll = setTimeout(refresh, 5000); }
}

(async function init() {
  const data = await api("/api/features");
  features = data.features;
  const on = Object.entries(data.ai).filter(([, v]) => v).map(([k]) => k);
  $("ai-status").textContent = on.length ? `AI services on: ${on.join(", ")}. Others use free local mode.`
    : "Free mode only (no AI key set). Add OPENROUTER_API_KEY to .env for AI video and scripts.";
  $("tabs").replaceChildren(...features.map((f) => el("button", { type: "button", role: "tab", "data-id": f.id, text: f.name,
    onclick: null })));
  document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => select(features.find((f) => f.id === b.dataset.id))));
  $("form").addEventListener("submit", submit);
  $("form").addEventListener("input", updateEstimate);
  $("form").addEventListener("change", updateEstimate);
  if (features.length) select(features[0]);
  refresh();
})();
