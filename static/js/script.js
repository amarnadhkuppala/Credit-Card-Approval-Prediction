/**
 * script.js — CreditScope front-end
 *
 * Sections:
 *   1. Constants & state
 *   2. API helpers
 *   3. Step wizard
 *   4. Form utilities
 *   5. Result rendering
 *   6. History table
 *   7. Model stats (metrics, feature bars, confusion matrix)
 *   8. Bootstrap / event wiring
 */

"use strict";

// ─────────────────────────────────────────────
// 1. Constants & state
// ─────────────────────────────────────────────

const GENDER_LABELS = { M: "Male", F: "Female" };

/** Maps select element IDs → feature_meta.json categorical_options keys */
const SELECT_MAP = {
  gender:        "CODE_GENDER",
  family_status: "NAME_FAMILY_STATUS",
  income_type:   "NAME_INCOME_TYPE",
  occupation:    "OCCUPATION_TYPE",
  education:     "NAME_EDUCATION_TYPE",
  housing_type:  "NAME_HOUSING_TYPE",
};

/** All submissions kept in JS so we can re-render without a fetch */
let submissionsCache = [];

/** Currently shown step (1-indexed) */
let currentStep = 1;
const TOTAL_STEPS = 3;


// ─────────────────────────────────────────────
// 2. API helpers
// ─────────────────────────────────────────────

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  const text = await res.text();

  let json;
  try { json = JSON.parse(text); } catch {
    throw new Error(`Non-JSON response from ${url}: ${text.slice(0, 120)}`);
  }

  if (!res.ok) {
    throw new Error(json.error || json.message || `HTTP ${res.status}`);
  }
  return json;
}


// ─────────────────────────────────────────────
// 3. Step wizard
// ─────────────────────────────────────────────

function showStep(n) {
  currentStep = Math.max(1, Math.min(n, TOTAL_STEPS));

  // Show / hide step panels
  for (let i = 1; i <= TOTAL_STEPS; i++) {
    document.getElementById(`step-${i}`).classList.toggle("hidden", i !== currentStep);
  }

  // Update step button states
  document.querySelectorAll(".step").forEach(btn => {
    const s = Number(btn.dataset.step);
    btn.classList.remove("active", "done");
    btn.setAttribute("aria-pressed", s === currentStep ? "true" : "false");
    if (s === currentStep) btn.classList.add("active");
    else if (s < currentStep)  btn.classList.add("done");
  });
}

function wireStepButtons() {
  document.querySelectorAll(".btn-next").forEach(btn => {
    btn.addEventListener("click", () => showStep(Number(btn.dataset.next)));
  });
  document.querySelectorAll(".btn-back").forEach(btn => {
    btn.addEventListener("click", () => showStep(Number(btn.dataset.back)));
  });

  // Clicking a step indicator navigates directly (only allow going back / to done steps)
  document.querySelectorAll(".step").forEach(btn => {
    btn.addEventListener("click", () => {
      const target = Number(btn.dataset.step);
      if (target < currentStep) showStep(target);
    });
  });
}


// ─────────────────────────────────────────────
// 4. Form utilities
// ─────────────────────────────────────────────

function populateSelects(categoricalOptions) {
  for (const [fieldId, optionKey] of Object.entries(SELECT_MAP)) {
    const sel = document.getElementById(fieldId);
    if (!sel) continue;
    const values = categoricalOptions[optionKey] || [];
    sel.innerHTML = "";

    if (!values.length) {
      sel.innerHTML = '<option value="" disabled selected>No options</option>';
      continue;
    }

    values.forEach(val => {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = fieldId === "gender" ? (GENDER_LABELS[val] || val) : val;
      sel.appendChild(opt);
    });
  }
}

function collectPayload() {
  const g = id => document.getElementById(id);
  return {
    gender:         g("gender").value,
    age:            g("age").value,
    family_status:  g("family_status").value,
    children:       g("children").value,
    family_members: g("family_members").value,
    income_type:    g("income_type").value,
    occupation:     g("occupation").value,
    income:         g("income").value,
    years_employed: g("years_employed").value,
    education:      g("education").value,
    housing_type:   g("housing_type").value,
    own_car:        g("own_car").value,
    own_realty:     g("own_realty").value,
    work_phone:     g("work_phone").checked ? 1 : 0,
    phone:          g("phone").checked     ? 1 : 0,
    email:          g("email").checked     ? 1 : 0,
  };
}

function fillFormFromPayload(payload) {
  const g = id => document.getElementById(id);
  g("gender").value         = payload.gender;
  g("age").value            = payload.age;
  g("family_status").value  = payload.family_status;
  g("children").value       = payload.children;
  g("family_members").value = payload.family_members;
  g("income_type").value    = payload.income_type;
  g("occupation").value     = payload.occupation;
  g("income").value         = payload.income;
  g("years_employed").value = payload.years_employed;
  g("education").value      = payload.education;
  g("housing_type").value   = payload.housing_type;
  g("own_car").value        = payload.own_car;
  g("own_realty").value     = payload.own_realty;
  g("work_phone").checked   = Boolean(Number(payload.work_phone));
  g("phone").checked        = Boolean(Number(payload.phone));
  g("email").checked        = Boolean(Number(payload.email));

  // Jump to step 1 so the user can review / edit
  showStep(1);
}


// ─────────────────────────────────────────────
// 5. Result rendering
// ─────────────────────────────────────────────

const ICONS = {
  approved: "✓",
  rejected: "✕",
  idle:     "◌",
};

function renderResult(data) {
  const approved   = data.prediction === 1;
  const pct        = (data.probability_approved * 100).toFixed(1);
  const card       = document.getElementById("resultCard");
  const icon       = document.getElementById("resultIcon");
  const verdict    = document.getElementById("resultVerdict");
  const band       = document.getElementById("resultBand");
  const pctEl      = document.getElementById("resultPct");
  const gaugeFill  = document.getElementById("gaugeFill");

  // State class
  card.classList.remove("state-approved", "state-rejected");
  card.classList.add(approved ? "state-approved" : "state-rejected");

  icon.textContent    = approved ? ICONS.approved : ICONS.rejected;
  verdict.textContent = data.label;
  band.textContent    = data.confidence_band;
  pctEl.textContent   = pct + "%";

  // Animate gauge — small delay so CSS transition fires after paint
  requestAnimationFrame(() => {
    gaugeFill.style.width = pct + "%";
  });

  // Scroll result into view on mobile
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function resetResult() {
  const card = document.getElementById("resultCard");
  card.classList.remove("state-approved", "state-rejected");
  document.getElementById("resultIcon").textContent    = "";
  document.getElementById("resultVerdict").textContent = "—";
  document.getElementById("resultBand").textContent    = "Submit an application to see a result";
  document.getElementById("resultPct").textContent     = "—";
  document.getElementById("gaugeFill").style.width     = "0%";
}


// ─────────────────────────────────────────────
// 6. History table
// ─────────────────────────────────────────────

function renderHistory(submissions) {
  submissionsCache = submissions;

  const body     = document.getElementById("historyBody");
  const approved = submissions.filter(s => s.prediction === 1).length;
  const rejected = submissions.length - approved;

  document.getElementById("approvedCount").textContent  = `${approved} approved`;
  document.getElementById("rejectedCount").textContent  = `${rejected} rejected`;
  document.getElementById("totalSubmissions").textContent = `${submissions.length} total`;

  if (!submissions.length) {
    body.innerHTML = `<tr><td colspan="7" class="empty-row">No submissions yet — run an estimate above.</td></tr>`;
    return;
  }

  body.innerHTML = "";
  submissions.forEach((sub, idx) => {
    const approvedClass = sub.prediction === 1 ? "approved" : "rejected";
    const pct = (sub.probability_approved * 100).toFixed(1) + "%";
    const time = new Date(sub.timestamp).toLocaleString(undefined, {
      month: "short", day: "numeric",
      hour: "2-digit", minute: "2-digit",
    });

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${time}</td>
      <td>${GENDER_LABELS[sub.payload.gender] || sub.payload.gender} · ${sub.payload.income_type}</td>
      <td>₹${Number(sub.payload.income).toLocaleString()}</td>
      <td>${sub.payload.age} yrs</td>
      <td><span class="outcome-badge ${approvedClass}">${sub.label}</span></td>
      <td><span class="score-mono">${pct}</span></td>
      <td><button class="load-row-btn" data-idx="${idx}" type="button" aria-label="Load application ${idx + 1}">Load</button></td>
    `;
    body.appendChild(tr);
  });

  // Wire load buttons
  body.querySelectorAll(".load-row-btn").forEach(btn => {
    btn.addEventListener("click", e => {
      const sub = submissionsCache[Number(e.currentTarget.dataset.idx)];
      fillFormFromPayload(sub.payload);
      renderResult(sub);

      // Scroll sidebar into view
      document.getElementById("form-panel").scrollIntoView({ behavior: "smooth" });
    });
  });
}

async function fetchAndRenderHistory() {
  try {
    const data = await apiFetch("/api/submissions");
    renderHistory(data.submissions || []);
  } catch (err) {
    console.warn("Could not load history:", err.message);
    renderHistory([]);
  }
}


// ─────────────────────────────────────────────
// 7. Model stats
// ─────────────────────────────────────────────

function pct(x) {
  return (x * 100).toFixed(1) + "%";
}

function renderMetrics(metrics) {
  document.getElementById("mAccuracy").textContent  = pct(metrics.accuracy);
  document.getElementById("mPrecision").textContent = pct(metrics.precision);
  document.getElementById("mRecall").textContent    = pct(metrics.recall);
  document.getElementById("mF1").textContent        = pct(metrics.f1_score);
  document.getElementById("mAuc").textContent       = metrics.roc_auc.toFixed(3);
  document.getElementById("nAlgo").textContent      = metrics.model_type;
  document.getElementById("nTrain").textContent     = metrics.n_train.toLocaleString();
  document.getElementById("nTest").textContent      = metrics.n_test.toLocaleString();
  document.getElementById("modelType").textContent  = metrics.model_type;

  // Confusion matrix: [[TN, FP], [FN, TP]]
  if (metrics.confusion_matrix) {
    const [[tn, fp], [fn, tp]] = metrics.confusion_matrix;
    document.getElementById("cmTN").textContent = tn.toLocaleString();
    document.getElementById("cmFP").textContent = fp.toLocaleString();
    document.getElementById("cmFN").textContent = fn.toLocaleString();
    document.getElementById("cmTP").textContent = tp.toLocaleString();
  }
}

function prettyFeatureName(raw) {
  return raw
    .replace(/^(num__|cat__)/, "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, c => c.toUpperCase());
}

function renderFeatureBars(features) {
  const container = document.getElementById("featureBars");
  container.innerHTML = "";
  if (!features.length) return;

  const max = Math.max(...features.map(f => f.importance));

  features.slice(0, 8).forEach(f => {
    const widthPct = ((f.importance / max) * 100).toFixed(1);
    const row = document.createElement("div");
    row.className = "feature-row";
    row.innerHTML = `
      <span class="feature-name" title="${prettyFeatureName(f.feature)}">${prettyFeatureName(f.feature)}</span>
      <span class="feature-track"><span class="feature-bar" style="width:0%"></span></span>
      <span class="feature-score">${f.importance.toFixed(3)}</span>
    `;
    container.appendChild(row);

    // Animate bar width after insertion
    requestAnimationFrame(() => {
      row.querySelector(".feature-bar").style.width = widthPct + "%";
    });
  });
}

async function loadMeta() {
  try {
    const data = await apiFetch("/api/meta");
    populateSelects(data.form_options?.categorical_options || {});
    renderMetrics(data.metrics);
    renderFeatureBars(data.metrics.top_features || []);
  } catch (err) {
    console.error("Failed to load meta:", err.message);
    // Populate selects with empty so form is still usable
    populateSelects({});
    document.getElementById("resultBand").textContent =
      "Could not load model metadata — check server logs.";
  }
}


// ─────────────────────────────────────────────
// 8. Bootstrap / event wiring
// ─────────────────────────────────────────────

function setSubmitLoading(loading) {
  const btn     = document.getElementById("submitBtn");
  const label   = document.getElementById("submitLabel");
  const spinner = document.getElementById("submitSpinner");

  btn.disabled          = loading;
  label.textContent     = loading ? "Estimating…" : "Get Estimate";
  spinner.classList.toggle("hidden", !loading);
}

async function handleSubmit(e) {
  e.preventDefault();
  setSubmitLoading(true);
  resetResult();

  try {
    const result = await apiFetch("/api/predict", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify(collectPayload()),
    });

    renderResult(result);
    await fetchAndRenderHistory();

    // Scroll to result on mobile
    document.getElementById("result-section").scrollIntoView({ behavior: "smooth", block: "start" });

  } catch (err) {
    document.getElementById("resultBand").textContent = "Error: " + err.message;
  } finally {
    setSubmitLoading(false);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  // Initial data load
  loadMeta();
  fetchAndRenderHistory();

  // Step wizard
  showStep(1);
  wireStepButtons();

  // Form submission
  document.getElementById("predictForm").addEventListener("submit", handleSubmit);
});
