const state = {
  runs: [],
  current: null,
  stageIndex: 0,
  pollTimer: null,
};

const els = {
  runList: document.getElementById("run-list"),
  runTitle: document.getElementById("run-title"),
  runSubtitle: document.getElementById("run-subtitle"),
  stageTabs: document.getElementById("stage-tabs"),
  stageView: document.getElementById("stage-view"),
  classSection: document.getElementById("classes-section"),
  classGrid: document.getElementById("class-grid"),
  stepIndicator: document.getElementById("step-indicator"),
  prevStep: document.getElementById("prev-step"),
  nextStep: document.getElementById("next-step"),
  jobStatus: document.getElementById("job-status"),
  runForm: document.getElementById("run-form"),
  runBtn: document.getElementById("run-btn"),
  sampleSelect: document.getElementById("sample-select"),
  categorySelect: document.getElementById("category-select"),
  imageInput: document.getElementById("image-input"),
  disableSam2: document.getElementById("disable-sam2"),
  disableFlorence: document.getElementById("disable-florence"),
  enableOccluders: document.getElementById("enable-occluders"),
  resetBtn: document.getElementById("reset-btn"),
  gpuStatus: document.getElementById("gpu-status"),
  metrics: document.getElementById("metrics"),
  mInitial: document.getElementById("m-initial"),
  mFinal: document.getElementById("m-final"),
  mDelta: document.getElementById("m-delta"),
  mNeck: document.getElementById("m-neck"),
  mImproved: document.getElementById("m-improved"),
  mFg: document.getElementById("m-fg"),
  lightbox: document.getElementById("lightbox"),
  lightboxImg: document.getElementById("lightbox-img"),
  lightboxClose: document.getElementById("lightbox-close"),
};

function fmt(n, digits = 4) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  if (typeof n === "boolean") return n ? "yes" : "no";
  if (typeof n === "number") return n.toFixed(digits);
  return String(n);
}

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.error || `HTTP ${res.status}`);
  }
  return res.json();
}

async function loadRuns() {
  const data = await api("/api/runs");
  state.runs = data.runs || [];
  renderRunList();
  updateJobStatus(data.job);
  if (!state.current && state.runs.length) {
    await openRun(state.runs[0].name);
  }
}

async function loadSamples() {
  const data = await api("/api/samples");
  els.sampleSelect.innerHTML = `<option value="">Or pick sample…</option>`;
  for (const s of data.samples || []) {
    const opt = document.createElement("option");
    opt.value = s.name;
    opt.textContent = s.name;
    els.sampleSelect.appendChild(opt);
  }
}

function renderRunList() {
  els.runList.innerHTML = "";
  if (!state.runs.length) {
    els.runList.innerHTML = `<p style="color:#a89f90;font-size:0.85rem;margin:0">No runs yet.</p>`;
    return;
  }
  for (const run of state.runs) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `run-item${state.current?.name === run.name ? " active" : ""}`;
    const score = run.metrics?.final_leakage_score;
    btn.innerHTML = `<strong>${run.name}</strong><span>leakage ${fmt(score)}</span>`;
    btn.addEventListener("click", () => openRun(run.name));
    els.runList.appendChild(btn);
  }
}

async function openRun(name) {
  const data = await api(`/api/runs/${encodeURIComponent(name)}`);
  state.current = data;
  state.stageIndex = Math.max(
    0,
    data.stages.findIndex((s) => s.available)
  );
  els.runTitle.textContent = data.name;
  els.runSubtitle.textContent =
    "Walk each stage to judge parsing quality, leakage, and refinement accuracy.";
  renderMetrics(data);
  renderStageTabs();
  renderStage();
  renderClasses(data.classes || []);
  renderRunList();
}

function renderMetrics(data) {
  const m = data.metrics || {};
  const d = data.derived || {};
  els.metrics.classList.remove("empty");
  els.mInitial.textContent = fmt(m.initial_leakage_score);
  els.mFinal.textContent = fmt(m.final_leakage_score);

  const delta = d.leakage_delta;
  els.mDelta.textContent = fmt(delta);
  els.mDelta.className = "";
  if (typeof delta === "number") {
    els.mDelta.classList.add(delta > 0 ? "good" : delta < 0 ? "bad" : "");
  }

  els.mImproved.textContent = fmt(m.improved);
  els.mImproved.className = m.improved ? "good" : "warn";

  const neck = m.neck_continuity;
  els.mNeck.textContent = fmt(neck);
  els.mNeck.className = "";
  if (typeof neck === "number") {
    els.mNeck.classList.add(neck >= 0.7 ? "good" : neck >= 0.4 ? "warn" : "bad");
  }

  const fgInit = m.mask_fg_ratio_initial;
  const fgRef = m.mask_fg_ratio_refined;
  if (typeof fgInit === "number" && typeof fgRef === "number") {
    const diff = fgRef - fgInit;
    els.mFg.textContent = `${diff >= 0 ? "+" : ""}${diff.toFixed(4)}`;
  } else {
    els.mFg.textContent = "—";
  }
}

function renderStageTabs() {
  const stages = state.current?.stages || [];
  els.stageTabs.innerHTML = "";
  stages.forEach((stage, i) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `stage-tab${i === state.stageIndex ? " active" : ""}${
      stage.available ? "" : " missing"
    }`;
    btn.textContent = stage.title.replace(/^\d+\.\s*/, "");
    btn.addEventListener("click", () => {
      state.stageIndex = i;
      renderStageTabs();
      renderStage();
    });
    els.stageTabs.appendChild(btn);
  });
}

function renderStage() {
  const stages = state.current?.stages || [];
  const stage = stages[state.stageIndex];
  els.stepIndicator.textContent = stages.length
    ? `${state.stageIndex + 1} / ${stages.length}`
    : "0 / 0";

  if (!stage) {
    els.stageView.innerHTML = `<div class="empty-state"><h2>No run loaded</h2><p>Pick a finished run on the left, or upload an image to process.</p></div>`;
    return;
  }

  if (!stage.available || !stage.files.length) {
    els.stageView.innerHTML = `
      <div class="stage-head">
        <h2>${stage.title}</h2>
        <p>${stage.description}</p>
      </div>
      <div class="empty-state"><h2>Artifacts missing</h2><p>This stage has no output files for this run.</p></div>`;
    return;
  }

  const cards = stage.files
    .map(
      (f) => `
      <article class="media-card">
        <header><span>${f.name}</span><span>click to enlarge</span></header>
        <img src="${f.url}?t=${Date.now()}" alt="${f.name}" data-full="${f.url}" />
      </article>`
    )
    .join("");

  els.stageView.innerHTML = `
    <div class="stage-head">
      <h2>${stage.title}</h2>
      <p>${stage.description}</p>
    </div>
    <div class="media-grid">${cards}</div>`;

  els.stageView.querySelectorAll("img").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.dataset.full));
  });
}

function renderClasses(classes) {
  if (!classes.length) {
    els.classSection.classList.add("hidden");
    return;
  }
  els.classSection.classList.remove("hidden");
  els.classGrid.innerHTML = classes
    .map(
      (c) => `
      <article class="class-card">
        <span>${c.name}</span>
        <img src="${c.url}?t=${Date.now()}" alt="${c.name}" data-full="${c.url}" />
      </article>`
    )
    .join("");
  els.classGrid.querySelectorAll("img").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.dataset.full));
  });
}

function openLightbox(url) {
  els.lightboxImg.src = url;
  els.lightbox.classList.remove("hidden");
}

function closeLightbox() {
  els.lightbox.classList.add("hidden");
  els.lightboxImg.src = "";
}

function updateJobStatus(job) {
  if (!job) return;
  if (job.running) {
    els.jobStatus.textContent = job.message || "Running…";
    els.runBtn.disabled = true;
  } else {
    els.jobStatus.textContent = job.message || "Idle";
    els.runBtn.disabled = false;
  }
}

function updateGpuStatus(gpu) {
  if (!els.gpuStatus || !gpu) return;
  if (gpu.cuda) {
    els.gpuStatus.textContent = `GPU: ${gpu.name} · ${gpu.vram_gb}GB · used ${gpu.allocated_gb ?? 0}GB`;
  } else {
    els.gpuStatus.textContent = "GPU: CUDA not available (CPU mode — install CUDA torch)";
  }
}

async function pollJob() {
  try {
    const data = await api("/api/health");
    const wasRunning = els.runBtn.disabled;
    updateJobStatus(data.job);
    updateGpuStatus(data.gpu);
    if (wasRunning && data.job && !data.job.running && data.job.last_run) {
      await loadRuns();
      await openRun(data.job.last_run);
    }
  } catch (_) {
    /* ignore transient */
  }
}

els.prevStep.addEventListener("click", () => {
  if (!state.current) return;
  state.stageIndex = Math.max(0, state.stageIndex - 1);
  renderStageTabs();
  renderStage();
});

els.nextStep.addEventListener("click", () => {
  if (!state.current) return;
  state.stageIndex = Math.min(state.current.stages.length - 1, state.stageIndex + 1);
  renderStageTabs();
  renderStage();
});

els.runForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData();
  fd.append("disable_sam2", els.disableSam2.checked ? "true" : "false");
  fd.append("disable_florence", els.disableFlorence?.checked ? "true" : "false");
  fd.append("enable_occluders", els.enableOccluders?.checked ? "true" : "false");
  fd.append("category", els.categorySelect?.value || "tops");
  if (els.imageInput.files[0]) {
    fd.append("image", els.imageInput.files[0]);
  } else if (els.sampleSelect.value) {
    fd.append("sample", els.sampleSelect.value);
  } else {
    els.jobStatus.textContent = "Choose an upload or sample first.";
    return;
  }

  els.runBtn.disabled = true;
  els.jobStatus.textContent = "Starting…";
  try {
    await api("/api/run", { method: "POST", body: fd });
    els.jobStatus.textContent = "Pipeline running…";
  } catch (err) {
    els.jobStatus.textContent = err.message;
    els.runBtn.disabled = false;
  }
});

els.resetBtn?.addEventListener("click", async () => {
  try {
    await api("/api/cancel", { method: "POST" });
    els.jobStatus.textContent = "Reset — ready to run again";
    els.runBtn.disabled = false;
  } catch (err) {
    els.jobStatus.textContent = err.message;
  }
});

els.lightboxClose.addEventListener("click", closeLightbox);
els.lightbox.addEventListener("click", (e) => {
  if (e.target === els.lightbox) closeLightbox();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeLightbox();
  if (e.key === "ArrowRight") els.nextStep.click();
  if (e.key === "ArrowLeft") els.prevStep.click();
});

(async function init() {
  await loadSamples();
  await loadRuns();
  state.pollTimer = setInterval(pollJob, 2000);
})();
