const state = {
  catalog: [],
  workspace: [],
  events: [],
  samples: { images: [], videos: [] },
  activeTab: "image",
  activeVideoJobId: null,
  activeBatchId: null,
  activeWs: null,
  batchWs: null,
  batchSlots: [
    { file: null, samplePath: "", modelId: "auto" },
    { file: null, samplePath: "", modelId: "auto" },
    { file: null, samplePath: "", modelId: "auto" },
    { file: null, samplePath: "", modelId: "auto" },
  ],
  batchFeedStats: {},
  webcamStream: null,
  webcamTimer: null,
};

const $ = (id) => document.getElementById(id);

const STEP_LABELS = {
  PLANNER: "Getting Ready",
  PERCEPTION: "What I Saw",
  EVALUATOR: "Check Result",
  ALERT_DISPATCH: "Heads Up Sent",
  RECOMMENDATION: "Suggested Next Step",
  ERROR: "Something Went Wrong",
};

let lastBeepTimeMs = 0;
function playAlertBeep() {
  if (!$("sound-toggle").checked) return;
  const now = Date.now();
  if (now - lastBeepTimeMs < 1500) return;
  lastBeepTimeMs = now;
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(660, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(520, ctx.currentTime + 0.16);
    gain.gain.setValueAtTime(0.06, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.2);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.22);
  } catch (_) {}
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || "Request failed");
  return data;
}

// ------------------------------------------------------------
// Active Watchers & Model Catalog
// ------------------------------------------------------------
async function refreshCatalogAndWorkspace() {
  const data = await api("/api/catalog");
  state.catalog = data.catalog;
  state.workspace = data.workspace;
  renderWorkspaceModels();
  renderCatalogGrid();
  renderBatchSlots();
  const activeCount = state.workspace.filter((m) => m.enabled).length;
  $("stat-active-models").textContent = activeCount;
}

function renderWorkspaceModels() {
  const container = $("workspace-models-list");
  if (!state.workspace.length) {
    container.innerHTML = `<div class="empty-note">You don't have any active watchers yet. Click <strong>＋ Add</strong> to pick one (like <em>Water Bottle Cap Inspector</em>).</div>`;
    return;
  }

  container.innerHTML = "";
  for (const m of state.workspace) {
    const card = document.createElement("div");
    card.className = `model-card ${m.enabled ? "" : "disabled"}`;

    const negSet = new Set(m.negative_classes || []);
    const pillsHtml = (m.classes || [])
      .map((cls) => {
        const isNeg = negSet.has(cls);
        return `<span class="class-pill ${isNeg ? "is-negative" : ""}" data-mid="${m.model_id}" data-cls="${cls}" title="Click to toggle alert when spotted">${isNeg ? "🔔 " : ""}${cls}</span>`;
      })
      .join("");

    card.innerHTML = `
      <div class="model-card-top">
        <div>
          <div class="model-title">${m.name}</div>
          <span class="role-tag">${m.role}</span>
        </div>
        <div class="model-actions">
          <label class="switch" title="Turn this watcher on or off">
            <input type="checkbox" ${m.enabled ? "checked" : ""} data-toggle-mid="${m.model_id}" />
            <span class="slider"></span>
          </label>
          <button class="btn-remove" data-remove-mid="${m.model_id}" title="Remove from workspace">✕</button>
        </div>
      </div>
      <div class="conf-row">
        <span>Sensitivity: <strong id="conf-val-${m.model_id}">${Math.round(Number(m.conf_threshold) * 100)}%</strong></span>
        <input type="range" min="0.05" max="0.90" step="0.05" value="${m.conf_threshold}" data-conf-mid="${m.model_id}" />
      </div>
      ${
        m.model_id === "production_parts"
          ? `<div class="counting-row">
              <label title="Track items and count when they cross the line">
                <input type="checkbox" ${m.counting_enabled ? "checked" : ""} data-count-mid="${m.model_id}" />
                <span>Count items passed</span>
              </label>
              <select class="select-input select-sm" data-ori-mid="${m.model_id}" ${m.counting_enabled ? "" : "disabled"}>
                <option value="auto" ${m.line_orientation === "auto" ? "selected" : ""}>Auto line</option>
                <option value="horizontal" ${m.line_orientation === "horizontal" ? "selected" : ""}>Horizontal</option>
                <option value="vertical" ${m.line_orientation === "vertical" ? "selected" : ""}>Vertical</option>
              </select>
            </div>`
          : ""
      }
      <div class="class-pills-label">Alert me if Anovi spots:</div>
      <div class="class-pills">${pillsHtml}</div>
    `;
    container.appendChild(card);
  }

  container.querySelectorAll("[data-toggle-mid]").forEach((el) => {
    el.addEventListener("change", async (e) => {
      await api("/api/workspace/update", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: e.target.dataset.toggleMid, enabled: e.target.checked }),
      });
      await refreshCatalogAndWorkspace();
    });
  });

  container.querySelectorAll("[data-remove-mid]").forEach((el) => {
    el.addEventListener("click", async (e) => {
      await api("/api/workspace/remove", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: e.target.dataset.removeMid }),
      });
      await refreshCatalogAndWorkspace();
    });
  });

  container.querySelectorAll("[data-conf-mid]").forEach((el) => {
    el.addEventListener("input", (e) => {
      $(`conf-val-${e.target.dataset.confMid}`).textContent = `${Math.round(Number(e.target.value) * 100)}%`;
    });
    el.addEventListener("change", async (e) => {
      await api("/api/workspace/update", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: e.target.dataset.confMid, conf_threshold: parseFloat(e.target.value) }),
      });
      await refreshCatalogAndWorkspace();
    });
  });

  container.querySelectorAll("[data-count-mid]").forEach((el) => {
    el.addEventListener("change", async (e) => {
      await api("/api/workspace/update", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: e.target.dataset.countMid, counting_enabled: e.target.checked }),
      });
      await refreshCatalogAndWorkspace();
    });
  });

  container.querySelectorAll("[data-ori-mid]").forEach((el) => {
    el.addEventListener("change", async (e) => {
      await api("/api/workspace/update", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: e.target.dataset.oriMid, line_orientation: e.target.value }),
      });
      await refreshCatalogAndWorkspace();
    });
  });

  container.querySelectorAll(".class-pill").forEach((pill) => {
    pill.addEventListener("click", async () => {
      const mid = pill.dataset.mid;
      const cls = pill.dataset.cls;
      const spec = state.workspace.find((x) => x.model_id === mid);
      if (!spec) return;
      const currentNeg = new Set(spec.negative_classes || []);
      if (currentNeg.has(cls)) currentNeg.delete(cls);
      else currentNeg.add(cls);
      await api("/api/workspace/update", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: mid, negative_classes: Array.from(currentNeg) }),
      });
      await refreshCatalogAndWorkspace();
    });
  });
}

function renderCatalogGrid() {
  const query = ($("catalog-search").value || "").toLowerCase().trim();
  const grid = $("catalog-grid");
  grid.innerHTML = "";

  const filtered = state.catalog.filter((m) => {
    if (!query) return true;
    const blob = `${m.model_id} ${m.name} ${m.role} ${m.description} ${(m.classes || []).join(" ")}`.toLowerCase();
    return blob.includes(query);
  });

  for (const m of filtered) {
    const card = document.createElement("div");
    card.className = "catalog-card";
    const negPreview = (m.negative_classes || []).length
      ? `Alerts on: <strong>${m.negative_classes.join(", ")}</strong>`
      : "No alerts set yet (you can click any label after adding)";

    card.innerHTML = `
      <div>
        <span class="role-tag">${m.role}</span>
        <h4>${m.name}</h4>
        <p>${m.description}</p>
        <p style="margin-top:7px;font-size:11.5px;color:#be123c;">${negPreview}</p>
      </div>
      <div>
        ${
          m.in_workspace
            ? `<button class="btn btn-sm btn-secondary" style="width:100%" data-cat-remove="${m.model_id}">✓ Added (Click to Remove)</button>`
            : `<button class="btn btn-sm btn-primary" style="width:100%" data-cat-add="${m.model_id}">＋ Add to Main Interface</button>`
        }
      </div>
    `;
    grid.appendChild(card);
  }

  grid.querySelectorAll("[data-cat-add]").forEach((b) => {
    b.addEventListener("click", async () => {
      await api("/api/workspace/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: b.dataset.catAdd }),
      });
      await refreshCatalogAndWorkspace();
    });
  });

  grid.querySelectorAll("[data-cat-remove]").forEach((b) => {
    b.addEventListener("click", async () => {
      await api("/api/workspace/remove", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: b.dataset.catRemove }),
      });
      await refreshCatalogAndWorkspace();
    });
  });
}

// ------------------------------------------------------------
// Conversational Agent Bubbles & Friendly Pop-up Cards
// ------------------------------------------------------------
function showPopupAlert(alertObj) {
  playAlertBeep();
  const container = $("popup-container");
  const toast = document.createElement("div");
  toast.className = "popup-toast";
  toast.innerHTML = `
    <div class="popup-top">
      <span class="popup-badge">🔔 Heads Up · ${alertObj.severity} Priority</span>
      <button class="btn-icon" style="font-size:13px;padding:2px 7px;" title="Dismiss">Got it</button>
    </div>
    <div class="popup-title">Anovi spotted "${alertObj.negative_class}" (${(alertObj.confidence * 100).toFixed(0)}% sure)</div>
    <div class="popup-desc">
      From <strong>${alertObj.model_name}</strong>:<br/>
      ${alertObj.recommendation}
    </div>
    <div class="popup-foot">
      <span>${alertObj.timestamp}</span>
      ${alertObj.evidence_url ? `<button class="agent-ev-btn" style="margin:0">See Snapshot</button>` : ""}
    </div>
  `;

  toast.querySelector(".btn-icon").addEventListener("click", () => toast.remove());
  const evBtn = toast.querySelector(".agent-ev-btn");
  if (evBtn) {
    evBtn.addEventListener("click", () => openEvidenceModal(alertObj));
  }

  container.prepend(toast);
  while (container.children.length > 4) {
    container.lastElementChild.remove();
  }
  setTimeout(() => {
    if (toast.isConnected) toast.remove();
  }, 10000);
}

function appendAgentSequence(messages, clearFirst = false) {
  const feed = $("agent-sequence-feed");
  if (clearFirst || feed.querySelector(".chat-welcome") || feed.querySelector(".empty-note")) {
    feed.innerHTML = "";
  }
  for (const msg of messages) {
    const row = document.createElement("div");
    row.className = "agent-bubble-row";

    const friendlyStep = msg.step_label || STEP_LABELS[msg.step] || msg.step;
    row.innerHTML = `
      <div class="chat-avatar" title="Anovi"><img src="/static/anovi_logo.png?v=9" alt="Anovi" /></div>
      <div class="agent-msg level-${msg.level || "info"}">
        <div class="agent-msg-head">
          <span class="agent-step">Anovi · ${friendlyStep}</span>
          <span class="agent-time">${msg.timestamp}</span>
        </div>
        <div class="agent-msg-title">${msg.title}</div>
        <div class="agent-msg-body">${msg.text}</div>
        ${msg.evidence_url ? `<button class="agent-ev-btn">🔍 Open Saved Snapshot</button>` : ""}
      </div>
    `;
    const evBtn = row.querySelector(".agent-ev-btn");
    if (evBtn) {
      evBtn.addEventListener("click", () =>
        openEvidenceModal({
          negative_class: msg.title,
          model_name: "Saved by Anovi",
          evidence_url: msg.evidence_url,
          recommendation: msg.text,
        })
      );
    }
    feed.appendChild(row);
  }
  while (feed.children.length > 80) {
    feed.firstElementChild.remove();
  }
  feed.scrollTop = feed.scrollHeight;
}

function updateProductionCountUI(pc, isFinal = false) {
  const bar = $("production-count-bar");
  const hasCountingModel = Boolean(pc && pc.by_model && pc.by_model.length > 0);
  const trackedTotal = (pc && pc.tracked_total) || 0;
  if (!pc || (!hasCountingModel && trackedTotal === 0)) {
    bar.classList.add("hidden");
    return;
  }
  bar.classList.remove("hidden");
  bar.classList.toggle("finalized", isFinal);

  const total = pc.total_passed || 0;
  $("stat-production-count").textContent = total > 0 ? total : trackedTotal;
  $("prod-badge").textContent = isFinal ? "FINAL PRODUCTION COUNT" : "LIVE PRODUCTION COUNT";
  $("prod-total").textContent =
    total > 0
      ? `${total} item${total === 1 ? "" : "s"} passed${trackedTotal > total ? ` (${trackedTotal} tracked)` : ""}`
      : trackedTotal > 0
      ? `0 passed · ${trackedTotal} item${trackedTotal === 1 ? "" : "s"} tracked`
      : `0 items passed`;

  const breakdown = $("prod-breakdown");
  const passedEntries = Object.entries(pc.by_class || {});
  const trackedEntries = Object.entries(pc.tracked_by_class || {});
  if (passedEntries.length) {
    breakdown.innerHTML = passedEntries.map(([cls, cnt]) => `<span class="prod-pill">${cls}: ${cnt}</span>`).join("");
  } else if (trackedEntries.length) {
    breakdown.innerHTML = trackedEntries
      .map(([cls, cnt]) => `<span class="prod-pill">${cls}: ${cnt} tracked</span>`)
      .join("");
  } else {
    breakdown.innerHTML = `<span class="prod-pill">Waiting for items to cross line…</span>`;
  }
}

function renderInferencePayload(payload, appendSeq = false) {
  $("viewport-placeholder").classList.add("hidden");
  $("batch-grid").classList.add("hidden");
  const img = $("annotated-output");
  img.src = payload.annotated_b64;
  img.classList.remove("hidden");

  $("stat-latency").textContent = `${payload.total_latency_ms} ms`;
  if (payload.production_counts) {
    updateProductionCountUI(payload.production_counts, false);
  }

  const badge = $("stage-status-badge");
  if (payload.status === "NEGATIVE_DETECTED") {
    const count = (payload.negative_hits || []).length || payload.popup_alerts.length;
    badge.className = "stage-badge badge-alert";
    badge.textContent = `Needs Attention · ${count} issue(s)`;
  } else if (payload.status === "CLEAN") {
    badge.className = "stage-badge badge-clean";
    badge.textContent = "All Good ✓";
  } else {
    badge.className = "stage-badge badge-idle";
    badge.textContent = payload.status;
  }

  const strip = $("model-results-strip");
  strip.innerHTML = "";
  for (const ms of payload.model_summaries || []) {
    const chip = document.createElement("div");
    chip.className = `result-chip ${ms.negative_count > 0 ? "has-neg" : ""}`;
    const pcExtra = ms.extra && ms.extra.production_count ? ` · Passed: ${ms.extra.production_count.total_passed}` : "";
    const countsTxt = Object.entries(ms.class_counts || {})
      .map(([k, v]) => `${v}× ${k}`)
      .join(", ") || "Nothing spotted";
    chip.innerHTML = `
      <div class="result-chip-title">${ms.model_name} · ${ms.latency_ms}ms</div>
      <div class="result-chip-meta">${countsTxt}${pcExtra}</div>
    `;
    strip.appendChild(chip);
  }

  appendAgentSequence(payload.agent_messages || [], !appendSeq);

  if ((payload.popup_alerts || []).length > 0) {
    for (const al of payload.popup_alerts) {
      showPopupAlert(al);
    }
    refreshIncidentHistory();
  }
}

async function refreshIncidentHistory() {
  const data = await api("/api/events?limit=40");
  state.events = data.events || [];
  $("stat-alert-count").textContent = state.events.length;

  const feed = $("agent-history-feed");
  if (!state.events.length) {
    feed.innerHTML = `<div class="empty-note">Nothing flagged yet — all quiet on the floor.</div>`;
    return;
  }
  feed.innerHTML = "";
  for (const ev of state.events) {
    const row = document.createElement("div");
    row.className = "agent-bubble-row";
    row.innerHTML = `
      <div class="chat-avatar" title="Anovi"><img src="/static/anovi_logo.png?v=9" alt="Anovi" /></div>
      <div class="agent-msg level-alert">
        <div class="agent-msg-head">
          <span class="agent-step">${ev.role} · ${ev.severity}</span>
          <span class="agent-time">${ev.timestamp}</span>
        </div>
        <div class="agent-msg-title">Spotted "${ev.negative_class}" (${(ev.confidence * 100).toFixed(0)}%) via ${ev.model_name}</div>
        <div class="agent-msg-body">${ev.recommendation}</div>
        ${ev.evidence_url ? `<button class="agent-ev-btn">🔍 View Snapshot</button>` : ""}
      </div>
    `;
    const btn = row.querySelector(".agent-ev-btn");
    if (btn) btn.addEventListener("click", () => openEvidenceModal(ev));
    feed.appendChild(row);
  }
}

function openEvidenceModal(ev) {
  $("evidence-modal-title").textContent = `${ev.negative_class} — ${ev.model_name}`;
  $("evidence-modal-img").src = ev.evidence_url;
  $("evidence-modal-meta").textContent = ev.recommendation || "";
  $("evidence-modal").classList.remove("hidden");
}

// ------------------------------------------------------------
// Samples & Direct Input Handlers
// ------------------------------------------------------------
async function loadSamples() {
  const data = await api("/api/samples");
  state.samples = data;

  const imgSel = $("sample-image-select");
  imgSel.innerHTML = (data.images || []).map((s) => `<option value="${s.path}">${s.label}</option>`).join("");

  const vidSel = $("sample-video-select");
  vidSel.innerHTML = (data.videos || []).map((s) => `<option value="${s.path}">${s.label}</option>`).join("");

  renderBatchSlots();
}

function renderBatchSlots() {
  const grid = $("batch-slots-grid");
  if (!grid) return;

  const sampleOptions = [
    `<option value="">— Or pick sample —</option>`,
    ...(state.samples.videos || []).map((s) => `<option value="${s.path}">[VIDEO] ${s.label}</option>`),
    ...(state.samples.images || []).map((s) => `<option value="${s.path}">[IMAGE] ${s.label}</option>`),
  ];
  const modelOptions = [
    `<option value="auto">🤖 Auto (Best Match Model)</option>`,
    `<option value="all">All Active Watchers</option>`,
    ...(state.catalog || []).map((m) => `<option value="${m.model_id}">${m.name}</option>`),
  ];

  grid.innerHTML = "";
  state.batchSlots.forEach((slot, idx) => {
    const hasInput = Boolean(slot.file || slot.samplePath);
    const labelText = slot.file
      ? `🎬 ${slot.file.name}`
      : slot.samplePath
      ? `📌 ${slot.samplePath.split("/").pop()}`
      : `📁 Upload Video / Photo`;

    const card = document.createElement("div");
    card.className = `batch-slot-card ${hasInput ? "filled" : ""}`;
    card.innerHTML = `
      <div class="batch-slot-top">
        <span class="batch-slot-title">Video / Input Slot ${idx + 1}</span>
        ${hasInput ? `<button class="btn-remove" data-slot-clear="${idx}" title="Clear Slot ${idx + 1}">✕</button>` : ""}
      </div>
      <div class="batch-slot-controls">
        <label class="slot-upload-btn" title="Upload a video or image for Slot ${idx + 1}">
          <input type="file" accept="image/*,video/*" data-slot-file="${idx}" />
          <span>${labelText}</span>
        </label>
        <select class="select-input slot-select" data-slot-sample="${idx}">
          ${sampleOptions.join("")}
        </select>
        <select class="select-input slot-select" data-slot-model="${idx}" title="Which model(s) should run on Slot ${idx + 1}">
          ${modelOptions.join("")}
        </select>
      </div>
    `;

    card.querySelector(`[data-slot-sample="${idx}"]`).value = slot.samplePath || "";
    card.querySelector(`[data-slot-model="${idx}"]`).value = slot.modelId || "auto";

    card.querySelector(`[data-slot-file="${idx}"]`).addEventListener("change", (e) => {
      if (e.target.files[0]) {
        state.batchSlots[idx].file = e.target.files[0];
        state.batchSlots[idx].samplePath = "";
        renderBatchSlots();
      }
    });
    card.querySelector(`[data-slot-sample="${idx}"]`).addEventListener("change", (e) => {
      state.batchSlots[idx].samplePath = e.target.value;
      if (e.target.value) state.batchSlots[idx].file = null;
      renderBatchSlots();
    });
    card.querySelector(`[data-slot-model="${idx}"]`).addEventListener("change", (e) => {
      state.batchSlots[idx].modelId = e.target.value;
    });
    const clr = card.querySelector(`[data-slot-clear="${idx}"]`);
    if (clr) {
      clr.addEventListener("click", () => {
        state.batchSlots[idx] = { file: null, samplePath: "", modelId: "auto" };
        renderBatchSlots();
      });
    }

    grid.appendChild(card);
  });
}

function createBatchFeedTiles(feeds) {
  $("viewport-placeholder").classList.add("hidden");
  $("annotated-output").classList.add("hidden");
  const grid = $("batch-grid");
  grid.classList.remove("hidden");
  grid.innerHTML = "";
  state.batchFeedStats = {};

  for (const fd of feeds) {
    state.batchFeedStats[fd.feed_id] = { total_passed: 0, by_class: {}, by_model: [] };
    const tile = document.createElement("div");
    tile.className = "feed-tile";
    tile.id = `tile-${fd.feed_id}`;
    tile.innerHTML = `
      <div class="feed-tile-head">
        <span class="feed-tile-title" title="${fd.source_name}">${fd.feed_id} · ${fd.source_name}</span>
        <span id="tile-status-${fd.feed_id}" class="feed-tile-status">Starting…</span>
      </div>
      <div class="feed-tile-media" id="tile-media-${fd.feed_id}">Waiting for frame…</div>
      <div class="feed-tile-foot">
        <div class="progress-bar"><div id="tile-prog-${fd.feed_id}" class="progress-fill" style="width:0%"></div></div>
        <div class="feed-tile-meta">
          <span id="tile-count-${fd.feed_id}">Passed: 0</span>
          <span id="tile-prog-txt-${fd.feed_id}">0%</span>
        </div>
      </div>
    `;
    grid.appendChild(tile);
  }
}

function updateAggregateBatchProductionCount(isFinal = false) {
  let totalPassed = 0;
  let trackedTotal = 0;
  const byClass = {};
  const trackedByClass = {};
  const byModel = [];
  for (const st of Object.values(state.batchFeedStats)) {
    totalPassed += st.total_passed || 0;
    trackedTotal += st.tracked_total || 0;
    for (const [k, v] of Object.entries(st.by_class || {})) {
      byClass[k] = (byClass[k] || 0) + v;
    }
    for (const [k, v] of Object.entries(st.tracked_by_class || {})) {
      trackedByClass[k] = (trackedByClass[k] || 0) + v;
    }
    for (const m of st.by_model || []) byModel.push(m);
  }
  updateProductionCountUI(
    {
      total_passed: totalPassed,
      by_class: byClass,
      tracked_total: trackedTotal,
      tracked_by_class: trackedByClass,
      by_model: byModel,
    },
    isFinal
  );
}

async function runBatchSimultaneous() {
  await stopBatchStream();
  const filledSlots = state.batchSlots.filter((s) => s.file || s.samplePath);
  if (!filledSlots.length) {
    return alert("Please upload a video/photo or pick a sample in at least one of the 4 slots.");
  }

  const form = new FormData();
  const fileModels = [];
  const samplePaths = [];
  const sampleModels = [];

  for (const s of filledSlots) {
    if (s.file) {
      form.append("files", s.file);
      fileModels.push(s.modelId || "auto");
    } else if (s.samplePath) {
      samplePaths.push(s.samplePath);
      sampleModels.push(s.modelId || "auto");
    }
  }
  form.append("file_models", JSON.stringify(fileModels));
  form.append("sample_paths", JSON.stringify(samplePaths));
  form.append("sample_models", JSON.stringify(sampleModels));
  form.append("stride", $("batch-stride").value);

  $("stage-status-badge").className = "stage-badge badge-idle";
  $("stage-status-badge").textContent = "Running multi-feed…";
  $("agent-sequence-feed").innerHTML = "";

  const res = await api("/api/infer/batch", { method: "POST", body: form });
  state.activeBatchId = res.batch_id;
  createBatchFeedTiles(res.feeds);
  $("btn-stop-batch").classList.remove("hidden");

  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/batch/${res.batch_id}`);
  state.batchWs = ws;

  ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.type === "feed_update") {
      const fid = msg.feed_id;
      const mediaEl = $(`tile-media-${fid}`);
      if (mediaEl && msg.annotated_b64) {
        mediaEl.innerHTML = `<img src="${msg.annotated_b64}" alt="${msg.source_name}" />`;
      }
      const stEl = $(`tile-status-${fid}`);
      const tileEl = $(`tile-${fid}`);
      if (stEl) {
        if (msg.status === "NEGATIVE_DETECTED") {
          stEl.className = "feed-tile-status alert";
          stEl.textContent = msg.done ? "Alert (Done)" : "Alert!";
          if (tileEl) tileEl.classList.add("has-alert");
        } else {
          stEl.className = "feed-tile-status clean";
          stEl.textContent = msg.done ? "Done ✓" : "All Good";
        }
      }
      const progEl = $(`tile-prog-${fid}`);
      const progTxt = $(`tile-prog-txt-${fid}`);
      if (progEl) progEl.style.width = `${msg.progress}%`;
      if (progTxt) progTxt.textContent = `${msg.progress}%`;

      if (msg.production_counts) {
        const pc = msg.production_counts;
        state.batchFeedStats[fid] = pc;
        const cntEl = $(`tile-count-${fid}`);
        if (cntEl) {
          const passedStr = Object.entries(pc.by_class || {})
            .map(([k, v]) => `${k}:${v}`)
            .join(", ");
          const trackedStr = Object.entries(pc.tracked_by_class || {})
            .map(([k, v]) => `${k}:${v}`)
            .join(", ");
          const detEntries = Object.entries(pc.detected_counts || {});
          const detStr = detEntries.map(([k, v]) => `${v}× ${k}`).join(", ");
          const hasCounting = (pc.by_model || []).length > 0 || (pc.total_passed || 0) > 0 || (pc.tracked_total || 0) > 0;

          if (hasCounting) {
            let text = `Passed: ${pc.total_passed || 0}${passedStr ? ` (${passedStr})` : ""}`;
            if ((pc.tracked_total || 0) > 0 && pc.tracked_total !== pc.total_passed) {
              text += ` · Tracked: ${pc.tracked_total}${trackedStr ? ` (${trackedStr})` : ""}`;
            }
            cntEl.textContent = text;
          } else if (detStr) {
            cntEl.textContent = `Spotted: ${detStr}`;
          } else {
            cntEl.textContent = `Passed: 0`;
          }
        }
        updateAggregateBatchProductionCount(false);
      }

      $("stat-latency").textContent = `${msg.total_latency_ms} ms`;
      if ((msg.agent_messages || []).length > 0) {
        appendAgentSequence(msg.agent_messages, false);
      }
      if ((msg.popup_alerts || []).length > 0) {
        for (const al of msg.popup_alerts) showPopupAlert(al);
        refreshIncidentHistory();
      }
    } else if (msg.type === "batch_completed") {
      $("btn-stop-batch").classList.add("hidden");
      state.activeBatchId = null;
      if (msg.final_production_counts) {
        updateProductionCountUI(msg.final_production_counts, true);
      }
      if (msg.summary_message) {
        appendAgentSequence([msg.summary_message], false);
      }
      $("stage-status-badge").className = "stage-badge badge-clean";
      $("stage-status-badge").textContent = "Batch Complete ✓";
    }
  };
  ws.onclose = () => {
    $("btn-stop-batch").classList.add("hidden");
  };
}

async function stopBatchStream() {
  if (state.activeBatchId) {
    try {
      await api(`/api/batch/stop/${state.activeBatchId}`, { method: "POST" });
    } catch (_) {}
    state.activeBatchId = null;
  }
  if (state.batchWs) {
    state.batchWs.close();
    state.batchWs = null;
  }
  $("btn-stop-batch").classList.add("hidden");
}

async function runImageInspection({ file = null, samplePath = null }) {
  const form = new FormData();
  if (file) form.append("file", file);
  else if (samplePath) form.append("sample_path", samplePath);
  else return alert("Please pick or drop a photo first.");

  $("stage-status-badge").className = "stage-badge badge-idle";
  $("stage-status-badge").textContent = "Anovi is looking...";
  const res = await api("/api/infer/image", { method: "POST", body: form });
  renderInferencePayload(res, false);
}

async function runVideoStream({ file = null, samplePath = null }) {
  stopVideoStream();
  const form = new FormData();
  if (file) form.append("file", file);
  else if (samplePath) form.append("sample_path", samplePath);
  else return alert("Please pick or drop a video first.");
  form.append("stride", $("video-stride").value);

  const job = await api("/api/infer/video", { method: "POST", body: form });
  state.activeVideoJobId = job.job_id;

  $("btn-stop-video").classList.remove("hidden");
  $("video-progress-wrap").classList.remove("hidden");
  $("video-progress-fill").style.width = "0%";
  $("video-progress-text").textContent = "0%";
  $("agent-sequence-feed").innerHTML = "";

  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/video/${job.job_id}`);
  state.activeWs = ws;

  ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.type === "frame") {
      $("video-progress-fill").style.width = `${msg.progress}%`;
      $("video-progress-text").textContent = `${msg.progress}%`;
      renderInferencePayload(msg, true);
    } else if (msg.type === "completed") {
      $("btn-stop-video").classList.add("hidden");
      state.activeVideoJobId = null;
      if (msg.final_production_counts) {
        updateProductionCountUI(msg.final_production_counts, true);
      }
      if (msg.summary_message) {
        appendAgentSequence([msg.summary_message], false);
      }
    } else if (msg.type === "error") {
      alert(msg.detail);
      $("btn-stop-video").classList.add("hidden");
    }
  };
  ws.onclose = () => {
    $("btn-stop-video").classList.add("hidden");
  };
}

async function stopVideoStream() {
  if (state.activeVideoJobId) {
    try {
      await api(`/api/video/stop/${state.activeVideoJobId}`, { method: "POST" });
    } catch (_) {}
    state.activeVideoJobId = null;
  }
  if (state.activeWs) {
    state.activeWs.close();
    state.activeWs = null;
  }
  $("btn-stop-video").classList.add("hidden");
}

async function startWebcam() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    state.webcamStream = stream;
    const vid = $("webcam-video");
    vid.srcObject = stream;
    $("btn-snap-webcam").disabled = false;
    $("btn-stop-webcam").classList.remove("hidden");
    $("btn-start-webcam").classList.add("hidden");
  } catch (err) {
    alert("Could not open camera: " + err.message);
  }
}

async function inspectWebcamSnapshot() {
  const vid = $("webcam-video");
  if (!state.webcamStream || !vid.videoWidth) return;
  const canvas = $("webcam-canvas");
  canvas.width = vid.videoWidth;
  canvas.height = vid.videoHeight;
  canvas.getContext("2d").drawImage(vid, 0, 0);
  const b64 = canvas.toDataURL("image/jpeg", 0.85);
  const res = await api("/api/infer/webcam", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_b64: b64 }),
  });
  renderInferencePayload(res, false);
}

function stopWebcam() {
  if (state.webcamTimer) {
    clearInterval(state.webcamTimer);
    state.webcamTimer = null;
  }
  $("webcam-auto-toggle").checked = false;
  if (state.webcamStream) {
    state.webcamStream.getTracks().forEach((t) => t.stop());
    state.webcamStream = null;
  }
  $("btn-snap-webcam").disabled = true;
  $("btn-stop-webcam").classList.add("hidden");
  $("btn-start-webcam").classList.remove("hidden");
}

// ------------------------------------------------------------
// Wire Events & Init
// ------------------------------------------------------------
document.addEventListener("DOMContentLoaded", async () => {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.tab;
      ["image", "video", "batch", "webcam"].forEach((t) => $(`tab-${t}`).classList.toggle("hidden", t !== target));
      state.activeTab = target;
    });
  });

  document.querySelectorAll(".agent-tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".agent-tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const t = btn.dataset.atab;
      $("agent-sequence-feed").classList.toggle("hidden", t !== "sequence");
      $("agent-history-feed").classList.toggle("hidden", t !== "history");
    });
  });

  $("image-file-input").addEventListener("change", (e) => {
    if (e.target.files[0]) $("image-file-label").textContent = `📄 Selected: ${e.target.files[0].name}`;
  });
  $("video-file-input").addEventListener("change", (e) => {
    if (e.target.files[0]) $("video-file-label").textContent = `🎬 Selected: ${e.target.files[0].name}`;
  });

  $("btn-run-image").addEventListener("click", () => runImageInspection({ file: $("image-file-input").files[0] }));
  $("btn-run-sample-image").addEventListener("click", () => runImageInspection({ samplePath: $("sample-image-select").value }));
  $("btn-run-video").addEventListener("click", () => runVideoStream({ file: $("video-file-input").files[0] }));
  $("btn-run-sample-video").addEventListener("click", () => runVideoStream({ samplePath: $("sample-video-select").value }));
  $("btn-stop-video").addEventListener("click", stopVideoStream);

  // Multi-Feed 4-Slot Batch listeners
  $("btn-clear-batch").addEventListener("click", () => {
    state.batchSlots = [
      { file: null, samplePath: "", modelId: "auto" },
      { file: null, samplePath: "", modelId: "auto" },
      { file: null, samplePath: "", modelId: "auto" },
      { file: null, samplePath: "", modelId: "auto" },
    ];
    renderBatchSlots();
  });
  $("btn-run-batch").addEventListener("click", runBatchSimultaneous);
  $("btn-stop-batch").addEventListener("click", stopBatchStream);

  $("btn-start-webcam").addEventListener("click", startWebcam);
  $("btn-snap-webcam").addEventListener("click", inspectWebcamSnapshot);
  $("btn-stop-webcam").addEventListener("click", stopWebcam);
  $("webcam-auto-toggle").addEventListener("change", (e) => {
    if (e.target.checked) {
      state.webcamTimer = setInterval(inspectWebcamSnapshot, 1500);
    } else if (state.webcamTimer) {
      clearInterval(state.webcamTimer);
      state.webcamTimer = null;
    }
  });

  const openCatalog = () => $("catalog-modal").classList.remove("hidden");
  $("btn-open-catalog").addEventListener("click", openCatalog);
  $("btn-add-inline").addEventListener("click", openCatalog);
  $("btn-close-catalog").addEventListener("click", () => $("catalog-modal").classList.add("hidden"));
  $("catalog-search").addEventListener("input", renderCatalogGrid);

  $("btn-register-custom").addEventListener("click", async () => {
    const name = $("custom-name").value.trim();
    const role = $("custom-role").value.trim() || "Custom Inspector";
    const pathVal = $("custom-path").value.trim();
    const negVal = $("custom-neg").value.trim();
    const fileVal = $("custom-pt-file").files[0];

    if (!name) {
      $("custom-status").textContent = "Please enter a friendly name first.";
      return;
    }
    $("custom-status").textContent = "Checking your model and adding it...";

    try {
      if (fileVal) {
        const form = new FormData();
        form.append("file", fileVal);
        form.append("name", name);
        form.append("role", role);
        form.append("negative_classes", negVal);
        await api("/api/models/upload", { method: "POST", body: form });
      } else if (pathVal) {
        const negList = negVal ? negVal.split(",").map((s) => s.trim()).filter(Boolean) : null;
        await api("/api/models/register", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name, role, model_path: pathVal, negative_classes: negList }),
        });
      } else {
        $("custom-status").textContent = "Please enter a local .pt path or choose a .pt file.";
        return;
      }
      $("custom-status").textContent = `✓ Added '${name}' to Your Active Watchers!`;
      await refreshCatalogAndWorkspace();
    } catch (err) {
      $("custom-status").textContent = `Could not load model: ${err.message}`;
    }
  });

  $("btn-clear-agent").addEventListener("click", async () => {
    $("agent-sequence-feed").innerHTML = `<div class="empty-note">Conversation cleared — ready when you are!</div>`;
    await api("/api/events/clear", { method: "POST" });
    await refreshIncidentHistory();
  });

  $("btn-close-evidence").addEventListener("click", () => $("evidence-modal").classList.add("hidden"));

  await Promise.all([refreshCatalogAndWorkspace(), loadSamples(), refreshIncidentHistory()]);
});
