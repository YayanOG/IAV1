(() => {
  "use strict";

  const state = {
    source: null,
    samples: [],
    recentVideos: [],
    history: [],
    activeBench: null,
    modelsCatalog: null,
    selectedModelPath: "",
    selectedModelName: "Latest (En entrenamiento)",
    lastPackagedNotes: "",
    pollTimer: null,
    lastJobStatus: "idle",
    zoom: 1,
    wipePct: 50,
    panX: 0,
    panY: 0,
  };

  const $ = (id) => document.getElementById(id);

  // ---------- Utilities ----------
  let toastTimer = null;
  function showToast(msg, kind = "info") {
    const el = $("toast");
    el.textContent = msg;
    el.className = `toast ${kind}`;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 4000);
  }

  async function api(url, method = "GET", body = null) {
    const opts = { method, headers: {} };
    if (body !== null) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    const resp = await fetch(url, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error || `Error HTTP ${resp.status}`);
    }
    return data;
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
  }

  function formatNum(val, digits = 2) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
    return Number(val).toFixed(digits);
  }

  function switchTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `panel-${tabName}`);
    });
  }

  // ---------- Models & Releases ----------
  async function copyTextToClipboard(text, okMsg = "Copiado al portapapeles") {
    if (!text) return;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }
      showToast(okMsg, "success");
    } catch {
      showToast("No se pudo copiar al portapapeles.", "error");
    }
  }

  function updateSelectedModelFromSelect() {
    const sel = $("active-model-select");
    if (!sel) return;
    state.selectedModelPath = sel.value || "";
    const opt = sel.options[sel.selectedIndex];
    state.selectedModelName = opt ? opt.dataset.label || opt.textContent : "Latest (En entrenamiento)";
    const exists = opt ? opt.dataset.exists === "true" : false;

    const badge = $("model-badge");
    badge.classList.remove("model-loading", "model-ready", "model-missing");
    badge.classList.add(exists ? "model-ready" : "model-missing");
    badge.title = opt ? opt.title || state.selectedModelName : "Modelo activo";
    updateEncodeSummary();
  }

  async function loadModelsCatalog() {
    try {
      const data = await api("/api/models");
      state.modelsCatalog = data;
      const active = data.active_model || {};
      const releases = data.releases || [];

      const sel = $("active-model-select");
      const prevVal = state.selectedModelPath || sel.value;
      sel.innerHTML = "";

      const latestOpt = document.createElement("option");
      latestOpt.value = active.local_path || "";
      latestOpt.textContent = active.local_exists
        ? `Latest (En entrenamiento) · ${active.size_mb} MB`
        : "Latest (ONNX no encontrado)";
      latestOpt.dataset.label = `Latest (${active.filename || "iav1_perceptual_v02.onnx"})`;
      latestOpt.dataset.exists = active.local_exists ? "true" : "false";
      latestOpt.title = active.local_exists
        ? `${active.filename} (${active.size_mb} MB) · Actualizado: ${active.updated_display || ""}`
        : `No encontrado: ${active.local_path || ""}`;
      sel.appendChild(latestOpt);

      for (const rel of releases) {
        if (!rel.local_exists) continue;
        const opt = document.createElement("option");
        opt.value = rel.local_path;
        opt.textContent = `${rel.display_name} (${rel.size_mb} MB)`;
        opt.dataset.label = rel.display_name;
        opt.dataset.exists = "true";
        opt.title = `${rel.filename} · SHA-256: ${(rel.sha256 || "").slice(0, 12)}`;
        sel.appendChild(opt);
      }

      if (prevVal && Array.from(sel.options).some((o) => o.value === prevVal)) {
        sel.value = prevVal;
      }
      updateSelectedModelFromSelect();

      const activeMeta = $("active-model-meta");
      if (activeMeta) {
        activeMeta.textContent = active.local_exists
          ? `${active.filename} · ${active.size_mb} MB · ${active.updated_display || ""}`
          : `No encontrado (${active.filename || "iav1_perceptual_v02.onnx"})`;
      }

      renderReleasesList(releases);
    } catch {
      const badge = $("model-badge");
      if (badge) {
        badge.classList.remove("model-loading", "model-ready");
        badge.classList.add("model-missing");
      }
    }
  }

  function renderReleasesList(releases) {
    const container = $("models-releases-list");
    if (!container) return;
    if (!releases || !releases.length) {
      container.innerHTML =
        '<div class="empty-cell">Aún no hay versiones empaquetadas. Congela el modelo actual para crear tu primer Release.</div>';
      return;
    }

    container.innerHTML = releases
      .map((rel) => {
        const m = rel.metrics || {};
        const lossTxt = m.best_val_loss != null ? Number(m.best_val_loss).toFixed(4) : "N/A";
        const epochTxt = m.epoch != null ? String(m.epoch) : "N/A";
        const roundTxt = m.round_idx != null ? String(m.round_idx) : "N/A";
        const shaShort = rel.sha256 ? `${rel.sha256.slice(0, 16)}…${rel.sha256.slice(-8)}` : "N/A";
        const statusPill = rel.local_exists
          ? '<span class="pill pill-10bit">ONNX Local</span>'
          : '<span class="pill">Solo Manifiesto</span>';
        const dt = (rel.created_at || "").replace("T", " ").replace("Z", " UTC");

        return `
          <article class="release-card" data-model-id="${escapeHtml(rel.id)}">
            <div class="release-card-top">
              <div class="release-title-group">
                <strong>${escapeHtml(rel.display_name || rel.filename)}</strong>
                ${statusPill}
                ${rel.github_release_tag ? `<span class="pill">${escapeHtml(rel.github_release_tag)}</span>` : ""}
              </div>
              <small class="muted">${escapeHtml(dt)} · ${escapeHtml(rel.size_mb)} MB</small>
            </div>
            <div class="release-meta-row">
              <span>Archivo: <code>${escapeHtml(rel.filename)}</code></span>
              <span>Loss: <strong>${escapeHtml(lossTxt)}</strong></span>
              <span>Epoch: <strong>${escapeHtml(epochTxt)}</strong></span>
              <span>Ronda: <strong>${escapeHtml(roundTxt)}</strong></span>
            </div>
            <div class="release-sha" title="${escapeHtml(rel.sha256 || "")}">SHA-256: ${escapeHtml(shaShort)}</div>
            ${rel.notes ? `<p class="release-notes-snippet">${escapeHtml(rel.notes)}</p>` : ""}
            <div class="release-actions">
              ${
                rel.local_exists
                  ? `<button class="btn-secondary" type="button" data-action="use" data-path="${escapeHtml(rel.local_path)}">Usar en Studio</button>`
                  : ""
              }
              ${
                rel.release_notes_md
                  ? `<button class="btn-secondary" type="button" data-action="copy-notes" data-id="${escapeHtml(rel.id)}">Copiar Notas para GitHub</button>`
                  : ""
              }
              ${
                rel.local_exists && !rel.untracked
                  ? `<button class="btn-secondary" type="button" data-action="publish-gh" data-id="${escapeHtml(rel.id)}">Publicar en GitHub (gh CLI)</button>`
                  : ""
              }
              ${
                rel.github_new_release_url
                  ? `<a class="btn-secondary btn-link" href="${escapeHtml(rel.github_new_release_url)}" target="_blank" rel="noopener noreferrer">GitHub Releases ↗</a>`
                  : ""
              }
            </div>
          </article>
        `;
      })
      .join("");
  }

  async function handlePackageModelSubmit(e) {
    e.preventDefault();
    const form = $("package-model-form");
    const verInput = $("pkg-version");
    const codeInput = $("pkg-codename");
    const notesInput = $("pkg-notes");

    verInput.setCustomValidity("");
    codeInput.setCustomValidity("");
    if (!verInput.checkValidity()) {
      verInput.setCustomValidity("Usa formato tipo v0.2, v0.3 o v1.0.");
      verInput.reportValidity();
      verInput.focus();
      return;
    }
    if (!codeInput.checkValidity()) {
      codeInput.setCustomValidity("Indica un nombre clave como Prism, Lumen o Apex.");
      codeInput.reportValidity();
      codeInput.focus();
      return;
    }

    const submitBtn = $("btn-package-model");
    submitBtn.disabled = true;
    submitBtn.textContent = "Empaquetando snapshot...";
    try {
      const res = await api("/api/models/package", "POST", {
        version: verInput.value.trim(),
        codename: codeInput.value.trim(),
        notes: notesInput.value.trim(),
      });
      state.lastPackagedNotes = res.release_notes_md || "";
      $("package-notes-preview").textContent = state.lastPackagedNotes;
      $("link-latest-gh-release").href = res.model?.github_new_release_url || "#";
      $("package-notes-box").classList.remove("hidden");
      form.reset();
      await loadModelsCatalog();
      showToast(`Modelo empaquetado: ${res.model?.display_name || ""}`, "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Congelar Snapshot y Registrar en Manifiesto";
    }
  }

  async function handlePublishGh(modelId, triggerBtn) {
    const feedback = $("gh-publish-feedback");
    if (triggerBtn) {
      triggerBtn.disabled = true;
      triggerBtn.textContent = "Publicando...";
    }
    try {
      const res = await api("/api/models/publish-gh", "POST", { model_id: modelId });
      feedback.classList.remove("hidden", "warn", "ok");
      if (res.published) {
        feedback.classList.add("ok");
        feedback.innerHTML = `
          <div><strong>✓ ${escapeHtml(res.message)}</strong></div>
          <div><a class="btn-secondary btn-link" href="${escapeHtml(res.release_url || res.github_new_release_url)}" target="_blank" rel="noopener noreferrer">Ver Release en GitHub ↗</a></div>
        `;
        showToast(res.message, "success");
      } else {
        feedback.classList.add("warn");
        state.lastPackagedNotes = res.release_notes_md || "";
        feedback.innerHTML = `
          <div><strong>Aviso:</strong> ${escapeHtml(res.message)}</div>
          <div class="release-notes-actions">
            <button id="btn-feedback-copy-notes" class="btn-secondary" type="button">Copiar Notas Markdown</button>
            <a class="btn-secondary btn-link" href="${escapeHtml(res.github_new_release_url)}" target="_blank" rel="noopener noreferrer">Crear Release manualmente en GitHub ↗</a>
          </div>
        `;
        const copyBtn = $("btn-feedback-copy-notes");
        if (copyBtn) {
          copyBtn.addEventListener("click", () =>
            copyTextToClipboard(state.lastPackagedNotes, "Notas de Release copiadas")
          );
        }
        showToast("gh CLI no disponible: usa el enlace directo a GitHub", "info");
      }
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      if (triggerBtn) {
        triggerBtn.disabled = false;
        triggerBtn.textContent = "Publicar en GitHub (gh CLI)";
      }
    }
  }

  // ---------- Source Video Probing ----------
  async function loadSourceVideo(filePath) {
    if (!filePath) return;
    try {
      $("source-filename").textContent = "Analizando video con ffprobe...";
      const info = await api("/api/probe", "POST", { path: filePath });
      state.source = info;

      const nameEl = $("source-filename");
      nameEl.textContent = info.filename;
      nameEl.title = info.path;
      nameEl.classList.remove("placeholder");

      const pills = [];
      pills.push(`<span class="pill">${escapeHtml(info.resolution)}</span>`);
      pills.push(`<span class="pill">${escapeHtml(info.fps_label)}</span>`);
      pills.push(`<span class="pill">${escapeHtml(info.duration_formatted)}</span>`);
      pills.push(`<span class="pill pill-10bit">${escapeHtml(info.bit_depth_label)}</span>`);
      const isHdr = info.hdr_format && info.hdr_format !== "sdr";
      pills.push(`<span class="pill ${isHdr ? "pill-hdr" : ""}">${escapeHtml(info.color_label)}</span>`);
      $("source-pills").innerHTML = pills.join("");

      // Update range max
      const maxSec = Math.max(1, Math.floor(info.duration_sec || 15));
      $("range-end").max = String(maxSec);
      $("range-start").max = String(Math.max(0, maxSec - 1));
      if (Number($("range-end").value) > maxSec) {
        $("range-end").value = String(Math.min(15, maxSec));
      }

      // Suggest output path
      updateSuggestedOutput();
      $("btn-start-encode").disabled = false;
      refreshVideoSelectors();
      updateEncodeSummary();
      showToast(`Video cargado: ${info.filename}`, "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function selectedEngine() {
    const checked = document.querySelector('input[name="engine"]:checked');
    return checked ? checked.value : "iav1_neural";
  }

  function updateSuggestedOutput() {
    if (!state.source) return;
    const eng = selectedEngine();
    const tag = eng === "svt_standard" ? "svtav1" : "iav1";
    const full = state.source.path;
    const dot = full.lastIndexOf(".");
    const base = dot > 0 ? full.slice(0, dot) : full;
    const outPath = `${base}_${tag}.mkv`;
    $("output-path").value = outPath;
    $("encode-preview-file").textContent = outPath.split(/[\\/]/).pop();
  }

  function updateEncodeSummary() {
    const eng = selectedEngine();
    const engLabel =
      eng === "svt_standard"
        ? "SVT-AV1 Estándar"
        : `IAV1 Neural (${state.selectedModelName || "Latest"})`;
    const mode = $("encode-mode").value;
    const preset = $("encode-preset").value;
    const bitDepth = $("encode-archival12").checked ? "12-bit" : `${$("encode-bitdepth").value}-bit`;
    const rate = mode === "vod" ? `CRF ${$("encode-crf").value}` : `${$("encode-bitrate").value} kbps CBR`;
    const range =
      $("range-mode").value === "seconds"
        ? ` · ${$("range-start").value}s–${$("range-end").value}s`
        : "";
    $("encode-summary-text").textContent = `${engLabel} · ${mode.toUpperCase()} · Preset ${preset} · ${rate} · ${bitDepth}${range}`;

    const outVal = $("output-path").value.trim();
    $("encode-preview-file").textContent = outVal ? outVal.split(/[\\/]/).pop() : "—";
  }

  // ---------- Samples & Video Selectors ----------
  async function loadSamples() {
    try {
      const data = await api("/api/samples");
      state.samples = data.samples || [];
      refreshVideoSelectors();
    } catch {
      state.samples = [];
    }
  }

  function collectAllVideoOptions() {
    const map = new Map();
    const add = (label, path) => {
      if (path && !map.has(path)) map.set(path, { label, path });
    };

    if (state.source) {
      add(`Origen actual: ${state.source.filename}`, state.source.path);
    }
    for (const v of state.recentVideos) {
      add(v.label, v.path);
    }
    for (const s of state.samples) {
      add(`[${s.group}] ${s.name} (${s.size_mb} MB)`, s.path);
    }
    return Array.from(map.values());
  }

  function populateSelect(selectEl, options, preserveValue = true) {
    const prev = preserveValue ? selectEl.value : "";
    selectEl.innerHTML = "";
    if (!options.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "— Selecciona o explora un video —";
      selectEl.appendChild(opt);
      return;
    }
    for (const item of options) {
      const opt = document.createElement("option");
      opt.value = item.path;
      opt.textContent = item.label;
      selectEl.appendChild(opt);
    }
    if (prev && options.some((o) => o.path === prev)) {
      selectEl.value = prev;
    }
  }

  function refreshVideoSelectors() {
    const opts = collectAllVideoOptions();
    populateSelect($("bench-clip-select"), opts, true);
    populateSelect($("compare-video-a"), opts, true);
    populateSelect($("compare-video-b"), opts, true);
    if (!$("compare-video-b").value && opts.length > 1) {
      $("compare-video-b").value = opts[1].path;
    }
  }

  // ---------- Encode & Benchmark Execution ----------
  function getRangePayload() {
    const mode = $("range-mode").value;
    return {
      range_mode: mode,
      range_start: Number($("range-start").value || 0),
      range_end: Number($("range-end").value || 15),
    };
  }

  async function startEncode() {
    if (!state.source) {
      showToast("Primero abre un video de origen.", "error");
      return;
    }
    const outputPath = $("output-path").value.trim();
    if (!outputPath) {
      showToast("Indica una ruta de salida en «Guardar como».", "error");
      return;
    }

    const payload = {
      input_path: state.source.path,
      output_path: outputPath,
      engine: selectedEngine(),
      mode: $("encode-mode").value,
      preset: Number($("encode-preset").value),
      crf: Number($("encode-crf").value),
      bitrate: Number($("encode-bitrate").value),
      bit_depth: Number($("encode-bitdepth").value),
      archival_12bit: $("encode-archival12").checked,
      device: $("encode-device").value,
      model_path: state.selectedModelPath || undefined,
      ...getRangePayload(),
    };

    try {
      await api("/api/encode/start", "POST", payload);
      $("log-details").open = true;
      showToast("Codificación iniciada", "info");
      startPolling();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function startBenchmark() {
    const inputPath = $("bench-clip-select").value || (state.source ? state.source.path : "");
    if (!inputPath) {
      showToast("Elige un clip de custom_samples/ o abre un video.", "error");
      return;
    }

    const payload = {
      input_path: inputPath,
      crfs: $("bench-crfs").value,
      preset: Number($("bench-preset").value),
      mode: "vod",
      bit_depth: 10,
      device: $("encode-device").value || "auto",
      model_path: state.selectedModelPath || undefined,
      model_name: state.selectedModelName || undefined,
      ...getRangePayload(),
    };

    try {
      await api("/api/benchmark/start", "POST", payload);
      showToast("Benchmark AV1 vs IAV1 iniciado", "info");
      startPolling();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function stopActiveJob() {
    try {
      await api("/api/job/cancel", "POST", {});
      showToast("Deteniendo tarea...", "info");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function startPolling() {
    if (state.pollTimer) return;
    pollJobStatus();
    state.pollTimer = setInterval(pollJobStatus, 900);
  }

  function stopPolling() {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  async function pollJobStatus() {
    try {
      const st = await api("/api/job/status");
      const running = st.status === "running";

      $("btn-stop-job").disabled = !running;
      $("btn-start-encode").disabled = running || !state.source;
      $("btn-run-benchmark").disabled = running;

      const prog = $("job-progress");
      if (running && st.indeterminate) {
        prog.removeAttribute("value");
      } else {
        prog.value = Number(st.progress || 0);
      }

      $("job-stage-text").textContent = st.stage || "Listo";
      $("job-elapsed-text").textContent =
        st.elapsed_sec && st.status !== "idle" ? `${st.elapsed_sec.toFixed(1)}s` : "";

      if (st.logs && st.logs.length) {
        const logEl = $("job-log-output");
        logEl.textContent = st.logs.join("\n");
        logEl.scrollTop = logEl.scrollHeight;
      }

      if (Array.isArray(st.recent_videos) && st.recent_videos.length !== state.recentVideos.length) {
        state.recentVideos = st.recent_videos;
        refreshVideoSelectors();
      }

      if (state.lastJobStatus === "running" && !running) {
        stopPolling();
        if (st.status === "completed") {
          if (st.job_type === "benchmark" && st.result) {
            renderBenchmarkResults(st.result);
            await loadBenchmarkHistory();
            showToast("Benchmark completado con éxito", "success");
          } else if (st.job_type === "encode" && st.result) {
            showToast(`Codificación lista: ${st.result.output_name} (${st.result.size_mb} MB)`, "success");
          }
        } else if (st.status === "failed") {
          showToast(st.error || "La tarea falló.", "error");
        } else if (st.status === "cancelled") {
          showToast("Tarea detenida por el usuario.", "info");
        }
      }
      state.lastJobStatus = st.status;
    } catch {
      stopPolling();
    }
  }

  // ---------- Benchmark Results & SVG Chart ----------
  function setDeltaPill(el, value, suffix = "", higherIsBetter = true) {
    el.classList.remove("good", "bad", "neutral");
    if (value === null || value === undefined || Number.isNaN(Number(value))) {
      el.textContent = "N/A";
      el.classList.add("neutral");
      return;
    }
    const num = Number(value);
    const sign = num > 0 ? "+" : "";
    el.textContent = `${sign}${num.toFixed(2)}${suffix}`;
    if (Math.abs(num) < 0.005) {
      el.classList.add("neutral");
    } else if ((higherIsBetter && num > 0) || (!higherIsBetter && num < 0)) {
      el.classList.add("good");
    } else {
      el.classList.add("bad");
    }
  }

  function renderBenchmarkResults(record) {
    if (!record || !record.summary) return;
    state.activeBench = record;
    const s = record.summary;

    $("bench-results-section").classList.remove("hidden");
    const modelTag = record.model_name ? ` · ${record.model_name}` : "";
    $("bench-results-title").textContent = `Resultado: ${record.clip_name}${modelTag} (Preset ${record.preset} · CRF ${(record.crfs || []).join(", ")})`;

    $("kpi-ss2-std").textContent = formatNum(s.std_ssimulacra2, 2);
    $("kpi-ss2-iav1").textContent = formatNum(s.iav1_ssimulacra2, 2);
    setDeltaPill($("kpi-ss2-delta"), s.ssimulacra2_delta, " pts", true);

    $("kpi-br-std").textContent = formatNum(s.std_bitrate_kbps, 1);
    $("kpi-br-iav1").textContent = formatNum(s.iav1_bitrate_kbps, 1);
    setDeltaPill($("kpi-br-delta"), s.bitrate_delta_pct, "%", false);

    $("kpi-mb-std").textContent = formatNum(s.std_size_mb, 2);
    $("kpi-mb-iav1").textContent = formatNum(s.iav1_size_mb, 2);
    setDeltaPill($("kpi-mb-delta"), s.size_delta_pct, "%", false);

    $("kpi-time-std").textContent = `${formatNum(s.std_time_sec, 1)}s`;
    $("kpi-time-iav1").textContent = `${formatNum(s.iav1_time_sec, 1)}s`;
    setDeltaPill($("kpi-time-delta"), s.time_delta_sec, "s", false);

    const comps = record.comparison_videos || [];
    $("btn-send-to-compare").classList.toggle("hidden", comps.length < 2);

    renderBenchmarkSvgChart(s);
  }

  function renderBenchmarkSvgChart(s) {
    const svg = $("bench-chart-svg");
    const metrics = [
      { label: "SSIMULACRA2", std: s.std_ssimulacra2 || 0, iav1: s.iav1_ssimulacra2 || 0, unit: "" },
      { label: "Bitrate (kbps)", std: s.std_bitrate_kbps || 0, iav1: s.iav1_bitrate_kbps || 0, unit: "k" },
      { label: "Tamaño (MB)", std: s.std_size_mb || 0, iav1: s.iav1_size_mb || 0, unit: "MB" },
      { label: "Tiempo (s)", std: s.std_time_sec || 0, iav1: s.iav1_time_sec || 0, unit: "s" },
    ];

    const width = 720;
    const height = 220;
    const groupW = width / metrics.length;
    const maxBarH = 128;
    const baseY = 175;

    const parts = [];
    parts.push(`<line x1="20" y1="${baseY}" x2="${width - 20}" y2="${baseY}" stroke="#2e3848" stroke-width="1"/>`);

    metrics.forEach((m, idx) => {
      const cx = idx * groupW + groupW / 2;
      const peak = Math.max(m.std, m.iav1, 1);
      const hStd = Math.max(4, (m.std / peak) * maxBarH);
      const hIav1 = Math.max(4, (m.iav1 / peak) * maxBarH);

      const xStd = cx - 42;
      const xIav1 = cx + 6;
      const barW = 36;

      parts.push(`<rect x="${xStd}" y="${baseY - hStd}" width="${barW}" height="${hStd}" rx="5" fill="#64748b"/>`);
      parts.push(`<rect x="${xIav1}" y="${baseY - hIav1}" width="${barW}" height="${hIav1}" rx="5" fill="#38bdf8"/>`);

      parts.push(
        `<text x="${xStd + barW / 2}" y="${baseY - hStd - 6}" text-anchor="middle" fill="#b9c4d4" font-size="11" font-weight="600">${Number(m.std).toFixed(1)}</text>`
      );
      parts.push(
        `<text x="${xIav1 + barW / 2}" y="${baseY - hIav1 - 6}" text-anchor="middle" fill="#7dd3fc" font-size="11" font-weight="700">${Number(m.iav1).toFixed(1)}</text>`
      );
      parts.push(
        `<text x="${cx}" y="${baseY + 24}" text-anchor="middle" fill="#e2e8f0" font-size="12" font-weight="600">${escapeHtml(m.label)}</text>`
      );
    });

    svg.innerHTML = parts.join("");
  }

  async function loadBenchmarkHistory() {
    try {
      const data = await api("/api/benchmarks/history");
      state.history = data.history || [];
      const tbody = $("bench-history-body");
      if (!state.history.length) {
        tbody.innerHTML = '<tr><td colspan="8" class="empty-cell">Aún no hay benchmarks guardados.</td></tr>';
        return;
      }

      tbody.innerHTML = state.history
        .map((item) => {
          const s = item.summary || {};
          const dt = (item.recorded_utc || item.timestamp_utc || "").replace("T", " ").replace("Z", "");
          const d = s.ssimulacra2_delta;
          const dClass = d == null ? "neutral" : d >= 0 ? "good" : "bad";
          const dText = d == null ? "N/A" : `${d > 0 ? "+" : ""}${Number(d).toFixed(2)}`;
          const modelLabel = item.model_name || "Latest";
          return `
            <tr data-id="${escapeHtml(item.id)}">
              <td>${escapeHtml(dt)}</td>
              <td><strong>${escapeHtml(item.clip_name || "Clip")}</strong></td>
              <td><span class="pill">${escapeHtml(modelLabel)}</span></td>
              <td>${escapeHtml(item.range_label || "Completo")} · CRF ${escapeHtml((item.crfs || []).join(","))}</td>
              <td>${formatNum(s.std_ssimulacra2, 2)} → <strong>${formatNum(s.iav1_ssimulacra2, 2)}</strong></td>
              <td><span class="delta-pill ${dClass}">${dText}</span></td>
              <td>${formatNum(s.std_bitrate_kbps, 0)} → ${formatNum(s.iav1_bitrate_kbps, 0)}</td>
              <td><button class="btn-icon-del" data-del="${escapeHtml(item.id)}" title="Eliminar" type="button">✕</button></td>
            </tr>
          `;
        })
        .join("");
    } catch {
      // ignore
    }
  }

  // ---------- Visual A/B Comparator ----------
  function applyCompareTransform() {
    const pct = state.wipePct;
    $("frame-a-clip").style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    $("wipe-handle").style.left = `${pct}%`;
    $("wipe-range").value = String(Math.round(pct));
    $("wipe-pct").textContent = `${Math.round(pct)}%`;
    $("compare-canvas").style.transform = `scale(${state.zoom}) translate(${state.panX}px, ${state.panY}px)`;
  }

  async function extractCompareFrames() {
    const videoA = $("compare-video-a").value;
    const videoB = $("compare-video-b").value;
    const sec = Number($("compare-sec").value || 0);

    if (!videoA || !videoB) {
      showToast("Selecciona Video A y Video B para comparar.", "error");
      return;
    }

    try {
      $("btn-extract-frame").disabled = true;
      $("btn-extract-frame").textContent = "Extrayendo PNG...";
      const res = await api("/api/compare/extract", "POST", {
        video_a: videoA,
        video_b: videoB,
        timestamp_sec: sec,
      });

      $("img-frame-a").src = `${res.frame_a_url}?t=${Date.now()}`;
      $("img-frame-b").src = `${res.frame_b_url}?t=${Date.now()}`;
      $("label-a-tag").textContent = `A: ${res.video_a_name}`;
      $("label-b-tag").textContent = `B: ${res.video_b_name}`;

      $("compare-placeholder").classList.add("hidden");
      $("compare-viewport").classList.remove("hidden");
      state.wipePct = 50;
      state.panX = 0;
      state.panY = 0;
      applyCompareTransform();
      showToast(`Fotogramas extraídos en ${res.timestamp_sec}s`, "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      $("btn-extract-frame").disabled = false;
      $("btn-extract-frame").textContent = "Extraer Fotograma";
    }
  }

  function bindWipeInteractions() {
    const viewport = $("compare-viewport");
    let draggingWipe = false;

    const updateFromClientX = (clientX) => {
      const rect = viewport.getBoundingClientRect();
      const rel = ((clientX - rect.left) / rect.width) * 100;
      state.wipePct = Math.max(0, Math.min(100, rel));
      applyCompareTransform();
    };

    viewport.addEventListener("pointerdown", (e) => {
      draggingWipe = true;
      viewport.setPointerCapture(e.pointerId);
      updateFromClientX(e.clientX);
    });

    viewport.addEventListener("pointermove", (e) => {
      if (!draggingWipe) return;
      updateFromClientX(e.clientX);
    });

    viewport.addEventListener("pointerup", () => {
      draggingWipe = false;
    });

    $("wipe-range").addEventListener("input", (e) => {
      state.wipePct = Number(e.target.value);
      applyCompareTransform();
    });

    $("wipe-handle").addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") {
        state.wipePct = Math.max(0, state.wipePct - 2);
        applyCompareTransform();
      } else if (e.key === "ArrowRight") {
        state.wipePct = Math.min(100, state.wipePct + 2);
        applyCompareTransform();
      }
    });

    document.querySelectorAll(".zoom-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".zoom-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.zoom = Number(btn.dataset.zoom || 1);
        if (state.zoom === 1) {
          state.panX = 0;
          state.panY = 0;
        }
        applyCompareTransform();
      });
    });
  }

  // ---------- Event Binding ----------
  function bindEvents() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    $("btn-quick-benchmark").addEventListener("click", () => switchTab("benchmark"));

    $("btn-open-video").addEventListener("click", async () => {
      try {
        const res = await api("/api/pick-file", "POST", { mode: "open" });
        if (res.path) await loadSourceVideo(res.path);
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("btn-browse-output").addEventListener("click", async () => {
      try {
        const cur = $("output-path").value.trim();
        const defName = cur ? cur.split(/[\\/]/).pop() : "output_iav1.mkv";
        const res = await api("/api/pick-file", "POST", { mode: "save", default_name: defName });
        if (res.path) {
          $("output-path").value = res.path;
          updateEncodeSummary();
        }
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("btn-bench-browse").addEventListener("click", async () => {
      try {
        const res = await api("/api/pick-file", "POST", { mode: "open", title: "Elegir video para Benchmark" });
        if (res.path) {
          await loadSourceVideo(res.path);
          $("bench-clip-select").value = res.path;
        }
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    const pickCompareVideo = async (selectId, title) => {
      try {
        const res = await api("/api/pick-file", "POST", { mode: "open", title });
        if (res.path) {
          const name = res.path.split(/[\\/]/).pop();
          state.recentVideos.unshift({ label: `Seleccionado (${name})`, path: res.path });
          refreshVideoSelectors();
          $(selectId).value = res.path;
        }
      } catch (err) {
        showToast(err.message, "error");
      }
    };

    $("btn-pick-a").addEventListener("click", () => pickCompareVideo("compare-video-a", "Elegir Video A"));
    $("btn-pick-b").addEventListener("click", () => pickCompareVideo("compare-video-b", "Elegir Video B"));

    $("btn-start-encode").addEventListener("click", startEncode);
    $("btn-stop-job").addEventListener("click", stopActiveJob);
    $("btn-run-benchmark").addEventListener("click", startBenchmark);
    $("btn-extract-frame").addEventListener("click", extractCompareFrames);

    $("btn-send-to-compare").addEventListener("click", () => {
      if (!state.activeBench || !state.activeBench.comparison_videos) return;
      const vids = state.activeBench.comparison_videos;
      for (const v of vids) {
        if (!state.recentVideos.some((r) => r.path === v.path)) {
          state.recentVideos.unshift(v);
        }
      }
      refreshVideoSelectors();
      const stdV = vids.find((v) => v.label.includes("SVT-AV1"));
      const iav1V = vids.find((v) => v.label.includes("IAV1"));
      if (stdV) $("compare-video-a").value = stdV.path;
      if (iav1V) $("compare-video-b").value = iav1V.path;
      switchTab("compare");
    });

    $("range-mode").addEventListener("change", () => {
      $("range-seconds-box").classList.toggle("hidden", $("range-mode").value !== "seconds");
      updateEncodeSummary();
    });
    $("range-start").addEventListener("input", updateEncodeSummary);
    $("range-end").addEventListener("input", updateEncodeSummary);

    document.querySelectorAll('input[name="engine"]').forEach((radio) => {
      radio.addEventListener("change", () => {
        document.querySelectorAll(".engine-option").forEach((opt) => {
          opt.classList.toggle("active", opt.dataset.engine === selectedEngine());
        });
        updateSuggestedOutput();
        updateEncodeSummary();
      });
    });

    $("encode-mode").addEventListener("change", () => {
      const isLive = $("encode-mode").value === "live";
      $("vod-crf-group").classList.toggle("hidden", isLive);
      $("live-bitrate-group").classList.toggle("hidden", !isLive);
      $("encode-preset").value = isLive ? "9" : "6";
      $("encode-preset-val").textContent = `Preset ${$("encode-preset").value}`;
      updateEncodeSummary();
    });

    $("encode-preset").addEventListener("input", (e) => {
      $("encode-preset-val").textContent = `Preset ${e.target.value}`;
      updateEncodeSummary();
    });

    $("encode-crf").addEventListener("input", (e) => {
      $("encode-crf-val").textContent = `CRF ${e.target.value}`;
      updateEncodeSummary();
    });

    $("encode-bitrate").addEventListener("input", updateEncodeSummary);
    $("encode-bitdepth").addEventListener("change", updateEncodeSummary);
    $("encode-archival12").addEventListener("change", updateEncodeSummary);
    $("output-path").addEventListener("input", updateEncodeSummary);

    $("bench-history-body").addEventListener("click", async (e) => {
      const delBtn = e.target.closest("[data-del]");
      if (delBtn) {
        e.stopPropagation();
        try {
          await api("/api/benchmarks/delete", "POST", { id: delBtn.dataset.del });
          await loadBenchmarkHistory();
        } catch (err) {
          showToast(err.message, "error");
        }
        return;
      }
      const row = e.target.closest("tr[data-id]");
      if (row) {
        const found = state.history.find((h) => h.id === row.dataset.id);
        if (found) renderBenchmarkResults(found);
      }
    });

    $("active-model-select").addEventListener("change", updateSelectedModelFromSelect);
    $("package-model-form").addEventListener("submit", handlePackageModelSubmit);
    $("pkg-version").addEventListener("input", (e) => e.target.setCustomValidity(""));
    $("pkg-codename").addEventListener("input", (e) => e.target.setCustomValidity(""));

    $("btn-copy-latest-notes").addEventListener("click", () => {
      copyTextToClipboard(state.lastPackagedNotes, "Notas Markdown copiadas para GitHub");
    });

    $("btn-refresh-models").addEventListener("click", async () => {
      await loadModelsCatalog();
      showToast("Catálogo de modelos actualizado", "info");
    });

    $("btn-open-releases-dir").addEventListener("click", async () => {
      try {
        await api("/api/models/open-releases-dir", "POST", {});
        showToast("Carpeta models/releases/ abierta", "info");
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("models-releases-list").addEventListener("click", async (e) => {
      const btn = e.target.closest("button[data-action]");
      if (!btn) return;
      const action = btn.dataset.action;
      if (action === "use") {
        const path = btn.dataset.path;
        const sel = $("active-model-select");
        if (path && sel) {
          sel.value = path;
          updateSelectedModelFromSelect();
          showToast(`Modelo activo cambiado a ${state.selectedModelName}`, "success");
        }
      } else if (action === "copy-notes") {
        const id = btn.dataset.id;
        const rel = (state.modelsCatalog?.releases || []).find((r) => r.id === id);
        if (rel && rel.release_notes_md) {
          await copyTextToClipboard(rel.release_notes_md, `Notas de ${rel.display_name} copiadas`);
        }
      } else if (action === "publish-gh") {
        const id = btn.dataset.id;
        if (id) await handlePublishGh(id, btn);
      }
    });

    bindWipeInteractions();
  }

  // ---------- Init ----------
  async function init() {
    bindEvents();
    updateEncodeSummary();
    await Promise.all([loadModelsCatalog(), loadSamples(), loadBenchmarkHistory()]);
    await pollJobStatus();
    if (state.lastJobStatus === "running") {
      startPolling();
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
