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
    selectedModelName: "IAV1 General v0.2",
    lastPackagedNotes: "",
    presets: [],
    activePresetId: "",
    queue: [],
    previewFrames: [],
    previewIndex: 0,
    audioTracks: null, // null = passthru all; array = explicit tracks
    subtitleTracks: null, // null = passthru all; array = explicit tracks
    chapters: [],
    pollTimer: null,
    pollInFlight: false,
    lastLogCount: -1,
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

  async function pickNativeFilePath(opts = {}) {
    const mode = opts.mode || "open";
    const initialDir = opts.initial_dir || null;
    const defaultName = opts.default_name || null;
    const title = opts.title || null;
    if (window.pywebview && window.pywebview.api && typeof window.pywebview.api.pick_file === "function") {
      try {
        const chosen = await window.pywebview.api.pick_file(mode, initialDir, defaultName, title);
        return chosen || null;
      } catch {
        // Fallback to HTTP picker
      }
    }
    const res = await api("/api/pick-file", "POST", opts);
    return res.path || null;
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

  function formatSec(sec) {
    const total = Math.max(0, Math.round(Number(sec) || 0));
    const hrs = Math.floor(total / 3600);
    const mins = Math.floor((total % 3600) / 60);
    const s = total % 60;
    const pad = (n) => String(n).padStart(2, "0");
    return hrs > 0 ? `${pad(hrs)}:${pad(mins)}:${pad(s)}` : `${pad(mins)}:${pad(s)}`;
  }

  function switchTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      const active = panel.id === `panel-${tabName}`;
      panel.classList.toggle("active", active);
      panel.hidden = !active;
    });
  }

  function switchSubtab(subName) {
    document.querySelectorAll(".subtab-btn").forEach((btn) => {
      const active = btn.dataset.subtab === subName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
      if (active && btn.scrollIntoView) {
        btn.scrollIntoView({ block: "nearest", inline: "nearest" });
      }
    });
    document.querySelectorAll(".subtab-panel").forEach((panel) => {
      const active = panel.id === `subpanel-${subName}`;
      panel.classList.toggle("active", active);
      panel.hidden = !active;
    });
  }

  // Light-dismiss fallback for browsers without native <dialog closedby="any">
  function setupDialogFallbacks() {
    if ("closedBy" in HTMLDialogElement.prototype) return;
    const isOutside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    document.querySelectorAll('dialog[closedby="any"]').forEach((dialog) => {
      let pressedOutside = false;
      dialog.addEventListener("pointerdown", (e) => {
        pressedOutside = isOutside(e, dialog);
      });
      dialog.addEventListener("pointerup", (e) => {
        if (pressedOutside && isOutside(e, dialog)) dialog.close();
      });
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
    state.selectedModelName = opt ? opt.dataset.label || opt.textContent : "IAV1 General v0.2";
    const exists = opt ? opt.dataset.exists === "true" : false;

    const badge = $("model-badge");
    badge.classList.remove("model-loading", "model-ready", "model-missing");
    badge.classList.add(exists ? "model-ready" : "model-missing");
    badge.title = opt ? opt.title || state.selectedModelName : "Modelo activo";
    updateEncodeSummary();
  }

  function applyModelsCatalog(data) {
    state.modelsCatalog = data || {};
    const active = state.modelsCatalog.active_model || {};
    const releases = state.modelsCatalog.releases || [];

    const sel = $("active-model-select");
    const prevVal = state.selectedModelPath || sel.value;
    sel.innerHTML = "";

    const addedLabels = new Set();

    // Published / stable models first (e.g. IAV1 General v0.2) without raw .onnx names
    for (const rel of releases) {
      if (!rel.local_exists) continue;
      const cleanLabel = rel.display_name || "IAV1 General v0.2";
      const opt = document.createElement("option");
      opt.value = rel.local_path;
      opt.textContent = cleanLabel;
      opt.dataset.label = cleanLabel;
      opt.dataset.exists = "true";
      opt.title = `${cleanLabel} (${rel.size_mb} MB)`;
      sel.appendChild(opt);
      addedLabels.add(cleanLabel);
    }

    // Active dev model if checkpoint exists (IAV1 General (Dev)) or fallback if no releases
    if (active.is_dev || sel.options.length === 0) {
      const activeLabel = active.display_name || (active.is_dev ? "IAV1 General (Dev)" : "IAV1 General v0.2");
      if (!addedLabels.has(activeLabel)) {
        const devOpt = document.createElement("option");
        devOpt.value = active.local_path || "";
        devOpt.textContent = active.local_exists ? activeLabel : `${activeLabel} (No encontrado)`;
        devOpt.dataset.label = activeLabel;
        devOpt.dataset.exists = active.local_exists ? "true" : "false";
        devOpt.title = active.local_exists
          ? `${activeLabel} (${active.size_mb} MB) · Actualizado: ${active.updated_display || ""}`
          : `Modelo no encontrado`;
        sel.appendChild(devOpt);
      }
    }

    if (prevVal && Array.from(sel.options).some((o) => o.value === prevVal)) {
      sel.value = prevVal;
    }
    updateSelectedModelFromSelect();

    const activeMeta = $("active-model-meta");
    if (activeMeta) {
      const label = active.display_name || "IAV1 General v0.2";
      activeMeta.textContent = active.local_exists
        ? `${label} · ${active.size_mb} MB · ${active.updated_display || ""}`
        : `${label} (No encontrado)`;
    }

    renderReleasesList(releases);
  }

  async function loadModelsCatalog() {
    try {
      const data = await api("/api/models");
      applyModelsCatalog(data);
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

  // ---------- Source Video Probing & 10-Frame Preview ----------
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

      const nAudio = (info.audio_tracks || []).length;
      const nSubs = (info.subtitle_tracks || []).length;
      const nChap = (info.chapters || []).length;
      const pills = [
        `<span class="pill">${escapeHtml(info.resolution)}</span>`,
        `<span class="pill">${escapeHtml(info.fps_label)}</span>`,
        `<span class="pill">${escapeHtml(info.duration_formatted)}</span>`,
        `<span class="pill pill-10bit">${escapeHtml(info.bit_depth_label)}</span>`,
      ];
      const isHdr = info.hdr_format && info.hdr_format !== "sdr";
      pills.push(`<span class="pill ${isHdr ? "pill-hdr" : ""}">${escapeHtml(info.color_label)}</span>`);
      pills.push(`<span class="pill">Audio: ${nAudio}</span>`);
      if (nSubs > 0) pills.push(`<span class="pill">Subs: ${nSubs}</span>`);
      if (nChap > 0) pills.push(`<span class="pill">Cap: ${nChap}</span>`);
      $("source-pills").innerHTML = pills.join("");

      // Range limits
      const maxSec = Math.max(0.5, Math.ceil((info.duration_sec || 15) * 10) / 10);
      $("range-end").max = String(maxSec);
      $("range-start").max = String(Math.max(0, Number((maxSec - 0.1).toFixed(1))));
      if (Number($("range-end").value) > maxSec) {
        $("range-end").value = String(Math.min(15, maxSec));
      }

      // Initialize tracks & chapters from probed source
      state.audioTracks = (info.audio_tracks || []).map((t) => ({
        source_index: t.audio_index,
        codec: "copy",
        bitrate_kbps: t.bitrate_kbps || 192,
        mixdown: "original",
        sample_rate: "auto",
        gain_db: 0,
        language: t.language || "",
        title: t.title || "",
      }));
      state.subtitleTracks = (info.subtitle_tracks || []).map((s) => ({
        source_type: "embedded",
        source_index: s.sub_index,
        file_path: "",
        forced: Boolean(s.forced),
        default: Boolean(s.default),
        burn_in: false,
        language: s.language || "",
        title: s.title || "",
        codec: s.codec || "",
      }));
      state.chapters = (info.chapters || []).map((c) => ({ ...c }));

      renderAudioTracks();
      renderSubtitleTracks();
      renderChapters();
      populateChapterRangeSelects();

      // Enable toolbar controls
      $("btn-start-encode").disabled = false;
      $("btn-add-queue").disabled = false;
      $("btn-open-preview").disabled = false;
      $("btn-refresh-preview").disabled = false;
      $("btn-auto-crop").disabled = false;

      updateSuggestedOutput();
      refreshVideoSelectors();
      updateEncodeSummary();
      showToast(`Fuente cargada: ${info.filename}`, "success");

      // Automatically fetch 10-frame preview in background
      loadPreviewFrames();
    } catch (err) {
      const nameEl = $("source-filename");
      if (state.source) {
        nameEl.textContent = state.source.filename;
        nameEl.classList.remove("placeholder");
      } else {
        nameEl.textContent = "Ningún video abierto — pulsa «Abrir fuente»";
        nameEl.classList.add("placeholder");
      }
      showToast(err.message, "error");
    }
  }

  async function loadPreviewFrames() {
    if (!state.source) return;
    const btn = $("btn-refresh-preview");
    btn.disabled = true;
    btn.textContent = "Cargando...";
    try {
      const res = await api("/api/preview-frames", "POST", {
        path: state.source.path,
        count: 10,
        duration_sec: state.source.duration_sec || 0,
      });
      state.previewFrames = res.frames || [];
      state.previewIndex = 0;
      renderPreviewFrame();
    } catch (err) {
      showToast(`Previsualización: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Cargar 10 fotogramas";
    }
  }

  function renderPreviewFrame() {
    const frames = state.previewFrames;
    const total = frames.length;
    const img = $("preview-img");
    const ph = $("preview-placeholder");
    const badge = $("preview-time-badge");

    if (!total) {
      img.classList.add("hidden");
      badge.classList.add("hidden");
      ph.classList.remove("hidden");
      $("preview-counter").textContent = "0 de 10";
      $("btn-prev-frame").disabled = true;
      $("btn-next-frame").disabled = true;
      return;
    }

    const idx = Math.max(0, Math.min(total - 1, state.previewIndex));
    state.previewIndex = idx;
    const f = frames[idx];
    img.src = f.url;
    img.classList.remove("hidden");
    ph.classList.add("hidden");
    badge.textContent = f.timestamp_formatted || formatSec(f.timestamp_sec);
    badge.classList.remove("hidden");
    $("preview-counter").textContent = `${idx + 1} de ${total}`;
    $("btn-prev-frame").disabled = idx <= 0;
    $("btn-next-frame").disabled = idx >= total - 1;
  }

  async function runAutoCrop() {
    if (!state.source) return;
    const btn = $("btn-auto-crop");
    btn.disabled = true;
    btn.textContent = "Detectando...";
    try {
      const res = await api("/api/probe/cropdetect", "POST", {
        path: state.source.path,
        width: state.source.width,
        height: state.source.height,
        duration_sec: state.source.duration_sec,
      });
      const c = res.crop || { top: 0, bottom: 0, left: 0, right: 0 };
      $("opt-crop-top").value = String(c.top || 0);
      $("opt-crop-bottom").value = String(c.bottom || 0);
      $("opt-crop-left").value = String(c.left || 0);
      $("opt-crop-right").value = String(c.right || 0);
      updateEncodeSummary();
      showToast(`Recorte detectado: T${c.top} B${c.bottom} L${c.left} R${c.right}`, "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Detectar Automático";
    }
  }

  // ---------- Audio, Subtitles & Chapters Tables ----------
  function renderAudioTracks() {
    const tbody = $("audio-tracks-body");
    const srcAudio = state.source?.audio_tracks || [];
    const list = state.audioTracks;

    if (!list || !list.length) {
      tbody.innerHTML =
        '<tr><td colspan="8" class="empty-cell">Sin pistas de audio seleccionadas (sin audio en salida si se limpió, o Passthru por defecto sin fuente).</td></tr>';
      updateEncodeSummary();
      return;
    }

    tbody.innerHTML = list
      .map((tr, idx) => {
        const srcOpts = srcAudio.length
          ? srcAudio
              .map(
                (s) =>
                  `<option value="${s.audio_index}" ${s.audio_index === tr.source_index ? "selected" : ""}>#${s.audio_index + 1} ${escapeHtml(s.language.toUpperCase())} · ${escapeHtml(s.codec.toUpperCase())} ${escapeHtml(s.channel_layout)}</option>`
              )
              .join("")
          : `<option value="${tr.source_index}">Pista #${tr.source_index + 1}</option>`;
        const isCopy = tr.codec === "copy";
        const isFlac = tr.codec === "flac";
        return `
          <tr data-audio-idx="${idx}">
            <td><select class="compact-select" data-field="source_index">${srcOpts}</select></td>
            <td>
              <select class="compact-select" data-field="codec">
                <option value="copy" ${tr.codec === "copy" ? "selected" : ""}>Passthru (Copiar)</option>
                <option value="opus" ${tr.codec === "opus" ? "selected" : ""}>Opus</option>
                <option value="aac" ${tr.codec === "aac" ? "selected" : ""}>AAC</option>
                <option value="flac" ${tr.codec === "flac" ? "selected" : ""}>FLAC (Sin pérdida)</option>
              </select>
            </td>
            <td>
              <select class="compact-select" data-field="bitrate_kbps" ${isCopy || isFlac ? "disabled" : ""}>
                ${[96, 128, 160, 192, 256, 320, 448, 512]
                  .map((b) => `<option value="${b}" ${Number(tr.bitrate_kbps) === b ? "selected" : ""}>${b} kbps</option>`)
                  .join("")}
              </select>
            </td>
            <td>
              <select class="compact-select" data-field="mixdown" ${isCopy ? "disabled" : ""}>
                <option value="original" ${tr.mixdown === "original" ? "selected" : ""}>Original</option>
                <option value="stereo" ${tr.mixdown === "stereo" ? "selected" : ""}>Estéreo (2.0)</option>
                <option value="5.1" ${tr.mixdown === "5.1" ? "selected" : ""}>5.1 Surround</option>
                <option value="mono" ${tr.mixdown === "mono" ? "selected" : ""}>Mono</option>
              </select>
            </td>
            <td>
              <select class="compact-select" data-field="sample_rate" ${isCopy ? "disabled" : ""}>
                <option value="auto" ${!tr.sample_rate || tr.sample_rate === "auto" ? "selected" : ""}>Auto</option>
                <option value="44100" ${String(tr.sample_rate) === "44100" ? "selected" : ""}>44.1 kHz</option>
                <option value="48000" ${String(tr.sample_rate) === "48000" ? "selected" : ""}>48 kHz</option>
              </select>
            </td>
            <td><input class="input-control" type="number" step="0.5" min="-20" max="20" data-field="gain_db" value="${Number(tr.gain_db || 0)}" ${isCopy ? "disabled" : ""}></td>
            <td><input class="input-control" type="text" data-field="title" value="${escapeHtml(tr.title || "")}" placeholder="Opcional"></td>
            <td><button class="btn-icon-del" type="button" data-remove-audio="${idx}" title="Quitar pista">✕</button></td>
          </tr>
        `;
      })
      .join("");
    updateEncodeSummary();
  }

  function renderSubtitleTracks() {
    const tbody = $("subtitle-tracks-body");
    const srcSubs = state.source?.subtitle_tracks || [];
    const list = state.subtitleTracks;

    if (!list || !list.length) {
      tbody.innerHTML =
        '<tr><td colspan="6" class="empty-cell">Sin pistas de subtítulos agregadas.</td></tr>';
      updateEncodeSummary();
      return;
    }

    tbody.innerHTML = list
      .map((sub, idx) => {
        let sourceCell = "";
        if (sub.source_type === "external") {
          const fname = (sub.file_path || "").split(/[\\/]/).pop() || "externo.srt";
          sourceCell = `<span class="pill pill-10bit">Externo</span> <code title="${escapeHtml(sub.file_path)}">${escapeHtml(fname)}</code>`;
        } else {
          const opts = srcSubs.length
            ? srcSubs
                .map(
                  (s) =>
                    `<option value="${s.sub_index}" ${s.sub_index === sub.source_index ? "selected" : ""}>#${s.sub_index + 1} ${escapeHtml(s.language.toUpperCase())} · ${escapeHtml(s.codec.toUpperCase())}${s.title ? ` (${escapeHtml(s.title)})` : ""}</option>`
                )
                .join("")
            : `<option value="${sub.source_index}">Pista #${sub.source_index + 1}</option>`;
          sourceCell = `<select class="compact-select" data-sub-field="source_index">${opts}</select>`;
        }
        return `
          <tr data-sub-idx="${idx}">
            <td>${sourceCell}</td>
            <td><input class="input-control" style="width:70px" type="text" data-sub-field="language" value="${escapeHtml(sub.language || "")}" placeholder="spa"></td>
            <td><input type="checkbox" data-sub-field="forced" ${sub.forced ? "checked" : ""}></td>
            <td><input type="checkbox" data-sub-field="default" ${sub.default ? "checked" : ""}></td>
            <td><input type="checkbox" data-sub-field="burn_in" ${sub.burn_in ? "checked" : ""}></td>
            <td><button class="btn-icon-del" type="button" data-remove-sub="${idx}" title="Quitar subtítulo">✕</button></td>
          </tr>
        `;
      })
      .join("");
    updateEncodeSummary();
  }

  function renderChapters() {
    const tbody = $("chapters-body");
    if (!state.chapters.length) {
      tbody.innerHTML =
        '<tr><td colspan="6" class="empty-cell">No hay capítulos. Pulsa «+ Agregar capítulo» o importa un archivo.</td></tr>';
      updateEncodeSummary();
      return;
    }

    tbody.innerHTML = state.chapters
      .map((ch, idx) => {
        const dur = Math.max(0, Number(ch.end_sec || 0) - Number(ch.start_sec || 0));
        return `
          <tr data-ch-idx="${idx}">
            <td>${idx + 1}</td>
            <td><input class="input-control" type="number" step="0.1" min="0" data-ch-field="start_sec" value="${Number(ch.start_sec || 0)}"></td>
            <td><input class="input-control" type="number" step="0.1" min="0" data-ch-field="end_sec" value="${Number(ch.end_sec || 0)}"></td>
            <td>${formatSec(dur)}</td>
            <td><input class="input-control" type="text" data-ch-field="title" value="${escapeHtml(ch.title || `Capítulo ${idx + 1}`)}"></td>
            <td><button class="btn-icon-del" type="button" data-remove-ch="${idx}" title="Eliminar capítulo">✕</button></td>
          </tr>
        `;
      })
      .join("");
    updateEncodeSummary();
  }

  function populateChapterRangeSelects() {
    const sStart = $("range-ch-start");
    const sEnd = $("range-ch-end");
    sStart.innerHTML = "";
    sEnd.innerHTML = "";
    if (!state.chapters.length) {
      sStart.innerHTML = '<option value="0">—</option>';
      sEnd.innerHTML = '<option value="0">—</option>';
      return;
    }
    state.chapters.forEach((ch, idx) => {
      const label = `${idx + 1}: ${ch.title || `Cap ${idx + 1}`}`;
      const o1 = document.createElement("option");
      o1.value = String(idx);
      o1.textContent = label;
      sStart.appendChild(o1);
      const o2 = o1.cloneNode(true);
      sEnd.appendChild(o2);
    });
    sStart.value = "0";
    sEnd.value = String(state.chapters.length - 1);
  }

  function exportChaptersFfmetadata() {
    if (!state.chapters.length) {
      showToast("No hay capítulos para exportar.", "error");
      return;
    }
    const lines = [";FFMETADATA1"];
    state.chapters.forEach((ch, idx) => {
      const startMs = Math.max(0, Math.round((Number(ch.start_sec) || 0) * 1000));
      const endMs = Math.max(startMs + 1, Math.round((Number(ch.end_sec) || 0) * 1000));
      lines.push("[CHAPTER]", "TIMEBASE=1/1000", `START=${startMs}`, `END=${endMs}`, `title=${ch.title || `Capítulo ${idx + 1}`}`);
    });
    const blob = new Blob([lines.join("\n") + "\n"], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${state.source?.stem || "iav1"}_chapters.ffmeta.txt`;
    a.click();
    URL.revokeObjectURL(a.href);
    showToast("Capítulos exportados en formato FFMETADATA", "success");
  }

  // ---------- Encoding Options Collector & Presets ----------
  function selectedEngine() {
    const checked = document.querySelector('input[name="engine"]:checked');
    return checked ? checked.value : "iav1_neural";
  }

  function collectEncodeOptions() {
    return {
      container: $("opt-container").value,
      web_optimized: $("opt-web-optimized").checked,
      preserve_metadata: $("opt-preserve-metadata").checked,
      hflip: $("opt-hflip").checked,
      rotate: Number($("opt-rotate").value || 0),
      crop_top: Number($("opt-crop-top").value || 0),
      crop_bottom: Number($("opt-crop-bottom").value || 0),
      crop_left: Number($("opt-crop-left").value || 0),
      crop_right: Number($("opt-crop-right").value || 0),
      resolution_limit: $("opt-res-limit").value,
      scale_width: $("opt-scale-w").value ? Number($("opt-scale-w").value) : null,
      scale_height: $("opt-scale-h").value ? Number($("opt-scale-h").value) : null,
      keep_aspect: $("opt-keep-aspect").checked,
      allow_upscale: $("opt-allow-upscale").checked,
      pad_top: Number($("opt-pad-top").value || 0),
      pad_bottom: Number($("opt-pad-bottom").value || 0),
      pad_left: Number($("opt-pad-left").value || 0),
      pad_right: Number($("opt-pad-right").value || 0),
      pad_color: $("opt-pad-color").value,
      deinterlace: $("opt-deinterlace").value,
      denoise: $("opt-denoise").value,
      sharpen: $("opt-sharpen").value,
      deblock: $("opt-deblock").value,
      colorspace: $("opt-colorspace").value,
      grayscale: $("opt-grayscale").checked,
      hwaccel: $("opt-hwaccel") ? $("opt-hwaccel").value : "auto",
      fps_mode: $("opt-fps-mode").value,
      fps_pacing: $("opt-fps-pacing").value,
      color_range: $("opt-color-range").value,
      tune: $("opt-tune").value,
      fast_decode: Number($("opt-fast-decode").value || 0),
      encoder_profile: $("opt-profile").value,
      encoder_level: $("opt-level").value,
      extra_options: $("opt-extra-svt").value.trim(),
      audio_tracks: state.audioTracks !== null ? state.audioTracks : null,
      subtitle_tracks: state.subtitleTracks !== null ? state.subtitleTracks : null,
      create_chapters: $("opt-create-chapters").checked,
      chapters: state.chapters.length ? state.chapters : null,
    };
  }

  function getRangePayload() {
    const mode = $("range-mode").value;
    if (mode === "chapters" && state.chapters.length) {
      const iStart = Math.max(0, Number($("range-ch-start").value || 0));
      const iEnd = Math.max(iStart, Number($("range-ch-end").value || iStart));
      const chStart = state.chapters[iStart] || state.chapters[0];
      const chEnd = state.chapters[iEnd] || chStart;
      return {
        range_mode: "chapters",
        range_start: Number(chStart.start_sec || 0),
        range_end: Number(chEnd.end_sec || chStart.start_sec || 0),
      };
    }
    return {
      range_mode: mode,
      range_start: Number($("range-start").value || 0),
      range_end: Number($("range-end").value || 15),
    };
  }

  const QUALITY_MODES = {
    capped_crf: {
      label: "Tope Inteligente",
      hint: "CRF constante con techo de kbps: ahorra en escenas fáciles y sube solo hasta el tope.",
    },
    crf: {
      label: "CRF",
      hint: "Calidad estable sin techo de bitrate: el tamaño depende del contenido.",
    },
    vbr: {
      label: "VBR",
      hint: "Bitrate medio objetivo para un tamaño de archivo predecible; 2 pasadas lo afinan.",
    },
    cbr: {
      label: "CBR en vivo",
      hint: "Bitrate fijo y baja latencia: pensado solo para streaming en directo.",
    },
  };

  function qualityMode() {
    const v = $("encode-mode").value;
    return Object.prototype.hasOwnProperty.call(QUALITY_MODES, v) ? v : "crf";
  }

  /** Show only the controls relevant to the selected quality-control mode. */
  function updateQualityPanel() {
    const m = qualityMode();
    $("vod-crf-group").classList.toggle("hidden", m === "vbr" || m === "cbr");
    $("capped-bitrate-group").classList.toggle("hidden", m !== "capped_crf");
    $("live-bitrate-group").classList.toggle("hidden", m !== "vbr" && m !== "cbr");
    $("vbr-passes-group").classList.toggle("hidden", m !== "vbr");
    $("encode-crf-label").textContent = m === "capped_crf" ? "CRF base (calidad objetivo)" : "Calidad Constante (CRF)";
    $("encode-bitrate-label").textContent = m === "cbr" ? "Bitrate Fijo (kbps)" : "Bitrate Promedio (kbps)";
    $("encode-bitrate-hint").textContent =
      m === "cbr"
        ? "Tasa constante para transmisión en directo (baja latencia)."
        : "Tamaño de archivo predecible alrededor de este bitrate medio.";
    $("quality-mode-hint").textContent = QUALITY_MODES[m].hint;
    const isStd = selectedEngine() === "svt_standard";
    $("roi-strength-group").classList.toggle("hidden", isStd);
  }

  function qualityRateText() {
    const m = qualityMode();
    if (m === "capped_crf") return `CRF ${$("encode-crf").value} + tope ${$("encode-maxbitrate").value} kbps`;
    if (m === "vbr") return `${$("encode-bitrate").value} kbps VBR${$("encode-two-pass").checked ? " (2 pasadas)" : ""}`;
    if (m === "cbr") return `${$("encode-bitrate").value} kbps CBR`;
    return `CRF ${$("encode-crf").value}`;
  }

  function buildFullEncodePayload() {
    const qm = qualityMode();
    return {
      input_path: state.source ? state.source.path : "",
      output_path: $("output-path").value.trim(),
      engine: selectedEngine(),
      mode: qm === "cbr" ? "live" : "vod",
      rate_control: qm,
      preset: Number($("encode-preset").value),
      crf: Number($("encode-crf").value),
      bitrate: Number($("encode-bitrate").value),
      max_bitrate: Number($("encode-maxbitrate").value),
      passes: qm === "vbr" && $("encode-two-pass").checked ? 2 : 1,
      roi_strength: $("encode-roi-strength").value,
      bit_depth: Number($("encode-bitdepth").value),
      archival_12bit: $("encode-archival12").checked,
      device: $("encode-device").value,
      model_path: state.selectedModelPath || undefined,
      ...getRangePayload(),
      options: collectEncodeOptions(),
    };
  }

  function applyConfigToUi(cfg) {
    if (!cfg) return;
    if (cfg.engine) {
      const r = document.querySelector(`input[name="engine"][value="${cfg.engine}"]`);
      if (r) {
        r.checked = true;
        document.querySelectorAll(".engine-option").forEach((opt) => {
          opt.classList.toggle("active", opt.dataset.engine === cfg.engine);
        });
      }
    }
    // Backward compatible with presets saved before the 4-mode selector (mode: vod|live)
    const cfgRc = cfg.rate_control && QUALITY_MODES[cfg.rate_control] ? cfg.rate_control : cfg.mode === "live" ? "cbr" : cfg.mode ? "crf" : null;
    if (cfgRc) $("encode-mode").value = cfgRc;
    if (cfg.max_bitrate != null) $("encode-maxbitrate").value = String(cfg.max_bitrate);
    if (cfg.passes != null) $("encode-two-pass").checked = Number(cfg.passes) === 2;
    if (cfg.roi_strength) $("encode-roi-strength").value = String(cfg.roi_strength);
    updateQualityPanel();
    if (cfg.preset != null) {
      $("encode-preset").value = String(cfg.preset);
      $("encode-preset-val").textContent = `Preset ${cfg.preset}`;
    }
    if (cfg.crf != null) {
      $("encode-crf").value = String(cfg.crf);
      $("encode-crf-val").textContent = `CRF ${cfg.crf}`;
    }
    if (cfg.bitrate != null) $("encode-bitrate").value = String(cfg.bitrate);
    if (cfg.bit_depth != null) $("encode-bitdepth").value = String(cfg.bit_depth);
    if (cfg.device) $("encode-device").value = cfg.device;
    if (cfg.archival_12bit != null) $("encode-archival12").checked = Boolean(cfg.archival_12bit);

    if (cfg.range_mode) {
      $("range-mode").value = cfg.range_mode;
      updateRangeVisibility();
    }
    if (cfg.range_start != null) $("range-start").value = String(cfg.range_start);
    if (cfg.range_end != null) $("range-end").value = String(cfg.range_end);

    const o = cfg.options || {};
    if (o.container) $("opt-container").value = o.container;
    if (o.web_optimized != null) $("opt-web-optimized").checked = Boolean(o.web_optimized);
    if (o.preserve_metadata != null) $("opt-preserve-metadata").checked = Boolean(o.preserve_metadata);
    if (o.hflip != null) $("opt-hflip").checked = Boolean(o.hflip);
    if (o.rotate != null) $("opt-rotate").value = String(o.rotate);
    if (o.crop_top != null) $("opt-crop-top").value = String(o.crop_top);
    if (o.crop_bottom != null) $("opt-crop-bottom").value = String(o.crop_bottom);
    if (o.crop_left != null) $("opt-crop-left").value = String(o.crop_left);
    if (o.crop_right != null) $("opt-crop-right").value = String(o.crop_right);
    if (o.resolution_limit) $("opt-res-limit").value = o.resolution_limit;
    $("opt-scale-w").value = o.scale_width ? String(o.scale_width) : "";
    $("opt-scale-h").value = o.scale_height ? String(o.scale_height) : "";
    if (o.keep_aspect != null) $("opt-keep-aspect").checked = Boolean(o.keep_aspect);
    if (o.allow_upscale != null) $("opt-allow-upscale").checked = Boolean(o.allow_upscale);
    if (o.pad_top != null) $("opt-pad-top").value = String(o.pad_top);
    if (o.pad_bottom != null) $("opt-pad-bottom").value = String(o.pad_bottom);
    if (o.pad_left != null) $("opt-pad-left").value = String(o.pad_left);
    if (o.pad_right != null) $("opt-pad-right").value = String(o.pad_right);
    if (o.pad_color) $("opt-pad-color").value = o.pad_color;
    if (o.deinterlace) $("opt-deinterlace").value = o.deinterlace;
    if (o.denoise) $("opt-denoise").value = o.denoise;
    if (o.sharpen) $("opt-sharpen").value = o.sharpen;
    if (o.deblock) $("opt-deblock").value = o.deblock;
    if (o.colorspace) $("opt-colorspace").value = o.colorspace;
    if (o.grayscale != null) $("opt-grayscale").checked = Boolean(o.grayscale);
    if (o.hwaccel && $("opt-hwaccel")) $("opt-hwaccel").value = o.hwaccel;
    if (o.fps_mode) $("opt-fps-mode").value = o.fps_mode;
    if (o.fps_pacing) $("opt-fps-pacing").value = o.fps_pacing;
    if (o.color_range) $("opt-color-range").value = o.color_range;
    if (o.tune) $("opt-tune").value = o.tune;
    if (o.fast_decode != null) $("opt-fast-decode").value = String(o.fast_decode);
    if (o.encoder_profile) $("opt-profile").value = o.encoder_profile;
    if (o.encoder_level) $("opt-level").value = o.encoder_level;
    if (o.extra_options != null) $("opt-extra-svt").value = o.extra_options;
    if (o.create_chapters != null) $("opt-create-chapters").checked = Boolean(o.create_chapters);

    updateSuggestedOutput();
    updateEncodeSummary();
  }

  function applyPresets(presets) {
    state.presets = Array.isArray(presets) ? presets : [];
    const sel = $("preset-select");
    const prev = state.activePresetId || sel.value;
    sel.innerHTML = "";
    for (const p of state.presets) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = `${p.builtin ? "[IAV1] " : "[Usuario] "}${p.name}`;
      sel.appendChild(opt);
    }
    if (prev && state.presets.some((p) => p.id === prev)) {
      sel.value = prev;
    }
    state.activePresetId = sel.value;
    updatePresetInfo();
  }

  async function loadPresets() {
    try {
      const data = await api("/api/presets");
      applyPresets(data.presets || []);
    } catch {
      // ignore
    }
  }

  function updatePresetInfo() {
    const p = state.presets.find((x) => x.id === $("preset-select").value);
    $("preset-desc-text").textContent = p ? p.description || "" : "";
    $("btn-preset-delete").classList.toggle("hidden", !p || Boolean(p.builtin));
  }

  function updateSuggestedOutput() {
    if (!state.source) return;
    const eng = selectedEngine();
    const tag = eng === "svt_standard" ? "svtav1" : "iav1";
    const ext = $("opt-container").value || "mkv";
    const full = state.source.path;
    const dot = full.lastIndexOf(".");
    const base = dot > 0 ? full.slice(0, dot) : full;
    const outPath = `${base}_${tag}.${ext}`;
    $("output-path").value = outPath;
    $("encode-preview-file").textContent = outPath.split(/[\\/]/).pop();
  }

  function updateEncodeSummary() {
    const eng = selectedEngine();
    const engLabel =
      eng === "svt_standard"
        ? "SVT-AV1 Estándar"
        : `IAV1 Neural (${state.selectedModelName || "Latest"})`;
    const preset = $("encode-preset").value;
    const bitDepth = $("encode-archival12").checked ? "12-bit" : `${$("encode-bitdepth").value}-bit`;
    const rate = qualityRateText();
    const cont = ($("opt-container").value || "mkv").toUpperCase();
    const range =
      $("range-mode").value === "seconds"
        ? ` · ${$("range-start").value}s–${$("range-end").value}s`
        : $("range-mode").value === "chapters"
        ? " · Rango capítulos"
        : "";
    $("encode-summary-text").textContent = `${engLabel} · ${cont} · Preset ${preset} · ${rate} · ${bitDepth}${range}`;

    // Dimensions & filters summary
    const srcW = state.source?.width || 0;
    const srcH = state.source?.height || 0;
    const activeFilters = [];
    if ($("opt-deinterlace").value !== "off") activeFilters.push($("opt-deinterlace").value);
    if ($("opt-denoise").value !== "off") activeFilters.push($("opt-denoise").value);
    if ($("opt-sharpen").value !== "off") activeFilters.push(`sharpen:${$("opt-sharpen").value}`);
    if ($("opt-deblock").value !== "off") activeFilters.push(`deblock:${$("opt-deblock").value}`);
    if ($("opt-grayscale").checked) activeFilters.push("grises");

    let dimTxt = srcW && srcH ? `${srcW}×${srcH}` : "Original";
    if ($("opt-res-limit").value !== "none") dimTxt += ` (máx ${$("opt-res-limit").value})`;
    if ($("opt-scale-w").value || $("opt-scale-h").value) {
      dimTxt = `${$("opt-scale-w").value || "auto"}×${$("opt-scale-h").value || "auto"}`;
    }
    $("dims-output-readout").textContent = dimTxt;
    $("summary-dims-text").textContent = `${dimTxt} · ${activeFilters.length ? activeFilters.join(", ") : "Sin filtros"}`;

    const aCount = state.audioTracks === null ? "Passthru" : `${state.audioTracks.length} pista(s)`;
    const sCount = state.subtitleTracks === null ? "Passthru" : `${state.subtitleTracks.length} pista(s)`;
    const chTxt = $("opt-create-chapters").checked ? `${state.chapters.length || "Sí"}` : "No";
    $("summary-tracks-text").textContent = `Audio: ${aCount} · Subtítulos: ${sCount} · Capítulos: ${chTxt}`;

    const outVal = $("output-path").value.trim();
    $("encode-preview-file").textContent = outVal ? outVal.split(/[\\/]/).pop() : "—";
  }

  function updateRangeVisibility() {
    const m = $("range-mode").value;
    $("range-seconds-box").classList.toggle("hidden", m !== "seconds");
    $("range-chapters-box").classList.toggle("hidden", m !== "chapters");
    updateEncodeSummary();
  }

  // ---------- Queue Management ----------
  function applyQueue(data) {
    state.queue = Array.isArray(data?.items) ? data.items : Array.isArray(data) ? data : [];
    renderQueue();
  }

  async function loadQueue() {
    try {
      const data = await api("/api/queue");
      applyQueue(data);
    } catch {
      // ignore
    }
  }

  function renderQueue() {
    const pendingCount = state.queue.filter((x) => x.status === "pending").length;
    $("queue-count-badge").textContent = String(pendingCount);
    const tbody = $("queue-table-body");
    if (!state.queue.length) {
      tbody.innerHTML = '<tr><td colspan="4" class="empty-cell">La cola está vacía.</td></tr>';
      return;
    }
    tbody.innerHTML = state.queue
      .map(
        (item, idx) => `
        <tr data-q-id="${escapeHtml(item.id)}">
          <td>${idx + 1}</td>
          <td>
            <strong>${escapeHtml(item.title)}</strong>
            ${item.error ? `<div class="muted" style="color:var(--red)">${escapeHtml(item.error)}</div>` : ""}
          </td>
          <td><span class="pill queue-status-${escapeHtml(item.status)}">${escapeHtml(item.status)}</span></td>
          <td>
            <div class="inline-actions">
              <button class="btn-secondary btn-xs" type="button" data-q-act="up" data-q-id="${escapeHtml(item.id)}" title="Subir">↑</button>
              <button class="btn-secondary btn-xs" type="button" data-q-act="down" data-q-id="${escapeHtml(item.id)}" title="Bajar">↓</button>
              <button class="btn-icon-del" type="button" data-q-act="remove" data-q-id="${escapeHtml(item.id)}" title="Eliminar">✕</button>
            </div>
          </td>
        </tr>
      `
      )
      .join("");
  }

  function validateEncodePayload(payload) {
    if (!payload.output_path) {
      return "Indica una ruta de salida en «Guardar Como».";
    }
    const rc = payload.rate_control || (payload.mode === "live" ? "cbr" : "crf");
    const inRange = (v) => Number.isFinite(Number(v)) && Number(v) >= 200 && Number(v) <= 100000;
    if (rc === "cbr" || rc === "vbr") {
      if (!inRange(payload.bitrate)) {
        return "El bitrate debe estar entre 200 y 100000 kbps.";
      }
    }
    if (rc === "capped_crf" && !inRange(payload.max_bitrate)) {
      return "El tope de bitrate debe estar entre 200 y 100000 kbps.";
    }
    if (rc === "crf" || rc === "capped_crf") {
      const crf = Number(payload.crf);
      if (!Number.isFinite(crf) || crf < 1 || crf > 70) {
        return "El valor CRF debe estar entre 1 y 70.";
      }
    }
    if (payload.range_mode === "seconds" || payload.range_mode === "chapters") {
      const rs = Number(payload.range_start);
      const re = Number(payload.range_end);
      if (!Number.isFinite(rs) || rs < 0 || !Number.isFinite(re) || re <= rs) {
        return "El rango en segundos es inválido (el fin debe ser mayor al inicio).";
      }
    }
    return null;
  }

  async function addCurrentToQueue() {
    if (!state.source) {
      showToast("Primero abre una fuente de video.", "error");
      return;
    }
    const payload = buildFullEncodePayload();
    const errMsg = validateEncodePayload(payload);
    if (errMsg) {
      showToast(errMsg, "error");
      return;
    }
    try {
      const res = await api("/api/queue/add", "POST", { payload });
      state.queue = res.items || [];
      renderQueue();
      showToast("Trabajo agregado a la cola", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function startQueueProcessing() {
    try {
      await api("/api/queue/start", "POST", {});
      $("dialog-queue").close();
      showToast("Procesando cola de codificación...", "info");
      startPolling();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  // ---------- Samples & Video Selectors ----------
  function applySamples(samples) {
    state.samples = Array.isArray(samples) ? samples : [];
    refreshVideoSelectors();
  }

  async function loadSamples() {
    try {
      const data = await api("/api/samples");
      applySamples(data.samples || []);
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
  async function startEncode() {
    if (!state.source) {
      showToast("Primero abre un video de origen.", "error");
      return;
    }
    const payload = buildFullEncodePayload();
    const errMsg = validateEncodePayload(payload);
    if (errMsg) {
      showToast(errMsg, "error");
      return;
    }

    try {
      await api("/api/encode/start", "POST", payload);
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

  async function handleWhenDoneAction(result) {
    const action = $("when-done-select").value;
    if (action === "open_folder" && result?.output_path) {
      try {
        await api("/api/open-folder", "POST", { path: result.output_path });
      } catch {
        // ignore
      }
    } else if (action === "notify") {
      if ("Notification" in window && Notification.permission === "granted") {
        new Notification("IAV1 Studio Pro", { body: "Codificación finalizada." });
      } else {
        showToast("✓ Codificación finalizada", "success");
      }
    }
  }

  function startPolling() {
    if (state.pollTimer) return;
    state.lastLogCount = -1;
    pollJobStatus();
    state.pollTimer = setInterval(pollJobStatus, 500);
  }

  function stopPolling() {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
    state.pollInFlight = false;
  }

  function formatInt(val) {
    return Math.max(0, Math.round(Number(val) || 0)).toLocaleString("en-US");
  }

  /** `42.5 % • Frame 100 / 240 • 35.9 fps (1.2x) • 00:03 • ETA 00:04` (phase shown in the stage chip). */
  function formatLiveProgressLine(st) {
    const pct = Number(st.percent ?? st.progress ?? 0);
    const curr = Number(st.current_frame || 0);
    const total = Number(st.total_frames || 0);
    const fps = Number(st.fps || 0);
    const srcFps = Number(st.source_fps || 0);
    const speedRaw = st.speed_x != null ? Number(st.speed_x) : srcFps > 0 && fps > 0 ? fps / srcFps : 0;
    const elapsed = Number(st.elapsed_sec || 0);
    const eta = st.eta_sec;

    const parts = [`${pct.toFixed(1)} %`];
    if (total > 0) {
      parts.push(`Frame ${formatInt(curr)} / ${formatInt(total)}`);
    }
    if (fps > 0) {
      parts.push(speedRaw > 0 ? `${fps.toFixed(1)} fps (${speedRaw.toFixed(1)}x)` : `${fps.toFixed(1)} fps`);
    }
    parts.push(`Transcurrido ${formatSec(elapsed)}`);
    if (eta !== null && eta !== undefined && Number.isFinite(Number(eta))) {
      parts.push(`ETA ${formatSec(eta)}`);
    }
    return parts.join(" • ");
  }

  async function applyJobStatus(st) {
    const running = st.status === "running";

    $("btn-stop-job").disabled = !running;
    $("btn-start-encode").disabled = running || !state.source;
    $("btn-run-benchmark").disabled = running;

    const prog = $("job-progress");
    const pctVal = Number(st.percent ?? st.progress ?? 0);
    if (running && st.indeterminate && pctVal <= 0) {
      prog.removeAttribute("value");
    } else {
      prog.value = pctVal;
    }

    $("job-stage-text").textContent = st.stage || "Listo";
    prog.dataset.state = st.status || "idle";
    if (running && !st.indeterminate && (st.total_frames > 0 || pctVal > 0)) {
      $("job-elapsed-text").textContent = formatLiveProgressLine(st);
    } else if (running && st.elapsed_sec) {
      $("job-elapsed-text").textContent = `Transcurrido ${formatSec(st.elapsed_sec)}`;
    } else if (st.status === "completed" && st.elapsed_sec) {
      $("job-elapsed-text").textContent = `100.0 % • Transcurrido ${formatSec(st.elapsed_sec)}`;
    } else if (st.status === "cancelled" && st.elapsed_sec) {
      $("job-elapsed-text").textContent = `Detenido (${pctVal.toFixed(1)} %) • Transcurrido ${formatSec(st.elapsed_sec)}`;
    } else if (st.status === "failed") {
      $("job-elapsed-text").textContent = st.elapsed_sec
        ? `Error • Transcurrido ${formatSec(st.elapsed_sec)}`
        : "Error";
    } else {
      $("job-elapsed-text").textContent = "";
    }

    if (Array.isArray(st.logs) && st.logs.length) {
      const logEl = $("job-log-output");
      logEl.textContent = st.logs.join("\n");
      logEl.scrollTop = logEl.scrollHeight;
    }
    if (typeof st.log_count === "number") {
      state.lastLogCount = st.log_count;
    }

    if (Array.isArray(st.recent_videos) && st.recent_videos.length !== state.recentVideos.length) {
      state.recentVideos = st.recent_videos;
      refreshVideoSelectors();
    }

    if (state.lastJobStatus === "running" && !running) {
      stopPolling();
      await loadQueue();
      if (st.status === "completed") {
        if (st.job_type === "benchmark" && st.result) {
          renderBenchmarkResults(st.result);
          await loadBenchmarkHistory();
          showToast("Benchmark completado con éxito", "success");
        } else if ((st.job_type === "encode" || st.job_type === "queue") && st.result) {
          showToast(
            st.job_type === "queue"
              ? `Cola finalizada (${st.result.completed} OK)`
              : `Codificación lista: ${st.result.output_name} (${st.result.size_mb} MB)`,
            "success"
          );
          await handleWhenDoneAction(st.result);
        }
      } else if (st.status === "failed") {
        showToast(st.error || "La tarea falló.", "error");
      } else if (st.status === "cancelled") {
        showToast("Tarea detenida por el usuario.", "info");
      }
    }
    state.lastJobStatus = st.status;
  }

  async function pollJobStatus() {
    if (state.pollInFlight) return;
    state.pollInFlight = true;
    try {
      const qs = state.lastLogCount >= 0 ? `?since_log=${state.lastLogCount}` : "";
      const st = await api(`/api/status${qs}`);
      await applyJobStatus(st);
    } catch {
      stopPolling();
    } finally {
      state.pollInFlight = false;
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
      { label: "SSIMULACRA2", std: s.std_ssimulacra2 || 0, iav1: s.iav1_ssimulacra2 || 0 },
      { label: "Bitrate (kbps)", std: s.std_bitrate_kbps || 0, iav1: s.iav1_bitrate_kbps || 0 },
      { label: "Tamaño (MB)", std: s.std_size_mb || 0, iav1: s.iav1_size_mb || 0 },
      { label: "Tiempo (s)", std: s.std_time_sec || 0, iav1: s.iav1_time_sec || 0 },
    ];

    const width = 720;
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

  function applyBenchmarkHistory(history) {
    state.history = Array.isArray(history) ? history : [];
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
  }

  async function loadBenchmarkHistory() {
    try {
      const data = await api("/api/benchmarks/history");
      applyBenchmarkHistory(data.history || []);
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
    document.querySelectorAll(".subtab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchSubtab(btn.dataset.subtab));
    });

    $("btn-open-video").addEventListener("click", async () => {
      try {
        const chosen = await pickNativeFilePath({ mode: "open" });
        if (chosen) await loadSourceVideo(chosen);
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("btn-add-queue").addEventListener("click", addCurrentToQueue);
    $("btn-start-encode").addEventListener("click", startEncode);
    $("btn-stop-job").addEventListener("click", stopActiveJob);

    $("btn-open-queue").addEventListener("click", async () => {
      await loadQueue();
      $("dialog-queue").showModal();
    });

    $("btn-open-preview").addEventListener("click", () => {
      switchTab("encode");
      switchSubtab("summary");
      if (!state.previewFrames.length && state.source) {
        loadPreviewFrames();
      }
    });

    $("btn-open-activity").addEventListener("click", () => {
      $("dialog-activity").showModal();
    });

    $("btn-copy-log").addEventListener("click", () => {
      copyTextToClipboard($("job-log-output").textContent, "Registro CLI copiado");
    });

    // Preview nav
    $("btn-prev-frame").addEventListener("click", () => {
      state.previewIndex = Math.max(0, state.previewIndex - 1);
      renderPreviewFrame();
    });
    $("btn-next-frame").addEventListener("click", () => {
      state.previewIndex = Math.min(state.previewFrames.length - 1, state.previewIndex + 1);
      renderPreviewFrame();
    });
    $("btn-refresh-preview").addEventListener("click", loadPreviewFrames);
    $("btn-auto-crop").addEventListener("click", runAutoCrop);

    // Presets
    $("preset-select").addEventListener("change", () => {
      state.activePresetId = $("preset-select").value;
      updatePresetInfo();
      const p = state.presets.find((x) => x.id === state.activePresetId);
      if (p) applyConfigToUi(p.config);
    });
    $("btn-preset-reload").addEventListener("click", () => {
      const p = state.presets.find((x) => x.id === $("preset-select").value);
      if (p) {
        applyConfigToUi(p.config);
        showToast(`Preajuste recargado: ${p.name}`, "info");
      }
    });
    $("btn-preset-save").addEventListener("click", () => {
      $("new-preset-name").value = "";
      $("new-preset-desc").value = "";
      $("dialog-save-preset").showModal();
    });
    $("btn-cancel-preset").addEventListener("click", () => $("dialog-save-preset").close());
    $("save-preset-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const name = $("new-preset-name").value.trim();
      const desc = $("new-preset-desc").value.trim();
      if (!name) return;
      try {
        const cfg = buildFullEncodePayload();
        delete cfg.input_path;
        delete cfg.output_path;
        const res = await api("/api/presets/save", "POST", { name, description: desc, config: cfg });
        state.activePresetId = res.preset?.id || "";
        await loadPresets();
        $("dialog-save-preset").close();
        showToast(`Preajuste guardado: ${name}`, "success");
      } catch (err) {
        showToast(err.message, "error");
      }
    });
    $("btn-preset-delete").addEventListener("click", async () => {
      const id = $("preset-select").value;
      if (!id) return;
      try {
        await api("/api/presets/delete", "POST", { id });
        state.activePresetId = "";
        await loadPresets();
        showToast("Preajuste eliminado", "info");
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    // Queue modal actions
    $("btn-queue-start").addEventListener("click", startQueueProcessing);
    $("btn-queue-clear-done").addEventListener("click", async () => {
      try {
        const res = await api("/api/queue/clear", "POST", { mode: "completed" });
        state.queue = res.items || [];
        renderQueue();
      } catch (err) {
        showToast(err.message, "error");
      }
    });
    $("btn-queue-clear-all").addEventListener("click", async () => {
      try {
        const res = await api("/api/queue/clear", "POST", { mode: "all" });
        state.queue = res.items || [];
        renderQueue();
      } catch (err) {
        showToast(err.message, "error");
      }
    });
    $("queue-table-body").addEventListener("click", async (e) => {
      const btn = e.target.closest("button[data-q-act]");
      if (!btn) return;
      const act = btn.dataset.qAct;
      const id = btn.dataset.qId;
      try {
        if (act === "remove") {
          const res = await api("/api/queue/remove", "POST", { id });
          state.queue = res.items || [];
        } else if (act === "up" || act === "down") {
          const res = await api("/api/queue/reorder", "POST", { id, direction: act });
          state.queue = res.items || [];
        }
        renderQueue();
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    // Audio table actions
    $("btn-audio-add").addEventListener("click", () => {
      if (state.audioTracks === null) state.audioTracks = [];
      state.audioTracks.push({
        source_index: 0,
        codec: "copy",
        bitrate_kbps: 192,
        mixdown: "original",
        sample_rate: "auto",
        gain_db: 0,
        language: "",
        title: "",
      });
      renderAudioTracks();
    });
    $("btn-audio-reset").addEventListener("click", () => {
      const src = state.source?.audio_tracks || [];
      state.audioTracks = src.map((t) => ({
        source_index: t.audio_index,
        codec: "copy",
        bitrate_kbps: t.bitrate_kbps || 192,
        mixdown: "original",
        sample_rate: "auto",
        gain_db: 0,
        language: t.language || "",
        title: t.title || "",
      }));
      renderAudioTracks();
    });
    $("btn-audio-clear").addEventListener("click", () => {
      state.audioTracks = [];
      renderAudioTracks();
    });
    $("audio-tracks-body").addEventListener("change", (e) => {
      const tr = e.target.closest("tr[data-audio-idx]");
      if (!tr || !state.audioTracks) return;
      const idx = Number(tr.dataset.audioIdx);
      const field = e.target.dataset.field;
      if (!field) return;
      const item = state.audioTracks[idx];
      if (!item) return;
      if (field === "source_index" || field === "bitrate_kbps") {
        item[field] = Number(e.target.value);
      } else if (field === "gain_db") {
        item[field] = Number(e.target.value || 0);
      } else {
        item[field] = e.target.value;
      }
      if (field === "codec") renderAudioTracks();
      else updateEncodeSummary();
    });
    $("audio-tracks-body").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-remove-audio]");
      if (!btn || !state.audioTracks) return;
      state.audioTracks.splice(Number(btn.dataset.removeAudio), 1);
      renderAudioTracks();
    });

    // Subtitles table actions
    $("btn-sub-add").addEventListener("click", () => {
      if (state.subtitleTracks === null) state.subtitleTracks = [];
      state.subtitleTracks.push({
        source_type: "embedded",
        source_index: 0,
        file_path: "",
        forced: false,
        default: false,
        burn_in: false,
        language: "",
        title: "",
      });
      renderSubtitleTracks();
    });
    $("btn-sub-import").addEventListener("click", async () => {
      try {
        const chosen = await pickNativeFilePath({ mode: "subtitle" });
        if (chosen) {
          if (state.subtitleTracks === null) state.subtitleTracks = [];
          state.subtitleTracks.push({
            source_type: "external",
            source_index: 0,
            file_path: chosen,
            forced: false,
            default: false,
            burn_in: false,
            language: "spa",
            title: "",
          });
          renderSubtitleTracks();
          showToast("Subtítulo externo agregado", "success");
        }
      } catch (err) {
        showToast(err.message, "error");
      }
    });
    $("btn-sub-clear").addEventListener("click", () => {
      state.subtitleTracks = [];
      renderSubtitleTracks();
    });
    $("subtitle-tracks-body").addEventListener("change", (e) => {
      const tr = e.target.closest("tr[data-sub-idx]");
      if (!tr || !state.subtitleTracks) return;
      const idx = Number(tr.dataset.subIdx);
      const field = e.target.dataset.subField;
      const item = state.subtitleTracks[idx];
      if (!item || !field) return;
      if (e.target.type === "checkbox") {
        item[field] = e.target.checked;
      } else if (field === "source_index") {
        item[field] = Number(e.target.value);
      } else {
        item[field] = e.target.value;
      }
      updateEncodeSummary();
    });
    $("subtitle-tracks-body").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-remove-sub]");
      if (!btn || !state.subtitleTracks) return;
      state.subtitleTracks.splice(Number(btn.dataset.removeSub), 1);
      renderSubtitleTracks();
    });

    // Chapters actions
    $("btn-ch-add").addEventListener("click", () => {
      const prev = state.chapters[state.chapters.length - 1];
      const start = prev ? Number(prev.end_sec || 0) : 0;
      const end = Math.max(start + 60, Number(state.source?.duration_sec || start + 60));
      state.chapters.push({
        index: state.chapters.length + 1,
        start_sec: start,
        end_sec: Math.round(end * 10) / 10,
        title: `Capítulo ${state.chapters.length + 1}`,
      });
      renderChapters();
      populateChapterRangeSelects();
    });
    $("btn-ch-export").addEventListener("click", exportChaptersFfmetadata);
    $("btn-ch-import").addEventListener("click", () => $("chapters-file-input").click());
    $("chapters-file-input").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      try {
        const text = await file.text();
        const parsed = JSON.parse(text);
        if (!Array.isArray(parsed)) throw new Error("El JSON debe ser una lista de capítulos.");
        state.chapters = parsed.map((c, idx) => ({
          index: idx + 1,
          start_sec: Number(c.start_sec || 0),
          end_sec: Number(c.end_sec || 0),
          title: String(c.title || `Capítulo ${idx + 1}`),
        }));
        renderChapters();
        populateChapterRangeSelects();
        showToast(`${state.chapters.length} capítulos importados`, "success");
      } catch (err) {
        showToast(`Error importando capítulos: ${err.message}`, "error");
      } finally {
        e.target.value = "";
      }
    });
    $("chapters-body").addEventListener("change", (e) => {
      const tr = e.target.closest("tr[data-ch-idx]");
      if (!tr) return;
      const idx = Number(tr.dataset.chIdx);
      const field = e.target.dataset.chField;
      const item = state.chapters[idx];
      if (!item || !field) return;
      item[field] = field === "title" ? e.target.value : Number(e.target.value || 0);
      renderChapters();
      populateChapterRangeSelects();
    });
    $("chapters-body").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-remove-ch]");
      if (!btn) return;
      state.chapters.splice(Number(btn.dataset.removeCh), 1);
      renderChapters();
      populateChapterRangeSelects();
    });

    // Output path & container sync
    $("opt-container").addEventListener("change", () => {
      updateSuggestedOutput();
      updateEncodeSummary();
    });
    $("btn-browse-output").addEventListener("click", async () => {
      try {
        const cur = $("output-path").value.trim();
        const defName = cur ? cur.split(/[\\/]/).pop() : "output_iav1.mkv";
        const chosen = await pickNativeFilePath({ mode: "save", default_name: defName });
        if (chosen) {
          $("output-path").value = chosen;
          updateEncodeSummary();
        }
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    // Range & video controls
    $("range-mode").addEventListener("change", updateRangeVisibility);
    $("range-start").addEventListener("input", updateEncodeSummary);
    $("range-end").addEventListener("input", updateEncodeSummary);
    $("range-ch-start").addEventListener("change", updateEncodeSummary);
    $("range-ch-end").addEventListener("change", updateEncodeSummary);

    document.querySelectorAll('input[name="engine"]').forEach((radio) => {
      radio.addEventListener("change", () => {
        document.querySelectorAll(".engine-option").forEach((opt) => {
          opt.classList.toggle("active", opt.dataset.engine === selectedEngine());
        });
        updateQualityPanel();
        updateSuggestedOutput();
        updateEncodeSummary();
      });
    });

    $("encode-mode").addEventListener("change", () => {
      const m = qualityMode();
      if (m === "capped_crf") {
        $("encode-crf").value = "22";
        $("encode-crf-val").textContent = "CRF 22";
      }
      $("encode-preset").value = m === "cbr" ? "9" : "6";
      $("encode-preset-val").textContent = `Preset ${$("encode-preset").value}`;
      updateQualityPanel();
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

    [
      "encode-bitrate",
      "encode-maxbitrate",
      "encode-two-pass",
      "encode-roi-strength",
      "encode-bitdepth",
      "encode-archival12",
      "output-path",
      "opt-res-limit",
      "opt-scale-w",
      "opt-scale-h",
      "opt-deinterlace",
      "opt-denoise",
      "opt-sharpen",
      "opt-deblock",
      "opt-grayscale",
      "opt-create-chapters",
    ].forEach((id) => {
      const el = $(id);
      if (el) el.addEventListener("change", updateEncodeSummary);
    });

    // Benchmark & Compare bindings (100% preserved)
    $("btn-bench-browse").addEventListener("click", async () => {
      try {
        const chosen = await pickNativeFilePath({ mode: "open", title: "Elegir video para Benchmark" });
        if (chosen) {
          await loadSourceVideo(chosen);
          $("bench-clip-select").value = chosen;
        }
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    const pickCompareVideo = async (selectId, title) => {
      try {
        const chosen = await pickNativeFilePath({ mode: "open", title });
        if (chosen) {
          const name = chosen.split(/[\\/]/).pop();
          state.recentVideos.unshift({ label: `Seleccionado (${name})`, path: chosen });
          refreshVideoSelectors();
          $(selectId).value = chosen;
        }
      } catch (err) {
        showToast(err.message, "error");
      }
    };

    $("btn-pick-a").addEventListener("click", () => pickCompareVideo("compare-video-a", "Elegir Video A"));
    $("btn-pick-b").addEventListener("click", () => pickCompareVideo("compare-video-b", "Elegir Video B"));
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

    // Models & Releases bindings (100% preserved)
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
    setupDialogFallbacks();
  }

  // ---------- Init ----------
  async function init() {
    bindEvents();
    updateQualityPanel();
    updateEncodeSummary();
    try {
      const boot = await api("/api/bootstrap");
      applyModelsCatalog(boot.models || {});
      applySamples(boot.samples || []);
      applyPresets(boot.presets || []);
      applyQueue(boot.queue || { items: [] });
      if (Array.isArray(boot.history)) {
        applyBenchmarkHistory(boot.history);
      } else {
        await loadBenchmarkHistory();
      }
      if (boot.status) {
        await applyJobStatus(boot.status);
      } else {
        await pollJobStatus();
      }
    } catch {
      await Promise.all([
        loadModelsCatalog(),
        loadSamples(),
        loadBenchmarkHistory(),
        loadPresets(),
        loadQueue(),
      ]);
      await pollJobStatus();
    }
    if (state.lastJobStatus === "running") {
      startPolling();
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
