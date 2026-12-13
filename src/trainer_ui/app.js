(() => {
  "use strict";

  const state = {
    running: false,
    lastLogCount: -1,
    pollTimer: null,
    pollInFlight: false,
    pendingResetPayload: null,
  };

  const $ = (id) => document.getElementById(id);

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

  function formatSec(sec) {
    const total = Math.max(0, Math.round(Number(sec) || 0));
    const hrs = Math.floor(total / 3600);
    const mins = Math.floor((total % 3600) / 60);
    const s = total % 60;
    const pad = (n) => String(n).padStart(2, "0");
    return hrs > 0 ? `${pad(hrs)}:${pad(mins)}:${pad(s)}` : `${pad(mins)}:${pad(s)}`;
  }

  function renderLossChart(history) {
    const svg = $("loss-chart-svg");
    const sub = $("chart-subtitle");
    const W = 680;
    const H = 230;
    const padL = 52;
    const padR = 16;
    const padT = 16;
    const padB = 30;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    if (!Array.isArray(history) || history.length === 0) {
      sub.textContent = "Esperando épocas completadas...";
      svg.innerHTML = `
        <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#1d1d26" stroke-width="1"/>
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#1d1d26" stroke-width="1"/>
        <text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#9494a3" font-size="12">
          Inicia el entrenamiento para visualizar la curva Train Loss vs Val Loss (EMA)
        </text>
      `;
      return;
    }

    const vals = [];
    for (const p of history) {
      if (Number.isFinite(p.train)) vals.push(p.train);
      if (Number.isFinite(p.val)) vals.push(p.val);
    }
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    const spanV = Math.max(maxV - minV, 0.02);
    const yMin = Math.max(0, minV - spanV * 0.12);
    const yMax = maxV + spanV * 0.12;

    const minE = history[0].epoch;
    const maxE = history[history.length - 1].epoch;
    const spanE = Math.max(maxE - minE, 1);

    const xOf = (ep) => padL + ((ep - minE) / spanE) * plotW;
    const yOf = (v) => padT + (1 - (v - yMin) / Math.max(yMax - yMin, 1e-6)) * plotH;

    const parts = [];
    // Horizontal gridlines & Y ticks
    const gridSteps = 4;
    for (let i = 0; i <= gridSteps; i++) {
      const frac = i / gridSteps;
      const y = padT + frac * plotH;
      const val = yMax - frac * (yMax - yMin);
      parts.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#1d1d26" stroke-width="1"/>`);
      parts.push(
        `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#9494a3" font-size="10.5" font-family="Consolas, monospace">${val.toFixed(3)}</text>`
      );
    }

    // Best Val horizontal dashed marker
    const latest = history[history.length - 1];
    if (latest.best != null && Number.isFinite(latest.best)) {
      const by = yOf(latest.best);
      if (by >= padT && by <= H - padB) {
        parts.push(
          `<line x1="${padL}" y1="${by.toFixed(1)}" x2="${W - padR}" y2="${by.toFixed(1)}" stroke="#f59e0b" stroke-width="1.2" stroke-dasharray="5 4" opacity="0.8"/>`
        );
      }
    }

    const trainPts = history.map((p) => `${xOf(p.epoch).toFixed(1)},${yOf(p.train).toFixed(1)}`).join(" ");
    const valPts = history.map((p) => `${xOf(p.epoch).toFixed(1)},${yOf(p.val).toFixed(1)}`).join(" ");

    if (history.length > 1) {
      parts.push(`<polyline fill="none" stroke="#00d4ff" stroke-width="2" stroke-linejoin="round" points="${trainPts}"/>`);
      parts.push(`<polyline fill="none" stroke="#10b981" stroke-width="2.2" stroke-linejoin="round" points="${valPts}"/>`);
    }

    // Latest point dots
    const lx = xOf(latest.epoch).toFixed(1);
    parts.push(`<circle cx="${lx}" cy="${yOf(latest.train).toFixed(1)}" r="3.5" fill="#00d4ff"/>`);
    parts.push(`<circle cx="${lx}" cy="${yOf(latest.val).toFixed(1)}" r="4" fill="#10b981"/>`);

    // X axis labels
    parts.push(
      `<text x="${padL}" y="${H - 8}" text-anchor="start" fill="#9494a3" font-size="10.5" font-family="Consolas, monospace">Ep ${minE}</text>`
    );
    parts.push(
      `<text x="${W - padR}" y="${H - 8}" text-anchor="end" fill="#9494a3" font-size="10.5" font-family="Consolas, monospace">Ep ${maxE}</text>`
    );

    sub.textContent = `${history.length} época(s) registradas · Última: Train ${latest.train.toFixed(4)} / Val ${latest.val.toFixed(4)}`;
    svg.innerHTML = parts.join("");
  }

  function applyStatus(st) {
    state.running = Boolean(st.running);
    $("btn-start").disabled = state.running;
    $("btn-stop").disabled = !state.running;

    ["cfg-device", "cfg-cache-gb", "cfg-epr", "cfg-batch", "cfg-epochs", "cfg-early-stop", "cfg-rebuild", "cfg-reset"].forEach(
      (id) => {
        const el = $(id);
        if (el) el.disabled = state.running;
      }
    );

    const pill = $("status-pill");
    pill.className = `status-pill tone-${st.status_tone || "idle"}`;
    $("status-banner-text").textContent = st.status_banner || "PAUSADO / LISTO";

    // Hardware, dataset, ONNX strip
    if (st.gpu) {
      $("gpu-pill").textContent = `GPU: ${st.gpu.label || st.gpu.name || "CPU"}`;
      $("val-gpu-short").textContent = st.gpu.cuda_available ? `${st.gpu.name}` : "Modo CPU";
    }
    if (st.dataset) {
      $("dataset-pill").textContent = `custom_samples/: ${st.dataset.count} clip(s) · ${st.dataset.total_size_mb} MB`;
      const warnEl = $("dataset-warning");
      if (st.dataset.warning) {
        warnEl.textContent = st.dataset.warning;
        warnEl.classList.remove("hidden");
      } else {
        warnEl.classList.add("hidden");
      }
    }
    if (st.onnx) {
      $("onnx-pill").textContent = st.onnx.exists
        ? `ONNX activo: ${st.onnx.filename} (${st.onnx.size_mb} MB)`
        : "ONNX: sin exportar aún";
    }

    $("elapsed-readout").textContent = formatSec(st.elapsed_sec || 0);

    // Telemetry KPIs
    $("val-round").textContent = st.round ?? "0";
    $("val-epoch").textContent = st.epoch ?? "0";
    $("val-patches-cache").textContent = `Parches: ${st.patches ?? "—"} · Caché: ${st.cache_gb ?? "—"} GB`;
    $("val-train-loss").textContent = st.train_loss ?? "—";
    $("val-val-loss").textContent = st.val_loss ?? "—";
    $("val-best-loss").textContent = st.best_val_loss ?? "—";
    $("val-mean-dqp").textContent = st.mean_dqp ?? "—";
    $("val-acc").textContent = st.acc ?? "—";
    $("val-lr").textContent = st.lr ?? "—";
    $("val-vram").textContent = st.vram_mb ?? "—";

    // Early Stopping Patience bar
    const pCur = Number(st.patience_cur || 0);
    const pMax = Number(st.patience_max || 0);
    const pBar = $("patience-progress");
    if (pMax > 0) {
      pBar.max = pMax;
      pBar.value = Math.min(pCur, pMax);
      const ratio = pCur / pMax;
      pBar.dataset.level = ratio >= 0.75 ? "high" : ratio >= 0.45 ? "warn" : "ok";
      $("val-patience-text").textContent = `${pCur} / ${pMax}`;
      $("val-patience-hint").textContent = `Tope: ${st.early_stop_rounds || 0} rondas × ${st.epochs_per_round || 8} ép.`;
    } else {
      pBar.max = 1;
      pBar.value = 0;
      pBar.dataset.level = "ok";
      $("val-patience-text").textContent = "Desactivado";
      $("val-patience-hint").textContent = "Early Stop en 0 (modo manual)";
    }

    // Error banner
    const errEl = $("error-banner");
    if (st.error) {
      errEl.textContent = st.error;
      errEl.classList.remove("hidden");
    } else {
      errEl.classList.add("hidden");
    }

    renderLossChart(st.loss_history || []);

    if (Array.isArray(st.logs)) {
      const logEl = $("trainer-logs");
      logEl.textContent = st.logs.length ? st.logs.join("\n") : "Esperando salida del entrenador...";
      if ($("chk-autoscroll").checked) {
        logEl.scrollTop = logEl.scrollHeight;
      }
    }
    if (typeof st.log_count === "number") {
      state.lastLogCount = st.log_count;
    }
  }

  function collectParams(confirmReset = false) {
    return {
      device: $("cfg-device").value,
      max_cache_gb: Number($("cfg-cache-gb").value),
      epochs_per_round: Number($("cfg-epr").value),
      batch_size: Number($("cfg-batch").value),
      epochs: Number($("cfg-epochs").value),
      early_stop_patience_rounds: Number($("cfg-early-stop").value),
      rebuild_cache: $("cfg-rebuild").checked,
      reset: $("cfg-reset").checked,
      confirm_reset: confirmReset,
    };
  }

  async function launchTraining(payload) {
    try {
      const st = await api("/api/train/start", "POST", payload);
      $("cfg-rebuild").checked = false;
      $("cfg-reset").checked = false;
      applyStatus(st);
      showToast("Entrenamiento iniciado", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function pollStatus() {
    if (state.pollInFlight) return;
    state.pollInFlight = true;
    try {
      const qs = state.lastLogCount >= 0 ? `?since_log=${state.lastLogCount}` : "";
      const st = await api(`/api/status${qs}`);
      applyStatus(st);
    } catch {
      // Transient local fetch issue; keep polling
    } finally {
      state.pollInFlight = false;
    }
  }

  function bindEvents() {
    $("btn-start").addEventListener("click", async () => {
      const payload = collectParams(false);
      if (payload.reset) {
        state.pendingResetPayload = { ...payload, confirm_reset: true };
        $("dialog-confirm-reset").showModal();
        return;
      }
      await launchTraining(payload);
    });

    $("btn-cancel-reset").addEventListener("click", () => {
      state.pendingResetPayload = null;
      $("cfg-reset").checked = false;
      $("dialog-confirm-reset").close();
    });

    $("btn-confirm-reset").addEventListener("click", async () => {
      const p = state.pendingResetPayload;
      state.pendingResetPayload = null;
      $("dialog-confirm-reset").close();
      if (p) await launchTraining(p);
    });

    $("btn-stop").addEventListener("click", async () => {
      try {
        const st = await api("/api/train/stop", "POST", { force: false });
        applyStatus(st);
        showToast("Parada segura solicitada. Guardando checkpoint...", "info");
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("btn-rescan").addEventListener("click", async () => {
      try {
        const info = await api("/api/samples/rescan", "POST", {});
        $("cfg-rebuild").checked = true;
        showToast(`Detectados ${info.count} clip(s). Se reconstruirá el caché al iniciar.`, "success");
        await pollStatus();
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("btn-open-samples").addEventListener("click", async () => {
      try {
        await api("/api/open-folder", "POST", { kind: "samples" });
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("btn-open-models").addEventListener("click", async () => {
      try {
        await api("/api/open-folder", "POST", { kind: "models" });
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("btn-copy-logs").addEventListener("click", async () => {
      const text = $("trainer-logs").textContent || "";
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text);
        }
        showToast("Logs copiados al portapapeles", "success");
      } catch {
        showToast("No se pudieron copiar los logs.", "error");
      }
    });
  }

  async function init() {
    bindEvents();
    await pollStatus();
    state.pollTimer = setInterval(pollStatus, 750);

    const qs = new URLSearchParams(window.location.search);
    if (qs.get("autostart") === "1" && !state.running) {
      await launchTraining(collectParams(false));
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
