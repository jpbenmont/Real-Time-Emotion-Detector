const EMOTIONS = [
  "happy", "excited", "proud", "curious", "calm", "neutral", "surprise",
  "confused", "anxious", "fear", "frustrated", "angry", "sad", "disgust",
];

// Restrained, desaturated editorial studio palette (no neon slop)
const COLORS = {
  happy: "#52b788",
  excited: "#38a3a5",
  proud: "#d6b25e",
  curious: "#67b7c4",
  calm: "#6c91bf",
  neutral: "#7e8794",
  surprise: "#7fb3d5",
  confused: "#9e86b8",
  anxious: "#c98b5b",
  fear: "#c79a52",
  frustrated: "#c96f73",
  angry: "#c45b5b",
  sad: "#6e7eb5",
  disgust: "#8f75a8",
  uncertain: "#646d7a",
};

const el = (id) => document.getElementById(id);

const video = el("video");
const overlay = el("overlay");
const overlayCtx = overlay.getContext("2d");
const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d");

let stream = null;
let ws = null;
let audioWs = null;
let audioCtx = null;
let audioProcessor = null;
let pcmChunks = [];
let pcmSamples = 0;
let micEnabled = true;
let sending = false;
let audioSending = false;
let showAllEmotions = false;
let loopTimer = null;
let summaryTimer = null;
let chart = null;

function initProbBars() {
  const container = el("prob-list");
  container.innerHTML = "";
  EMOTIONS.forEach((name, idx) => {
    const row = document.createElement("div");
    row.className = idx >= 7 ? "prob-row extra" : "prob-row";
    row.dataset.emotion = name;
    row.innerHTML = `
      <span class="prob-name">${name}</span>
      <div class="prob-track"><div class="prob-fill" id="bar-${name}" style="background:${COLORS[name]}"></div></div>
      <span class="prob-pct" id="pct-${name}">0.0%</span>
    `;
    container.appendChild(row);
  });
}

function updateProbBars(probs) {
  const sorted = [...EMOTIONS].sort((a, b) => (probs[b] || 0) - (probs[a] || 0));
  const container = el("prob-list");
  sorted.forEach((name, idx) => {
    const pct = ((probs[name] || 0) * 100).toFixed(1);
    const bar = el(`bar-${name}`);
    const lbl = el(`pct-${name}`);
    if (!bar || !lbl) return;
    const row = bar.closest(".prob-row");
    row.classList.toggle("extra", idx >= 7);
    bar.style.width = `${pct}%`;
    lbl.textContent = `${pct}%`;
    container.appendChild(row);
  });
}

function initChart() {
  const ctx = el("timeline-chart").getContext("2d");
  chart = new Chart(ctx, {
    type: "line",
    data: {
      labels: [],
      datasets: [
        {
          label: "Engagement",
          data: [],
          borderColor: "#f2f3f5",
          backgroundColor: "rgba(242, 243, 245, 0.06)",
          fill: true,
          tension: 0.3,
          borderWidth: 1.5,
          pointRadius: 0,
        },
        {
          label: "Positive affect %",
          data: [],
          borderColor: "#52b788",
          borderWidth: 1.25,
          tension: 0.3,
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      scales: {
        x: {
          ticks: { color: "#646d7a", maxTicksLimit: 9, font: { family: "JetBrains Mono", size: 10 } },
          grid: { color: "#191c22" },
        },
        y: {
          min: 0,
          max: 100,
          ticks: { color: "#646d7a", font: { family: "JetBrains Mono", size: 10 } },
          grid: { color: "#191c22" },
        },
      },
      plugins: {
        legend: {
          align: "end",
          labels: { color: "#9ba3b0", boxWidth: 10, boxHeight: 2, font: { size: 11 } },
        },
      },
    },
  });
}

function encodePcm16Wav(float32Samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + float32Samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + float32Samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, float32Samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < float32Samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, float32Samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buffer;
}

function downsampleTo16k(input, inRate) {
  if (inRate === 16000) return input;
  const ratio = inRate / 16000;
  const outLen = Math.floor(input.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) out[i] = input[Math.floor(i * ratio)];
  return out;
}

function dbToPercent(db) {
  return Math.max(0, Math.min(100, ((db + 60) / 55) * 100));
}

async function loadStatus() {
  try {
    const [healthRes, modelsRes, langRes, benchRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/models"),
      fetch("/api/languages"),
      fetch("/api/benchmarks"),
    ]);
    const health = await healthRes.json();
    const gpuShort = (health.gpu_name || health.device).replace("NVIDIA GeForce ", "");
    el("sys-meta").textContent = `${gpuShort} · ${health.precision.toUpperCase()}`;

    const models = await modelsRes.json();
    const mSelect = el("model-select");
    mSelect.innerHTML = "";
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m.key;
      opt.textContent = `${m.display_name}`;
      if (m.active) opt.selected = true;
      mSelect.appendChild(opt);
    }

    const langs = await langRes.json();
    const lSelect = el("lang-select");
    lSelect.innerHTML = "";
    for (const l of langs.languages || []) {
      const opt = document.createElement("option");
      opt.value = l.code;
      opt.textContent = l.name;
      if (l.code === langs.active) opt.selected = true;
      lSelect.appendChild(opt);
    }

    const bench = await benchRes.json();
    if (bench && bench.results && bench.results.length > 0) {
      el("benchmark-card").classList.remove("hidden");
      el("bench-gpu").textContent = bench.gpu_name || bench.device;
      const tbody = el("bench-body");
      tbody.innerHTML = "";
      for (const r of bench.results) {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>${r.model_key === "convnextv2" ? "ConvNeXt-V2 Large" : "ViT-Base Multi-Dataset"}</td>
          <td>${r.runtime}</td>
          <td>${r.precision.toUpperCase()}</td>
          <td class="num">${r.avg_latency_ms} ms</td>
          <td class="num">${r.p95_latency_ms} ms</td>
          <td class="num">${r.fps} FPS</td>
          <td class="num">${r.peak_vram_mb !== null ? `${r.peak_vram_mb} MB` : "CPU"}</td>
        `;
        tbody.appendChild(tr);
      }
    }
  } catch (err) {
    console.error("Status load failed:", err);
  }
}

async function refreshSummary() {
  try {
    const s = await (await fetch("/api/session/summary")).json();
    el("sum-samples").textContent = s.samples;
    el("sum-duration").textContent = `${s.duration_seconds}s`;
    el("sum-avg-eng").textContent = s.avg_engagement !== null ? s.avg_engagement : "—";
    el("sum-dominant").textContent = s.dominant_emotion || "—";
  } catch (_) {}
}

function updateMultimodalPanel(mm) {
  if (!mm) return;
  const w = mm.weights || {};
  const parts = [];
  if (w.face) parts.push(`F ${Math.round(w.face * 100)}`);
  if (w.voice) parts.push(`V ${Math.round(w.voice * 100)}`);
  if (w.speech) parts.push(`T ${Math.round(w.speech * 100)}`);
  el("mod-weights").textContent = parts.length ? parts.join(" · ") : "Idle";

  el("kpi-emotion").textContent = mm.emotion;
  el("kpi-emotion").style.color = COLORS[mm.emotion] || "#f2f3f5";
  el("kpi-confidence").textContent = `${(mm.confidence * 100).toFixed(1)}%`;
  el("kpi-engagement").textContent = `${mm.engagement_score}`;
  el("kpi-band").textContent = `${mm.engagement_band} engagement proxy`;
  const fill = el("eng-bar-fill");
  fill.style.width = `${mm.engagement_score}%`;
  fill.style.background = COLORS[mm.emotion] || "#f2f3f5";

  if (mm.probabilities) updateProbBars(mm.probabilities);

  const banner = el("mismatch-banner");
  if (mm.mismatch_alert) {
    banner.textContent = mm.mismatch_alert;
    banner.classList.remove("hidden");
  } else {
    banner.classList.add("hidden");
  }

  if (mm.detected_language) {
    const pct = mm.language_confidence ? ` ${Math.round(mm.language_confidence * 100)}%` : "";
    el("detected-lang").textContent = `${(mm.detected_language_name || mm.detected_language).toUpperCase()}${pct}`;
  }
  if (mm.transcript) el("transcript-box").textContent = `“${mm.transcript}”`;
  const enBox = el("transcript-en");
  if (mm.transcript_en) {
    enBox.textContent = `EN: ${mm.transcript_en}`;
    enBox.classList.remove("hidden");
  } else {
    enBox.classList.add("hidden");
  }
  if (mm.voice_emotion) {
    el("voice-emotion-pill").textContent = `Tone: ${mm.voice_emotion} ${Math.round((mm.voice_confidence || 0) * 100)}%`;
  }
  if (typeof mm.energy_db === "number") {
    el("mic-energy").textContent = `${mm.energy_db.toFixed(0)} dB`;
    el("level-fill").style.width = `${dbToPercent(mm.energy_db)}%`;
  }
  if (mm.text_top_emotions && mm.text_top_emotions.length > 0) {
    el("goemotions-chips").innerHTML = mm.text_top_emotions
      .map((i) => `<span class="chip">${i.label} ${(i.score * 100).toFixed(0)}%</span>`)
      .join("");
  }
}

// MediaPipe 478-point canonical facial contour loops (clean studio wireframe)
const FACE_OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109,10];
const LEFT_EYE = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246,33];
const RIGHT_EYE = [263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466,263];
const LEFT_BROW = [70,63,105,66,107,55,65,52,53,46];
const RIGHT_BROW = [300,293,334,296,336,285,295,282,283,276];
const NOSE_BRIDGE = [168,6,197,195,5,4,1];
const NOSE_BASE = [98,97,2,326,327];
const LIPS_OUTER = [61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185,61];
const LIPS_INNER = [78,95,88,178,87,14,317,402,318,324,308,415,310,311,312,13,82,81,80,191,78];
const LEFT_IRIS = [469,470,471,472,469];
const RIGHT_IRIS = [474,475,476,477,474];
const CONTOURS = [FACE_OVAL, LEFT_EYE, RIGHT_EYE, LEFT_BROW, RIGHT_BROW, NOSE_BRIDGE, NOSE_BASE, LIPS_OUTER, LIPS_INNER];

function drawPath(ctx, pts, indices, mapX, mapY) {
  ctx.beginPath();
  let started = false;
  for (const idx of indices) {
    const p = pts[idx];
    if (!p) continue;
    const x = mapX(p[0]);
    const y = mapY(p[1]);
    if (!started) { ctx.moveTo(x, y); started = true; }
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

// Crisp precision corner brackets instead of clunky thick boxes
function drawCornerBox(ctx, x1, y1, x2, y2, color) {
  const len = Math.max(12, Math.min(28, (x2 - x1) * 0.18));
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.75;
  ctx.beginPath();
  ctx.moveTo(x1, y1 + len); ctx.lineTo(x1, y1); ctx.lineTo(x1 + len, y1);
  ctx.moveTo(x2 - len, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + len);
  ctx.moveTo(x2, y2 - len); ctx.lineTo(x2, y2); ctx.lineTo(x2 - len, y2);
  ctx.moveTo(x1 + len, y2); ctx.lineTo(x1, y2); ctx.lineTo(x1, y2 - len);
  ctx.stroke();

  ctx.strokeStyle = "rgba(255,255,255,0.12)";
  ctx.lineWidth = 0.75;
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
}

function drawTelemetry(t) {
  // Match HiDPI canvas size and exact object-fit: cover projection so ALL 478 dots
  // lock pixel-accurately onto the webcam video regardless of aspect ratio.
  const cw = overlay.clientWidth || t.frame_width;
  const ch = overlay.clientHeight || t.frame_height;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.round(cw * dpr);
  const targetH = Math.round(ch * dpr);
  if (overlay.width !== targetW || overlay.height !== targetH) {
    overlay.width = targetW;
    overlay.height = targetH;
  }
  overlayCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  overlayCtx.clearRect(0, 0, cw, ch);

  const scale = Math.max(cw / t.frame_width, ch / t.frame_height);
  const offX = (cw - t.frame_width * scale) * 0.5;
  const offY = (ch - t.frame_height * scale) * 0.5;
  const mapX = (px) => px * scale + offX;
  const mapY = (py) => py * scale + offY;

  const showMesh = el("toggle-landmarks").checked;

  for (const face of t.faces) {
    const color = COLORS[face.emotion] || "#f2f3f5";
    const x1 = mapX(face.bbox.x1);
    const y1 = mapY(face.bbox.y1);
    const x2 = mapX(face.bbox.x2);
    const y2 = mapY(face.bbox.y2);
    drawCornerBox(overlayCtx, x1, y1, x2, y2, color);

    // Subtle precision label chip
    const label = `${face.emotion.toUpperCase()}  ${(face.confidence * 100).toFixed(0)}%`;
    overlayCtx.font = "500 11px 'JetBrains Mono', monospace";
    const tw = overlayCtx.measureText(label).width + 14;
    const ly = Math.max(6, y1 - 24);
    overlayCtx.fillStyle = "rgba(11, 12, 14, 0.84)";
    overlayCtx.fillRect(x1, ly, tw, 19);
    overlayCtx.fillStyle = color;
    overlayCtx.fillRect(x1, ly, 2, 19);
    overlayCtx.fillStyle = "#f2f3f5";
    overlayCtx.fillText(label, x1 + 8, ly + 13);

    if (!showMesh) continue;

    if (face.mesh_points && face.mesh_points.length >= 468) {
      const pts = face.mesh_points;

      // Delicate wireframe contours (studio mocap aesthetic)
      overlayCtx.strokeStyle = "rgba(242, 243, 245, 0.24)";
      overlayCtx.lineWidth = 0.85;
      for (const loop of CONTOURS) {
        drawPath(overlayCtx, pts, loop, mapX, mapY);
      }

      // Crisp iris rings when 478-point iris tracking is available
      if (pts.length >= 478) {
        overlayCtx.strokeStyle = color;
        overlayCtx.globalAlpha = 0.72;
        overlayCtx.lineWidth = 1.0;
        drawPath(overlayCtx, pts, LEFT_IRIS, mapX, mapY);
        drawPath(overlayCtx, pts, RIGHT_IRIS, mapX, mapY);
        overlayCtx.globalAlpha = 1.0;
      }

      // All 478 precision micro-dots
      overlayCtx.fillStyle = "rgba(242, 243, 245, 0.56)";
      for (let i = 0; i < pts.length; i++) {
        const px = mapX(pts[i][0]);
        const py = mapY(pts[i][1]);
        overlayCtx.fillRect(px - 0.8, py - 0.8, 1.6, 1.6);
      }

      // True pupil/iris center highlights
      if (pts.length >= 478) {
        overlayCtx.fillStyle = color;
        for (const irisIdx of [468, 473]) {
          overlayCtx.beginPath();
          overlayCtx.arc(mapX(pts[irisIdx][0]), mapY(pts[irisIdx][1]), 2.2, 0, Math.PI * 2);
          overlayCtx.fill();
        }
      }
    } else if (face.landmarks) {
      overlayCtx.fillStyle = "rgba(242, 243, 245, 0.82)";
      for (const pt of face.landmarks) {
        overlayCtx.beginPath();
        overlayCtx.arc(mapX(pt.x), mapY(pt.y), 2.0, 0, Math.PI * 2);
        overlayCtx.fill();
      }
    }
  }
}

function updateUI(t) {
  el("hud-fps").textContent = `${t.fps.toFixed(1)} FPS`;
  el("hud-latency").textContent = `${t.total_ms.toFixed(0)} ms`;
  el("hud-faces").textContent = `${t.face_count} ${t.face_count === 1 ? "face" : "faces"}`;
  el("hud-vram").textContent = t.vram_mb !== null ? `${t.vram_mb} MB` : "CPU";
  el("stat-det").textContent = t.det_ms.toFixed(1);
  el("stat-cls").textContent = t.cls_ms.toFixed(1);

  if (t.multimodal && t.multimodal.active_modalities.length > 0) {
    updateMultimodalPanel(t.multimodal);
    const p = t.multimodal.probabilities || {};
    const pos = ((p.happy || 0) + (p.excited || 0) + (p.proud || 0) + (p.calm || 0)) * 100;
    pushTimelinePoint(t.multimodal.engagement_score, pos);
  } else if (t.faces.length === 0) {
    el("kpi-emotion").textContent = "No face";
    el("kpi-emotion").style.color = "#646d7a";
    el("kpi-confidence").textContent = "—";
  }
}

function pushTimelinePoint(engagement, positivePct) {
  if (!chart) return;
  const label = new Date().toLocaleTimeString([], { minute: "2-digit", second: "2-digit" });
  chart.data.labels.push(label);
  chart.data.datasets[0].data.push(engagement);
  chart.data.datasets[1].data.push(Number(Math.min(100, positivePct).toFixed(1)));
  if (chart.data.labels.length > 60) {
    chart.data.labels.shift();
    chart.data.datasets[0].data.shift();
    chart.data.datasets[1].data.shift();
  }
  chart.update();
}

function sendNextFrame() {
  if (!ws || ws.readyState !== WebSocket.OPEN || !video.videoWidth || sending) return;
  sending = true;
  const targetW = Math.min(640, video.videoWidth);
  const scale = targetW / video.videoWidth;
  captureCanvas.width = targetW;
  captureCanvas.height = Math.round(video.videoHeight * scale);
  captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
  captureCanvas.toBlob(
    (blob) => {
      if (blob && ws && ws.readyState === WebSocket.OPEN) ws.send(blob);
      else sending = false;
    },
    "image/jpeg",
    0.82
  );
}

function startAudioPipeline(mediaStream, wsProto) {
  if (mediaStream.getAudioTracks().length === 0) return;

  audioWs = new WebSocket(`${wsProto}://${location.host}/ws/audio`);
  audioWs.onmessage = (event) => {
    audioSending = false;
    const data = JSON.parse(event.data);
    el("mic-energy").textContent = `${data.energy_db.toFixed(0)} dB`;
    el("level-fill").style.width = `${dbToPercent(data.energy_db)}%`;
    if (data.multimodal) updateMultimodalPanel(data.multimodal);
    if (data.transcript) el("transcript-box").textContent = `“${data.transcript}”`;
  };

  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const source = audioCtx.createMediaStreamSource(mediaStream);
  audioProcessor = audioCtx.createScriptProcessor(4096, 1, 1);

  const CHUNK_SAMPLES = 16000 * 3.0;
  audioProcessor.onaudioprocess = (e) => {
    if (!micEnabled || !audioWs || audioWs.readyState !== WebSocket.OPEN) return;
    const ds = downsampleTo16k(e.inputBuffer.getChannelData(0), audioCtx.sampleRate);
    pcmChunks.push(ds);
    pcmSamples += ds.length;
    if (pcmSamples >= CHUNK_SAMPLES && !audioSending) {
      const merged = new Float32Array(pcmSamples);
      let off = 0;
      for (const c of pcmChunks) {
        merged.set(c, off);
        off += c.length;
      }
      pcmChunks = [];
      pcmSamples = 0;
      audioSending = true;
      audioWs.send(encodePcm16Wav(merged, 16000));
    }
  };
  source.connect(audioProcessor);
  audioProcessor.connect(audioCtx.destination);
}

async function startCamera() {
  try {
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 360 }, facingMode: "user" },
        audio: { echoCancellation: true, noiseSuppression: true },
      });
    } catch {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 360 }, facingMode: "user" },
        audio: false,
      });
    }

    video.srcObject = stream;
    el("placeholder").classList.add("hidden");
    el("live-dot").classList.add("on");

    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/stream`);
    ws.onopen = () => {
      el("btn-start").classList.add("hidden");
      el("btn-stop").classList.remove("hidden");
      el("btn-mic").disabled = stream.getAudioTracks().length === 0;
      sendNextFrame();
      loopTimer = setInterval(sendNextFrame, 120);
      summaryTimer = setInterval(refreshSummary, 1500);
    };
    ws.onmessage = (event) => {
      sending = false;
      const t = JSON.parse(event.data);
      drawTelemetry(t);
      updateUI(t);
    };
    ws.onclose = () => stopCamera();

    startAudioPipeline(stream, proto);
  } catch (err) {
    alert(`Could not access camera/mic: ${err.message}`);
  }
}

function stopCamera() {
  if (loopTimer) clearInterval(loopTimer);
  if (summaryTimer) clearInterval(summaryTimer);
  loopTimer = null;
  summaryTimer = null;
  sending = false;
  audioSending = false;
  pcmChunks = [];
  pcmSamples = 0;

  if (audioProcessor) { audioProcessor.disconnect(); audioProcessor = null; }
  if (audioCtx) { audioCtx.close().catch(() => {}); audioCtx = null; }
  if (audioWs) { audioWs.close(); audioWs = null; }
  if (ws) { ws.onclose = null; ws.close(); ws = null; }
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }

  video.srcObject = null;
  overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
  el("placeholder").classList.remove("hidden");
  el("live-dot").classList.remove("on");
  el("btn-start").classList.remove("hidden");
  el("btn-stop").classList.add("hidden");
  el("btn-mic").disabled = true;
  el("level-fill").style.width = "0%";
}

async function applyModelSwitch() {
  const modelKey = el("model-select").value;
  const runtime = el("runtime-select").value;
  const btn = el("btn-apply-model");
  btn.disabled = true;
  btn.textContent = "Loading…";
  try {
    const res = await fetch("/api/models/switch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_key: modelKey, runtime }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Switch failed");
    el("sys-meta").textContent = `${data.device.toUpperCase()} · ${data.precision.toUpperCase()}`;
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Switch";
  }
}

async function postSetting(payload) {
  await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

async function analyzeVideoFile(file) {
  const status = el("upload-status");
  const report = el("video-report");
  report.classList.add("hidden");
  status.textContent = `Analyzing ${file.name}…`;
  const form = new FormData();
  form.append("file", file);
  try {
    const res = await fetch("/api/analyze/video", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Analysis failed");
    status.textContent = `Completed · ${data.sampled_frames} frames · ${data.avg_latency_ms} ms/frame`;
    report.innerHTML = `
      <strong>${data.filename}</strong> · ${data.duration_seconds}s ·
      Dominant: <span class="cap" style="color:${COLORS[data.summary.dominant_emotion] || "#f2f3f5"}">${data.summary.dominant_emotion || "—"}</span> ·
      Avg Engagement: <span class="mono">${data.summary.avg_engagement ?? "—"}</span>
    `;
    report.classList.remove("hidden");
    if (chart && data.timeline.length > 0) {
      chart.data.labels = data.timeline.map((r) => `${r.elapsed_s}s`);
      chart.data.datasets[0].data = data.timeline.map((r) => r.engagement_score ?? 0);
      chart.data.datasets[1].data = data.timeline.map((r) => Number(((r.prob_happy || 0) * 100).toFixed(1)));
      chart.update();
    }
  } catch (err) {
    status.textContent = `Error: ${err.message}`;
  }
}

initProbBars();
initChart();
loadStatus();

el("btn-start").addEventListener("click", startCamera);
el("btn-stop").addEventListener("click", stopCamera);
el("btn-mic").addEventListener("click", () => {
  micEnabled = !micEnabled;
  el("btn-mic").textContent = micEnabled ? "Mic On" : "Muted";
});
el("btn-apply-model").addEventListener("click", applyModelSwitch);
el("btn-toggle-emotions").addEventListener("click", () => {
  showAllEmotions = !showAllEmotions;
  el("prob-list").classList.toggle("expanded", showAllEmotions);
  el("btn-toggle-emotions").textContent = showAllEmotions ? "Top 7" : "Show all 14";
});
el("btn-reset").addEventListener("click", async () => {
  await fetch("/api/session/reset", { method: "POST" });
  el("transcript-box").innerHTML = `<span class="muted">Listening begins when you start a session — speak in any language.</span>`;
  el("transcript-en").classList.add("hidden");
  el("goemotions-chips").innerHTML = "";
  el("mismatch-banner").classList.add("hidden");
  el("detected-lang").textContent = "AUTO";
  el("voice-emotion-pill").textContent = "Tone —";
  if (chart) {
    chart.data.labels = [];
    chart.data.datasets.forEach((ds) => (ds.data = []));
    chart.update();
  }
  refreshSummary();
});

el("lang-select").addEventListener("change", (e) => {
  const code = e.target.value;
  el("detected-lang").textContent = code === "auto" ? "AUTO" : code.toUpperCase();
  postSetting({ speech_language: code });
});
el("ema-slider").addEventListener("input", (e) => {
  el("ema-value").textContent = Number(e.target.value).toFixed(2);
});
el("ema-slider").addEventListener("change", (e) => {
  postSetting({ ema_alpha: Number(e.target.value) });
});
el("toggle-align").addEventListener("change", (e) => {
  postSetting({ enable_alignment: e.target.checked });
});

document.querySelectorAll(".seg").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".seg").forEach((t) => t.classList.remove("active"));
    btn.classList.add("active");
    const isWebcam = btn.dataset.mode === "webcam";
    el("stage-webcam").classList.toggle("hidden", !isWebcam);
    el("stage-video").classList.toggle("hidden", isWebcam);
  });
});

el("video-input").addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) analyzeVideoFile(file);
});
