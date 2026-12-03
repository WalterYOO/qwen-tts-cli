/* qtts true-streaming demo ------------------------------------------------ */

const $ = (id) => document.getElementById(id);

const COLORS = {
  gen: "#35d0ff",
  genSoft: "rgba(53, 208, 255, 0.16)",
  play: "#7cf59a",
  playSoft: "rgba(124, 245, 154, 0.16)",
  ref: "rgba(139, 151, 168, 0.45)",
  grid: "rgba(255, 255, 255, 0.06)",
  axis: "#5d6878",
  text: "#8b97a8",
  warm: "#ffb454",
};

const S = {
  mode: "stream",
  running: false,
  abort: null,
  t0: 0,
  sr: 24000,
  chunks: 0,
  bytes: 0,
  delivered: 0,
  events: [],        // {t: wall seconds, sec: cumulative audio seconds}
  ticks: [],         // {t: wall seconds, dur: chunk seconds}
  firstDataWall: 0,
  playStartWall: 0,
  playStartWallEst: 0,
  scheduled: 0,
  done: false,
  doneWall: 0,
  playing: false,
  finished: false,
  ac: null,
  master: null,
  analyser: null,
  sources: [],
  nextTime: 0,
  scope: [],
  level: 0,
  results: { stream: null, buffered: null },
  raf: 0,
  finalMs: null,
};

/* -- audio ---------------------------------------------------------------- */

function ensureAudio() {
  if (S.ac) return;
  const Ctx = window.AudioContext || window.webkitAudioContext;
  S.ac = new Ctx();
  S.master = S.ac.createGain();
  S.master.gain.value = 0.85;
  S.analyser = S.ac.createAnalyser();
  S.analyser.fftSize = 2048;
  S.master.connect(S.analyser);
  S.analyser.connect(S.ac.destination);
}

function pcm16ToFloat32(b64) {
  const bin = atob(b64);
  const n = bin.length >> 1;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
    out[i] = (v >= 0x8000 ? v - 0x10000 : v) / 32768;
  }
  return out;
}

function markPlaying(atWall) {
  if (S.playStartWall) return;
  S.playStartWall = atWall;
  const ms = Math.max(0, atWall - S.t0);
  S.finalMs = ms;
  $("mTtfa").textContent = Math.round(ms);
  if (S.results[S.mode] == null || ms < S.results[S.mode]) {
    S.results[S.mode] = ms;
    renderCompare();
  }
  if (S.mode === "stream") {
    const note = S.firstDataWall
      ? `首包 ${Math.round(S.firstDataWall - S.t0)} ms，+60 ms 抖动缓冲`
      : "";
    $("mTtfaNote").textContent = note;
  }
  $("status").textContent = "播放中 · 生成中";
}

function scheduleSamples(samples, sr, lead) {
  if (!samples.length) return;
  const buf = S.ac.createBuffer(1, samples.length, sr);
  buf.copyToChannel(samples, 0);
  const src = S.ac.createBufferSource();
  src.buffer = buf;
  src.connect(S.master);
  const when = Math.max(S.ac.currentTime + lead, S.nextTime);
  src.start(when);
  S.sources.push(src);
  S.nextTime = when + buf.duration;
  S.scheduled += buf.duration;
  if (!S.playStartWall) {
    markPlaying(performance.now() + (when - S.ac.currentTime) * 1000);
  }
}

function stopAudio() {
  for (const src of S.sources) {
    try { src.stop(); } catch (_) { /* already stopped */ }
  }
  S.sources = [];
  S.nextTime = 0;
  S.scheduled = 0;
}

function resetAudio() {
  stopAudio();
  S.scope = [];
  S.level = 0;
  $("level").style.width = "0%";
}

/* -- run lifecycle -------------------------------------------------------- */

function resetRun() {
  S.running = true;
  S.t0 = performance.now();
  S.chunks = 0;
  S.bytes = 0;
  S.delivered = 0;
  S.events = [];
  S.ticks = [];
  S.firstDataWall = 0;
  S.playStartWall = 0;
  S.done = false;
  S.doneWall = 0;
  S.playing = false;
  S.finished = false;
  S.finalMs = null;
  S.abort = new AbortController();
  resetAudio();
  ensureAudio();
  if (S.ac.state === "suspended") S.ac.resume();
  $("error").hidden = true;
  $("run").disabled = true;
  $("stop").disabled = false;
  $("status").textContent = "请求中…";
  $("mTtfa").textContent = "—";
  $("mTtfaNote").textContent = "请求 → 第一块音频到达";
  $("mGen").textContent = "0.0";
  $("mPlay").textContent = "0.0";
  $("mLead").textContent = "0.0";
  $("mRate").textContent = "—";
  $("mChunks").textContent = "0";
  $("mBytes").textContent = "0 B";
  $("srTag").textContent = "—";
  startLoop();
}

function finishRun(statusText) {
  S.running = false;
  S.done = true;
  S.doneWall = S.doneWall || performance.now();
  $("run").disabled = false;
  $("stop").disabled = true;
  if (statusText) $("status").textContent = statusText;
  if (S.finalMs != null) {
    $("mTtfa").textContent = Math.round(S.finalMs);
  }
}

function fail(message) {
  S.running = false;
  $("run").disabled = false;
  $("stop").disabled = true;
  $("status").textContent = "失败";
  const box = $("error");
  box.hidden = false;
  box.textContent = message;
  stopAudio();
}

/* -- streaming ------------------------------------------------------------ */

async function runStreaming(text, voice) {
  const res = await fetch("/api/speech", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      input: text,
      voice,
      response_format: "pcm",
      stream_format: "sse",
    }),
    signal: S.abort.signal,
  });
  if (!res.ok) {
    throw new Error(await res.text());
  }
  if (!res.body) throw new Error("response body is not readable");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      for (const line of frame.split("\n")) {
        if (!line.startsWith("data:")) continue;
        let event;
        try {
          event = JSON.parse(line.slice(5).trim());
        } catch (_) {
          continue;
        }
        handleEvent(event);
      }
    }
  }
  if (!S.done) {
    finishRun("连接结束");
  }
}

function handleEvent(event) {
  const now = performance.now();
  const t = (now - S.t0) / 1000;
  if (event.type === "speech.audio.delta") {
    if (event.sample_rate) S.sr = event.sample_rate;
    if (!S.firstDataWall) {
      S.firstDataWall = now;
      S.finalMs = now - S.t0;
      $("mTtfa").textContent = Math.round(S.finalMs);
      $("mTtfaNote").textContent = "第一块音频已到达，等待出声";
    }
    const samples = pcm16ToFloat32(event.audio);
    const dur = samples.length / S.sr;
    S.chunks += 1;
    S.bytes += samples.length * 2;
    S.delivered += dur;
    S.events.push({ t, sec: S.delivered });
    S.ticks.push({ t, dur });
    if (S.ticks.length > 4000) S.ticks.splice(0, S.ticks.length - 4000);
    scheduleSamples(samples, S.sr, 0.06);
    $("srTag").textContent = `${S.sr} Hz · s16le · mono`;
    $("mChunks").textContent = S.chunks;
    $("mBytes").textContent = formatBytes(S.bytes);
  } else if (event.type === "speech.audio.done") {
    S.done = true;
    S.doneWall = now;
    if (typeof event.duration === "number" && event.duration > S.delivered) {
      S.delivered = event.duration;
      S.events.push({ t, sec: S.delivered });
    }
    $("status").textContent = S.playStartWall ? "播放中 · 生成完成" : "生成完成，准备播放";
  } else if (event.type === "speech.audio.error") {
    const msg = (event.error && event.error.message) || "stream failed";
    fail(msg);
  }
}

/* -- buffered ------------------------------------------------------------- */

async function runBuffered(text, voice) {
  const res = await fetch("/api/speech", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      input: text,
      voice,
      response_format: "wav",
    }),
    signal: S.abort.signal,
  });
  if (!res.ok) throw new Error(await res.text());
  $("status").textContent = "整段已下载，解码中…";
  const data = await res.arrayBuffer();
  const wavBytes = data.byteLength; // decodeAudioData detaches the buffer
  const now = performance.now();
  const decoded = await S.ac.decodeAudioData(data);
  const dur = decoded.duration;
  S.doneWall = performance.now();
  S.delivered = dur;
  S.chunks = 1;
  S.bytes = wavBytes;
  $("mChunks").textContent = "1";
  $("mBytes").textContent = formatBytes(S.bytes);
  $("srTag").textContent = `${decoded.sampleRate} Hz · wav`;
  S.done = true;
  const src = S.ac.createBufferSource();
  src.buffer = decoded;
  src.connect(S.master);
  const when = S.ac.currentTime + 0.02;
  src.start(when);
  S.sources.push(src);
  S.scheduled = dur;
  S.nextTime = when + dur;
  const playWall = performance.now() + (when - S.ac.currentTime) * 1000;
  S.playStartWall = playWall;
  const ms = playWall - S.t0;
  S.finalMs = ms;
  S.results.buffered = ms;
  renderCompare();
  $("mTtfa").textContent = Math.round(ms);
  $("mTtfaNote").textContent = "整段 WAV 下载并解码完成后才出声";
  // The chart sees a single vertical jump at the moment the WAV was ready.
  const readyT = (now - S.t0) / 1000;
  S.events = [
    { t: 0, sec: 0 },
    { t: readyT, sec: 0 },
    { t: readyT, sec: dur },
  ];
  S.ticks = [{ t: (now - S.t0) / 1000, dur }];
  $("status").textContent = "播放中";
}

/* -- wiring --------------------------------------------------------------- */

async function start() {
  if (S.running) return;
  const text = $("text").value.trim();
  if (!text) {
    fail("请先输入文本");
    return;
  }
  const voice = $("voice").value;

  if (S.ac) {
    stopAudio();
  }
  // Stop the previous rAF loop before starting a new run.
  cancelAnimationFrame(S.raf);
  S.raf = 0;
  resetRun();
  $("modeHint").textContent =
    S.mode === "stream"
      ? "流式：response_format=pcm，stream_format=sse，收到一块播一块。"
      : "缓冲：不请求流式，等整段 WAV 生成完再解码播放。";
  if (S.mode === "buffered") {
    $("status").textContent = "等待整段合成…（期间没有声音是正常的）";
  }
  try {
    if (S.mode === "stream") {
      ensureAudio();
      await runStreaming(text, voice);
    } else {
      await runBuffered(text, voice);
    }
  } catch (err) {
    if (err && err.name === "AbortError") {
      finishRun("已停止");
      return;
    }
    fail(String((err && err.message) || err));
  }
}

function stop() {
  if (!S.running) return;
  if (S.abort) S.abort.abort();
  stopAudio();
  S.playStartWall = 0;
  finishRun("已停止");
}

/* -- rendering ------------------------------------------------------------ */

function fit(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.floor(canvas.clientWidth));
  const h = Math.max(1, Math.floor(canvas.clientHeight));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function niceCeil(v) {
  if (v <= 5) return 5;
  if (v <= 10) return 10;
  if (v <= 20) return 20;
  if (v <= 30) return 30;
  if (v <= 60) return 60;
  return Math.ceil(v / 30) * 30;
}

function drawChart() {
  const { ctx, w, h } = fit($("chart"));
  ctx.clearRect(0, 0, w, h);
  const padL = 46, padR = 14, padT = 12, padB = 30;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const now = performance.now();
  const wall = S.t0 ? Math.max(0, (now - S.t0) / 1000) : 0;
  const xMax = niceCeil(Math.max(3, (S.doneWall ? (S.doneWall - S.t0) / 1000 : wall) + 0.5));
  const yMax = niceCeil(Math.max(3, S.delivered + 0.6, S.scheduled + 0.6));
  const X = (v) => padL + (v / xMax) * plotW;
  const Y = (v) => padT + plotH - (v / yMax) * plotH;

  // grid
  ctx.strokeStyle = COLORS.grid;
  ctx.lineWidth = 1;
  ctx.font = "10px ui-monospace, Menlo, monospace";
  ctx.fillStyle = COLORS.axis;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const yStep = yMax <= 10 ? 2 : yMax <= 30 ? 5 : 10;
  for (let v = 0; v <= yMax + 0.01; v += yStep) {
    const y = Y(v);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(`${v}s`, padL - 8, y);
  }
  const xStep = xMax <= 10 ? 2 : xMax <= 30 ? 5 : 10;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let v = 0; v <= xMax + 0.01; v += xStep) {
    const x = X(v);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
    ctx.fillText(`${v}s`, x, padT + plotH + 8);
  }

  // 1x reference
  const refEnd = Math.min(xMax, yMax);
  ctx.save();
  ctx.setLineDash([4, 5]);
  ctx.strokeStyle = COLORS.ref;
  ctx.beginPath();
  ctx.moveTo(X(0), Y(0));
  ctx.lineTo(X(refEnd), Y(refEnd));
  ctx.stroke();
  ctx.restore();

  // delivered (step area)
  if (S.events.length) {
    ctx.beginPath();
    ctx.moveTo(X(0), Y(0));
    for (const p of S.events) ctx.lineTo(X(p.t), Y(p.sec));
    if (!S.done) ctx.lineTo(X(wall), Y(S.delivered));
    const endX = X(S.done ? S.events[S.events.length - 1].t : wall);
    ctx.lineTo(endX, Y(0));
    ctx.closePath();
    ctx.fillStyle = COLORS.genSoft;
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(X(0), Y(0));
    for (const p of S.events) ctx.lineTo(X(p.t), Y(p.sec));
    if (!S.done) ctx.lineTo(X(wall), Y(S.delivered));
    ctx.strokeStyle = COLORS.gen;
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // chunk ticks along the bottom
  ctx.save();
  ctx.fillStyle = "rgba(53, 208, 255, 0.35)";
  const base = padT + plotH;
  for (const tick of S.ticks) {
    const hgt = Math.max(2, Math.min(plotH * 0.18, (tick.dur / yMax) * plotH));
    ctx.fillRect(X(tick.t) - 0.5, base - hgt, 1.2, hgt);
  }
  ctx.restore();

  // played line (1x from first sound)
  if (S.playStartWall) {
    const playFrom = (S.playStartWall - S.t0) / 1000;
    const played = playedSeconds(now);
    ctx.beginPath();
    ctx.moveTo(X(playFrom), Y(0));
    ctx.lineTo(X(playFrom + played), Y(played));
    ctx.strokeStyle = COLORS.play;
    ctx.lineWidth = 2.4;
    ctx.stroke();
    const px = X(playFrom + played);
    ctx.beginPath();
    ctx.arc(px, Y(played), 3.5, 0, Math.PI * 2);
    ctx.fillStyle = COLORS.play;
    ctx.fill();
  }

  // axis titles
  ctx.fillStyle = COLORS.axis;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("音频秒", 4, 4);
  ctx.textAlign = "right";
  ctx.textBaseline = "bottom";
  ctx.fillText("墙钟秒", w - padR, h - 2);
}

function playedSeconds(now = performance.now()) {
  if (!S.playStartWall) return 0;
  const elapsed = Math.max(0, (now - S.playStartWall) / 1000);
  return Math.min(elapsed, S.scheduled);
}

function drawScope() {
  const { ctx, w, h } = fit($("scope"));
  ctx.clearRect(0, 0, w, h);
  if (S.analyser) {
    const data = new Uint8Array(S.analyser.fftSize);
    S.analyser.getByteTimeDomainData(data);
    let peak = 0;
    let sum = 0;
    for (let i = 0; i < data.length; i++) {
      const v = (data[i] - 128) / 128;
      peak = Math.max(peak, Math.abs(v));
      sum += v * v;
    }
    const rms = Math.sqrt(sum / data.length);
    S.level = Math.max(rms * 1.8, S.level * 0.85);
    $("level").style.width = `${Math.min(100, S.level * 140)}%`;
    if (S.playStartWall) {
      S.scope.push(peak);
      if (S.scope.length > 260) S.scope.shift();
    }
  }
  const mid = h / 2;
  ctx.strokeStyle = COLORS.grid;
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(w, mid);
  ctx.stroke();
  const n = S.scope.length;
  const step = w / 260;
  for (let i = 0; i < n; i++) {
    const x = w - (n - i) * step;
    const amp = Math.max(0.5, S.scope[i] * (h * 0.46));
    ctx.fillStyle = `rgba(124, 245, 154, ${0.35 + S.scope[i] * 0.65})`;
    ctx.fillRect(x, mid - amp, Math.max(1, step - 1), amp * 2);
  }
}

function drawChunks() {
  const { ctx, w, h } = fit($("chunks"));
  ctx.clearRect(0, 0, w, h);
  if (!S.ticks.length) return;
  const now = performance.now();
  const wall = Math.max(1, (S.doneWall ? S.doneWall - S.t0 : now - S.t0) / 1000);
  const window = Math.max(4, wall);
  const maxDur = Math.max(...S.ticks.map((t) => t.dur), 0.2);
  const base = h - 16;
  for (const tick of S.ticks) {
    const x = (tick.t / window) * w;
    const hgt = Math.max(2, (tick.dur / maxDur) * (h - 30));
    ctx.fillStyle = tick === S.ticks[S.ticks.length - 1]
      ? COLORS.gen
      : "rgba(53, 208, 255, 0.45)";
    ctx.fillRect(x, base - hgt, Math.max(1, Math.min(3, w / window / 20)), hgt);
  }
  ctx.fillStyle = COLORS.axis;
  ctx.font = "10px ui-monospace, Menlo, monospace";
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  ctx.fillText(`${window.toFixed(1)} s · 每块 ${(maxDur * 1000).toFixed(0)} ms 满格`, 2, h - 2);
}

function formatBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(2)} MB`;
}

function updateMetrics() {
  const now = performance.now();
  const wall = (now - S.t0) / 1000;
  const played = playedSeconds(now);
  $("mGen").textContent = S.delivered.toFixed(1);
  $("mPlay").textContent = played.toFixed(1);
  $("mLead").textContent = Math.max(0, S.delivered - played).toFixed(1);
  // Generation rate stops ticking once the last chunk arrives; otherwise the
  // value would decay during playback for no reason.
  const genWall = S.doneWall ? (S.doneWall - S.t0) / 1000 : wall;
  $("mRate").textContent =
    genWall > 0.05 ? (S.delivered / genWall).toFixed(1) : "—";
  $("clock").textContent = `${wall.toFixed(1)} s`;
}

function renderCompare() {
  const a = S.results.stream;
  const b = S.results.buffered;
  const max = Math.max(a || 0, b || 0, 1);
  $("vStream").textContent = a == null ? "—" : `${Math.round(a)} ms`;
  $("vBuffered").textContent = b == null ? "—" : `${Math.round(b)} ms`;
  $("barStream").style.width = a == null ? "0%" : `${(a / max) * 100}%`;
  $("barBuffered").style.width = b == null ? "0%" : `${(b / max) * 100}%`;
}

function startLoop() {
  cancelAnimationFrame(S.raf);
  const tick = () => {
    drawChart();
    drawScope();
    drawChunks();
    updateMetrics();
    const doneStreaming = S.done && S.delivered > 0;
    const playedAll = S.playStartWall && playedSeconds() >= S.scheduled - 0.05;
    if (S.running && playedAll && doneStreaming) {
      S.running = false;
      S.playing = false;
      $("run").disabled = false;
      $("stop").disabled = true;
      $("status").textContent = "播放完成";
      $("mTtfa").textContent = Math.round(S.finalMs ?? S.results[S.mode] ?? 0);
    }
    S.raf = requestAnimationFrame(tick);
  };
  S.raf = requestAnimationFrame(tick);
}

/* -- backend checkpoint --------------------------------------------------- */

const MODE_LABEL = {
  clone: "Base · 克隆",
  design: "VoiceDesign · 设计",
  builtin: "CustomVoice · 内置",
};

async function loadBackendInfo() {
  try {
    const res = await fetch("/api/info");
    if (!res.ok) throw new Error(String(res.status));
    const payload = await res.json();
    const model = payload && payload.models && payload.models.data
      ? payload.models.data[0].id
      : "";
    const mode = /VoiceDesign$/i.test(model)
      ? "design"
      : /-Base$/i.test(model)
      ? "clone"
      : /CustomVoice$/i.test(model)
      ? "builtin"
      : null;
    if (!mode) {
      $("voiceHint").textContent = `后端模型：${model || "未知"}`;
      return;
    }
    const select = $("voice");
    for (const opt of select.querySelectorAll("option")) {
      opt.disabled = opt.dataset.mode !== mode;
      opt.title = opt.disabled
        ? `需要 ${MODE_LABEL[opt.dataset.mode]} checkpoint`
        : "";
    }
    const current = select.selectedOptions[0];
    if (current && current.disabled) {
      const first = [...select.options].find((opt) => !opt.disabled);
      if (first) select.value = first.value;
    }
    $("voiceHint").textContent =
      `当前后端：${model}（${MODE_LABEL[mode]}）；其它模式的音色已置灰。`;
  } catch (_) {
    $("voiceHint").textContent = "读取后端信息失败，音色未做可用性过滤。";
  }
}

/* -- init ----------------------------------------------------------------- */

loadBackendInfo();

for (const btn of document.querySelectorAll("#mode button")) {
  btn.addEventListener("click", () => {
    if (S.running) return;
    for (const b of document.querySelectorAll("#mode button")) {
      b.classList.toggle("active", b === btn);
    }
    S.mode = btn.dataset.mode;
    $("modeHint").textContent =
      S.mode === "stream"
        ? "流式：response_format=pcm，stream_format=sse，收到一块播一块。"
        : "缓冲：不请求流式，等整段 WAV 生成完再解码播放。";
  });
}

$("run").addEventListener("click", start);
$("stop").addEventListener("click", stop);

fetch("/api/health")
  .then((r) => r.json())
  .then((info) => {
    $("conn").textContent = `qtts · ${info.upstream}`;
    $("conn").classList.add("ok");
  })
  .catch(() => {
    $("conn").textContent = "demo 服务不可用";
    $("conn").classList.add("bad");
  });

renderCompare();
startLoop();
