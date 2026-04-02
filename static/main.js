const videoEl = document.getElementById("webcam");
const canvasEl = document.getElementById("captureCanvas");
const emotionLabelEl = document.getElementById("emotionLabel");
const emotionConfidenceEl = document.getElementById("emotionConfidence");
const trendChartCanvas = document.getElementById("trendChart");
const cameraStatusEl = document.getElementById("cameraStatus");
const startCameraBtn = document.getElementById("startCameraBtn");
const allScoresEl = document.getElementById("allScores");
const backendHintEl = document.getElementById("backendHint");
const profilePanel = document.getElementById("profilePanel");
const profileStatus = document.getElementById("profileStatus");
const profileLayout = document.getElementById("profileLayout");
const profileBars = document.getElementById("profileBars");
const profileMoodImg = document.getElementById("profileMoodImg");
const profileFlashImg = document.getElementById("profileFlashImg");
const webcamFlashDock = document.getElementById("webcamFlashDock");

const EMOTIONS = ["happy", "sad", "angry", "surprised", "neutral", "fear", "disgust"];
const EMOTION_COLORS = {
  happy: "#2ee59d",
  sad: "#5eb3ff",
  angry: "#ff4d4d",
  surprised: "#ffc14d",
  neutral: "#b8b8b8",
  fear: "#c792ff",
  disgust: "#b8e04d",
};

const POSITIVE = new Set(["happy", "surprised"]);
const NEGATIVE = new Set(["sad", "angry", "fear", "disgust"]);

const PROFILE_WINDOW_SEC = 5;
const PROFILE_MIN_MS = PROFILE_WINDOW_SEC * 1000;
const ROLLING_WINDOW_MS = PROFILE_WINDOW_SEC * 1000;

const CHART_TEXT = "#8a8a8a";
const CHART_GRID = "rgba(255,255,255,0.05)";
const CHART_AXIS = "#5c5c5c";
const CHART_LINE = "#2a2a2a";

const FLASH_DOCK_W = 168;
const FLASH_HOLD_MS = 2800;
const FLASH_FADE_MS = 650;

function positionWebcamFlashDock() {
  const dock = webcamFlashDock;
  const panel = document.querySelector(".panel--video");
  if (!dock || !panel) return;
  const r = panel.getBoundingClientRect();
  const leftInGutter = Math.max(12, (r.left - FLASH_DOCK_W) / 2);
  dock.style.left = `${leftInGutter}px`;
  dock.style.top = `${r.top + r.height / 2}px`;
  dock.style.transform = "translateY(-50%)";
}

let trendChart;
let sendingFrame = false;
let webcamReady = false;
let profileClockStart = null;
let samples = [];
let lastMoodFlashSrc = null;
const leftFlashTimers = { hold: null, cleanup: null };

function cancelLeftFlash() {
  if (leftFlashTimers.hold) clearTimeout(leftFlashTimers.hold);
  if (leftFlashTimers.cleanup) clearTimeout(leftFlashTimers.cleanup);
  leftFlashTimers.hold = leftFlashTimers.cleanup = null;
  if (webcamFlashDock) webcamFlashDock.classList.remove("is-live");
}

function scheduleLeftFlash(src) {
  if (!src || !profileFlashImg) return;
  cancelLeftFlash();
  positionWebcamFlashDock();
  if (webcamFlashDock) webcamFlashDock.classList.add("is-live");
  const el = profileFlashImg;
  el.hidden = false;
  el.classList.remove("is-active", "is-fading");
  el.src = src;
  requestAnimationFrame(() => {
    requestAnimationFrame(() => el.classList.add("is-active"));
  });
  leftFlashTimers.hold = setTimeout(() => {
    el.classList.remove("is-active");
    el.classList.add("is-fading");
  }, FLASH_HOLD_MS);
  leftFlashTimers.cleanup = setTimeout(() => {
    el.hidden = true;
    el.removeAttribute("src");
    el.classList.remove("is-active", "is-fading");
    if (webcamFlashDock) webcamFlashDock.classList.remove("is-live");
  }, FLASH_HOLD_MS + FLASH_FADE_MS);
}

function resetProfileSession() {
  profileClockStart = null;
  samples = [];
  lastMoodFlashSrc = null;
  cancelLeftFlash();
  profileLayout.hidden = true;
  profileMoodImg.hidden = true;
  profileMoodImg.removeAttribute("src");
  if (profileFlashImg) {
    profileFlashImg.hidden = true;
    profileFlashImg.removeAttribute("src");
    profileFlashImg.classList.remove("is-active", "is-fading");
  }
  profileBars.innerHTML = "";
  if (profileStatus) {
    profileStatus.textContent = "Start the camera and stay in frame.";
  }
}

function setEmotionDisplay(label, confidenceText, state) {
  emotionLabelEl.className = "emotion-value";
  if (state === "ok" && label && EMOTION_COLORS[label]) {
    emotionLabelEl.classList.add(`emotion-${label}`);
    emotionLabelEl.textContent = label;
  } else if (state === "noface") {
    emotionLabelEl.textContent = "No face";
  } else if (state === "error") {
    emotionLabelEl.textContent = "Error";
  } else {
    emotionLabelEl.textContent = "—";
  }
  emotionConfidenceEl.textContent = confidenceText;
}

function weightedAverageScores(sampleList) {
  let wsum = 0;
  for (const s of sampleList) wsum += s.confidence;
  if (wsum <= 0) return null;
  const out = {};
  for (const e of EMOTIONS) {
    let acc = 0;
    for (const s of sampleList) acc += (s.scores[e] || 0) * s.confidence;
    out[e] = acc / wsum;
  }
  const total = EMOTIONS.reduce((a, e) => a + out[e], 0) || 1;
  for (const e of EMOTIONS) out[e] = out[e] / total;
  return out;
}

function dominantLabel(avg) {
  let best = EMOTIONS[0];
  let max = -1;
  for (const e of EMOTIONS) {
    if (avg[e] > max) {
      max = avg[e];
      best = e;
    }
  }
  return best;
}

function pushSample(data) {
  const now = performance.now();
  if (profileClockStart === null) profileClockStart = now;
  samples.push({
    t: now,
    scores: { ...data.scores },
    confidence: Math.max(0.001, Number(data.confidence) || 0.2),
  });
}

function pruneSamples(now) {
  samples = samples.filter((s) => now - s.t <= ROLLING_WINDOW_MS);
}

function renderProfileBars(avg) {
  profileBars.innerHTML = "";
  const rows = EMOTIONS.map((e) => [e, avg[e] || 0]).sort((a, b) => b[1] - a[1]);
  for (const [name, val] of rows) {
    const pct = Math.round(val * 1000) / 10;
    const li = document.createElement("li");
    li.className = `profile-bar-row emotion-${name}`;
    li.style.setProperty("--pct", String(pct));
    li.innerHTML = `
      <span class="profile-bar-name">${name}</span>
      <div class="profile-bar-track" role="presentation"><div class="profile-bar-fill"></div></div>
      <span class="profile-bar-val">${pct.toFixed(1)}%</span>
    `;
    profileBars.appendChild(li);
  }
}

function loadMoodImage(img, baseUrl, onLoaded) {
  if (!baseUrl) {
    img.hidden = true;
    if (onLoaded) onLoaded(null);
    return;
  }
  const variants = [
    baseUrl,
    baseUrl.replace(/\.png$/i, ".jpg"),
    baseUrl.replace(/\.png$/i, ".jpeg"),
    baseUrl.replace(/\.png$/i, ".webp"),
  ];
  let idx = 0;
  function tryNext() {
    if (idx >= variants.length) {
      img.removeAttribute("src");
      img.hidden = true;
      if (onLoaded) onLoaded(null);
      return;
    }
    const url = variants[idx];
    idx += 1;
    img.onload = () => {
      img.hidden = false;
      if (onLoaded) onLoaded(img.src);
    };
    img.onerror = () => {
      tryNext();
    };
    img.src = url;
  }
  tryNext();
}

function tickProfile() {
  const now = performance.now();
  pruneSamples(now);

  if (profileClockStart === null) {
    if (webcamReady)
      profileStatus.textContent = `Stay in frame to begin the ${PROFILE_WINDOW_SEC}s profile timer.`;
    else profileStatus.textContent = "Start the camera and stay in frame.";
    profileLayout.hidden = true;
    profileMoodImg.hidden = true;
    cancelLeftFlash();
    lastMoodFlashSrc = null;
    return;
  }

  const elapsed = now - profileClockStart;
  if (elapsed < PROFILE_MIN_MS) {
    const secLeft = Math.max(1, Math.ceil((PROFILE_MIN_MS - elapsed) / 1000));
    profileStatus.textContent = `Building profile · ${secLeft}s left (confidence-weighted average over a rolling ${PROFILE_WINDOW_SEC}s window once ready)`;
    profileLayout.hidden = true;
    profileMoodImg.hidden = true;
    profileMoodImg.removeAttribute("src");
    cancelLeftFlash();
    lastMoodFlashSrc = null;
    return;
  }

  if (samples.length === 0) {
    profileStatus.textContent =
      `Emotion profile: no face samples in the last ${PROFILE_WINDOW_SEC}s · stay in frame to refresh.`;
    profileLayout.hidden = true;
    profileMoodImg.hidden = true;
    profileMoodImg.removeAttribute("src");
    cancelLeftFlash();
    lastMoodFlashSrc = null;
    return;
  }

  const avg = weightedAverageScores(samples);
  if (!avg) {
    profileLayout.hidden = true;
    return;
  }

  profileLayout.hidden = false;
  profileStatus.textContent = `Confidence-weighted average · rolling last ${PROFILE_WINDOW_SEC}s of detections`;
  renderProfileBars(avg);

  const dom = dominantLabel(avg);
  const positiveUrl = profilePanel?.dataset?.positiveUrl;
  const negativeUrl = profilePanel?.dataset?.negativeUrl;

  profileMoodImg.hidden = true;
  profileMoodImg.removeAttribute("src");

  if (dom === "neutral") {
    lastMoodFlashSrc = null;
    cancelLeftFlash();
    return;
  }

  const onMoodLoaded = (src) => {
    if (!src) return;
    if (src !== lastMoodFlashSrc) {
      lastMoodFlashSrc = src;
      scheduleLeftFlash(src);
    }
  };

  if (POSITIVE.has(dom)) {
    loadMoodImage(profileMoodImg, positiveUrl, onMoodLoaded);
  } else if (NEGATIVE.has(dom)) {
    loadMoodImage(profileMoodImg, negativeUrl, onMoodLoaded);
  }
}

async function setupWebcam() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    cameraStatusEl.textContent = "Browser does not support webcam API";
    return;
  }

  try {
    cameraStatusEl.textContent = "Requesting camera permission…";
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 480 }, height: { ideal: 360 } },
      audio: false,
    });
    videoEl.srcObject = stream;
    await videoEl.play();
    webcamReady = true;
    cameraStatusEl.textContent = "Camera live";
    startCameraBtn.disabled = true;
    resetProfileSession();
  } catch (error) {
    webcamReady = false;
    cameraStatusEl.textContent = "Camera blocked · tap Start camera";
  }
}

function setupChart() {
  trendChart = new Chart(trendChartCanvas, {
    type: "line",
    data: {
      labels: [],
      datasets: EMOTIONS.map((label) => ({
        label,
        borderColor: EMOTION_COLORS[label] || "#888888",
        backgroundColor: "transparent",
        borderWidth: 2,
        pointRadius: 0,
        pointHoverRadius: 4,
        tension: 0.22,
        data: [],
      })),
    },
    options: {
      maintainAspectRatio: false,
      animation: false,
      responsive: true,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          position: "bottom",
          labels: {
            color: CHART_TEXT,
            boxWidth: 8,
            boxHeight: 8,
            padding: 12,
            font: { family: "Papyrus", size: 10 },
            usePointStyle: true,
            pointStyle: "line",
          },
        },
      },
      scales: {
        x: {
          ticks: { color: CHART_AXIS, maxTicksLimit: 10, font: { size: 10 } },
          grid: { color: CHART_GRID },
          border: { color: CHART_LINE },
        },
        y: {
          beginAtZero: true,
          suggestedMax: 1,
          ticks: { color: CHART_AXIS, font: { size: 10 } },
          grid: { color: CHART_GRID },
          border: { color: CHART_LINE },
        },
      },
    },
  });
}

function captureBlob() {
  const ctx = canvasEl.getContext("2d");
  ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
  return new Promise((resolve) => canvasEl.toBlob(resolve, "image/jpeg", 0.72));
}

function renderScores(scores, backend) {
  allScoresEl.innerHTML = "";
  if (!scores) return;
  const entries = EMOTIONS.map((k) => [k, scores[k] ?? 0]).sort((a, b) => b[1] - a[1]);
  for (const [name, val] of entries) {
    const li = document.createElement("li");
    li.className = `emotion-${name}`;
    const pct = (Number(val) * 100).toFixed(1);
    li.innerHTML = `<span class="emotion-name">${name}</span><span class="emotion-pct">${pct}%</span>`;
    allScoresEl.appendChild(li);
  }
  backendHintEl.textContent = backend ? backend : "";
}

async function sendFrame() {
  if (!webcamReady || sendingFrame || videoEl.readyState < 2) return;
  sendingFrame = true;

  try {
    const blob = await captureBlob();
    if (!blob) {
      tickProfile();
      return;
    }

    const formData = new FormData();
    formData.append("frame", blob, "frame.jpg");

    const res = await fetch("/predict_frame", { method: "POST", body: formData });
    const data = await res.json();

    if (!data.ok || !data.face_found) {
      setEmotionDisplay(null, "—", "noface");
      allScoresEl.innerHTML = "";
      backendHintEl.textContent = "";
      tickProfile();
      return;
    }

    pushSample(data);
    setEmotionDisplay(data.label, `${(data.confidence * 100).toFixed(1)}%`, "ok");
    renderScores(data.scores, data.backend);
    tickProfile();
  } catch (error) {
    setEmotionDisplay(null, "—", "error");
    tickProfile();
  } finally {
    sendingFrame = false;
  }
}

async function refreshTrends() {
  try {
    const res = await fetch("/emotion_trends");
    const data = await res.json();
    if (!data.ok) return;

    trendChart.data.labels = data.labels;
    trendChart.data.datasets.forEach((dataset) => {
      dataset.data = data.series[dataset.label] || [];
    });
    trendChart.update();
  } catch (error) {
    // silent
  }
}

async function init() {
  setupChart();
  startCameraBtn.addEventListener("click", setupWebcam);
  window.addEventListener("resize", positionWebcamFlashDock);
  await setupWebcam();
  positionWebcamFlashDock();

  setInterval(sendFrame, 400);
  setInterval(refreshTrends, 900);
}

init();
