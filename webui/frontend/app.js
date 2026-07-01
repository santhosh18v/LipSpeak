// LipSpeak frontend: webcam capture, live lip-box overlay, record + predict flow,
// human-in-the-loop confirmation, and browser text-to-speech.

const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const overlayCtx = overlay.getContext("2d");
const countdownEl = document.getElementById("countdown");
const recordBtn = document.getElementById("recordBtn");
const retryBtn = document.getElementById("retryBtn");
const statusText = document.getElementById("statusText");
const resultPanel = document.getElementById("resultPanel");
const choicesEl = document.getElementById("choices");

const BOX_POLL_MS = 150;
const RECORD_MS = 2000;
const CAPTURE_FPS = 15;
const JPEG_QUALITY = 0.7;

// Offscreen canvas used only to grab raw (unmirrored) frames for the backend.
const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d");

let boxPollTimer = null;
let isRecording = false;

async function initCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 } },
    audio: false,
  });
  video.srcObject = stream;
  await new Promise((resolve) => (video.onloadedmetadata = resolve));

  const w = video.videoWidth;
  const h = video.videoHeight;
  captureCanvas.width = w;
  captureCanvas.height = h;
  overlay.width = w;
  overlay.height = h;
  video.closest(".camera-wrap").style.aspectRatio = `${w} / ${h}`;

  startBoxPolling();
}

function captureFrameDataUrl() {
  captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
  return captureCanvas.toDataURL("image/jpeg", JPEG_QUALITY);
}

function drawBox(box) {
  overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
  if (!box) return;
  const [x0, y0, x1, y1] = box;
  overlayCtx.strokeStyle = "#ffa500";
  overlayCtx.lineWidth = 3;
  overlayCtx.strokeRect(x0, y0, x1 - x0, y1 - y0);
}

async function pollLipBox() {
  if (isRecording) return;
  try {
    const res = await fetch("/api/lip_box", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: captureFrameDataUrl() }),
    });
    const data = await res.json();
    drawBox(data.box);
  } catch (err) {
    // transient network hiccup while polling; ignore and retry next tick
  }
}

function startBoxPolling() {
  stopBoxPolling();
  boxPollTimer = setInterval(pollLipBox, BOX_POLL_MS);
}

function stopBoxPolling() {
  if (boxPollTimer) clearInterval(boxPollTimer);
  boxPollTimer = null;
  overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function runCountdown() {
  countdownEl.classList.remove("hidden");
  for (const label of ["3", "2", "1", "Speak now!"]) {
    countdownEl.textContent = label;
    await sleep(500);
  }
  countdownEl.classList.add("hidden");
}

async function captureRecording() {
  const frames = [];
  const intervalMs = 1000 / CAPTURE_FPS;
  const start = performance.now();
  while (performance.now() - start < RECORD_MS) {
    frames.push(captureFrameDataUrl());
    await sleep(intervalMs);
  }
  return frames;
}

async function sendForPrediction(frames) {
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ frames }),
  });
  return res.json();
}

function showChoices(top3) {
  choicesEl.innerHTML = "";
  for (const { digit, confidence } of top3) {
    const pct = Math.round(confidence * 100);
    const btn = document.createElement("button");
    btn.className = "choice";
    btn.innerHTML = `
      <span class="digit">${digit}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${pct}%"></span></span>
      <span class="pct">${pct}%</span>
    `;
    btn.addEventListener("click", () => confirmDigit(digit));
    choicesEl.appendChild(btn);
  }
  resultPanel.classList.remove("hidden");
}

function confirmDigit(digit) {
  const utterance = new SpeechSynthesisUtterance(String(digit));
  window.speechSynthesis.speak(utterance);
  resetToIdle(`Spoke "${digit}". Press Record to try another digit.`);
}

function resetToIdle(message) {
  resultPanel.classList.add("hidden");
  choicesEl.innerHTML = "";
  statusText.textContent = message;
  recordBtn.disabled = false;
  isRecording = false;
  startBoxPolling();
}

async function handleRecordClick() {
  isRecording = true;
  recordBtn.disabled = true;
  resultPanel.classList.add("hidden");
  stopBoxPolling();

  await runCountdown();
  statusText.textContent = "Recording...";
  const frames = await captureRecording();

  statusText.textContent = "Analyzing...";
  let data;
  try {
    data = await sendForPrediction(frames);
  } catch (err) {
    resetToIdle("Prediction failed (server error) - try again.");
    return;
  }

  if (data.status === "no_face") {
    resetToIdle("No lips detected - try again.");
  } else if (data.status === "silence") {
    resetToIdle("No speech detected - try again.");
  } else {
    statusText.textContent = "Tap the digit you actually said:";
    recordBtn.disabled = false;
    isRecording = false;
    showChoices(data.top3);
  }
}

recordBtn.addEventListener("click", handleRecordClick);
retryBtn.addEventListener("click", () => resetToIdle("Press Record to try again."));

initCamera().catch((err) => {
  statusText.textContent = `Camera error: ${err.message}`;
});
