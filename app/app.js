"use strict";
/* Gole Q1 demo frontend — vanilla JS, fully offline, no external assets.
 *
 * Backend contract (see README.md): POST multipart/form-data with field
 * "image" to /api/predict; the JSON response may contain:
 *   tracking_number : string
 *   pairs           : array of two-digit strings, e.g. ["42", "07"]
 *   confidences     : array of numbers 0..1, aligned with pairs
 *   validation      : { length_ok, check_ok, accepted } booleans
 *   processing_ms   : number
 *   detected_region : base64 PNG data URL (or null)
 *   segments        : array of base64 PNG data URLs
 *   error           : string (present instead of a result on failure)
 * Every field is rendered defensively: missing fields show as "not
 * reported" rather than being guessed. This page never fabricates a
 * prediction — with no backend response there is no result.
 */

const MAX_BYTES = 10 * 1024 * 1024;

const els = {
  dropZone: document.getElementById("drop-zone"),
  fileInput: document.getElementById("file-input"),
  cameraInput: document.getElementById("camera-input"),
  webcamBtn: document.getElementById("webcam-btn"),
  webcamPanel: document.getElementById("webcam-panel"),
  webcamVideo: document.getElementById("webcam-video"),
  webcamCapture: document.getElementById("webcam-capture"),
  webcamStop: document.getElementById("webcam-stop"),
  previewFigure: document.getElementById("preview-figure"),
  previewImg: document.getElementById("preview-img"),
  previewCaption: document.getElementById("preview-caption"),
  predictBtn: document.getElementById("predict-btn"),
  status: document.getElementById("status"),
  resultCard: document.getElementById("result-card"),
  errorBox: document.getElementById("error-box"),
  resultBody: document.getElementById("result-body"),
  trackingNumber: document.getElementById("tracking-number"),
  validation: document.getElementById("validation"),
  processing: document.getElementById("processing"),
  pairs: document.getElementById("pairs"),
  pairsEmpty: document.getElementById("pairs-empty"),
  regionBlock: document.getElementById("region-block"),
  detectedRegion: document.getElementById("detected-region"),
  segmentsBlock: document.getElementById("segments-block"),
  segments: document.getElementById("segments"),
  copyBtn: document.getElementById("copy-btn"),
  downloadJsonBtn: document.getElementById("download-json-btn"),
  downloadTxtBtn: document.getElementById("download-txt-btn"),
  rawJson: document.getElementById("raw-json"),
};

let currentFile = null;      // File/Blob ready to POST
let currentName = "";        // display name for preview/downloads
let previewUrl = null;       // object URL to revoke
let lastResult = null;       // last JSON object from the backend
let webcamStream = null;

function setStatus(message, busy) {
  els.status.textContent = "";
  if (busy) {
    const spinner = document.createElement("span");
    spinner.className = "spinner";
    spinner.setAttribute("aria-hidden", "true");
    els.status.appendChild(spinner);
  }
  els.status.appendChild(document.createTextNode(message || ""));
}

function showError(message) {
  els.resultCard.hidden = false;
  els.errorBox.hidden = false;
  els.errorBox.textContent = message;
  els.resultBody.hidden = true;
  els.resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
}

function formatBytes(n) {
  if (n < 1024) return n + " B";
  if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " KB";
  return (n / (1024 * 1024)).toFixed(2) + " MB";
}

function setCurrentImage(blob, name) {
  if (!blob) return;
  if (blob.type && !blob.type.startsWith("image/")) {
    showError("That file is not an image (" + (blob.type || "unknown type") +
              "). Please choose a PNG or JPEG label photo.");
    return;
  }
  if (blob.size > MAX_BYTES) {
    showError("Image is " + formatBytes(blob.size) +
              "; the limit is 10 MB. Please use a smaller photo.");
    return;
  }
  currentFile = blob;
  currentName = name || "label-image";
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(blob);
  els.previewImg.src = previewUrl;
  els.previewCaption.textContent =
    currentName + " · " + formatBytes(blob.size);
  els.previewFigure.hidden = false;
  els.predictBtn.disabled = false;
  setStatus("Image ready. Press “Read tracking number”.", false);
}

/* ---- input: file picker, camera input, drag & drop ---- */

els.fileInput.addEventListener("change", () => {
  const f = els.fileInput.files[0];
  if (f) setCurrentImage(f, f.name);
  els.fileInput.value = "";
});

els.cameraInput.addEventListener("change", () => {
  const f = els.cameraInput.files[0];
  if (f) setCurrentImage(f, f.name || "camera-photo.jpg");
  els.cameraInput.value = "";
});

els.dropZone.addEventListener("click", () => els.fileInput.click());
els.dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    els.fileInput.click();
  }
});
["dragenter", "dragover"].forEach((ev) =>
  els.dropZone.addEventListener(ev, (e) => {
    e.preventDefault();
    els.dropZone.classList.add("dragover");
  }));
["dragleave", "drop"].forEach((ev) =>
  els.dropZone.addEventListener(ev, (e) => {
    e.preventDefault();
    els.dropZone.classList.remove("dragover");
  }));
els.dropZone.addEventListener("drop", (e) => {
  const f = e.dataTransfer && e.dataTransfer.files[0];
  if (f) setCurrentImage(f, f.name);
  else showError("No file was dropped. Please drop a PNG or JPEG image.");
});

/* ---- input: sample images (added by the coordinator later) ---- */

document.querySelectorAll(".btn-sample").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const path = btn.dataset.sample;
    setStatus("Loading " + path + " …", true);
    try {
      const resp = await fetch(path);
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const blob = await resp.blob();
      if (!blob.type.startsWith("image/")) {
        throw new Error("not an image");
      }
      setCurrentImage(blob, path.split("/").pop());
    } catch (err) {
      setStatus("", false);
      showError("Sample image “" + path + "” is not available yet " +
                "(it will be added with the model backend). " +
                "Please upload or photograph a label instead.");
    }
  });
});

/* ---- input: webcam via getUserMedia, with graceful fallback ---- */

function stopWebcam() {
  if (webcamStream) {
    webcamStream.getTracks().forEach((t) => t.stop());
    webcamStream = null;
  }
  els.webcamVideo.srcObject = null;
  els.webcamPanel.hidden = true;
}

els.webcamBtn.addEventListener("click", async () => {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("Webcam capture is not available in this browser. " +
              "Use “Take photo…” (camera input) or “Choose image…” instead.");
    return;
  }
  setStatus("Starting webcam …", true);
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment" },
      audio: false,
    });
    els.webcamVideo.srcObject = webcamStream;
    els.webcamPanel.hidden = false;
    setStatus("Webcam on. Frame the label, then capture.", false);
  } catch (err) {
    setStatus("", false);
    showError("Could not start the webcam (" + err.name + "). " +
              "Check camera permission, or use “Take photo…” / “Choose image…”.");
  }
});

els.webcamCapture.addEventListener("click", () => {
  const video = els.webcamVideo;
  if (!video.videoWidth) {
    showError("Webcam frame is not ready yet — wait a moment and retry.");
    return;
  }
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    if (blob) {
      setCurrentImage(blob, "webcam-capture.png");
      stopWebcam();
    } else {
      showError("Could not capture a frame from the webcam.");
    }
  }, "image/png");
});

els.webcamStop.addEventListener("click", () => {
  stopWebcam();
  setStatus("Webcam closed.", false);
});
window.addEventListener("beforeunload", stopWebcam);

/* ---- prediction ---- */

els.predictBtn.addEventListener("click", async () => {
  if (!currentFile) return;
  els.predictBtn.disabled = true;
  setStatus("Reading label …", true);
  els.resultCard.hidden = true;

  const form = new FormData();
  const filename = currentFile.name || currentName || "label.png";
  form.append("image", currentFile, filename);

  try {
    const resp = await fetch("/api/predict", { method: "POST", body: form });
    let data = null;
    try { data = await resp.json(); } catch (_) { /* non-JSON body */ }

    if (!resp.ok) {
      const msg = (data && data.error) ||
        ("Backend returned HTTP " + resp.status + ".");
      showError(resp.status === 503
        ? "Model backend not available yet: " + msg +
          " No prediction was made."
        : "Prediction failed: " + msg);
      setStatus("", false);
      return;
    }
    if (!data || typeof data !== "object") {
      showError("Backend returned an unreadable response. No prediction shown.");
      setStatus("", false);
      return;
    }
    if (data.error) {
      showError("Backend reported: " + data.error);
      setStatus("", false);
      return;
    }
    lastResult = data;
    renderResult(data);
    setStatus("Done.", false);
  } catch (err) {
    showError("Could not reach the local backend (/api/predict). " +
              "Is app/server.py running? No prediction was made.");
    setStatus("", false);
  } finally {
    els.predictBtn.disabled = !currentFile;
  }
});

/* ---- rendering ---- */

function badge(label, value) {
  const span = document.createElement("span");
  if (value === true) {
    span.className = "badge badge-ok";
    span.textContent = "✓ " + label;
  } else if (value === false) {
    span.className = "badge badge-bad";
    span.textContent = "✗ " + label;
  } else {
    span.className = "badge badge-unknown";
    span.textContent = "? " + label + " (not reported)";
  }
  return span;
}

function renderResult(data) {
  els.resultCard.hidden = false;
  els.errorBox.hidden = true;
  els.resultBody.hidden = false;

  const pairs = Array.isArray(data.pairs) ? data.pairs.map(String) : [];
  const confidences = Array.isArray(data.confidences)
    ? data.confidences : [];

  els.trackingNumber.textContent =
    (typeof data.tracking_number === "string" && data.tracking_number)
      ? data.tracking_number
      : (pairs.length ? pairs.join("") : "— (not reported)");

  const v = (data.validation && typeof data.validation === "object")
    ? data.validation : {};
  els.validation.textContent = "";
  els.validation.appendChild(badge("Length check", v.length_ok));
  els.validation.appendChild(badge("Check pair", v.check_ok));
  els.validation.appendChild(badge("Accepted", v.accepted));

  els.processing.textContent =
    (typeof data.processing_ms === "number")
      ? "Backend processing time: " + Math.round(data.processing_ms) + " ms"
      : "";

  els.pairs.textContent = "";
  els.pairsEmpty.hidden = pairs.length > 0;
  pairs.forEach((pair, i) => {
    const card = document.createElement("div");
    card.className = "pair";

    const idx = document.createElement("div");
    idx.className = "pair-index";
    idx.textContent = "Pair " + (i + 1);
    card.appendChild(idx);

    const val = document.createElement("div");
    val.className = "pair-value";
    val.textContent = pair;
    card.appendChild(val);

    const conf = confidences[i];
    if (typeof conf === "number" && isFinite(conf)) {
      const pct = Math.max(0, Math.min(1, conf)) * 100;
      const track = document.createElement("div");
      track.className = "conf-track";
      track.setAttribute("role", "img");
      track.setAttribute("aria-label",
        "Confidence for pair " + pair + ": " + pct.toFixed(1) + "%");
      const fill = document.createElement("div");
      fill.className = "conf-fill" + (pct < 60 ? " low" : "");
      fill.style.width = pct.toFixed(1) + "%";
      track.appendChild(fill);
      card.appendChild(track);

      const text = document.createElement("div");
      text.className = "conf-text";
      text.textContent = pct.toFixed(1) + "% confidence";
      card.appendChild(text);
    } else {
      const text = document.createElement("div");
      text.className = "conf-text";
      text.textContent = "confidence not reported";
      card.appendChild(text);
    }
    els.pairs.appendChild(card);
  });

  if (typeof data.detected_region === "string" &&
      data.detected_region.startsWith("data:image/")) {
    els.detectedRegion.src = data.detected_region;
    els.regionBlock.hidden = false;
  } else {
    els.detectedRegion.removeAttribute("src");
    els.regionBlock.hidden = true;
  }

  const segments = Array.isArray(data.segments)
    ? data.segments.filter(
        (s) => typeof s === "string" && s.startsWith("data:image/"))
    : [];
  els.segments.textContent = "";
  segments.forEach((src, i) => {
    const fig = document.createElement("figure");
    const img = document.createElement("img");
    img.src = src;
    img.alt = "Segmented glyph " + (i + 1) +
              (pairs[i] ? " (read as pair " + pairs[i] + ")" : "");
    const cap = document.createElement("figcaption");
    cap.textContent = pairs[i] ? pairs[i] : "#" + (i + 1);
    fig.appendChild(img);
    fig.appendChild(cap);
    els.segments.appendChild(fig);
  });
  els.segmentsBlock.hidden = segments.length === 0;

  els.rawJson.textContent = JSON.stringify(data, null, 2);
  els.resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ---- copy / download ---- */

function resultAsText(data) {
  const pairs = Array.isArray(data.pairs) ? data.pairs.map(String) : [];
  const confidences = Array.isArray(data.confidences)
    ? data.confidences : [];
  const v = data.validation || {};
  const lines = [
    "Gole tracking-number result",
    "Source image: " + (currentName || "(unknown)"),
    "Tracking number: " + (data.tracking_number || pairs.join("") || "(not reported)"),
    "Pairs: " + (pairs.join(" ") || "(none reported)"),
    "Confidences: " + (confidences.length
      ? confidences.map((c) =>
          typeof c === "number" ? (c * 100).toFixed(1) + "%" : "?").join(" ")
      : "(not reported)"),
    "Validation: length_ok=" + v.length_ok +
      ", check_ok=" + v.check_ok + ", accepted=" + v.accepted,
  ];
  if (typeof data.processing_ms === "number") {
    lines.push("Processing time: " + Math.round(data.processing_ms) + " ms");
  }
  lines.push("", "Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in");
  return lines.join("\n");
}

els.copyBtn.addEventListener("click", async () => {
  if (!lastResult) return;
  const text = resultAsText(lastResult);
  try {
    await navigator.clipboard.writeText(text);
    setStatus("Result copied to clipboard.", false);
  } catch (_) {
    // Clipboard API may be unavailable (e.g. plain http on some browsers).
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
    ta.remove();
    setStatus(ok ? "Result copied to clipboard."
                 : "Copy failed — use Download instead.", false);
  }
});

function download(filename, content, type) {
  const blob = new Blob([content], { type: type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

els.downloadJsonBtn.addEventListener("click", () => {
  if (!lastResult) return;
  download("gole-result.json", JSON.stringify(lastResult, null, 2),
           "application/json");
});
els.downloadTxtBtn.addEventListener("click", () => {
  if (!lastResult) return;
  download("gole-result.txt", resultAsText(lastResult), "text/plain");
});
