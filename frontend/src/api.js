/**
 * Typed REST/MJPEG client connecting the React UI to the untouched Python backend
 * via api_server.py.
 */

export async function fetchApiHealth() {
  const res = await fetch("/api/health");
  if (!res.ok) throw new Error("API offline");
  return res.json();
}

export async function runImageInspection(referenceFile, inspectionFile) {
  const form = new FormData();
  form.append("reference", referenceFile);
  form.append("inspection", inspectionFile);

  const res = await fetch("/api/inspect", {
    method: "POST",
    body: form,
  });
  const payload = await res.json();
  if (!res.ok || !payload.success) {
    throw new Error(payload.error || "Inspection failed.");
  }
  return payload;
}

export async function startLiveMonitoring(config) {
  const res = await fetch("/api/live/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  });
  const payload = await res.json();
  if (!res.ok || !payload.success) {
    throw new Error(payload.error || "Unable to start live camera.");
  }
  return payload;
}

export async function stopLiveMonitoring() {
  const res = await fetch("/api/live/stop", { method: "POST" });
  return res.json();
}

export async function updateLiveConfig(config) {
  const res = await fetch("/api/live/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  });
  return res.json();
}

export async function captureLiveBaseline() {
  const res = await fetch("/api/live/capture-baseline", { method: "POST" });
  const payload = await res.json();
  if (!res.ok || !payload.success) {
    throw new Error(payload.error || "Unable to capture baseline.");
  }
  return payload;
}

export async function saveLiveBaseline() {
  const res = await fetch("/api/live/save-baseline", { method: "POST" });
  const payload = await res.json();
  if (!res.ok || !payload.success) {
    throw new Error(payload.error || "Unable to save baseline.");
  }
  return payload;
}

export async function uploadLiveBaseline(file) {
  const form = new FormData();
  form.append("baseline", file);
  const res = await fetch("/api/live/upload-baseline", {
    method: "POST",
    body: form,
  });
  const payload = await res.json();
  if (!res.ok || !payload.success) {
    throw new Error(payload.error || "Unable to upload baseline.");
  }
  return payload;
}

export async function clearLiveBaseline() {
  const res = await fetch("/api/live/clear-baseline", { method: "POST" });
  return res.json();
}

export async function fetchLiveState() {
  const res = await fetch("/api/live/state");
  if (!res.ok) throw new Error("Failed to read live state");
  return res.json();
}

export function triggerTextDownload(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
