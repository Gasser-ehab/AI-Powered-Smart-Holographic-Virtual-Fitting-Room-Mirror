// Smart-mirror page: chat + voice input + 3D hologram avatar + photo try-on, all driven by the same NLU and
// dialogue manager as the text chat. Consent is asked before the microphone or a photo is used; audio and photos
// stay in memory (this tab and the local server) and are never saved.
import { createAvatar, slotOf } from "./avatar.js";

const $ = (id) => document.getElementById(id);
const sid = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random())).replace(/[^a-zA-Z0-9]/g, "").slice(0, 24);
const avatar = createAvatar($("avatar"));
const ORD = ["first", "second", "third", "fourth", "fifth"];
const CLOTHING = new Set(["top", "outer", "bottom", "full"]);
let busy = false, voiceConsent = false, photoConsent = false, photoBlob = null, photoUrl = null, pendingPhoto = null;
let tryonReady = false, tryonRunning = false, tryonQueued = null;

// ------------------------------------------------------------------ chat log
function add(cls, text, meta, cards) {
  const d = document.createElement("div"); d.className = "msg " + cls;
  const s = document.createElement("span"); s.textContent = text; d.appendChild(s);
  if (meta) { const m = document.createElement("div"); m.className = "meta"; m.textContent = meta; d.appendChild(m); }
  if (cards && cards.items.length) {
    const c = document.createElement("div"); c.className = "cards";
    cards.items.forEach((it, i) => {
      const k = document.createElement("div"); k.className = "card"; k.title = describe(it);
      k.innerHTML = `<img alt="" src="/garment/${it.id}.png"><div></div>`;
      k.lastChild.textContent = `${i + 1}. ${it.color} ${it.category} · ${Math.round(it.price)}`;
      if (cards.clickable) k.onclick = () => sendText(`try the ${ORD[i]} one`); else k.style.cursor = "default";
      c.appendChild(k);
    });
    d.appendChild(c);
  }
  $("log").appendChild(d); $("log").scrollTop = $("log").scrollHeight;
  return d;
}
const describe = (it) => `${it.color} ${it.style} ${it.material} ${it.category} (${Math.round(it.price)} EGP)`;
function fmtValue(v, text) {
  if (v === null || v === undefined) return text;
  if (typeof v === "object") return "amount" in v ? `${v.amount} ${v.currency ?? ""}`.trim() : JSON.stringify(v);
  return String(v);
}
async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return r.json();
}
function showItem(items, note) {
  const list = [].concat(items), it = list[0];
  $("labelImg").src = `/garment/${it.id}.png`; $("labelImg").style.display = "";
  $("labelTitle").textContent = list.map(describe).join(" + ");
  $("labelNote").textContent = note;
}

// ------------------------------------------------------------------ one dialogue turn
async function sendText(text, voice) {
  if (busy || !text) return;
  busy = true; $("send").disabled = true; $("send").textContent = "…";
  add("user", (voice ? "🎤 " : "") + text, voice ? `voice · ${voice.duration_s}s audio · transcribed in ${(voice.processing_ms / 1000).toFixed(1)}s` : null);
  try {
    const r = await post("/dialogue/turn", { text, session_id: sid });
    const slots = r.nlu.slots.map((s) => `${s.label}=${fmtValue(s.value, s.text)}`).join(", ");
    const k = r.action.kind;
    const cards = ["SEARCH", "FILTER", "RECOMMEND", "COMPARE"].includes(k) || (k === "TRY_ON" && r.items.length > 1)
      ? { items: r.items, clickable: k === "SEARCH" || k === "FILTER" } : null;
    add("bot", r.reply, `intent ${r.nlu.intent} (${r.nlu.confidence.toFixed(2)})${slots ? " · " + slots : ""} · action ${k}`, cards);
    react(r);
  } catch (err) {
    add("bot", "Sorry, something went wrong. Please try again.");
  } finally {
    busy = false; $("send").disabled = false; $("send").textContent = "Send"; $("t").focus();
  }
}

function react(r) {
  const k = r.action.kind, it = r.items[0];
  if ((k === "TRY_ON" || k === "MODIFY" || k === "SELECT") && it) {
    const items = k === "TRY_ON" ? r.items : [it]; // "try on black jeans and a white shirt" -> both
    items.forEach((x) => avatar.wear(x));
    showItem(items, k === "SELECT" ? "Selected. Say \"try it on\" to see it." : "Virtual preview only. It does not show your size or fit.");
    if (k !== "SELECT") photoTryOn(items);
  } else if (k === "RECOMMEND" && r.items.length) {
    if (r.active_item) avatar.wear(r.active_item);
    // One suggestion per body slot (two bottoms would just replace each other); the rest stay as cards.
    const used = new Set(r.active_item ? [avatar.slotOf(r.active_item.category)] : []);
    r.items.forEach((x) => { const s = avatar.slotOf(x.category); if (s && !used.has(s)) { used.add(s); avatar.wear(x); } });
    showItem(r.active_item || it, "Suggested outfit shown on the hologram.");
  }
}

$("f").addEventListener("submit", (e) => { e.preventDefault(); const t = $("t"); const v = t.value.trim(); t.value = ""; sendText(v); });
$("undo").onclick = async () => {
  const r = await post("/dialogue/undo", { session_id: sid });
  add("bot", r.reply);
  avatar.reset();
  const id = r.state && r.state.active_item;
  if (id) { const it = await (await fetch(`/catalog/${id}`)).json(); avatar.wear(it); showItem(it, "Back to the previous item."); }
};
$("reset").onclick = async () => {
  await post("/dialogue/reset", { session_id: sid });
  $("log").innerHTML = ""; avatar.reset(); $("photoResult").style.display = "none";
  $("labelImg").style.display = "none"; $("labelTitle").textContent = "Nothing selected yet";
  $("labelNote").textContent = "Say or type what you are looking for."; greet();
};

// ------------------------------------------------------------------ voice input
let rec = null;
$("mic").onclick = () => {
  if (rec) { rec.stop(); return; }
  if (!voiceConsent) { $("consentVoice").showModal(); return; }
  startRecording();
};
$("voiceYes").onclick = () => { voiceConsent = true; $("consentVoice").close(); startRecording(); };
$("voiceNo").onclick = () => $("consentVoice").close();

async function startRecording() {
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
  catch { add("bot", "I could not open the microphone. You can type instead."); return; }
  const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus") ? "audio/webm;codecs=opus" : "";
  const chunks = [];
  rec = new MediaRecorder(stream, mime ? { mimeType: mime } : {});
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  rec.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    const type = rec.mimeType; rec = null; $("mic").classList.remove("rec");
    await transcribe(new Blob(chunks, { type }));
  };
  rec.start(); $("mic").classList.add("rec");
  // Stop automatically after a pause (1.3 s of silence once speech was heard) or after 10 s.
  const ctx = new AudioContext(), an = ctx.createAnalyser(); an.fftSize = 2048;
  ctx.createMediaStreamSource(stream).connect(an);
  const buf = new Float32Array(an.fftSize); const t0 = performance.now(); let heard = false, quiet = t0;
  const tick = () => {
    if (!rec || rec.state !== "recording") { ctx.close(); return; }
    an.getFloatTimeDomainData(buf);
    let e = 0; for (const v of buf) e += v * v;
    const now = performance.now();
    if (Math.sqrt(e / buf.length) > 0.02) { heard = true; quiet = now; }
    if ((heard && now - quiet > 1300) || now - t0 > 10000) { rec.stop(); ctx.close(); return; }
    requestAnimationFrame(tick);
  };
  tick();
}

async function transcribe(blob) {
  const fd = new FormData(); fd.append("audio", blob, "voice.webm"); fd.append("consent", "true");
  const note = add("bot", "Listening done, transcribing…");
  try {
    const r = await fetch("/speech/transcribe", { method: "POST", body: fd });
    const j = await r.json();
    note.remove();
    if (!r.ok) { add("bot", `Voice input failed: ${j.detail || r.status}. You can type instead.`); return; }
    if (!j.text) { add("bot", "I didn't catch that. Please try again, or type your request."); return; }
    sendText(j.text, j);
  } catch { note.remove(); add("bot", "Voice input failed. You can type instead."); }
}

// ------------------------------------------------------------------ photo try-on
$("photoBtn").onclick = () => { pendingPhoto = "file"; photoConsent ? $("photoFile").click() : $("consentPhoto").showModal(); };
$("cameraBtn").onclick = async () => {
  if (!(await hasCamera())) { add("bot", cameraHelp("NotFoundError")); return; } // no point asking for consent
  pendingPhoto = "camera"; photoConsent ? openCamera() : $("consentPhoto").showModal();
};
$("photoYes").onclick = () => { photoConsent = true; $("consentPhoto").close(); pendingPhoto === "camera" ? openCamera() : $("photoFile").click(); };
$("photoNo").onclick = () => $("consentPhoto").close();
$("photoFile").onchange = async (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) setPhoto(await shrink(f)); };
$("photoClear").onclick = () => setPhoto(null);
$("closeResult").onclick = () => ($("photoResult").style.display = "none");

async function shrink(fileOrBlob) { // at most 1280 px tall, JPEG: smaller uploads, same result (the model uses 1024)
  const bmp = await createImageBitmap(fileOrBlob, { imageOrientation: "from-image" });
  const s = Math.min(1, 1280 / bmp.height), c = document.createElement("canvas");
  c.width = Math.round(bmp.width * s); c.height = Math.round(bmp.height * s);
  c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
  return new Promise((res) => c.toBlob(res, "image/jpeg", 0.92));
}
function setPhoto(blob) {
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoBlob = blob; photoUrl = blob ? URL.createObjectURL(blob) : null;
  $("photoThumb").src = photoUrl || ""; $("photoThumb").style.display = blob ? "" : "none";
  $("photoClear").style.display = blob ? "" : "none";
  $("photoBtn").textContent = blob ? "Change photo" : "Add my photo for try-on";
  if (!blob) $("photoResult").style.display = "none";
  else add("bot", tryonReady ? "Photo added. Each try-on will also be drawn on your photo (about 20–60 s on the GPU)."
    : "Photo added, but the GPU try-on service is not ready, so items are shown on the hologram only.");
}
let camStream = null;
async function hasCamera() {
  if (!navigator.mediaDevices?.getUserMedia) return false;
  try { return (await navigator.mediaDevices.enumerateDevices()).some((d) => d.kind === "videoinput"); }
  catch { return true; } // cannot tell: let getUserMedia report the reason
}
function cameraHelp(name) { // say why, so the user can fix it (the browser only gives an error name)
  const why = {
    NotFoundError: "No camera was found. The browser sees no camera on this computer: check that the camera is " +
      "switched on (some laptops have a camera key or privacy switch) and that it works in the Windows Camera app.",
    OverconstrainedError: "The camera does not support the requested picture size.",
    NotAllowedError: "Camera access is blocked. Allow the camera for this page (browser address bar) and in " +
      "Windows Settings > Privacy & security > Camera, then try again.",
    NotReadableError: "The camera could not start: another app (Teams, Zoom, the Camera app, ...) may be using it. " +
      "Close that app and try again.",
  }[name] || `The camera could not be opened (${name}).`;
  return `${why} You can upload a photo instead.`;
}
async function openCamera() {
  try { camStream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 }, height: { ideal: 1280 } } }); }
  catch (e) { add("bot", cameraHelp(e.name)); return; }
  $("video").srcObject = camStream; $("cameraDlg").showModal();
}
function closeCamera() { if (camStream) camStream.getTracks().forEach((t) => t.stop()); camStream = null; $("cameraDlg").close(); }
$("camClose").onclick = closeCamera;
$("snap").onclick = async () => {
  const v = $("video"), c = document.createElement("canvas"); c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  const blob = await new Promise((res) => c.toBlob(res, "image/jpeg", 0.92));
  closeCamera(); setPhoto(await shrink(blob));
};

async function photoTryOn(items) {
  items = [].concat(items);
  if (!photoBlob || !photoConsent) return;
  const wearable = items.filter((it) => CLOTHING.has(slotOf(it.category)));
  if (!wearable.length) {
    resultNote(`Photo try-on covers clothing only; the ${items.map((i) => i.category).join(" and ")} ${items.length > 1 ? "are" : "is"} shown on the hologram.`);
    return;
  }
  if (!tryonReady) { resultNote("The GPU try-on service is not ready; showing the hologram only."); return; }
  if (tryonRunning) { tryonQueued = items; return; } // keep only the latest request
  tryonRunning = true;
  $("photoResult").style.display = "block"; $("resultImg").style.opacity = 0.35;
  try {
    // Several garments: draw them one after another, each on the previous result (about 35 s each).
    let input = photoBlob, total = 0, notice = "";
    for (const [n, item] of wearable.entries()) {
      $("resultNote").textContent = `Drawing the ${item.color} ${item.category} on your photo` +
        (wearable.length > 1 ? ` (${n + 1} of ${wearable.length})…` : "…");
      const fd = new FormData(); fd.append("item_id", item.id); fd.append("consent", "true"); fd.append("photo", input, "photo.jpg");
      const r = await fetch("/tryon", { method: "POST", body: fd });
      const j = await r.json();
      if (!r.ok) throw new Error(j.detail || r.status);
      $("resultImg").src = j.image; total += j.processing_ms; notice = j.notice;
      if (n < wearable.length - 1) input = await (await fetch(j.image)).blob();
    }
    $("resultImg").style.opacity = 1;
    $("resultNote").textContent = `${wearable.map(describe).join(" + ")} · ${(total / 1000).toFixed(0)} s on the GPU. ${notice}`;
  } catch (e) {
    $("resultNote").textContent = `Photo try-on failed: ${e.message}`; $("resultImg").style.opacity = 1;
  } finally {
    tryonRunning = false;
    if (tryonQueued) { const next = tryonQueued; tryonQueued = null; photoTryOn(next); }
  }
}
function resultNote(text) { $("photoResult").style.display = "block"; $("resultNote").textContent = text; }

// ------------------------------------------------------------------ status chips
function chip(id, text, cls) { const c = $(id); c.textContent = text; c.className = "chip " + (cls || ""); }
async function refreshStatus() {
  try {
    const h = await (await fetch("/health")).json();
    chip("chipNlu", `NLU: ${h.model}`, "ok");
    chip("chipVoice", h.speech ? "Voice: ready (local)" : "Voice: not installed", h.speech ? "ok" : "warn");
    if (!h.speech) $("mic").disabled = true;
  } catch { chip("chipNlu", "NLU: offline", "warn"); }
  try {
    const s = await (await fetch("/tryon/status")).json();
    tryonReady = !!s.ready;
    chip("chipTry", s.ready ? `Photo try-on: ready (${s.device || "GPU"})` : s.available ? "Photo try-on: loading…" : "Photo try-on: offline",
      s.ready ? "ok" : "warn");
  } catch { tryonReady = false; chip("chipTry", "Photo try-on: offline", "warn"); }
}
refreshStatus(); setInterval(refreshStatus, 15000);

function greet() {
  add("bot", "Hi! Ask me for clothes by voice (🎤) or by typing, then say things like 'try the second one', 'in red', " +
    "'something cheaper' or 'what goes with it?'. Add your photo to see clothes on yourself.");
}
greet();
