// Smart-mirror page: chat + voice input + 3D hologram avatar + photo try-on, all driven by the same NLU and
// dialogue manager as the text chat. Consent is asked before the microphone or a photo is used; audio and photos
// stay in memory (this tab and the local server) and are never saved.
import { createAvatar, slotOf } from "./avatar.js";
import { createListener } from "./listen.js";

const $ = (id) => document.getElementById(id);
const sid = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random())).replace(/[^a-zA-Z0-9]/g, "").slice(0, 24);
const avatar = createAvatar($("avatar"));
const ORD = ["first", "second", "third", "fourth", "fifth"];
const CLOTHING = new Set(["top", "outer", "bottom", "full"]);
let busy = false, voiceConsent = false, photoConsent = false, cameraConsent = false, photoBlob = null, photoUrl = null;
let tryonReady = false;
let turnNo = 0; const turnLog = []; // dialogue turns, so Undo can also take back a try-on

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
const describe = (it) => `${it.color} ${it.style} ${it.material} ${it.pattern && it.pattern !== 'plain' ? it.pattern + ' ' : ''}${it.category} (${Math.round(it.price)} EGP)`;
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
    turnLog.push(++turnNo);
    react(r, turnNo);
  } catch (err) {
    add("bot", "Sorry, something went wrong. Please try again.");
  } finally {
    busy = false; $("send").disabled = false; $("send").textContent = "Send"; $("t").focus();
  }
}

function react(r, turn) {
  const k = r.action.kind, it = r.items[0];
  if ((k === "TRY_ON" || k === "MODIFY" || k === "SELECT") && it) {
    const items = k === "TRY_ON" ? r.items : [it]; // "try on black jeans and a white shirt" -> both
    items.forEach((x) => avatar.wear(x));
    showItem(items, k === "SELECT" ? "Selected. Say \"try it on\" to see it." : "Virtual preview only. It does not show your size or fit.");
    if (k !== "SELECT") photoTryOn(items, turn);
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
  const turn = turnLog.pop();
  await fitChain; // a try-on still drawing finishes first, then is taken back
  if (turn && fit.history.length && fit.history[fit.history.length - 1].turn === turn) {
    Object.assign(fit, fit.history.pop()); showFit(); fitButtons();
  }
  avatar.reset(); fit.worn.forEach((w) => avatar.wear(w));
  const id = r.state && r.state.active_item;
  if (id) { const it = await (await fetch(`/catalog/${id}`)).json(); avatar.wear(it); showItem(it, "Back to the previous item."); }
};
$("reset").onclick = async () => {
  await post("/dialogue/reset", { session_id: sid });
  $("log").innerHTML = ""; avatar.reset(); clearFit(); turnLog.length = 0;
  $("labelImg").style.display = "none"; $("labelTitle").textContent = "Nothing selected yet";
  $("labelNote").textContent = "Say or type what you are looking for."; greet();
};

// ------------------------------------------------------------------ hands-free voice
// After consent the mirror keeps listening; each spoken command is cut out (listen.js), transcribed on this
// computer and sent through the same dialogue path as typed text. Clips are never stored.
let listener = null;
$("mic").onclick = () => {
  if (listener) { stopListening(); return; }
  if (!voiceConsent) { $("consentVoice").showModal(); return; }
  startListening();
};
$("voiceYes").onclick = () => { voiceConsent = true; $("consentVoice").close(); startListening(); };
$("voiceNo").onclick = () => $("consentVoice").close();

async function startListening() {
  try { listener = await createListener({ onUtterance: handleUtterance, onState: micState }); }
  catch (e) { listener = null; add("bot", `I could not open the microphone (${e.name || e}). You can type instead.`); return; }
  micState("listening");
}
function stopListening() { if (listener) listener.stop(); listener = null; micState("off"); }
function micState(state) {
  const m = $("mic");
  m.classList.toggle("on", state === "listening"); m.classList.toggle("rec", state === "hearing");
  m.classList.toggle("think", state === "thinking");
  const text = { off: "Voice: ready (local)", listening: "Voice: listening…", hearing: "Voice: hearing you…",
    thinking: "Voice: understanding…", missed: "Voice: didn't catch that" }[state];
  if (text) chip("chipVoice", text, state === "off" ? "ok" : "");
}
async function handleUtterance(wav) {
  if (!listener) return;
  listener.pause(true); micState("thinking");
  try {
    const fd = new FormData(); fd.append("audio", wav, "voice.wav"); fd.append("consent", "true");
    const r = await fetch("/speech/transcribe", { method: "POST", body: fd });
    const j = await r.json();
    if (!r.ok) add("bot", `Voice input failed: ${j.detail || r.status}. You can type instead.`);
    else if (j.likely_noise || !j.text) { micState("missed"); await new Promise((res) => setTimeout(res, 1200)); }
    else await sendText(j.text, j);
  } catch { add("bot", "Voice input failed. You can type instead."); }
  finally { if (listener) { listener.pause(false); micState("listening"); } }
}

// ------------------------------------------------------------------ photo try-on
$("photoBtn").onclick = () => { photoConsent ? $("photoFile").click() : $("consentPhoto").showModal(); };
$("photoYes").onclick = () => { photoConsent = true; $("consentPhoto").close(); $("photoFile").click(); };
$("photoNo").onclick = () => $("consentPhoto").close();
$("photoFile").onchange = async (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) setPhoto(await shrink(f)); };
$("photoClear").onclick = () => setPhoto(null);
$("closeResult").onclick = () => ($("photoResult").style.display = "none"); // back to the live view

async function shrink(fileOrBlob) { // at most 1280 px tall, JPEG: smaller uploads, same result (the model uses 1024)
  const bmp = await createImageBitmap(fileOrBlob, { imageOrientation: "from-image" });
  const s = Math.min(1, 1280 / bmp.height), c = document.createElement("canvas");
  c.width = Math.round(bmp.width * s); c.height = Math.round(bmp.height * s);
  c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
  return new Promise((res) => c.toBlob(res, "image/jpeg", 0.92));
}
function setPhoto(blob) {
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoBlob = blob; photoUrl = blob ? URL.createObjectURL(blob) : null; clearFit(); // a new photo: a new outfit
  $("photoThumb").src = photoUrl || ""; $("photoThumb").style.display = blob ? "" : "none";
  $("photoClear").style.display = blob ? "" : "none";
  $("photoBtn").textContent = blob ? "Change photo" : "Add my photo for try-on";
  if (!blob) $("photoResult").style.display = "none";
  else add("bot", tryonReady ? "Photo added. Each try-on will also be drawn on your photo (about 25 s per garment on the GPU)."
    : "Photo added, but the GPU try-on service is not ready, so items are shown on the hologram only.");
}
// ------------------------------------------------------------------ mirror camera (the phone in the mirror)
// The phone streams frames to the local server (phone.html); this page shows the newest one live, mirror-image,
// and uses the newest one as the photo when the person tries something on. This computer's own camera is an
// alternative source. Nothing is stored; turning the camera off clears the last frame on the server too.
const cam = { on: false, source: null, seq: 0, last: null, lastAt: 0, url: null, stream: null };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function hasCamera() {
  if (!navigator.mediaDevices?.getUserMedia) return false;
  try { return (await navigator.mediaDevices.enumerateDevices()).some((d) => d.kind === "videoinput"); }
  catch { return true; } // cannot tell: let getUserMedia report the reason
}
function cameraHelp(name) { // say why, so the user can fix it (the browser only gives an error name)
  const why = {
    NotFoundError: "No camera was found on this computer: check that it is switched on (some laptops have a camera " +
      "key or privacy switch) and that it works in the Windows Camera app. You can connect the mirror's phone instead.",
    OverconstrainedError: "The camera does not support the requested picture size.",
    NotAllowedError: "Camera access is blocked. Allow the camera for this page (browser address bar) and in " +
      "Windows Settings > Privacy & security > Camera, then try again.",
    NotReadableError: "The camera could not start: another app (Teams, Zoom, the Camera app, ...) may be using it. " +
      "Close that app and try again.",
  }[name] || `The camera could not be opened (${name}).`;
  return why;
}
$("cameraBtn").onclick = () => { if (cam.on) cameraOff(); else if (cameraConsent) cameraOn(); else $("consentCamera").showModal(); };
$("camYes").onclick = () => { cameraConsent = true; $("consentCamera").close(); cameraOn(); };
$("camNo").onclick = () => $("consentCamera").close();
$("phoneClose").onclick = () => $("phoneDlg").close();
$("useLocal").onclick = useLocalCamera;

async function cameraOn() {
  cam.on = true; $("cameraBtn").textContent = "Camera off";
  try { await post("/camera/enable", { on: true }); } catch { /* the phone link is optional */ }
  liveLoop();
  let link = {};
  try { link = await (await fetch("/camera/link")).json(); } catch { /* server without the phone link */ }
  if (!cam.source && !link.phone_connected) {
    $("qr").innerHTML = link.qr_svg || "";
    $("phoneUrl").textContent = link.url || link.hint || "The phone link is not running.";
    $("useLocal").style.display = (await hasCamera()) ? "" : "none";
    $("phoneDlg").showModal();
  }
  setLive();
}
function cameraOff() {
  cam.on = false; $("cameraBtn").textContent = "Mirror camera";
  post("/camera/enable", { on: false }).catch(() => {});
  if (cam.stream) cam.stream.getTracks().forEach((t) => t.stop());
  cam.stream = null; cam.source = null; cam.last = null;
  if (cam.url) URL.revokeObjectURL(cam.url); cam.url = null; $("live").removeAttribute("src");
  if (fit.mirrored) clearFit(); // the person left: their pictures go too
  setLive();
}
async function useLocalCamera() {
  try { cam.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 }, height: { ideal: 1280 } } }); }
  catch (e) { $("phoneWait").textContent = cameraHelp(e.name); return; }
  $("liveVideo").srcObject = cam.stream; cam.source = "local"; $("phoneDlg").close(); setLive();
}
async function liveLoop() { // newest phone frame, as fast as they arrive (the request is also the page's heartbeat)
  while (cam.on) {
    if (cam.source === "local") { await sleep(1000); continue; }
    try {
      const r = await fetch(`/camera/frame?after=${cam.seq}`, { cache: "no-store" });
      if (r.status === 200) {
        cam.seq = +r.headers.get("X-Frame-Seq"); cam.last = await r.blob(); cam.lastAt = performance.now();
        const url = URL.createObjectURL(cam.last), old = cam.url; cam.url = url; $("live").src = url;
        if (old) setTimeout(() => URL.revokeObjectURL(old), 1000);
        if (cam.source !== "phone") { cam.source = "phone"; if ($("phoneDlg").open) $("phoneDlg").close(); setLive(); }
      } else await sleep(r.status === 204 ? 60 : 1000);
    } catch { await sleep(1000); }
  }
}
setInterval(() => { // the phone stopped sending (closed, asleep, out of Wi-Fi): fall back to the hologram
  if (cam.source === "phone" && performance.now() - cam.lastAt > 4000) { cam.source = null; setLive(); }
}, 1000);
function setLive() {
  const st = $("stage");
  st.classList.toggle("live", cam.on && !!cam.source);
  st.classList.toggle("live-phone", cam.on && cam.source === "phone");
  st.classList.toggle("live-local", cam.on && cam.source === "local");
  chip("chipCam", !cam.on ? "Camera: off" : cam.source === "phone" ? "Camera: phone (live)" :
    cam.source === "local" ? "Camera: this computer (live)" : "Camera: waiting for the phone", cam.on && cam.source ? "ok" : cam.on ? "warn" : "");
  fitButtons();
}
async function snapshot() { // the picture used for try-on: the person as they are right now
  if (!cam.on || !cameraConsent) return null;
  let blob = null;
  if (cam.source === "phone" && cam.last && performance.now() - cam.lastAt < 3000) blob = cam.last;
  if (cam.source === "local" && cam.stream) {
    const v = $("liveVideo"), c = document.createElement("canvas"); c.width = v.videoWidth; c.height = v.videoHeight;
    c.getContext("2d").drawImage(v, 0, 0);
    blob = await new Promise((res) => c.toBlob(res, "image/jpeg", 0.92));
  }
  if (blob) { const f = $("flash"); f.classList.remove("on"); void f.offsetWidth; f.classList.add("on"); }
  return blob;
}

// ------------------------------------------------------------------ photo try-on: one outfit, built up garment by garment
// The first try-on takes the picture; every later garment is drawn on the previous result, so "a red shirt" and then
// "black trousers" ends with both on. A garment for a slot that is taken replaces it (a dress replaces top and
// bottom; a top or bottom after a dress redraws the outfit on the original picture, since half a dress cannot be
// taken off). "New picture" draws the whole outfit again on a fresh picture; "Start over", Reset, a new photo or
// turning the camera off start a new outfit. Pictures stay in this page's memory only.
const fit = { base: null, result: null, mirrored: false, worn: [], history: [] };
const CLEARS = { full: ["full", "top", "bottom", "outer"], top: ["top", "full"], bottom: ["bottom", "full"], outer: ["outer"] };
let fitChain = Promise.resolve();
function clearFit() {
  fit.base = fit.result = null; fit.worn = []; fit.history = []; fit.mirrored = false;
  $("photoResult").style.display = "none"; fitButtons();
}
function fitButtons() {
  $("retake").style.display = fit.worn.length && cam.on && cam.source ? "" : "none";
  $("startOver").style.display = fit.worn.length ? "" : "none";
}
function photoTryOn(items, turn) {
  items = [].concat(items);
  if (!(cam.on && cam.source) && !(photoBlob && photoConsent)) return;
  const wearable = items.filter((it) => CLOTHING.has(slotOf(it.category)));
  if (!wearable.length) {
    resultNote(`Photo try-on covers clothing only; the ${items.map((i) => i.category).join(" and ")} ${items.length > 1 ? "are" : "is"} shown on the hologram.`);
    return;
  }
  if (!tryonReady) { resultNote("The GPU try-on service is not ready; showing the hologram only."); return; }
  // One after another: each request builds on the outfit the previous one left.
  fitChain = fitChain.then(() => drawOutfit(wearable, false, turn)).catch(() => {});
}
async function drawOutfit(newItems, fresh, turn) {
  let worn = fit.worn.slice(), rebuild = fresh || !fit.result;
  for (const it of newItems) {
    const slot = slotOf(it.category), gone = worn.filter((w) => CLEARS[slot].includes(slotOf(w.category)));
    if (slot !== "full" && gone.some((w) => slotOf(w.category) === "full")) rebuild = true;
    worn = worn.filter((w) => !gone.includes(w) && w.id !== it.id).concat(it);
  }
  let base = fit.base, mirrored = fit.mirrored;
  if (fresh || !fit.base) { // a new picture: the live camera wins over an uploaded photo (the person is standing there)
    if (cam.on && cam.source) showStatus("📸 Taking your picture…", 0);
    const live = await snapshot();
    base = live || (photoConsent ? photoBlob : null); mirrored = !!live;
    if (!base) { resultNote("The mirror camera has no picture yet; showing the hologram only."); return; }
  }
  const todo = rebuild ? worn : newItems, kept = rebuild ? [] : fit.worn.filter((w) => worn.includes(w));
  let input = rebuild ? base : fit.result;
  $("resultImg").classList.toggle("mirrored", mirrored); // match the mirror-image live view
  $("resultImg").src = URL.createObjectURL(input);
  $("photoResult").style.display = "block"; $("photoResult").classList.add("drawing");
  try {
    let total = 0, notice = "";
    for (const [n, item] of todo.entries()) {
      const label = `Putting on the ${item.color} ${item.category}` +
        (kept.length ? ` (keeping the ${kept.map((w) => `${w.color} ${w.category}`).join(" and ")})` : "") +
        (todo.length > 1 ? ` · ${n + 1} of ${todo.length}` : "");
      const stop = watchProgress(label, n, todo.length);
      const fd = new FormData(); fd.append("item_id", item.id); fd.append("consent", "true"); fd.append("photo", input, "photo.jpg");
      const r = await fetch("/tryon", { method: "POST", body: fd }).finally(stop);
      const j = await r.json();
      if (!r.ok) throw new Error(j.detail || r.status);
      $("resultImg").src = j.image; total += j.processing_ms; notice = j.notice;
      input = await (await fetch(j.image)).blob();
    }
    fit.history.push({ turn, base: fit.base, result: fit.result, mirrored: fit.mirrored, worn: fit.worn });
    Object.assign(fit, { base, result: input, mirrored, worn });
    showStatus(`✅ Wearing: ${worn.map(describe).join(" + ")} · ${(total / 1000).toFixed(0)} s on the GPU. ${notice}`, null);
  } catch (e) {
    showStatus(`Photo try-on failed: ${e.message}`, null);
    if (fit.result) $("resultImg").src = URL.createObjectURL(fit.result);
  } finally { $("photoResult").classList.remove("drawing"); fitButtons(); }
}
// Status while the GPU draws: the stage and denoising step come from the try-on service (polled), the time left
// is estimated from the steps done so far. frac = share of the whole outfit done (null hides the bar).
function showStatus(text, frac) {
  $("resultNote").textContent = text;
  const bar = $("fitBar");
  bar.style.display = frac === null ? "none" : "";
  if (frac !== null) bar.firstElementChild.style.width = `${Math.round(Math.min(1, frac) * 100)}%`;
}
function watchProgress(label, n, count) {
  let on = true;
  showStatus(`👕 ${label}…`, n / count);
  (async () => {
    while (on) {
      try {
        const p = await (await fetch("/tryon/progress", { cache: "no-store" })).json();
        if (!on) break;
        let part = 0, text = `👕 ${label}…`;
        if (p.stage === "outline") { part = 0.04; text = `👕 ${label} · finding your outline…`; }
        else if (p.stage === "drawing" && p.total) {
          part = 0.05 + 0.9 * p.step / p.total;
          const left = p.step >= 2 ? Math.max(1, Math.round(p.drawing_s / p.step * (p.total - p.step) + 1)) : null;
          text = p.step ? `👕 ${label} · step ${p.step} of ${p.total}` + (left ? ` · about ${left} s left` : "")
            : `👕 ${label} · starting to draw…`;
        } else if (p.stage === "checking") { part = 0.97; text = `👕 ${label} · checking the picture…`; }
        showStatus(text, (n + part) / count);
      } catch { /* keep the last status */ }
      await sleep(400);
    }
  })();
  return () => { on = false; };
}
function showFit() { // after undo: the outfit as it was
  if (!fit.result) { $("photoResult").style.display = "none"; return; }
  $("resultImg").classList.toggle("mirrored", fit.mirrored); $("resultImg").src = URL.createObjectURL(fit.result);
  resultNote(`Wearing: ${fit.worn.map(describe).join(" + ")}.`);
}
$("retake").onclick = () => { fitChain = fitChain.then(() => drawOutfit([], true)).catch(() => {}); };
$("startOver").onclick = () => { clearFit(); avatar.reset(); };
function resultNote(text) { $("photoResult").style.display = "block"; $("resultNote").textContent = text; }

// ------------------------------------------------------------------ status chips
function chip(id, text, cls) { const c = $(id); c.textContent = text; c.className = "chip " + (cls || ""); }
async function refreshStatus() {
  try {
    const h = await (await fetch("/health")).json();
    chip("chipNlu", `NLU: ${h.model}`, "ok");
    if (!listener) chip("chipVoice", h.speech ? "Voice: ready (local)" : "Voice: not installed", h.speech ? "ok" : "warn");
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
