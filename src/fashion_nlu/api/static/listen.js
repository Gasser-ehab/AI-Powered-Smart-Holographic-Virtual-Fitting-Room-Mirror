// Hands-free listening for the mirror: finds spoken commands in the microphone signal and hands each one over as a
// 16 kHz mono WAV clip. Detection is a simple adaptive energy threshold (no audio leaves the page except the clips,
// which the page sends to the local server for transcription and which are never stored).
const BLOCK_PRE_ROLL_S = 0.45;   // audio kept from just before speech is detected, so the first word is not cut
const END_SILENCE_S = 0.9;       // a command ends after this much quiet
const MAX_UTTERANCE_S = 12;
const MIN_VOICED_S = 0.25;       // shorter bursts (a cough, a door) are ignored
const START_BLOCKS = 4;          // consecutive loud blocks (~85 ms) needed to start

export async function createListener({ onUtterance, onState }) {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  const ctx = new AudioContext();
  await ctx.audioWorklet.addModule("/static/pcm-capture.js");
  await ctx.resume();
  const src = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, "pcm-capture");
  const mute = ctx.createGain(); mute.gain.value = 0;
  src.connect(node); node.connect(mute); mute.connect(ctx.destination); // keeps the worklet running, silently

  const sr = ctx.sampleRate, blockS = 1024 / sr, preRoll = Math.ceil(BLOCK_PRE_ROLL_S / blockS);
  let floor = 0.004, loudRun = 0, ring = [], speech = null, paused = false, stopped = false;

  node.port.onmessage = ({ data }) => {
    if (stopped) return;
    let e = 0; for (let i = 0; i < data.length; i++) e += data[i] * data[i];
    const rms = Math.sqrt(e / data.length);
    const thr = Math.max(0.012, floor * 3.5);
    if (!speech) { // track background noise only outside speech
      floor = rms < floor ? 0.9 * floor + 0.1 * rms : floor * 1.003;
      if (paused) { ring = []; loudRun = 0; return; }
      ring.push(data); if (ring.length > preRoll) ring.shift();
      loudRun = rms > thr ? loudRun + 1 : 0;
      if (loudRun >= START_BLOCKS) {
        speech = { blocks: ring.slice(), quiet: 0, voiced: loudRun * blockS };
        ring = []; loudRun = 0; onState("hearing");
      }
      return;
    }
    speech.blocks.push(data);
    if (rms > thr * 0.7) { speech.quiet = 0; speech.voiced += blockS; } else speech.quiet += blockS;
    const dur = speech.blocks.length * blockS;
    if (speech.quiet >= END_SILENCE_S || dur >= MAX_UTTERANCE_S) {
      const s = speech; speech = null;
      if (s.voiced >= MIN_VOICED_S) onUtterance(toWav(s.blocks, sr));
      else onState("listening");
    }
  };

  return {
    pause(on) { paused = on; if (on) { speech = null; ring = []; } },
    stop() { stopped = true; stream.getTracks().forEach((t) => t.stop()); ctx.close(); },
  };
}

function toWav(blocks, sr) { // downsample to 16 kHz mono, 16-bit PCM
  const n = blocks.reduce((a, b) => a + b.length, 0), all = new Float32Array(n);
  let o = 0; for (const b of blocks) { all.set(b, o); o += b.length; }
  const ratio = sr / 16000, len = Math.floor(n / ratio), pcm = new Int16Array(len);
  for (let i = 0; i < len; i++) {
    const a = Math.floor(i * ratio), b = Math.min(n, Math.floor((i + 1) * ratio));
    let s = 0; for (let j = a; j < b; j++) s += all[j];
    const v = Math.max(-1, Math.min(1, s / Math.max(1, b - a)));
    pcm[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
  }
  const buf = new ArrayBuffer(44 + pcm.length * 2), dv = new DataView(buf);
  const str = (p, t) => { for (let i = 0; i < t.length; i++) dv.setUint8(p + i, t.charCodeAt(i)); };
  str(0, "RIFF"); dv.setUint32(4, 36 + pcm.length * 2, true); str(8, "WAVE"); str(12, "fmt ");
  dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true); dv.setUint32(24, 16000, true);
  dv.setUint32(28, 32000, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true); str(36, "data");
  dv.setUint32(40, pcm.length * 2, true);
  new Int16Array(buf, 44).set(pcm);
  return new Blob([buf], { type: "audio/wav" });
}
