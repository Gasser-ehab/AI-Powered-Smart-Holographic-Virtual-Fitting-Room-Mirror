# Demo integration layers: voice input, 3D hologram avatar, photo try-on

Status 2026-12-09. These layers wrap the context-aware NLU engine (the research contribution) so the mirror can be
demonstrated end to end. **They are built and tested for function, not evaluated.** No accuracy, WER or try-on
quality metric was measured; the timings below are single measurements on one laptop. Nothing in this document
should be read as a result of the paper.

## 1. Architecture

```
phone in the mirror (phone.html) ── https://<LAN address>:8443, /phone only ──┐ frames, only while consented
                                                                             ▼
browser on the mirror screen (mirror.html + static/mirror.js, avatar.js, listen.js)
   │  text / hands-free voice / live camera or photo (each only after consent)
   ▼
main API  http://127.0.0.1:8000  (.venv, CPU)   fashion_nlu.api.app   (both ports: one process, scripts/run_mirror.py)
   ├─ /camera/link, /camera/enable, /camera/frame ─ newest phone frame, in memory   (fashion_nlu.api.phone)
   ├─ /dialogue/turn, /undo, /reset ─── NLU (DistilBERT or rules) + dialogue manager   (unchanged research code)
   ├─ /speech/transcribe ────────────── faster-whisper base.en, CPU int8               (fashion_nlu.speech)
   ├─ /catalog/{id}, /garment/{id}.png ─ procedural garment drawing of a catalogue item (fashion_nlu.visual)
   └─ /tryon, /tryon/status ─────────── forwards photo + garment drawing ──┐
                                                                            ▼
                                      try-on service :8001 (.venv-tryon, CUDA)  fashion_nlu.tryon.server
                                         SegFormer clothes parser → mask → CatVTON (SD 1.5 inpainting) → JPEG
```

The try-on service runs in its own environment so the experiments' CPU build of torch in `.venv` is never
changed (the Stage 3–5 results stay reproducible). The main API works without it: the page then shows
"Photo try-on: unavailable", and voice, text and the hologram keep working.

## 2. Running it

```powershell
# one-time: demo packages and models (see requirements-demo.txt / requirements-tryon.txt for the GPU env)
.venv\Scripts\python -m pip install -r requirements-demo.txt
.venv\Scripts\python scripts\setup_demo_models.py --skip-tryon
# terminal 1 (optional, NVIDIA GPU): photo try-on service
$env:HF_HUB_OFFLINE = "1"; .venv-tryon\Scripts\python -m uvicorn fashion_nlu.tryon.server:app --port 8001
# terminal 2: mirror page at http://localhost:8000 (text-only chat at /text) with the phone camera link
.venv\Scripts\python scripts\run_mirror.py
#   (or, without a phone camera: .venv\Scripts\python -m uvicorn fashion_nlu.api.app:app --port 8000)
```

Connecting the phone: on the mirror, click **Mirror camera** and agree; a QR code appears. The phone must be on the
same Wi-Fi as the computer. Scan the code, accept the phone's one-time warning about the certificate (the computer
made its own; choose *Advanced → Proceed*), allow the camera, and leave the page open with the phone mounted so it
sees the person from head to knees. The first time, Windows asks whether Python may accept network connections:
allow it on *private* networks only. Guest and many university Wi-Fi networks stop devices from reaching each
other; a phone hotspot or a home router works.

Environment variables: `FASHION_NLU_MODEL` (rules | transformer | path), `FASHION_TRYON_URL`
(default `http://127.0.0.1:8001`), `FASHION_TRYON_STEPS` (default 20; was 30), `FASHION_STT_MODEL` (default `base.en`),
`FASHION_WARMUP=0` to skip loading models at start-up.

## 3. Components

**Phone as the mirror's camera** (`fashion_nlu/api/phone.py`, `phone.html`, `scripts/run_mirror.py`). The launcher
runs one process with two listeners: the full app on `127.0.0.1:8000` (reachable only from the mirror computer) and
an HTTPS port on the local network (default 8443) that answers only the phone's page and its frame upload (every
other path is 404 there). Phones allow the camera only on HTTPS pages, so the launcher creates a self-signed
certificate for the computer's addresses in `artifacts/certs/` (git-ignored, renewed when the address changes).
The phone page streams about 8 JPEG frames a second (long side ≤ 1280 px) with a random token from the QR code; the
mirror page shows the newest frame full-screen, mirror-image, with the hologram in a corner. When the person tries
something on, the newest frame is the photo (a white flash shows the moment), and the result is shown over the live
view. Frames are accepted only while the person has turned the camera on at the mirror *and* the mirror page is
open (it polls; after 10 s without a poll the phone is paused); only the newest frame is kept, in memory, and
turning the camera off clears it. This computer's own webcam can be used instead from the same dialog. A portrait
layout (camera on top, conversation below) is used on tall screens such as a mirror display.

**Building an outfit.** Try-ons add up: the first takes the picture, and each later garment is drawn on the previous
result, so "try on a red shirt" and then "try on black trousers" ends with both (about 25 s per garment; requests
made while one is drawing wait their turn). A garment for a slot already taken replaces it; a dress replaces top and
bottom, and a top or bottom after a dress redraws the outfit on the original picture. **Undo** also takes back the
last try-on, **New picture** draws the whole outfit again on a fresh camera picture (if the person moved), and
**Start over**, Reset, a new photo or turning the camera off begin a new outfit. Each step re-draws an already
generated image, so small changes can build up over several garments; this was checked only with a two-garment
outfit (shirt, then trousers) on one example image.

**Speed and the progress display.** The try-on default is 20 denoising steps instead of 30 (about 25 s per garment
instead of 35). Judged by eye on one example image with one garment, 20 and 15 steps looked about the same as 30
and 10 steps gave a faded garment; this is not a quality measurement. While a garment is drawn, the page shows the
stage (taking the picture, finding the outline, drawing, checking the picture), the step ("step 8 of 20"), an
estimate of the time left from the steps done so far, and a progress bar. The GPU service reports the step by
counting calls to the scheduler's `step` (CatVTON's loop has no progress callback; its code is not changed), at
`/progress`, which the main API forwards at `/tryon/progress`. There is one record for the GPU because it draws one
image at a time.

**Voice input** (`fashion_nlu/speech/stt.py`, `static/listen.js`). Hands-free: after consent the mirror keeps
listening (green 🎤). An adaptive loudness threshold on the raw microphone signal (AudioWorklet) finds each spoken
command, with 0.45 s kept from before it starts so the first word is not cut, and ends it after 0.9 s of quiet
(10–12 s at most; bursts under 0.25 s are ignored). The clip is sent as a 16 kHz WAV to `/speech/transcribe`, and
listening pauses until the reply is shown. Results that are probably noise (nothing recognised, Whisper's own
no-speech probability above 0.6, or only a filler phrase such as "thank you" that Whisper tends to invent on noise)
are dropped without a chat message. Clicking 🎤 again stops listening. faster-whisper
(`base.en`, CPU int8, beam 5, voice-activity filter, a short fashion-vocabulary prompt) decodes it from memory;
no file is written. The text is shown in the chat ("🎤 …") and then goes through exactly the same `/dialogue/turn`
path as typed text, so the user can see and correct what was heard (Undo, or retype). Clips over 30 s or 5 MB are
refused. The models load at start-up, including one pass over silence, because the voice-activity model alone
took 8.8 s on first use.

**3D hologram avatar** (`static/avatar.js`, Three.js 0.187.0, MIT, vendored in `static/vendor/`). A procedural
mannequin (no third-party model files) with a fresnel/scan-line hologram shader. Each catalogue item is drawn as a
simple garment for its slot (top, outerwear, full-length, bottom, shoes, hat, scarf, bag, belt) in its colour and
pattern, and materialises from the feet up. TRY_ON, MODIFY and SELECT wear the item; RECOMMEND wears the active
item plus the first suggestion per slot; Undo and Reset follow the dialogue state. It is an illustration of
category, colour and pattern only: it does not model the user's body, size or fit.

**Several garments in one request** (`api/service.py`, demo layer; the evaluated executor is unchanged).
"Try on black jeans and a white shirt" is split into one request per garment: a colour, style, material or
pattern belongs to the garment after it ("black jeans") unless it follows a garment with no "and"/","/"with" in
between ("jeans in black"). Each garment is looked up like a single try-on, all of them are worn on the hologram,
and on the photo they are drawn one after another, each on the previous result (about 25 s per garment). A search
for two garments ("black jeans and white shirts") lists results for each in turn. Garment words outside the
catalogue ("sweatpants") are reported ("I don't have sweatpants in the catalogue") instead of being ignored, and
a try-on by description says when the item shown is only the closest match ("I don't have a green dress, so here
is the closest ..."). These rules were checked on a handful of sentences, not evaluated.

**Garment images** (`fashion_nlu/visual/garments.py`). The catalogue is synthetic and has no product photos, so
each item is drawn procedurally as a flat lay (768 × 1024, white background) from its category, colour and
pattern. These drawings are used for the result cards and as the garment input of try-on. They are not real
products.

**Photo try-on** (`fashion_nlu/tryon/engine.py`, `server.py`). After consent the user uploads a photo or takes
one with the camera; the page shrinks it to at most 1280 px and keeps it only in the browser tab. When an item is
tried on, the main API renders the garment drawing and forwards both images to the GPU service, which:
1. parses the person with SegFormer-B2 fine-tuned for clothes (`mattmdjaga/segformer_b2_clothes`, ATR labels);
2. builds the region to repaint for the garment type (upper / lower / overall): the convex hull of the current
   garment and the limbs it may cover, dilated, with face, hair and other garments protected. CatVTON's own
   code uses DensePose + SCHP for this; detectron2 does not install on Windows, so this is our substitute;
3. runs CatVTON (mix-48k-1024 attention weights on Stable Diffusion 1.5 inpainting, fp16 weights run in
   bfloat16, 30 DDIM steps, guidance 2.5) at 768 × 1024;
4. passes the result through the Stable Diffusion safety checker; a flagged image is not returned (HTTP 422).
Only one try-on request is kept queued in the page; a newer request replaces an older one.

## 4. Measured on the development laptop (single runs, not a benchmark)

RTX 4060 Laptop GPU (8 GB), driver 560.94 / CUDA 12.6; CPU inference for speech.

| What | Measurement |
|---|---|
| Try-on service load (all models) | 26–60 s (60 s first time, 26 s with warm disk cache) |
| Try-on, one image, 30 steps, 768 × 1024 | 35–37 s on the GPU; 37.6 s end to end through the main API |
| Try-on, same red shirt on one example image, 30 / 20 / 15 / 10 steps | 35.3 / 24.6 / 19.4 / 14.2 s |
| Try-on through the mirror page with the live status, 20 steps | 26 s on the GPU |
| Try-on peak GPU memory | 4.56 GB |
| Speech warm-up at start-up | 12.8 s (of which voice-activity model 8.8 s) |
| Speech, 3.4 s clip after warm-up | 1.1–1.4 s |
| Hands-free command "Try on a red shirt." (2.4 s clip, in the page) | transcribed in 2.9 s; try-on on the camera frame 36 s |

Functional checks that were run: two synthetic clips made with Windows text-to-speech ("Show me black jeans under
800 pounds.", "Can I try the second one in size XL?") were transcribed word for word, both through the API and,
for the first, through the page with the clip fed in as the microphone. This shows the path works; it says
nothing about accuracy on real voices, accents or noise (WER was not measured). Try-on was checked by eye on two
example person images from the CatVTON demo (CC BY-NC-SA 4.0; used only locally, not committed): a red shirt
(upper) and striped trousers (lower) looked plausible. A plain brown dress (overall) on a person wearing jeans gave
three different outputs for three seeds: a jumpsuit, a top with a skirt, and a dress-like garment. Full-length
garments drawn as flat shapes are therefore unreliable. In a two-garment check (black jeans, then a purple shirt
drawn on that result; 70 s) the jeans came out as black shorts and the shirt as a lighter mauve.
In a test with a real person in front of the phone camera, black *striped* trousers (the catalogue's only black
trousers) came out white: the garment picture then had wide white stripes over a third of its area. The stripes
are now thin and softened (6 px lines every 44 px, one third of the way from the base colour to the contrast
colour). On the two example images with seed 42, the old picture gave black-and-white and greyish-brown striped
trousers, and the new one dark grey trousers; a plain black picture gave black on one image and olive-grey on the
other. That is two images and one seed, judged by eye; it was not re-checked on the real person's photo. Replies
now name a pattern other than plain ("black regular cotton striped trousers") so a substitution is visible.

The camera button checks for a camera first and names the reason when it cannot open one (no camera found,
access blocked, camera busy in another app). On the development laptop Windows currently lists the built-in camera
as not present, so camera capture could not be tested there; photo upload was used instead.

## 5. Privacy and consent

- The live camera needs its own consent at the mirror; until then the phone's frames are dropped on arrival. The
  phone link needs a random token shown only on the mirror, and the network port serves only the phone page.
  Between phone and computer the frames are encrypted (HTTPS), but the certificate is self-signed, so the phone
  cannot verify it is talking to the right computer: use the link only on a trusted private network.
- Hands-free voice listens continuously while it is on (green 🎤 and a "Voice: listening…" chip); only clips with
  speech are transcribed, and neither clips nor transcripts are stored by the server.

- The microphone and camera/photo are used only after a consent dialog in the page; the server also refuses
  `/speech/transcribe` and `/tryon` without `consent=true` (HTTP 403).
- Audio and photos are processed in memory on this computer and are not stored by either server; the photo
  lives only in the browser tab until it is removed or the tab is closed. Audio and photos are never sent to an
  external service: all models run locally (they are downloaded once by the setup script).
- No model is trained or fine-tuned on user images or audio. No attribute of the user (age, gender, body shape,
  skin tone, emotion, …) is inferred from the photo or the voice; the parser labels clothing and body parts only
  to decide which pixels to repaint.
- Typing always works as the manual alternative to voice; Undo and Reset let the user correct a misunderstood
  command.
- Every try-on result, on the hologram and on the photo, is labelled as a virtual preview that does not guarantee
  fit or show exact measurements.

## 6. Licences of third-party parts (downloaded by `scripts/setup_demo_models.py`, not redistributed)

| Part | Source | Licence |
|---|---|---|
| CatVTON code and attention weights | HF `zhengchong/CatVTON` (model and Space) | CC BY-NC-SA 4.0 (non-commercial) |
| Stable Diffusion 1.5 inpainting UNet, scheduler, safety checker | HF `stable-diffusion-v1-5/stable-diffusion-inpainting` | CreativeML OpenRAIL-M |
| VAE | HF `stabilityai/sd-vae-ft-mse` | MIT |
| Clothes parser | HF `mattmdjaga/segformer_b2_clothes` (trained on ATR) | "other"; research use |
| Speech model | HF `Systran/faster-whisper-base.en` (Whisper base.en) | MIT |
| Three.js 0.187.0 | npm `three` (vendored) | MIT |

The non-commercial CatVTON licence and the research-only parser limit this demo to non-commercial research use.

## 7. Limitations

1. Nothing here is evaluated: no WER, no try-on quality metric (e.g. FID/SSIM), no user study.
1a. The phone camera link was tested with a simulated phone (a browser tab whose camera was replaced by a test
    image) and with HTTPS requests to the network address on the development laptop, **not yet with a real phone**.
    Hands-free voice was tested with a synthetic text-to-speech clip played in as the microphone, not in a real room:
    the loudness threshold may need tuning for noisy places, and with no wake word any nearby speech can be taken
    as a command.
2. Speech is English only (`base.en`) and was only tried on synthetic text-to-speech audio.
3. Garment images are procedural drawings of a synthetic catalogue, not product photos; CatVTON was trained on
   real garment photos, so results are rougher than in its paper, and full-length garments are unreliable.
4. The repaint mask uses a SegFormer clothes parser instead of CatVTON's DensePose + SCHP masks.
5. Try-on takes about 25 s per garment on a laptop GPU (20 steps), too slow for a live mirror; the hologram gives the immediate
   feedback. No real-time video try-on.
6. The hologram is a stylised mannequin, not the user's body, and shows no size or fit.
