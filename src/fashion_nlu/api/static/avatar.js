// Holographic 3D mannequin for the smart-mirror demo (Three.js, procedural geometry: no third-party model files).
// It shows a catalogue item's category, colour and pattern on a stylised body. It is an illustration only:
// it does not model the user's body, size or fit.
import * as THREE from "./vendor/three.module.min.js";

// Same colour names as fashion_nlu/visual/garments.py (the catalogue's colour values).
export const COLORS = {
  orange: "#e67e22", purple: "#8e44ad", navy: "#1f2d5a", brown: "#79553d", white: "#f3f3ee", pink: "#ec87aa",
  green: "#2e8b57", grey: "#808080", black: "#222224", beige: "#decba4", blue: "#3478c8", red: "#c8282d",
  yellow: "#f0c828", multicolor: "#c8282d",
};
const MULTI = ["#c8282d", "#f0c828", "#3478c8", "#2e8b57", "#8e44ad"];
const GROUPS = {
  top: ["t-shirt", "shirt", "polo", "blouse", "sweater", "hoodie", "sweatshirt"],
  outer: ["jacket", "coat", "blazer"],
  bottom: ["jeans", "trousers", "shorts", "skirt"],
  full: ["suit", "dress"],
  shoes: ["sneakers", "shoes", "boots", "sandals"],
  hat: ["hat"], scarf: ["scarf"], bag: ["bag"], belt: ["belt"],
};
export function slotOf(category) {
  for (const [slot, cats] of Object.entries(GROUPS)) if (cats.includes(category)) return slot;
  return null;
}

// ---------------------------------------------------------------- body proportions (metres, feet at y = 0)
const SHOULDER = { x: 0.19, y: 1.42 }, HIP = { x: 0.085, y: 0.84 };
const DEPTH = 0.66; // torso depth relative to width
// Radius of the torso/hips as a function of height (piecewise linear).
const TORSO = [[0.78, 0.10], [0.84, 0.150], [0.92, 0.160], [0.98, 0.136], [1.05, 0.128], [1.18, 0.142],
               [1.32, 0.170], [1.40, 0.180], [1.46, 0.160], [1.50, 0.07]];
function torsoR(y) {
  if (y <= TORSO[0][0]) return TORSO[0][1];
  for (let i = 1; i < TORSO.length; i++) {
    const [y1, r1] = TORSO[i - 1], [y2, r2] = TORSO[i];
    if (y <= y2) return r1 + (r2 - r1) * (y - y1) / (y2 - y1);
  }
  return TORSO[TORSO.length - 1][1];
}
// Lathe around the body axis between two heights; `flare` widens the hem below y = 0.84 (coats, dresses).
function shell(y0, y1, extra, flare = 0, steps = 28) {
  const pts = [];
  for (let k = 0; k <= steps; k++) {
    const y = y0 + (y1 - y0) * k / steps;
    const r = (y < 0.84 ? 0.155 + (0.84 - y) * flare : torsoR(y)) + extra;
    pts.push(new THREE.Vector2(Math.max(r, 0.01), y));
  }
  const g = new THREE.LatheGeometry(pts, 48);
  g.scale(1, 1, DEPTH);
  return g;
}
function tube(rTop, rBottom, length, yTop) { // open cylinder hanging down from yTop (limb-local coordinates)
  const g = new THREE.CylinderGeometry(rTop, rBottom, length, 28, 1, true);
  g.translate(0, yTop - length / 2, 0);
  return g;
}

// ---------------------------------------------------------------- materials
function hologramMaterial(color = "#5ef2ff") {
  return new THREE.ShaderMaterial({
    uniforms: { uTime: { value: 0 }, uColor: { value: new THREE.Color(color) } },
    vertexShader: `varying vec3 vN; varying vec3 vV; varying float vY;
      void main(){ vec4 wp = modelMatrix * vec4(position,1.0); vY = wp.y;
        vN = normalize(normalMatrix * normal); vec4 mv = viewMatrix * wp; vV = normalize(-mv.xyz);
        gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform float uTime; uniform vec3 uColor; varying vec3 vN; varying vec3 vV; varying float vY;
      void main(){ float f = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.2);
        float scan = smoothstep(0.6, 1.0, sin(vY * 140.0 - uTime * 5.0));
        float a = 0.10 + 0.80 * f + 0.10 * scan;
        gl_FragColor = vec4(uColor * (0.55 + 0.9 * f), a); }`,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
}

function patternTexture(color, pattern, seed) {
  const c = document.createElement("canvas");
  c.width = c.height = 256;
  const x = c.getContext("2d");
  let rnd = seed || 7;
  const rand = () => ((rnd = (rnd * 16807) % 2147483647) / 2147483647);
  const base = COLORS[color] || "#999";
  x.fillStyle = base; x.fillRect(0, 0, 256, 256);
  if (color === "multicolor") MULTI.slice(0, 4).forEach((m, i) => { x.fillStyle = m; x.fillRect(0, i * 64, 256, 64); });
  const lum = parseInt(base.slice(1, 3), 16) * 0.3 + parseInt(base.slice(3, 5), 16) * 0.59 + parseInt(base.slice(5, 7), 16) * 0.11;
  const alt = lum < 140 ? "#f5f5f0" : "#28282c";
  x.fillStyle = alt;
  if (pattern === "striped") for (let y = 0; y < 256; y += 32) x.fillRect(0, y, 256, 11);
  if (pattern === "checked") {
    x.globalAlpha = 0.45; x.fillStyle = "#000";
    for (let k = 0; k < 256; k += 48) { x.fillRect(k, 0, 18, 256); x.fillRect(0, k, 256, 18); }
    x.globalAlpha = 1;
  }
  if (pattern === "polka-dot") for (let y = 12; y < 256; y += 32) for (let k = (y / 32) % 2 ? 28 : 12; k < 256; k += 32) {
    x.beginPath(); x.arc(k, y, 6, 0, 7); x.fill();
  }
  if (pattern === "floral") for (let n = 0; n < 40; n++) {
    const px = rand() * 256, py = rand() * 256;
    x.fillStyle = [alt, "#ec87aa", "#f0c828"][n % 3];
    for (const [ox, oy] of [[0, -6], [6, 0], [0, 6], [-6, 0]]) { x.beginPath(); x.arc(px + ox, py + oy, 5, 0, 7); x.fill(); }
  }
  if (pattern === "printed") for (let n = 0; n < 10; n++) {
    x.strokeStyle = alt; x.lineWidth = 5; x.beginPath(); x.arc(rand() * 256, rand() * 256, 10 + rand() * 25, 0, 7); x.stroke();
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(3, 2);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// ---------------------------------------------------------------- the avatar
export function createAvatar(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.localClippingEnabled = true;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 50);
  camera.position.set(0, 1.05, 3.6);
  camera.lookAt(0, 0.92, 0);

  scene.add(new THREE.HemisphereLight("#bfe9ff", "#20103a", 1.6));
  const key = new THREE.DirectionalLight("#ffffff", 2.2); key.position.set(1.5, 2.5, 2.5); scene.add(key);
  const rim = new THREE.DirectionalLight("#5ef2ff", 2.0); rim.position.set(-2, 1.5, -2.5); scene.add(rim);

  // Projector base: glowing rings and a light cone.
  const holo = [];
  const ringMat = new THREE.MeshBasicMaterial({ color: "#5ef2ff", transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending });
  for (const [r, w] of [[0.55, 0.012], [0.42, 0.006], [0.66, 0.004]]) {
    const ring = new THREE.Mesh(new THREE.TorusGeometry(r, w, 8, 96), ringMat);
    ring.rotation.x = Math.PI / 2; scene.add(ring);
  }
  const cone = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.62, 2.0, 48, 1, true),
    new THREE.MeshBasicMaterial({ color: "#5ef2ff", transparent: true, opacity: 0.05, side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending, depthWrite: false }));
  cone.position.y = 1.0; scene.add(cone);

  const root = new THREE.Group(); scene.add(root);
  const bodyMat = hologramMaterial(); holo.push(bodyMat);
  const add = (geo, mat, parent = root) => { const m = new THREE.Mesh(geo, mat); parent.add(m); return m; };

  // Body.
  add(shell(0.78, 1.50, 0), bodyMat);
  add(new THREE.CylinderGeometry(0.045, 0.05, 0.09, 20), bodyMat).position.y = 1.53;
  const head = add(new THREE.SphereGeometry(0.105, 32, 24), bodyMat); head.position.y = 1.66; head.scale.set(0.92, 1.1, 1);
  const limbs = {};
  for (const side of [-1, 1]) {
    const arm = new THREE.Group(); arm.position.set(side * SHOULDER.x, SHOULDER.y, 0); arm.rotation.z = side * 0.2; root.add(arm);
    add(new THREE.SphereGeometry(0.05, 16, 12), bodyMat, arm);
    add(tube(0.045, 0.038, 0.28, 0), bodyMat, arm);
    add(tube(0.037, 0.03, 0.27, -0.29), bodyMat, arm);
    add(new THREE.SphereGeometry(0.038, 16, 12), bodyMat, arm).position.y = -0.6;
    const leg = new THREE.Group(); leg.position.set(side * HIP.x, HIP.y, 0); root.add(leg);
    add(tube(0.07, 0.052, 0.42, 0), bodyMat, leg);
    add(tube(0.05, 0.036, 0.38, -0.42), bodyMat, leg);
    const foot = add(new THREE.BoxGeometry(0.08, 0.05, 0.22), bodyMat, leg); foot.position.set(0, -0.815, 0.05);
    limbs[side] = { arm, leg };
  }

  // Scan line used when a garment materialises.
  const scanRing = new THREE.Mesh(new THREE.TorusGeometry(0.36, 0.006, 8, 96), ringMat);
  scanRing.rotation.x = Math.PI / 2; scanRing.visible = false; scene.add(scanRing);

  const slots = {}; // slot -> {group, plane}
  function garmentMaterial(item, plane) {
    return new THREE.MeshStandardMaterial({
      color: "#ffffff", map: patternTexture(item.color, item.pattern, parseInt(item.id.replace(/\D/g, "")) || 7),
      roughness: item.material === "leather" ? 0.35 : item.material === "silk" ? 0.3 : 0.75,
      metalness: 0.0, emissive: new THREE.Color(COLORS[item.color] || "#999").multiplyScalar(0.22),
      side: THREE.DoubleSide, clippingPlanes: [plane], transparent: true, opacity: 0.96,
    });
  }

  function build(item) {
    const g = new THREE.Group();
    const plane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 0); // reveals everything below its height
    const mat = garmentMaterial(item, plane);
    const put = (geo, parent = g) => add(geo, mat, parent);
    const cat = item.category, style = item.style;
    const sleeves = (len, r = 0.056) => {
      for (const side of [-1, 1]) {
        const arm = new THREE.Group(); arm.position.copy(limbs[side].arm.position); arm.rotation.copy(limbs[side].arm.rotation);
        g.add(arm);
        put(tube(r, r - 0.006, Math.min(len, 0.29), 0.02), arm);
        if (len > 0.29) put(tube(r - 0.008, r - 0.014, len - 0.29, -0.27), arm);
      }
    };
    const legs = (len, r = 0.082) => {
      for (const side of [-1, 1]) {
        const leg = new THREE.Group(); leg.position.copy(limbs[side].leg.position); g.add(leg);
        put(tube(r, r - 0.018, Math.min(len, 0.43), 0.02), leg);
        if (len > 0.43) put(tube(r - 0.022, r - 0.03, len - 0.43, -0.41), leg);
      }
    };
    const slot = slotOf(cat);
    if (slot === "top" || slot === "outer" || cat === "suit" || cat === "dress") {
      const outer = slot === "outer" || cat === "suit";
      const longSleeve = (["shirt", "blouse", "sweater", "hoodie", "sweatshirt"].includes(cat) || outer || style === "long-sleeve")
        && style !== "short-sleeve";
      const hem = cat === "coat" ? 0.42 : outer ? 0.80 : cat === "dress" ? 0.98 : style === "cropped" ? 1.10 : 0.86;
      put(shell(hem, 1.49, outer ? 0.03 : 0.014, cat === "coat" ? 0.35 : 0));
      if (cat !== "dress") sleeves(longSleeve ? 0.58 : 0.14, outer ? 0.064 : 0.056);
      if (cat === "hoodie") { const hood = put(new THREE.SphereGeometry(0.12, 24, 16, 0, Math.PI * 2, 0, Math.PI / 2)); hood.position.set(0, 1.5, -0.07); hood.rotation.x = -0.5; }
      if (["shirt", "polo", "blouse"].includes(cat) || outer) { const col = put(new THREE.TorusGeometry(0.06, 0.016, 8, 32)); col.position.y = 1.5; col.rotation.x = Math.PI / 2; }
      if (cat === "dress") { const sk = put(new THREE.CylinderGeometry(0.15, 0.34, 0.6, 48, 1, true)); sk.position.y = 0.70; sk.scale.z = 0.8; }
      if (cat === "suit") { put(shell(0.78, 0.98, 0.016)); legs(0.80); }
    } else if (slot === "bottom") {
      if (cat === "skirt") { const sk = put(new THREE.CylinderGeometry(0.168, 0.29, 0.40, 48, 1, true)); sk.position.y = 0.79; sk.scale.z = 0.78; }
      else { put(shell(0.78, 0.99, 0.018)); legs(cat === "shorts" ? 0.28 : 0.80); }
    } else if (slot === "shoes") {
      for (const side of [-1, 1]) {
        const leg = new THREE.Group(); leg.position.copy(limbs[side].leg.position); g.add(leg);
        const shoe = put(new THREE.BoxGeometry(0.095, cat === "sandals" ? 0.03 : 0.07, 0.25), leg); shoe.position.set(0, cat === "sandals" ? -0.825 : -0.81, 0.05);
        if (cat === "boots") put(tube(0.05, 0.046, 0.26, -0.52), leg);
      }
    } else if (slot === "hat") {
      const top = put(new THREE.CylinderGeometry(0.095, 0.11, 0.11, 32)); top.position.y = 1.79;
      const brim = put(new THREE.CylinderGeometry(0.18, 0.18, 0.01, 40)); brim.position.y = 1.74;
    } else if (slot === "scarf") {
      const s = put(new THREE.TorusGeometry(0.075, 0.03, 12, 32)); s.position.y = 1.49; s.rotation.x = Math.PI / 2; s.scale.y = 0.8;
      const end = put(new THREE.BoxGeometry(0.07, 0.30, 0.025)); end.position.set(0.05, 1.32, 0.13);
    } else if (slot === "bag") {
      const b = put(new THREE.BoxGeometry(0.24, 0.18, 0.08)); b.position.set(0.32, 0.86, 0.02);
      const strap = put(new THREE.TorusGeometry(0.30, 0.008, 6, 48, Math.PI)); strap.position.set(0.16, 1.0, 0.02); strap.rotation.z = 0.9;
    } else if (slot === "belt") {
      const b = put(new THREE.TorusGeometry(0.152, 0.014, 8, 48)); b.position.y = 0.95; b.rotation.x = Math.PI / 2; b.scale.y = DEPTH;
    }
    return { group: g, plane, slot };
  }

  // Every garment worn recently materialises on its own; several can be in flight (an outfit is worn in one go).
  let anims = []; // {plane, t0}
  function wear(item) {
    const slot = slotOf(item.category);
    if (!slot) return;
    const clear = slot === "full" ? ["full", "top", "bottom", "outer"] : slot === "top" || slot === "bottom" ? [slot, "full"] : [slot];
    for (const s of clear) if (slots[s]) { root.remove(slots[s].group); delete slots[s]; }
    const built = build(item);
    slots[slot] = built; root.add(built.group);
    anims.push({ plane: built.plane, t0: performance.now() + 250 * anims.length }); // stagger an outfit
  }
  function reset() { anims = []; scanRing.visible = false; for (const s of Object.keys(slots)) { root.remove(slots[s].group); delete slots[s]; } }

  // Drag to rotate; otherwise turn slowly.
  let dragging = false, lastX = 0, spin = 0.0035;
  canvas.addEventListener("pointerdown", (e) => { dragging = true; lastX = e.clientX; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => { if (dragging) { root.rotation.y += (e.clientX - lastX) * 0.01; lastX = e.clientX; } });
  canvas.addEventListener("pointerup", () => { dragging = false; });

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.floor(w * renderer.getPixelRatio()) || canvas.height !== Math.floor(h * renderer.getPixelRatio())) {
      renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
    }
  }
  const start = performance.now();
  renderer.setAnimationLoop(() => {
    resize();
    const now = performance.now(), t = (now - start) / 1000;
    for (const m of holo) m.uniforms.uTime.value = t;
    if (!dragging) root.rotation.y += spin;
    root.position.y = Math.sin(t * 1.4) * 0.008; // breathing / hover
    cone.material.opacity = 0.04 + 0.02 * Math.sin(t * 3);
    scanRing.visible = false;
    anims = anims.filter((a) => { // each garment materialises from the feet up
      const p = Math.max(0, Math.min(1, (now - a.t0) / 1400)), y = -0.05 + p * 1.95;
      a.plane.constant = p >= 1 ? 10 : y;
      if (p > 0 && p < 1) { scanRing.visible = true; scanRing.position.y = y; }
      return p < 1;
    });
    renderer.render(scene, camera);
  });
  return { wear, reset, slotOf };
}
