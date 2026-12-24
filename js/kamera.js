// Titik badan dan tangan daripada video, dengan MediaPipe. Semua fail dihoskan sendiri; video tidak dihantar ke mana-mana.
import { TITIK, KIRI, KANAN } from './model.js';
const V = new URL('../vendor/mediapipe/', import.meta.url).href;
let pose, tangan;

export async function sediakan(maklum = () => {}) {
  if (tangan) return;
  maklum('Memuatkan pengesan tangan (kira-kira 28 MB kali pertama)…');
  const { PoseLandmarker, HandLandmarker } = await import(V + 'vision_bundle.mjs');
  const fail = { wasmLoaderPath: V + 'vision_wasm_internal.js', wasmBinaryPath: V + 'vision_wasm_internal.wasm' };
  const bina = async delegate => {
    const p = await PoseLandmarker.createFromOptions(fail, { baseOptions: { modelAssetPath: V + 'pose_landmarker_lite.task', delegate }, runningMode: 'VIDEO', numPoses: 1 });
    const t = await HandLandmarker.createFromOptions(fail, { baseOptions: { modelAssetPath: V + 'hand_landmarker.task', delegate }, runningMode: 'VIDEO', numHands: 2 });
    pose = p; tangan = t;
  };
  try { await bina('GPU'); } catch (e) { console.warn('GPU tidak dapat digunakan, guna CPU', e); await bina('CPU'); }
}

// Satu bingkai -> { titik, tangan, terangkat } atau null jika tiada orang.
export function baca(video, ms) {
  const n = video.videoWidth / video.videoHeight, b = pose.detectForVideo(video, ms).landmarks[0];
  if (!b) return null;
  const t = new Float32Array(TITIK * 2), letak = (i, p) => { t[i * 2] = p.x * n; t[i * 2 + 1] = p.y; };
  letak(0, b[11]); letak(1, b[12]); letak(2, { x: (b[2].x + b[5].x) / 2, y: (b[2].y + b[5].y) / 2 }); letak(3, b[13]); letak(4, b[14]);
  const lebar = Math.hypot(t[0] - t[2], t[1] - t[3]), cy = (t[1] + t[3]) / 2, ada = [0, 0];
  // Padankan setiap tangan dengan pergelangan badan yang terdekat, bukan label kiri/kanan yang mudah tertukar.
  const jarak = [];
  tangan.detectForVideo(video, ms).landmarks.forEach((h, k) => [15, 16].forEach((w, s) => jarak.push({ h, k, s, d: Math.hypot((h[0].x - b[w].x) * n, h[0].y - b[w].y) / lebar })));
  const guna = new Set();
  for (const { h, k, s, d } of jarak.sort((a, c) => a.d - c.d)) {
    if (d > .8 || ada[s] || guna.has(k)) continue;
    ada[s] = 1; guna.add(k); h.forEach((p, j) => letak((s ? KANAN : KIRI) + j, p));
  }
  const terangkat = [KIRI, KANAN].some((i, s) => ada[s] && t[i * 2 + 1] < cy + lebar);
  return { titik: t, tangan: ada, terangkat };
}

// Isyarat bermula apabila tangan diangkat dan tamat apabila tangan diturunkan.
export class Pemotong {
  constructor(siap) { this.siap = siap; this.set(); }
  set() { this.klip = []; this.mula = 0; this.akhir = 0; }
  get merakam() { return this.klip.length > 0; }
  tambah(b, ms) {
    if (b?.terangkat) { if (!this.klip.length) this.mula = ms; this.klip.push(b); this.akhir = ms; }
    if (this.klip.length && (ms - this.akhir > 450 || ms - this.mula > 6000)) this.tamat();
  }
  tamat() { const k = this.klip, d = this.akhir - this.mula; this.set(); if (k.length >= 6 && d > 350) this.siap(k); }
}
