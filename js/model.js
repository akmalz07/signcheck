// Pengecam isyarat: rangkaian konvolusi kecil, dikira terus dalam pelayar tanpa pustaka.
// Susunan titik (47): bahu kiri, bahu kanan, mata, siku kiri, siku kanan, 21 titik tangan kiri, 21 titik tangan kanan.
export const TITIK = 47, KIRI = 5, KANAN = 26, LANGKAH = 32;
const median = a => { const s = [...a].sort((x, y) => x - y), n = s.length >> 1; return s.length % 2 ? s[n] : (s[n - 1] + s[n]) / 2; };

export async function muatModel(asas = 'data/') {
  const [meta, buf] = await Promise.all([fetch(asas + 'model.json').then(r => r.json()), fetch(asas + 'model.bin').then(r => r.arrayBuffer())]);
  return binaModel(meta, buf);
}
export function binaModel(meta, buf) {
  const semua = new Float32Array(buf), w = {};
  for (const l of meta.lapisan) w[l.nama] = semua.subarray(l.mula, l.mula + l.bentuk.reduce((a, b) => a * b, 1));
  return { meta, w, H: meta.lapisan[1].bentuk[0], F: meta.lapisan[0].bentuk[1], C: meta.lapisan[7].bentuk[0] };
}

// klip: [{ titik: 94 nombor (x,y dalam skala sama), tangan: [kiri, kanan] }]
export function ciri(klip) {
  const n = klip.length, f = Array.from({ length: LANGKAH }, (_, i) => klip[Math.floor(i * (n - 1) / (LANGKAH - 1) + .5)]);
  const cx = median(f.map(b => (b.titik[0] + b.titik[2]) / 2)), cy = median(f.map(b => (b.titik[1] + b.titik[3]) / 2));
  const lebar = median(f.map(b => Math.hypot(b.titik[0] - b.titik[2], b.titik[1] - b.titik[3]))) + 1e-6;
  return f.map(b => {
    const q = (i, k) => (b.titik[i * 2 + k] - (k ? cy : cx)) / lebar, o = [];
    for (const i of [2, 3, 4]) o.push(q(i, 0), q(i, 1));
    [KIRI, KANAN].forEach((h, s) => {
      const v = b.tangan[s] ? 1 : 0, x = q(h, 0), y = q(h, 1);
      o.push(v, v * x, v * y);
      for (let j = 1; j < 21; j++) o.push(v * 3 * (q(h + j, 0) - x), v * 3 * (q(h + j, 1) - y));
    });
    return o;
  });
}
function konv(x, w, b, k, langkah, H) {
  const T = x.length, I = x[0].length, K = Math.ceil(T / langkah), kiri = Math.max((K - 1) * langkah + k - T, 0) >> 1, y = [];
  for (let t = 0; t < K; t++) {
    const h = Float32Array.from(b);
    for (let j = 0; j < k; j++) {
      const r = x[t * langkah + j - kiri]; if (!r) continue;
      for (let i = 0; i < I; i++) { const v = r[i]; if (v) for (let c = 0, p = (j * I + i) * H; c < H; c++) h[c] += v * w[p + c]; }
    }
    for (let c = 0; c < H; c++) if (h[c] < 0) h[c] = 0;
    y.push(h);
  }
  return y;
}
export function logit(m, klip) {
  const { w, H, C } = m;
  const a = konv(ciri(klip), w.w1, w.b1, 5, 1, H);
  const b = konv(a, w.w2, w.b2, 5, 1, H).map((r, t) => r.map((v, c) => v + a[t][c]));
  const h = konv(b, w.w3, w.b3, 3, 2, H), z = [];
  for (const [p, q] of [[0, 6], [5, 11], [10, 16]]) for (let c = 0; c < H; c++) { let v = -Infinity; for (let t = p; t < q; t++) v = Math.max(v, h[t][c]); z.push(v); }
  for (let c = 0; c < H; c++) z.push(h.reduce((s, r) => s + r[c], 0) / h.length);
  return Array.from({ length: C }, (_, c) => z.reduce((s, v, i) => s + v * w.wo[i * C + c], w.bo[c]));
}
// Rangkaian dilatih dengan 150 isyarat; 132 yang lain berfungsi sebagai "bukan dalam senarai".
export const AMBANG = .4;
export function kecam(m, klip) {
  const l = logit(m, klip), mx = Math.max(...l), e = l.map(v => Math.exp(v - mx)), s = e.reduce((a, b) => a + b);
  const pilihan = m.meta.isyarat.map(i => ({ ...i, p: e[i.keluaran] / s })).sort((a, b) => b.p - a.p);
  return { pilihan: pilihan.slice(0, 3), yakin: pilihan[0].p >= AMBANG };
}
