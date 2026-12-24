import { KIRI, KANAN } from './model.js';
const JARI = [0, 1, 2, 3, 4].map(j => [0, 1, 2, 3, 4].map(k => k ? j * 4 + k : 0));
export function lukisRangka(g, b, peta, { badan = '#fff', jari = '#ffd21f', tebal = 3, kepala = true } = {}) {
  const P = i => peta(b.titik[i * 2], b.titik[i * 2 + 1]);
  const garis = (ix, warna, w) => { g.strokeStyle = warna; g.lineWidth = w; g.beginPath(); ix.forEach((i, k) => g[k ? 'lineTo' : 'moveTo'](...P(i))); g.stroke(); };
  g.lineCap = g.lineJoin = 'round';
  garis([3, 0, 1, 4], badan, tebal * 1.6);
  if (kepala) { const [x, y] = P(2), [a] = P(0), [c] = P(1); g.beginPath(); g.lineWidth = tebal * 1.6; g.strokeStyle = badan; g.ellipse(x, y, Math.abs(a - c) * .2, Math.abs(a - c) * .27, 0, 0, 7); g.stroke(); }
  [KIRI, KANAN].forEach((h, s) => { if (!b.tangan[s]) return; garis([3 + s, h], badan, tebal * 1.6); for (const j of JARI) garis(j.map(i => h + i), jari, tebal); });
}
export const dariContoh = c => c.titik.map((t, i) => ({ titik: t.map(v => v / 1000), tangan: c.tangan[i] }));
export function lukisContoh(kanvas, b, gaya) {
  const r = Math.min(devicePixelRatio || 1, 2), w = kanvas.clientWidth, h = kanvas.clientHeight; if (!w) return;
  if (kanvas.width !== Math.round(w * r)) { kanvas.width = Math.round(w * r); kanvas.height = Math.round(h * r); }
  const g = kanvas.getContext('2d'), s = Math.min(w / 3, h / 2.75);
  g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, w, h);
  // seperti cermin, sama dengan paparan kamera
  lukisRangka(g, b, (x, y) => [w / 2 - x * s, h * .42 + y * s], { tebal: Math.max(1.6, s * .028), ...gaya });
}
