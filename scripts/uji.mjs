import { readFileSync as baca } from 'node:fs'; import test from 'node:test'; import ok from 'node:assert/strict';
import { binaModel, logit, kecam } from '../js/model.js'; import { Pemotong } from '../js/kamera.js'; import { dariContoh } from '../js/lukis.js';
const f = p => new URL('../' + p, import.meta.url), j = p => JSON.parse(baca(f(p)));
const b = baca(f('data/model.bin')), m = binaModel(j('data/model.json'), b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), c = j('data/contoh.json');
test('kiraan pelayar sama dengan kiraan latihan', () => { for (const r of j('scripts/rujukan.json')) logit(m, dariContoh(c[r.id])).forEach((v, i) => ok.ok(Math.abs(v - r.logit[i]) < 2e-3, `${r.id} ${i}: ${v} vs ${r.logit[i]}`)); });
test('setiap contoh dikecam', () => { for (const id in c) { const h = kecam(m, dariContoh(c[id])); ok.equal(h.pilihan[0].id, id); ok.ok(h.yakin); } });
test('tiada tangan bermakna tidak pasti', () => { const k = dariContoh(c.FEVER).map(b => ({ ...b, tangan: [0, 0] })); ok.equal(kecam(m, k).yakin, false); });
test('pemotong: satu isyarat bagi satu angkat dan turun', () => { const s = [], p = new Pemotong(k => s.push(k.length)); for (let t = 0; t < 3000; t += 40) p.tambah({ terangkat: t > 500 && t < 1500 }, t); ok.deepEqual(s, [25]); });
test('pemotong: gerakan terlalu pendek diabaikan', () => { const s = [], p = new Pemotong(k => s.push(k)); for (let t = 0; t < 1500; t += 40) p.tambah({ terangkat: t > 500 && t < 700 }, t); ok.equal(s.length, 0); });
