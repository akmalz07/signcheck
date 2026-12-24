import { muatModel, kecam } from './model.js';
import { sediakan, baca, Pemotong } from './kamera.js';
import { lukisRangka, lukisContoh, dariContoh } from './lukis.js';

const $ = id => document.getElementById(id);
const el = (tag, teks, sifat = {}) => { const e = Object.assign(document.createElement(tag), sifat); if (teks != null) e.textContent = teks; return e; };
const BALASAN = ['Sejak bila?', 'Tunjuk di mana sakit', 'Ada alahan ubat?', 'Sila tunggu', 'Sila ambil nombor', 'Mahu jurubahasa isyarat?'];
const video = $('video'), lapis = $('lapis'), pentas = $('pentas');
let strim = null, gelung = 0, jeda = false, main = 0, larian = 0;

const [model, contoh] = await Promise.all([muatModel(), fetch('data/contoh.json').then(r => r.json())]);
const ISYARAT = model.meta.isyarat, status = t => { $('status').textContent = t; };

/* ---- pengesahan pesakit: tiada apa-apa sampai kepada staf tanpa langkah ini ---- */
function tanya(klip) {
  const { pilihan, yakin } = kecam(model, klip);
  jeda = true; $('sah').hidden = false; $('semua').hidden = true; $('nota').hidden = true;
  $('sahTajuk').textContent = yakin ? 'Adakah ini maksud anda?' : 'Kurang pasti. Ada yang betul?';
  status(yakin ? 'Sahkan perkataan' : 'Isyarat kurang jelas');
  $('pilihan').replaceChildren(...pilihan.map((p, i) => {
    const b = el('button', p.bm, { className: yakin ? '' : 'ragu', onclick: () => sahkan(p.bm) });
    b.append(el('small', yakin && !i ? 'Paling hampir' : 'Mungkin')); return b;
  }));
  $('pilihan').firstChild.focus({ preventScroll: true });
  $('sah').scrollIntoView({ block: 'nearest' });
}
function tutupSah() { jeda = false; potong.set(); $('sah').hidden = true; $('nota').hidden = false; status(gelung ? 'Sedia. Angkat tangan untuk memberi isyarat' : 'Pilih cara untuk bermula'); }
function sahkan(bm) { catat(bm, 'Disahkan oleh pesakit'); tutupSah(); }
$('ulang').onclick = tutupSah;
$('senarai').onclick = () => { $('semua').hidden = !$('semua').hidden; };
$('semua').append(...ISYARAT.map(i => el('button', i.bm, { onclick: () => sahkan(i.bm) })));

/* ---- staf ---- */
function catat(teks, nota, staf = false) {
  const kini = new Date(), li = el('li', null, { className: staf ? 'st' : '' }), t = el('div');
  t.append(el('b', teks), el('small', nota));
  li.append(el('time', kini.toLocaleTimeString('ms-MY', { hour: '2-digit', minute: '2-digit', hour12: false })), t,
    el('button', 'Padam', { ariaLabel: `Padam ${teks}`, onclick: () => { li.remove(); $('kosong').hidden = !!$('mesej').children.length; } }));
  $('mesej').append(li); $('kosong').hidden = true; li.parentNode.parentNode.scrollTop = 1e6;
}
function balas(t) { $('balasanTeks').textContent = t; $('balasan').hidden = false; jeda = true; catat(t, 'Balasan staf', true); }
$('balas').append(...BALASAN.map(t => el('button', t, { onclick: () => balas(t) })));
$('tulis').onsubmit = e => { e.preventDefault(); const t = $('teks').value.trim(); if (t) { balas(t); $('teks').value = ''; } };
$('tutupBalasan').onclick = () => { $('balasan').hidden = true; jeda = !$('sah').hidden; potong.set(); };
$('baharu').onclick = () => { $('mesej').replaceChildren(); $('kosong').hidden = false; $('balasan').hidden = true; tutupSah(); };

/* ---- kamera dan video ---- */
const potong = new Pemotong(tanya);
function henti() {
  larian++; cancelAnimationFrame(gelung); gelung = 0; cancelAnimationFrame(main); main = 0; strim?.getTracks().forEach(t => t.stop()); strim = null;
  if (video.src) URL.revokeObjectURL(video.src); video.pause(); video.srcObject = null; video.removeAttribute('src'); video.load();
  lapis.getContext('2d').clearRect(0, 0, lapis.width, lapis.height); $('rakam').hidden = true; $('mula').textContent = 'Mula kamera'; potong.set();
}
function lukisLapis(b) {
  const w = lapis.clientWidth, h = lapis.clientHeight; if (lapis.width !== w || lapis.height !== h) { lapis.width = w; lapis.height = h; }
  const g = lapis.getContext('2d'); g.clearRect(0, 0, w, h); if (!b) return;
  const s = Math.min(w / video.videoWidth, h / video.videoHeight), vh = video.videoHeight * s, ox = (w - video.videoWidth * s) / 2, oy = (h - vh) / 2;
  lukisRangka(g, b, (x, y) => [ox + x * vh, oy + y * vh], { tebal: 2.5, kepala: false });
}
function jalan() {
  let lama = -1, cap = 0;
  const langkah = () => {
    gelung = requestAnimationFrame(langkah);
    if (video.readyState < 2 || video.currentTime === lama) return;
    lama = video.currentTime;
    const ms = Math.max(performance.now(), cap + 1); cap = ms;
    let b; try { b = baca(video, ms); } catch (e) { console.error(e); henti(); status('Pengesan tangan terhenti. Cuba mula semula'); return; }
    lukisLapis(b);
    // Video fail diukur mengikut masa video, supaya peranti perlahan tidak memanjangkan isyarat.
    if (!jeda) { potong.tambah(b, strim ? ms : lama * 1000); if (!jeda) status(!b ? 'Tiada orang kelihatan' : potong.merakam ? 'Turunkan tangan apabila selesai' : 'Sedia. Angkat tangan untuk memberi isyarat'); }
    $('rakam').hidden = jeda || !potong.merakam;
  };
  gelung = requestAnimationFrame(langkah);
}
async function mulakan(sumber) {
  henti(); if (jeda) { $('balasan').hidden = true; tutupSah(); }
  const ini = larian; $('contohBesar').hidden = true; $('mula').disabled = true;
  try {
    // Minta kamera dahulu, semasa klik masih sah.
    const s = sumber ? null : await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }, audio: false });
    if (ini !== larian) return s?.getTracks().forEach(t => t.stop());
    strim = s; pentas.classList.toggle('cermin', !sumber);
    if (sumber) video.src = URL.createObjectURL(sumber); else { video.srcObject = strim; await video.play(); }
    await sediakan(status); if (ini !== larian) return;
    if (sumber) await video.play();
    $('mula').textContent = 'Henti'; status('Sedia. Angkat tangan untuk memberi isyarat'); jalan();
  } catch (e) {
    if (ini !== larian) return;
    console.error(e); henti(); $('contohBesar').hidden = false;
    status(sumber ? 'Video ini tidak dapat dibaca' : e.name === 'NotAllowedError' ? 'Kamera tidak dibenarkan di sini. Guna video atau contoh' : e.name === 'NotFoundError' ? 'Tiada kamera dijumpai. Guna video atau contoh' : 'Kamera tidak dapat dimulakan. Guna video atau contoh');
  } finally { $('mula').disabled = false; }
}
$('mula').onclick = () => { if (gelung) { henti(); $('contohBesar').hidden = false; status('Kamera dihentikan'); } else mulakan(); };
$('fail').onchange = e => { const f = e.target.files[0]; e.target.value = ''; if (f) mulakan(f); };
video.onended = () => { if (!jeda) potong.tamat(); if (!jeda) status('Video tamat'); };

/* ---- contoh dan kamus ---- */
function mainkan(kanvas, klip, siap, ulang = 1) {
  const n = klip.length; let mula = 0, id;
  const f = t => { mula ||= t; const k = Math.floor((t - mula) / 50); if (k >= n * ulang) { siap?.(); return; } lukisContoh(kanvas, klip[k % n]); id = requestAnimationFrame(f); if (kanvas === $('contohBesar')) main = id; };
  id = requestAnimationFrame(f); return () => cancelAnimationFrame(id);
}
$('contoh').append(el('option', 'Pilih isyarat', { value: '' }), ...ISYARAT.map(i => el('option', i.bm, { value: i.id })));
$('contoh').onchange = e => {
  const k = contoh[e.target.value]; if (!k) return; e.target.value = '';
  henti(); $('balasan').hidden = true; tutupSah(); $('contohBesar').hidden = false; status('Memainkan contoh isyarat');
  const klip = dariContoh(k); mainkan($('contohBesar'), klip, () => { main = 0; tanya(klip); });
};
let henti1;
$('grid').append(...ISYARAT.map(i => {
  const b = el('button'), k = el('canvas', null, { ariaHidden: 'true' }), klip = dariContoh(contoh[i.id]);
  b.append(k, i.bm); b.ariaLabel = `${i.bm}, lihat isyarat`;
  const pegun = () => lukisContoh(k, klip[22]);
  b.onclick = () => { henti1?.(); const s = mainkan(k, klip, pegun, 2); henti1 = () => { s(); pegun(); }; };
  new ResizeObserver(pegun).observe(k); return b;
}));
const pegunBesar = () => { if (!main) lukisContoh($('contohBesar'), dariContoh(contoh.FEVER)[24]); };
new ResizeObserver(pegunBesar).observe($('contohBesar'));

/* ---- ketepatan ---- */
const u = model.meta.ujian, pc = v => Math.round(v * 100) + '%';
$('k1').textContent = `${Math.round(u.tepat * u.klip)} daripada ${u.klip}`; $('k2').textContent = pc(u.tepat); $('k3').textContent = pc(u.tiga);
$('bar').append(...[...ISYARAT].sort((a, b) => b.tepat - a.tepat).map(i => { const d = el('div'), r = el('i'); r.style.setProperty('--w', pc(i.tepat)); d.append(el('span', i.bm), r, el('span', pc(i.tepat))); return d; }));
