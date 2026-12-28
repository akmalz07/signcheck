# IsyaratKlinik

Demo kaunter klinik yang mengecam 18 isyarat Bahasa Isyarat Malaysia (BIM) melalui kamera, terus dalam pelayar. Pesakit memberi isyarat, mengesahkan perkataan, barulah staf nampak teksnya.

**Demo sahaja.** Bukan alat perubatan yang diiktiraf dan bukan pengganti jurubahasa isyarat.

## Cara ia berfungsi
1. MediaPipe mencari titik badan dan tangan dalam setiap bingkai. Video tidak meninggalkan peranti.
2. Isyarat dipotong secara automatik: bermula apabila tangan diangkat, tamat apabila diturunkan.
3. Rangkaian konvolusi kecil (`js/model.js`, 176 ribu parameter, tanpa pustaka) memberi tiga pilihan teratas, atau "Kurang pasti".
4. Pesakit mengesahkan, mengulang, atau memilih daripada senarai.

## Ketepatan
**Rakaman gerakan 3D (MySign).** Seorang penutur diasingkan setiap kali (5 pusingan, 86 klip bagi 18 isyarat): 91% tekaan pertama, 95% dalam tiga teratas. Dengan sudut kamera dan tangan terlindung yang disimulasikan: 86% dan 95%. Angka ini milik lima model ujian; model yang dipasang dilatih dengan kelima-lima penutur.

**Titik tangan daripada kamera sebenar** ([set data lain](https://huggingface.co/datasets/PishangShedappp/malaysian-sign-language-dataset-v1), MIT, tidak digunakan untuk latihan), model yang dipasang:

| Ujian | Keputusan |
|---|---|
| Sakit | 21/21 yakin dan betul |
| Di mana | 72/72 dalam tiga teratas, 41 yakin dan semuanya betul |
| Isyarat di luar senarai yang tersalah diterima | 111/727 (15%), 62 daripadanya "polis" |

Batasan:
- 16 isyarat lain belum diuji dengan kamera. Bilangan penutur set data kamera tidak dinyatakan, dan nisbah imej 4:3 diandaikan.
- `tolong` dalam set data itu ialah isyarat lain (tapak tangan di muka), jadi ia dikira sebagai luar senarai. Label di sini "Bantu" (HELP / ASSIST).
- Versi pertama (50 isyarat latihan) tersalah terima 27%. 100 isyarat rawak ditambah selepas melihat angka itu; ambang tidak diubah.
- 18 isyarat dipilih selepas melihat keputusan awal, jadi angka sedikit optimistik.
- 113 daripada 750 klip MySign yang dimuat turun ialah salinan tepat di bawah label penutur berbeza. Satu salinan sahaja disimpan. Bagi klip itu, label penutur sebenar tidak pasti.

## Jalankan
`python3 -m http.server` dalam folder ini, kemudian buka http://localhost:8000. Ujian: `npm test`. Skrip latihan ada dalam `latihan/` (laluan fail di dalamnya perlu diubah).

## Lesen
- Kod: MIT.
- `data/` (model dan rangka contoh): terbitan daripada [MySign](https://huggingface.co/datasets/mysigner/MySign), Shen dll., NeurIPS 2026, **CC BY-NC-SA 4.0**, bukan komersial. Diubah: diunjurkan kepada 2D dan diringkaskan kepada 40 bingkai.
- `vendor/mediapipe`: Apache 2.0. `vendor/fonts`: Atkinson Hyperlegible, lihat LICENSE.
