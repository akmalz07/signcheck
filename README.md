# IsyaratKlinik

Demo kaunter klinik yang mengecam 18 isyarat Bahasa Isyarat Malaysia (BIM) melalui kamera, terus dalam pelayar. Pesakit memberi isyarat, mengesahkan perkataan, barulah staf nampak teksnya.

**Demo sahaja.** Bukan alat perubatan yang diiktiraf dan bukan pengganti jurubahasa isyarat.

## Cara ia berfungsi
1. MediaPipe mencari titik badan dan tangan dalam setiap bingkai. Video tidak meninggalkan peranti.
2. Isyarat dipotong secara automatik: bermula apabila tangan diangkat, tamat apabila diturunkan.
3. Rangkaian konvolusi kecil (`js/model.js`, 137 ribu parameter, tanpa pustaka) memberi tiga pilihan teratas, atau "Kurang pasti".
4. Pesakit mengesahkan, mengulang, atau memilih daripada senarai.

## Ketepatan
Diuji dengan mengasingkan seorang penutur setiap kali (5 pusingan, 86 klip bagi 18 isyarat): 88% tekaan pertama, 95% dalam tiga teratas. Dengan sudut kamera dan tangan terlindung yang disimulasikan: 87% dan 95%.

Batasan ujian:
- Data ialah rakaman gerakan 3D, **bukan video kamera sebenar**. Ketepatan kamera belum diukur.
- 18 isyarat dipilih selepas melihat keputusan 50 isyarat, jadi angka sedikit optimistik.
- Model yang dipasang dilatih semula dengan kelima-lima penutur; angka di atas ialah milik lima model ujian.
- 37 daripada 250 klip MySign yang dimuat turun ialah salinan tepat di bawah label penutur berbeza. Satu salinan sahaja disimpan, jadi tiada klip ujian berada dalam latihan. Bagi klip itu, label penutur sebenar tidak pasti.

## Jalankan
`python3 -m http.server` dalam folder ini, kemudian buka http://localhost:8000. Ujian: `npm test`. Skrip latihan ada dalam `latihan/` (laluan fail di dalamnya perlu diubah).

## Lesen
- Kod: MIT.
- `data/` (model dan rangka contoh): terbitan daripada [MySign](https://huggingface.co/datasets/mysigner/MySign), Shen dll., NeurIPS 2026, **CC BY-NC-SA 4.0**, bukan komersial. Diubah: diunjurkan kepada 2D dan diringkaskan kepada 40 bingkai.
- `vendor/mediapipe`: Apache 2.0. `vendor/fonts`: Atkinson Hyperlegible, lihat LICENSE.
