# Simulasi Kejadian Diskrit (DES) Citi Bike Koridor Sungai Hudson

[![Demo Web 3D](https://img.shields.io/badge/Demo%20Live-Cloudflare%20Workers-F38020?style=flat&logo=cloudflare&logoColor=white)](https://hudson-citibike-sim.anwarrohmadi111.workers.dev)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![MapLibre GL](https://img.shields.io/badge/Peta%203D-MapLibre%20GL%20%2B%20GeoJSON-2563EB?style=flat)](https://maplibre.org/)
[![Lisensi](https://img.shields.io/badge/Lisensi-MIT-16A34A?style=flat)](LICENSE)

Repositori ini memuat kode sumber mesin simulasi, dataset ringkasan, dan purwarupa web interaktif 3D untuk proyek **Pemodelan Sistem** mengenai simulasi sistem *bike-sharing* Citi Bike pada koridor delapan stasiun Sungai Hudson (Jersey City dan Hoboken) berbasis data perjalanan September 2026 (`106.628` perjalanan) serta kapasitas aktual *General Bikeshare Feed Specification* (GBFS, `216` dok fisik).

**Demo Interaktif Daring:** [https://hudson-citibike-sim.anwarrohmadi111.workers.dev](https://hudson-citibike-sim.anwarrohmadi111.workers.dev)

![Tampilan Purwarupa Web Simulasi 3D](citibike_assets/P_citibike_web_simulator_3d.png)

## Ringkasan Proyek

Permasalahan utama sistem *bike-sharing* berbasis dok pada koridor komuter adalah ketidakseimbangan arus penumpang antara jam sibuk pagi dan sore. Kondisi tersebut memicu kekosongan sepeda (*stockout*) dan kepenuhan dok (*dock-full*). Proyek ini membangun mesin *Discrete-Event Simulation* (DES) terpadu dengan pembangkit bilangan acak *Combined Linear Congruential Generator* (CLCG) L'Ecuyer dan proses kedatangan *Non-Homogeneous Poisson Process* (NHPP) untuk mengevaluasi kebijakan *rebalancing* fisik, insentif pengguna *Bike Angels*, dan ekspansi dok botol leher.

## Hasil Utama Simulasi (500 Replikasi Monte Carlo)

Seluruh skenario dijalankan pada horizon 24 jam (`1.440` menit) dengan jaminan konservasi massa eksak (`galat = 0` sepeda pada setiap replikasi):

| Skenario | Kapasitas Dok | Rata-rata Kegagalan Layanan | Selang Kepercayaan 95% | Penurunan vs Existing | Sepeda Dipindah / Hari | Jarak Tempuh Truk / Hari |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Existing** (0 Truk) | 216 dok | **16,34%** | 10,96% sampai 20,70% | Acuan | 0,0 | 0,0 km |
| **Usulan 1** (1 Truk Reaktif) | 216 dok | **10,71%** | 6,41% sampai 15,74% | -5,63 pp (-34,5%) | 191,7 | 92,9 km |
| **Usulan 2** (1 Truk Hibrid + Bike Angels 20%) | 216 dok | **8,70%** | 5,09% sampai 13,20% | -7,64 pp (-46,8%) | 195,8 | 91,6 km |
| **Usulan 3** (Ekspansi +48 Dok + 1 Truk Hibrid) | 264 dok | **6,93%** | 3,52% sampai 11,43% | -9,41 pp (-57,6%) | 171,6 | 81,9 km |

### Ringkasan Verifikasi dan Validasi
* **Kualitas Bilangan Acak CLCG (N = 100.000):** Uji Kolmogorov-Smirnov `p = 0,2553`, Uji Chi-Square `p = 0,9758`, dan autokorelasi lag-1 `r1 = -0,00405`.
* **Validasi Out-of-Sample (1 sampai 15 September vs 16 sampai 30 September 2026):** Koefisien determinasi `R2 = 0,9800`, koefisien ketidaksamaan Theil `U = 0,0519`, uji KS dua sampel `p = 0,4193`, dan uji Mann-Whitney `p = 0,2471`.
* **Verifikasi Struktural:** 6 dari 6 pengujian unit otomatis lulus (`test_citibike_vv.py`) dan konservasi massa 0 sepeda pada seluruh 500 replikasi.

![Perbandingan 500 Replikasi Monte Carlo](citibike_assets/P_citibike_vv_grafik6_realistic_scenarios_mc.png)

## Struktur Repositori

```text
.
├── citibike_vv_engine.py               # Mesin inti DES, CLCG L'Ecuyer, NHPP, dan modul V&V
├── test_citibike_vv.py                 # Unit test otomatis (6/6 pengujian konservasi & batas dok)
├── run_vv_colab.py                     # Skrip eksekusi 500 replikasi Monte Carlo & ekspor JSON
├── dataset_lampiran/                   # Tabel CSV kapasitas GBFS, matriks jarak, & hasil 500 replikasi
├── web_simulasi_citibike/              # Purwarupa web simulasi 3D (MapLibre GL, GeoJSON, Chart.js)
├── cf_worker/                          # Konfigurasi deployment Cloudflare Workers
└── citibike_assets/                    # Ringkasan JSON terverifikasi, grafik 300 DPI, & tangkapan layar
```

## Cara Menjalankan dan Reproduksi

### 1. Instalasi Dependensi Python
```bash
pip install -r requirements.txt
```

### 2. Menjalankan Pengujian Unit Otomatis
```bash
python test_citibike_vv.py
```

### 3. Menjalankan Purwarupa Web Simulasi Secara Lokal
Buka folder `web_simulasi_citibike/` lalu klik dua kali berkas `buka_web_simulasi.bat`, atau jalankan peladen lokal melalui terminal:
```bash
cd web_simulasi_citibike
python -m http.server 8080
```
Kemudian buka `http://localhost:8080` pada peramban.

## Tim Penyusun

**Kelompok 1, Mata Kuliah Pemodelan Sistem (3111030032)**  
Program Studi Sains Data, Fakultas Sains dan Teknologi, UIN Raden Mas Said Surakarta  
Dosen Pengampu: Febrianta Surya Nugraha, M.Kom.

| Nama Anggota | NIM |
| :--- | :---: |
| Anwar Rohmadi | 247411027 |
| Ahmad Ruhayani Azis | 247411018 |
| Muhammad Thoriq Yusron Muttaqiin | 247411016 |
