# Cambrian Explorer

Aplikasi Streamlit untuk membandingkan kemiripan komposisi organisme laut pada koleksi fosil
Kambrium (data PBDB) dengan **K-Means** dan **Hierarchical Clustering**.

## Struktur

```
cambrian_explorer/
├── app.py                 # antarmuka Streamlit
├── cambrian_core.py       # logika: baca data, matriks, clustering, evaluasi (tanpa Streamlit)
├── demo_data.py           # pembangkit data contoh SINTETIS
├── requirements.txt
└── data/contoh_data_pbdb_sintetis.csv
```

## Menjalankan di komputer (aplikasi unduhan)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Browser akan terbuka di `http://localhost:8501`.

## Menjalankan sebagai aplikasi web

1. Unggah folder ini ke repositori GitHub.
2. Di [share.streamlit.io](https://share.streamlit.io) pilih repositori, *main file* = `app.py`.
3. Streamlit Community Cloud memasang `requirements.txt` otomatis dan memberi tautan publik.

## Format data

CSV **Occurrences** dari [paleobiodb.org](https://paleobiodb.org) (filter waktu: Cambrian; aktifkan
keluaran Taxonomy dan Coordinates). Baris metadata di atas header dikenali otomatis.

| Kolom | Status |
|---|---|
| `collection_no` | wajib |
| salah satu dari `phylum`, `class`, `order`, `family`, `genus` | wajib |
| `max_ma`, `min_ma` | opsional (saring umur Kambrium) |
| `lat`, `lng` | opsional (peta) |

## Alur analisis

1. **Matriks koleksi × takson**: jumlah okupansi tiap takson per koleksi. Takson jarang dan koleksi
   miskin takson dibuang (ambang diatur di panel kiri).
2. **Transformasi**: Hellinger (akar proporsi, disarankan untuk data komposisi), proporsi relatif,
   atau presence/absence.
3. **Clustering** pada matriks hasil transformasi: K-Means (`n_init=10`) dan Agglomerative
   (linkage ward/average/complete, jarak Euclidean).
4. **Visualisasi**: peta PCA 2D, peta geografis, komposisi rata-rata per cluster, dendrogram
   (garis merah = potongan pada k).
5. **Evaluasi**: Silhouette Score (↑ lebih baik), Davies-Bouldin Index (↓ lebih baik),
   grafik skor untuk k = 2–10, dan Adjusted Rand Index antar algoritma.

## Catatan penting

- Nomor cluster Hierarchical **diselaraskan** dengan K-Means (algoritma Hungarian) hanya agar warna
  sebanding; pengelompokannya tidak berubah.
- PCA 2D hanya alat bantu visual. Clustering dilakukan pada matriks penuh, jadi dua titik yang
  tampak berdekatan di plot belum tentu satu cluster.
- Batas umur Kambrium (541–485,4 Ma) ada di `cambrian_core.py` (`CAMBRIAN_OLDEST_MA`,
  `CAMBRIAN_YOUNGEST_MA`) dan bisa disesuaikan.
- Koordinat pada peta adalah lokasi saat ini, bukan paleokoordinat.
- Data contoh bersifat **sintetis** (cluster-nya sengaja mudah dipisahkan) dan hanya untuk uji
  aplikasi. Data PBDB asli akan jauh lebih berantakan, dan skor evaluasi akan lebih rendah.
