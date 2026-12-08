# 🐚 Cambrian Explorer

Aplikasi web untuk mengelompokkan koleksi fosil Kambrium berdasarkan kemiripan komposisi organisme lautnya, memakai **K-Means** dan **Hierarchical Clustering**. Tidak perlu analisis manual.

🔗 **Buka aplikasi:** https://prediksi-app-hgvwrodjger7dcfxyl4fbf.streamlit.app/

Tidak perlu instal apa pun. Jika aplikasi sedang "tidur", klik tombol **Yes, get this app back up** dan tunggu sekitar satu menit.

## Cara memakai

### 1. Pilih data (panel kiri, bagian 1)
- **Mencoba cepat:** centang **Pakai data contoh (sintetis)**. Ini data buatan untuk demo, bukan data fosil asli.
- **Data asli:** klik **Upload**, lalu pilih file CSV hasil unduhan dari [PBDB (Paleobiology Database)](https://paleobiodb.org). Kolom yang dibutuhkan: `collection_no` dan minimal satu kolom taksonomi (`phylum`, `class`, `order`, `family`, atau `genus`). Kolom `max_ma`, `min_ma`, `lat`, dan `lng` bersifat opsional.

### 2. Atur pra-pemrosesan (panel kiri, bagian 2)
Jika bingung, pakai pengaturan bawaan.
- **Hanya umur Kambrium:** menyaring data agar hanya fosil berumur 541 sampai 485,4 juta tahun lalu.
- **Min. takson per koleksi:** koleksi yang isinya terlalu sedikit jenis dibuang.
- **Min. koleksi per takson:** takson yang terlalu jarang ditemukan dibuang.
- **Maks. jumlah takson (fitur):** membatasi jumlah takson yang dipakai untuk perhitungan.
- **Maks. koleksi dianalisis:** sampling acak agar perhitungan tetap cepat.
- **Transformasi komposisi:** cara mengolah jumlah okupansi sebelum clustering.

### 3. Atur clustering (panel kiri, bagian 3)
- **Jumlah cluster (k):** banyaknya kelompok yang ingin dibentuk.
- **Linkage Hierarchical:** metode penggabungan pada Hierarchical Clustering (ward, average, complete).
- **Random seed:** angka acuan agar hasil K-Means bisa diulang.

### 4. Lihat hasil lewat tab di bagian atas halaman
| Tab | Isi |
|---|---|
| **Data** | Ringkasan data (jumlah baris, koleksi, takson, rentang umur) dan grafik takson yang paling sering muncul |
| **Kelompok fosil** | Peta kemiripan koleksi (PCA) untuk K-Means dan Hierarchical, jumlah koleksi per cluster, dan sebaran geografis |
| **Komposisi cluster** | Takson apa saja yang dominan di tiap kelompok |
| **Dendrogram** | Diagram pohon kemiripan antar koleksi |
| **Evaluasi** | Ukuran kualitas pengelompokan (lihat penjelasan di bawah) |
| **Unduh** | Simpan hasil cluster dan evaluasi dalam format CSV |

## Penjelasan tab Evaluasi

- **Silhouette Score:** makin tinggi makin baik (maksimum 1).
- **Davies-Bouldin Index:** makin rendah makin baik (minimum 0).
- **Adjusted Rand Index:** tingkat kesepakatan K-Means dan Hierarchical (1 = identik).
- **Pemilihan k:** grafik skor untuk beberapa nilai k sebagai bantuan memilih jumlah cluster.
- **Confusion Matrix dan kurva ROC-AUC:** label cluster dipakai sebagai target untuk dilatih ulang dengan Random Forest (cross-validation). Hasilnya menunjukkan **seberapa jelas cluster dapat dibedakan satu sama lain**, bukan akurasi terhadap label fosil yang sebenarnya, karena clustering tidak punya label asli. Nilainya cenderung optimistis, jadi gunakan sebagai pelengkap Silhouette dan Davies-Bouldin.

## Catatan

- Tampilan terbaik di laptop atau komputer.
- Jika muncul error setelah mengunggah CSV, periksa bahwa file berasal dari PBDB dan kolom utamanya (koleksi dan taksonomi) masih ada.
- Koordinat pada peta adalah lokasi saat ini, bukan paleokoordinat Kambrium.
- Data contoh bersifat sintetis dan hanya untuk demonstrasi, bukan untuk kesimpulan ilmiah.

## Teknologi

Python, Streamlit, pandas, NumPy, scikit-learn, SciPy, Plotly, dan Matplotlib.
