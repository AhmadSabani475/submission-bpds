# Proyek Akhir: Menyelesaikan Permasalahan Institusi Pendidikan

## Business Understanding

Jaya Jaya Institut merupakan salah satu institusi pendidikan perguruan tinggi yang telah berdiri sejak tahun 2000 dan telah mencetak banyak lulusan dengan reputasi baik. Namun, institusi ini menghadapi tantangan serius berupa tingginya jumlah mahasiswa yang tidak menyelesaikan pendidikan (*dropout*).

Berdasarkan data historis mahasiswa pada `data.csv` yang terdiri dari **4.424 mahasiswa**, tercatat sebanyak **1.421 mahasiswa (32,12%)** berstatus *dropout* (`Dropout`), **2.209 mahasiswa (49,93%)** telah lulus (`Graduate`), dan **794 mahasiswa (17,95%)** masih berstatus aktif (`Enrolled`). Tingkat *dropout* yang mencapai hampir sepertiga dari total mahasiswa berpotensi menurunkan reputasi institusi, mengurangi efisiensi operasional akademik, serta merugikan mahasiswa secara finansial maupun karier. Oleh karena itu, manajemen Jaya Jaya Institut membutuhkan pendekatan berbasis data untuk memahami faktor pendorong *dropout* dan mendeteksi mahasiswa berisiko sedini mungkin agar dapat diberikan bimbingan serta intervensi tepat waktu.

### Permasalahan Bisnis

1. Tingginya angka *dropout* mahasiswa (**32,12%** dari total 4.424 mahasiswa) yang berisiko menurunkan reputasi institusi dan efisiensi operasional akademik.
2. Belum teridentifikasinya secara sistematis faktor-faktor utama—baik akademik, finansial, maupun demografis—yang paling kuat mendorong terjadinya *dropout*.
3. Belum tersedianya *business dashboard* pemantauan dan sistem deteksi dini (*early warning system*) untuk mengidentifikasi mahasiswa aktif (`Enrolled`) yang berisiko *dropout* agar dapat diberikan bimbingan dan intervensi sejak awal.

### Cakupan Proyek

1. Pemahaman data dan *Exploratory Data Analysis* (EDA) pada dataset `data.csv` (4.424 baris, 37 kolom), mencakup pemeriksaan kualitas data (*missing values*, data duplikat, serta konsistensi jumlah mata kuliah lulus terhadap yang diambil) dan analisis pola distribusi target maupun fitur.
2. *Data preparation*: menyaring data latih dan uji ke status final `Graduate` (2.209) dan `Dropout` (1.421) dengan total 3.630 data; memilih 11 fitur utama (profil/demografis, keuangan, serta performa akademik semester 1 dan 2); melakukan *stratified train-test split* 80:20 (2.904 data latih, 726 data uji); serta menerapkan standardisasi (`StandardScaler`) dan penyeimbangan kelas (`SMOTE`) di dalam `imblearn` `Pipeline` agar bebas dari *data leakage*.
3. Pemodelan dan evaluasi komparatif antara **Logistic Regression** dan **Random Forest** menggunakan `GridSearchCV` (5-fold CV, metrik F1), dilanjutkan penyimpanan model terbaik beserta daftar fiturnya ke `model/dropout_model.joblib`.
4. Penilaian risiko (*scoring*) terhadap seluruh **794 mahasiswa aktif (`Enrolled`)** menjadi `Risk_score` dan pengelompokan ke tingkat risiko `Risk_level` (`Rendah` < 30%, `Sedang` 30%–59%, `Tinggi` ≥ 60%), lalu mengekspor seluruh data ke `dashboard_data.csv` sebagai sumber data *Business Dashboard* (Metabase).
5. Pembangunan prototipe aplikasi web deteksi dini risiko *dropout* menggunakan **Streamlit** (`app.py`).
6. Perumusan kesimpulan berbasis data dan rekomendasi *action items* strategis bagi manajemen Jaya Jaya Institut untuk menekan angka *dropout*.

### Persiapan

**Sumber data:** `data.csv` — dataset performa mahasiswa Jaya Jaya Institut (4.424 baris, 37 kolom, pemisah titik koma `;`), bersumber dari dataset Dicoding / UCI *Predict Students' Dropout and Academic Success*.

**Setup environment:**

```bash
# 1. Buat dan aktifkan virtual environment (opsional namun disarankan)
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

# 2. Instal seluruh dependensi aplikasi dan pemodelan
pip install -r requirements.txt
```

Paket utama yang tercantum di `requirements.txt`: `scikit-learn==1.7.2`, `imbalanced-learn==0.14.1`, `pandas>=2.3.3,<3.0`, `numpy==2.3.3`, `joblib==1.5.2`, dan `streamlit`.

> **Catatan:** Apabila ingin menjalankan ulang proses EDA, pelatihan model, serta menghasilkan ulang `model/dropout_model.joblib` dan `dashboard_data.csv`, jalankan seluruh sel pada [notebook.ipynb](notebook.ipynb) (instal paket visualisasi & notebook terlebih dahulu dengan `pip install matplotlib seaborn jupyter`).

## Business Dashboard

*Business dashboard* dibangun menggunakan **Metabase** dengan sumber data dari `dashboard_data.csv` (4.424 baris mahasiswa dengan label kategori yang mudah dibaca, dilengkapi kolom `Risk_score` dan `Risk_level` hasil prediksi model untuk seluruh 794 mahasiswa aktif berstatus `Enrolled`).

Dashboard ini dirancang agar tim manajemen dan akademik dapat memantau kondisi mahasiswa secara menyeluruh serta menentukan prioritas intervensi. Informasi utama yang disajikan meliputi:

- **Ringkasan komposisi status mahasiswa:** `Graduate` **2.209 (49,93%)**, `Dropout` **1.421 (32,12%)**, dan `Enrolled` **794 (17,95%)**.
- **Segmentasi tingkat risiko mahasiswa aktif (`Enrolled`):**
  - Risiko **Tinggi** (≥ 60%): **361 mahasiswa (45,5%)**
  - Risiko **Sedang** (30%–59%): **220 mahasiswa (27,7%)**
  - Risiko **Rendah** (< 30%): **213 mahasiswa (26,8%)**
- **Perbandingan rasio *dropout* berdasarkan faktor utama:**
  - **Finansial:** kelancaran pembayaran UKT (`Tuition_fees_up_to_date`), status tunggakan utang (`Debtor`), dan status penerima beasiswa (`Scholarship_holder`).
  - **Demografis:** rasio *dropout* berdasarkan jenis kelamin (`Gender`), dilengkapi profil usia saat mendaftar (`Age_at_enrollment`) pada tabel daftar prioritas bimbingan.
  - **Akademik:** jumlah mata kuliah diambil/lulus serta rata-rata nilai pada semester 1 dan semester 2.
- **Filter interaktif & daftar prioritas:** dilengkapi 4 filter (`Status Mahasiswa`, `Status UKT`, `Penerima Beasiswa`, dan `Tingkat Risiko`) serta tabel **Daftar Prioritas Bimbingan** yang telah difilter khusus untuk **361 mahasiswa aktif Risiko Tinggi** dan diurutkan dari `Risk_score` tertinggi.

![Business Dashboard Jaya Jaya Institut](ahmad_rizki_sabani5-dashboard.png)

Dashboard beserta *database instance* Metabase telah diekspor pada berkas `metabase.db.mv.db`. Setelah menjalankan Metabase menggunakan berkas tersebut (umumnya pada `http://localhost:3000`), Anda dapat masuk menggunakan kredensial berikut:

- **Email:** `sabanirizki275@gmail.com`
- **Password:** `ahmadSukses05`

## Menjalankan Sistem Machine Learning

Prototipe *Early Warning System* dibangun menggunakan **Streamlit** ([app.py](app.py)) dan memuat model terbaik `LogisticRegression` dari `model/dropout_model.joblib`. Aplikasi ini memungkinkan tim akademik memasukkan data seorang mahasiswa secara langsung untuk memperoleh estimasi probabilitas *dropout*, rasio kelulusan mata kuliah semester 1, kategori risiko, serta rekomendasi tindak lanjut awal.

**Fitur input (11 variabel dalam 3 kelompok):**

- **Profil:** Usia saat mendaftar (`17–70`), Jenis kelamin (`Perempuan` / `Laki-laki`), Nilai masuk (`0–200`).
- **Keuangan:** Uang kuliah lancar (`Ya` / `Tidak`), Punya tunggakan utang (`Ya` / `Tidak`), Penerima beasiswa (`Ya` / `Tidak`).
- **Akademik:** MK diambil semester 1 (`0–30`), MK lulus semester 1 (`0–30`), Nilai rata-rata semester 1 (`0–20`), MK lulus semester 2 (`0–30`), Nilai rata-rata semester 2 (`0–20`).

Aplikasi dilengkapi validasi input dasar (mencegah jumlah **MK lulus semester 1** melebihi **MK diambil semester 1**) dan mengelompokkan hasil prediksi ke dalam tiga ambang risiko:

- **Risiko Tinggi (≥ 60%):** Jadwalkan bimbingan secepatnya dengan dosen wali dan cek status administrasi.
- **Risiko Sedang (30%–59%):** Pantau kehadiran dan hubungi dosen wali untuk evaluasi mata kuliah.
- **Risiko Rendah (< 30%):** Lanjutkan pemantauan rutin sesuai jadwal akademik.

Jalankan prototipe secara lokal dengan perintah berikut:

```bash
streamlit run app.py
```

Setelah dijalankan, aplikasi dapat diakses melalui browser pada alamat lokal yang ditampilkan di terminal (umumnya `http://localhost:8501`).

Link prototype: [Aplikasi Deteksi Dini Risiko Dropout (Streamlit)](https://submission-bpds-mevdbrf8sbfbjbgh5v6qgg.streamlit.app/)

## Conclusion

Berdasarkan hasil eksplorasi data, pemodelan *machine learning*, dan evaluasi terhadap 4.424 data mahasiswa Jaya Jaya Institut, diperoleh beberapa temuan utama:

1. **Kualitas Data & Gambaran Umum:** Dataset terdiri dari 4.424 baris dan 37 kolom yang bersih tanpa *missing value*, data duplikat, maupun inkonsistensi jumlah mata kuliah lulus terhadap yang diambil. Secara keseluruhan, **1.421 mahasiswa (32,12%)** mengalami *dropout*, **2.209 (49,93%)** lulus, dan **794 (17,95%)** masih aktif.
2. **Faktor Akademik sebagai Prediktor Paling Kuat:** Berdasarkan EDA dan bobot koefisien model *Logistic Regression* (fitur terstandardisasi), jumlah mata kuliah yang diambil/lulus serta capaian nilai semester 1 dan 2 menjadi pembeda terbesar antara mahasiswa *dropout* dan lulus:
   - `Curricular_units_1st_sem_enrolled` (koefisien **+2,6269**), `Curricular_units_2nd_sem_approved` (**-2,3057**), `Curricular_units_1st_sem_approved` (**-2,1713**), dan `Curricular_units_2nd_sem_grade` (**-0,7572**).
   - Mahasiswa *dropout* rata-rata hanya lulus **2,55 MK** di semester 1 (dari rata-rata **5,82 MK** yang diambil, nilai rata-rata **7,26**) dan menurun menjadi **1,94 MK** di semester 2 (nilai rata-rata **5,90**). Sebaliknya, lulusan rata-rata lulus **6,23 MK** (dari **6,67 MK**, nilai rata-rata **12,64**) di semester 1 dan **6,18 MK** (nilai rata-rata **12,70**) di semester 2.
3. **Faktor Finansial:** Kendala keuangan memiliki korelasi kuat terhadap tingginya tingkat *dropout*:
   - Mahasiswa dengan pembayaran UKT tidak lancar mencatat tingkat *dropout* **86,6%** (vs **24,7%** pada mahasiswa dengan UKT lancar).
   - Mahasiswa berstatus penunggak utang (`Debtor`) memiliki tingkat *dropout* **62,0%** (vs **28,3%** non-penunggak).
   - Sebaliknya, penerima beasiswa hanya mengalami *dropout* **12,2%** (vs **38,7%** non-penerima beasiswa).
4. **Faktor Demografis:** Rata-rata usia masuk mahasiswa *dropout* lebih tinggi (**26,07 tahun** vs **21,78 tahun** pada lulusan), dan tingkat *dropout* mahasiswa laki-laki (**45,1%**) lebih tinggi dibandingkan mahasiswa perempuan (**25,1%**).
5. **Performa Model & Profil Risiko Mahasiswa Aktif:** Model **Logistic Regression** (`C=1`) terpilih dibandingkan *Random Forest* (`max_depth=10`) karena keduanya memiliki akurasi **92%** dan F1-score *Dropout* **0,90**, namun *Logistic Regression* unggul pada **recall kelas Dropout (0,92 vs 0,88)** sehingga meminimalkan mahasiswa berisiko yang terlewat. Dari hasil *scoring* terhadap **794 mahasiswa aktif (`Enrolled`)**, teridentifikasi:
   - **361 mahasiswa (45,5%) Risiko Tinggi**, **220 (27,7%) Risiko Sedang**, dan **213 (26,8%) Risiko Rendah**.
   - Pada kelompok **361 mahasiswa Risiko Tinggi**, sebanyak **330** bukan penerima beasiswa, **71** berstatus penunggak utang, dan **36** memiliki UKT tidak lancar, dengan rata-rata kelulusan mata kuliah semester 1 hanya **3,33 MK** (nilai **10,24**) dan turun menjadi **2,81 MK** (nilai **10,13**) pada semester 2.

### Rekomendasi Action Items

Berdasarkan temuan di atas, berikut beberapa rekomendasi *action items* konkret dan terukur yang dapat dijalankan Jaya Jaya Institut untuk menekan angka *dropout* (baseline **32,12%**):

- **Aktivasi Protokol Intervensi Dini bagi Mahasiswa Aktif Berisiko Tinggi:** Segera jadwalkan sesi bimbingan wajib bersama dosen wali dan konselor akademik di awal semester bagi **361 mahasiswa aktif Risiko Tinggi (≥ 60%)**, serta lakukan pemantauan kehadiran dan capaian berkala bagi **220 mahasiswa Risiko Sedang (30%–59%)** dengan memanfaatkan *dashboard* Metabase dan aplikasi Streamlit sebagai acuan prioritas.
- **Restrukturisasi Pembayaran UKT & Penanganan Proaktif Tunggakan:** Sediakan opsi skema cicilan fleksibel, penundaan jatuh tempo bersyarat, dan sistem pengingat pembayaran dini sebelum jatuh tempo—dengan prioritas segera pada **36 mahasiswa aktif Risiko Tinggi dengan UKT tidak lancar** dan **71 mahasiswa berstatus penunggak utang** (mengingat kelompok UKT tidak lancar historisnya mencatat *dropout* **86,6%** dan penunggak utang **62,0%**).
- **Perluasan Skema Beasiswa Retensi & Bantuan Finansial Tepat Sasaran:** Perluas alokasi beasiswa berbasis kebutuhan/retensi maupun program kerja paruh waktu kampus (*campus work-study*) dengan target awal **330 mahasiswa aktif Risiko Tinggi yang belum menerima beasiswa**, mengingat penerima beasiswa memiliki tingkat *dropout* jauh lebih rendah (**12,2%** vs **38,7%**).
- **Program Pendampingan Akademik Tahun Pertama (*First-Year Support*) & Evaluasi Beban SKS:** Tetapkan ambang peringatan akademik otomatis segera setelah nilai semester 1 keluar (misalnya rasio kelulusan MK < 70% atau nilai rata-rata < 10) untuk mengarahkan mahasiswa ke kelas remedial, *peer tutoring*, dan peninjauan ulang beban SKS semester 2 agar kesulitan belajar di tahun pertama tidak berakumulasi menjadi *dropout*.
- **Dukungan Fleksibel bagi Mahasiswa Usia Lebih Tinggi & Pendampingan Kelompok Rentan:** Hadirkan skema belajar yang lebih fleksibel (kelas malam atau *hybrid*), program *mentoring* sebaya, serta bimbingan karier/manajemen waktu bagi mahasiswa yang masuk pada usia lebih tinggi (rata-rata usia *dropout* **26,07 tahun**), disertai pendekatan *engagement* dan pendampingan khusus bagi mahasiswa laki-laki yang mencatat tingkat *dropout* lebih tinggi (**45,1%**).
- **Integrasi Sistem Deteksi Dini & Evaluasi Berkala Berbasis Data:** Integrasikan pipeline *scoring* (`model/dropout_model.joblib`) dan *dashboard* Metabase secara langsung dengan sistem akademik (SIAKAD) serta bagian keuangan di setiap akhir semester. Tetapkan evaluasi rutin per semester untuk mengukur dampak program intervensi, dengan indikator keberhasilan berupa penurunan tingkat *dropout* dari baseline **32,12%** serta pergeseran proporsi mahasiswa aktif dari kategori **Risiko Tinggi** ke **Risiko Sedang/Rendah**.
