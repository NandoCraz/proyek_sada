PAKET LAPORAN PROSADA

1. Ekstrak ZIP, lalu buka folder Prosada_EDA.
2. Buka EDA_Prosada.ipynb dari folder tersebut.
3. Pilih kernel Python dan jalankan Run All.

DEPENDENSI
python -m pip install -r requirements.txt

Environment saat pembuatan: Python 3.14.0.

ISI
EDA_Prosada.ipynb: notebook beserta output tabel dan grafik.
prosada_sentiment.py: integrasi OpenAI dan pembacaan label tersedia.
wisata-jawa-timur-1000-normalized.pretty.json: data induk Google Maps.
aggregated-google-maps/: seluruh CSV tren mingguan, indeks, dan manifest.
rata_rata_tren_wisata3.csv: ringkasan tren yang digunakan pada core.
wisata-metadata-reviews-2025-awal-2026-labeled.json: label review tersedia.
wisata-rata-trends.json: referensi validasi scoring.
hasil_prosada/: output review sentimen dan scoring yang sudah siap.

Notebook menggunakan jalur relatif terhadap folder paket.
Mode bawaan memakai 9.172 anotasi yang tersedia sehingga tidak memerlukan
API key atau pemanggilan inferensi OpenAI baru untuk menjalankan laporan.
Untuk inferensi API baru, gunakan OPENAI_API_KEY yang valid pada environment
dan sesuaikan PANGGIL_OPENAI serta GUNAKAN_HASIL_SIAP pada notebook.
