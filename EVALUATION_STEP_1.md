# Langkah 1 — Modul Evaluasi Kualitas Jawaban

Modul `src/evaluation/evaluator.py` mengevaluasi satu file hasil RAG terhadap pasangan pertanyaan dan jawaban acuan pada `data/evaluation/ground_truth.csv`.

## 1. Isi ground truth

Buka `data/evaluation/ground_truth.csv` menggunakan Excel atau editor teks. Saat ini file berisi satu ground truth pilot sementara untuk pertanyaan DOC01 yang sudah dipakai dalam uji coba. Periksa kembali rumusannya terhadap isi DOC01 sebelum digunakan sebagai data final. Tambahkan satu baris untuk setiap pertanyaan eksperimen. Kolom:

- `question_id`: ID unik, misalnya Q001.
- `document_id`: ID dokumen sumber, misalnya DOC01. Boleh kosong bila tidak digunakan.
- `query`: pertanyaan yang sama persis dengan pertanyaan pada hasil RAG.
- `ground_truth`: jawaban acuan yang sudah diperiksa berdasarkan dokumen sumber.

Jangan mengisi jawaban acuan dengan jawaban hasil generasi sistem. Ground truth harus disusun dan divalidasi secara terpisah.

## 2. Instal dependensi evaluasi

Aktifkan virtual environment proyek di PowerShell, kemudian jalankan:

```powershell
pip install -r requirements-evaluation.txt
```

## 3. Uji evaluasi satu hasil pilot

Dari folder utama `RAG-Research`, jalankan:

```powershell
python -m src.evaluation.evaluator --result "results/pilot_rag/pilot_fixed_size_k3_20261205_145604_963854.json" --dataset "data/evaluation/ground_truth.csv"
```

Untuk uji awal tanpa memanggil model evaluator RAGAS:

```powershell
python -m src.evaluation.evaluator --result "results/pilot_rag/pilot_fixed_size_k3_20261205_145604_963854.json" --dataset "data/evaluation/ground_truth.csv" --skip-ragas
```

Hasil evaluasi disimpan pada `results/evaluation/` dengan format JSON. File hasil pilot asli tidak diubah.

## 4. Metrik yang dihitung

- ROUGE-1 recall, ROUGE-2 recall, dan ROUGE-L recall (mengikuti penekanan ROUGE sebagai metrik recall pada Bab II).
- BLEU-4 dengan smoothing untuk perhitungan tingkat kalimat.
- BERTScore precision, recall, dan F1 menggunakan model multilingual `bert-base-multilingual-cased` untuk teks Indonesia.
- RAGAS: faithfulness, answer relevancy, context precision, dan context recall.

BERTScore mengunduh model transformer pada penggunaan pertama. RAGAS menggunakan API model evaluator dan model embedding sehingga dapat menimbulkan biaya API tambahan.

## Catatan

Modul ini mengevaluasi satu file hasil RAG per eksekusi. Otomatisasi seluruh 9 skenario dan rekap 675 jawaban dibuat pada langkah experiment runner berikutnya, setelah format ground truth dan evaluasi satu sampel dinyatakan berjalan benar.
