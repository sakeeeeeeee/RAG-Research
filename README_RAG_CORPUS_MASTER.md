# Master Dataset Korpus RAG — Revisi

Isi paket:
- `corpus_inventory.csv`: profil 25 dokumen akademik.
- `ground_truth.csv`: 75 pertanyaan dan jawaban acuan (Q001–Q075), beserta jenis dan halaman sumber.
- `corpus_validation.csv`: status pemeriksaan, isu, tindakan, dan sumber verifikasi yang tersedia.

## Status dokumen
- **Layak**: dapat dipakai dalam korpus berdasarkan pemeriksaan saat ini.
- **Layak bersyarat**: dapat dipakai dengan memperhatikan catatan; pertanyaan dan ground truth harus tetap dibatasi pada bagian yang jelas dan dapat ditelusuri.

Status bukan klaim bahwa seluruh artikel bebas dari kesalahan atau semua metadata telah diverifikasi secara eksternal. Catatan dalam `corpus_validation.csv` harus dibaca sebelum eksperimen.

## Keputusan khusus
- **DOC03** dipertahankan sebagai artikel pengabdian masyarakat sesuai keputusan pengguna bahwa dokumen tersebut diperbolehkan karena merupakan jurnal dosen pengguna. Catatan mengenai sesi R3–R5 yang masih direncanakan tetap dipertahankan.
- **DOC20** dipertahankan. Metadata diverifikasi ke laman resmi AUTOMATA: Vol. 1 No. 2 (2020), halaman 1–8. Judul dan penulis cocok dengan PDF yang diunggah. DOI/ISSN spesifik artikel tidak dicantumkan karena tidak ditemukan pada sumber yang diperiksa.

## Kompatibilitas Experiment Runner
Kolom wajib `ground_truth.csv` tetap tersedia: `question_id`, `document_id`, `query`, `ground_truth`. Kolom `question_type` dan `source_pages` merupakan informasi tambahan.

`source_pages` mengacu pada nomor halaman PDF yang diaudit, bukan selalu nomor halaman tercetak pada jurnal/prosiding.
