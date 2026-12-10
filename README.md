# CONCEPTA

**Intelligent Learning Assistant for Programming Theory**

CONCEPTA adalah asisten belajar teori pemrograman berbasis tanya jawab. Jawaban disusun dari 9 buku kurikulum (Web Development, Python Programming, Artificial Intelligence) dan disertai nama modul serta nomor halaman. Sistem berjalan di komputer Anda menggunakan model bahasa lokal (Qwen2.5 1.5B melalui Ollama), tanpa biaya langganan API.

Disusun oleh Samuel Supardjo (535230002), dengan dosen pembimbing Viny Christanti Mawardi, M.Kom dan Manatap Dolok Lauro Sitorus, M.M.S.I.

## Persyaratan

| Komponen | Minimum | Rekomendasi |
|---|---|---|
| Prosesor | Intel Core i3 / AMD Ryzen 3 (quad-core) | Intel Core i5 / Core Ultra 5 / AMD Ryzen 5 |
| RAM | 8 GB | 16 GB |
| Penyimpanan | 10 GB kosong | 20 GB kosong (SSD) |
| Sistem operasi | Windows 10 (64-bit) | Windows 11 (64-bit) |
| Python | 3.12 | 3.12 |
| Runtime LLM | Ollama for Windows | Ollama for Windows |

Koneksi internet dibutuhkan saat instalasi dan saat aplikasi pertama kali dijalankan (mengunduh model embedding).

## Instalasi

1. Ambil proyek dari GitHub:

   ```
   git clone https://github.com/SamuelSupardjo1/Concepta.git
   cd Concepta
   ```

2. Pasang [Ollama](https://ollama.com/download), lalu unduh model AI:

   ```
   ollama pull qwen2.5:1.5b
   ```

3. Buat lingkungan virtual dan pasang pustaka:

   ```
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   Jika aktivasi ditolak karena Script Execution Policy, jalankan `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, lalu ulangi perintah aktivasi.

4. Taruh 9 file PDF buku kurikulum di folder `knowledge_base/`. Buku tidak disertakan di repositori ini; lihat [knowledge_base/README.md](knowledge_base/README.md).

5. (Opsional) Salin `.env.example` menjadi `.env` jika ingin mengubah pengaturan, misalnya alamat Ollama.

## Menjalankan Aplikasi

1. Pastikan Ollama aktif (ikon alpaka terlihat di system tray). Jika tidak, jalankan `ollama serve`.
2. Dari folder proyek dengan lingkungan virtual aktif, jalankan:

   ```
   streamlit run src/app.py
   ```

3. Buka URL lokal yang muncul di terminal (biasanya http://localhost:8501).

Saat pertama kali dijalankan, CONCEPTA membangun database pencarian dari PDF di `knowledge_base/`. Proses ini memakan waktu beberapa menit dan hanya terjadi sekali. Jika buku diganti, bangun ulang dengan `python scripts/rebuild_vector_db.py`.

## Masalah Umum

| Masalah | Cara mengatasi |
|---|---|
| `ConnectionRefusedError: [WinError 10061]` | Ollama belum aktif. Buka aplikasi Ollama atau jalankan `ollama serve`. |
| `Model 'qwen2.5:1.5b' not found` | Jalankan `ollama pull qwen2.5:1.5b` dengan koneksi internet aktif. |
| `Tidak ada PDF di: ...knowledge_base` | Taruh 9 PDF buku kurikulum di folder `knowledge_base/`. |
| Port 8501 sedang dipakai | Jalankan `streamlit run src/app.py --server.port 8502`. |

## Batasan Sistem

- Jawaban hanya berasal dari 9 buku kurikulum yang sudah diindeks.
- Topik di luar 9 buku tidak dijawab.
- Kode jawaban tugas atau PR tidak diberikan secara utuh untuk disalin.

## Struktur Proyek

```
Concepta/
├── src/
│   ├── app.py              # Antarmuka Streamlit
│   ├── config.py           # Pembaca config.yaml dan .env
│   ├── rag_pipeline.py     # Alur tanya jawab (guardrail, retrieval, validasi, generasi)
│   ├── ingestion/          # Ekstraksi PDF, preprocessing, Content Detection, Structure Chunking
│   ├── storage/            # Embedding, ChromaDB, indeks BM25
│   ├── retrieval/          # Hybrid Retrieval, query expansion, routing, reranker
│   ├── generation/         # Prompt dan pemanggilan Ollama
│   ├── validation/         # AnswerValidator
│   ├── baseline/           # Fixed Chunking (pembanding)
│   └── utils/
├── config/                 # config.yaml dan heuristics.json
├── scripts/
│   └── rebuild_vector_db.py
├── knowledge_base/         # Taruh PDF buku di sini (tidak ikut ke GitHub)
├── .streamlit/config.toml
├── .env.example
├── requirements.txt
└── app.py                  # Alternatif: streamlit run app.py
```
