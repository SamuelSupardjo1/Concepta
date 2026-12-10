# knowledge_base

Taruh 9 buku kurikulum (file PDF) di folder ini sebelum menjalankan CONCEPTA.

Buku-buku ini tidak disertakan di GitHub karena tidak boleh dipublikasikan. Mintalah filenya kepada pengelola kursus atau pembuat aplikasi.

Saat aplikasi pertama kali dijalankan, CONCEPTA membaca semua PDF di folder ini dan membangun database pencarian di `data/chroma/` secara otomatis. Proses ini hanya terjadi sekali.

Jika isi folder ini diubah (buku ditambah atau diganti), bangun ulang database dengan perintah:

```
python scripts/rebuild_vector_db.py
```
