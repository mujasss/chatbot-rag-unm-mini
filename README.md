# Chatbot RAG UNM Mini

Tugas Pertemuan 14 – Sistem Temu Kembali Informasi (RAG dan Sistem Temu Kembali Modern untuk Chatbot AI).

Chatbot RAG mini untuk layanan akademik UNM: 20 dokumen, 10 pertanyaan uji, retrieval Hybrid + Rerank, prompt anti-halusinasi, generation, dan evaluasi manual.

## Isi repositori
- `Pertemuan14.ipynb` – seluruh kode, hasil, dan evaluasi (Indexing → Retrieval → Augmentation → Generation → Evaluasi)
- `requirements.txt` – daftar pustaka Python

## Pipeline
1. **Indexing:** 20 dokumen dipotong per kalimat (maks. 400 kata, overlap 50), diubah menjadi embedding `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensi), disimpan sebagai matriks numpy (cosine similarity). Indeks BM25 dibuat dari chunk yang sama. Chroma tidak dipakai karena menyebabkan crash di laptop pengembang.
2. **Retrieval:** BM25 Top-8 + Dense Top-8 → Reciprocal Rank Fusion (k=60) → filter metadata tahun (dokumen terbaru) → rerank Cross-Encoder `mmarco-mMiniLMv2-L12-H384-v1` → Top-3 chunk.
3. **Augmentation:** prompt berisi peran, batas konteks, respons saat informasi tidak ada, format tiga poin, dan sumber.
4. **Generation:** LLM `gpt-4o-mini` bila `OPENAI_API_KEY` diatur; bila tidak, notebook memakai generator ekstraktif cadangan (menyalin kalimat dari konteks).
5. **Evaluasi:** Context Precision, Context Recall, MRR, Faithfulness, dan Answer Relevance (manual).

## Cara menjalankan
```bash
pip install -r requirements.txt
# opsional, untuk generation dengan LLM (jangan di-commit ke GitHub):
export OPENAI_API_KEY=sk-...        # Windows: set OPENAI_API_KEY=sk-...
```
Buka `Pertemuan14.ipynb` di VS Code/Jupyter lalu **Run All** (butuh internet untuk mengunduh model pada run pertama).

## Hasil ringkas (9 pertanyaan dengan chunk relevan)
| Sistem | CP ternormalisasi | Context Recall@3 | MRR | Usang@3 |
|---|---|---|---|---|
| BM25 | 0,907 | 0,907 | 0,889 | 0,111 |
| Dense | 0,870 | 0,870 | 0,944 | 0,111 |
| Hybrid RRF | 0,907 | 0,907 | 0,889 | 0,111 |
| **Hybrid + Rerank** | **0,963** | **0,963** | **1,000** | **0,000** |

Evaluasi manual: rata-rata Faithfulness 1,000 dan Answer Relevance 0,840. Q10 (di luar dokumen) ditolak dengan benar.

## Catatan
- 20 dokumen adalah **dokumen contoh** yang mengikuti skenario materi kuliah, bukan salinan resmi UNM. Ganti isi variabel `DOCS` di notebook untuk memakai dokumen asli.
- Hasil yang dilaporkan memakai generator ekstraktif (API key belum diatur saat dijalankan).
