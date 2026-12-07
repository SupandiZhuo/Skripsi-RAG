# Laporan Progres Penelitian (untuk Bimbingan)

Terakhir diperbarui: 2026-11-18. Dokumen ini merangkum hasil yang telah diperoleh
dan pekerjaan tersisa. Klaim empiris mengikuti batas di `RESEARCH_SCOPE.md` dan
`LIMITATIONS.md`.

Catatan untuk versi aplikasi saat ini: laporan ini mengarsipkan rencana dan
konfigurasi November 2026. Aplikasi sekarang memakai Gemini untuk inferensi.
Penggunaan Gemini dengan data perusahaan memerlukan izin pemrosesan cloud
tersendiri. Lihat panduan [penggunaan](USAGE.md) dan [metodologi](METHODOLOGY.md)
untuk alur saat ini.

## 1. Hasil yang telah diperoleh

### 1.1 Implementasi sistem (selesai)

- Pipeline lengkap: Acunetix CSV → NVD API → CPE applicability → retrieval
  RAG ter-filter aset → model → CVSS Environment deterministik → prioritas.
- Technical Severity dan Organizational Priority tetap terpisah
  (`organizational_priority.py` v2.0; rubrik lama disimpan sebagai baseline).
- Model tidak pernah menghitung angka CVSS; skor dari library `cvss`.
- Bukti RAG (accepted/rejected evidence, sitasi tervalidasi) tersimpan pada
  output dan history.
- 21 file test; suite offline lulus tanpa dependensi data proyek.

### 1.2 Keputusan metodologi (bimbingan terbaru)

| Keputusan | Konsekuensi |
|---|---|
| Izin perusahaan hanya untuk pengumpulan data, tidak mencakup cloud | Eksperimen E1–E3 memakai **model lokal (Ollama)**; konteks organisasi tidak keluar mesin |
| Studi kasus simulatif yang direkonstruksi dari referensi perusahaan (di-ACC dosen) | Klaim dibatasi: *case study yang dimodelkan dari referensi organisasi nyata*; metadata tetap `is_synthetic=true` |
| Anotator tunggal (peneliti) + dosen pembimbing mereview/adjudikasi label | Label adalah *reference labels* hasil prosedur rubrik eksplisit dari [1], bukan klaim multi-expert; keterbatasan dilaporkan di Bab Hasil |
| 3–5 skenario evaluasi | Analisis gaya *case study* dengan rantai bukti penuh per kasus; bukan klaim statistik agregat |

Referensi label: [1] FIRST, *Common Vulnerability Scoring System version 3.1:
Specification document*, 2019. https://www.first.org/cvss/v3-1/specification-document

### 1.3 Fase 0 — dukungan model lokal (selesai 2026-11-18)

Perubahan agar penilaian kontekstual dapat berjalan tanpa mengirim konteks
organisasi ke cloud:

- `src/skripsi_rag/llm_assessment.py`: parameter `provider` (`gemini` | `ollama`);
  jalur lokal via `langchain_ollama.ChatOllama`; validasi skema Pydantic dan
  pemeriksaan sitasi **tidak dilonggarkan**.
- `src/skripsi_rag/pipeline.py`, `src/skripsi_rag/va_batch.py`: provider
  diteruskan; consent cloud hanya wajib untuk provider `gemini`; audit trail
  kini mencatat `llm_provider` aktual.
- `src/skripsi_rag/ui.py`: Settings menyediakan pilihan provider; Ollama cukup
  nama model tanpa API key.
- `evaluation/config.py`, `evaluation/run_experiments.py`, `evaluation/config.json`:
  konfigurasi eksperimen menyimpan `provider`; runner tidak menuntut
  `--allow-cloud` untuk provider lokal.
- `pyproject.toml`: dependensi baru `langchain-ollama>=0.1` (terpasang 1.1.0).
- `.env.example`, `README.md`: opsi lokal terdokumentasi.
- `tests/test_local_provider.py` (baru): kontrak offline pemilihan provider.

Validasi: `pytest -q` → **398 passed, 11 subtests passed**. Empat kegagalan
(`test_cpe_correctness.py` ×2, `test_evaluation_infrastructure.py` ×2) sudah ada
sebelum perubahan dan disebabkan arsip snapshot NVD publik yang tidak di-bundle
(lihat `README.md` bagian "Tests and research status").

Cara menjalankan konfigurasi model lokal pada versi November 2026:

```powershell
ollama serve  # atau pastikan Ollama berjalan
ollama pull llama3.1
# jalankan aplikasi, pilih provider "ollama" di Settings
python -m streamlit run app.py
# eksperimen E1-E3 lokal: set "provider": "ollama" di evaluation/config.json,
# tanpa flag --allow-cloud dan tanpa API key
```

## 2. Pekerjaan yang tersisa (rencana Fase 1–5)

| Fase | Pekerjaan | Status |
|---|---|---|
| 1 | Dataset studi kasus simulatif: profil aset + inventaris software (CPE 2.3) + context JSONL sesuai `DATA_COLLECTION.md`; validasi `--validate-only` lalu ingest; bekukan 3–5 skenario + snapshot NVD | **Kerangka siap** (`data/private/case_study/` + template); **tertunda data mentah referensi perusahaan dari peneliti** |
| 2 | Instrumen anotasi: rubrik penurunan CR/IR/AR eksplisit dari [1] + kriteria operasional; formulir per skenario; anotasi → review dosen → file label final (terpisah dari model input); label relevansi retrieval | **Instrumen selesai** (`docs/ANNOTATION_INSTRUMENT.md`); anotasi menunggu dataset Fase 1 |
| 3 | Bekukan split validasi/test per grup aset; seleksi threshold retrieval di data validasi (menggantikan 0.15 heuristic di `evaluation/config.json`); review bobot prioritas dosen | **Belum** |
| 4 | Jalankan E0–E3 dengan provider lokal di split test; analisis per kasus (applicability matrix, Hit@K/MRR, kesepakatan CR/IR/AR, MAE skor Environmental vs label, prioritas deterministik vs label); inspeksi error/Unknown | **Belum** |
| 5 | Bab Hasil gaya case study + keterbatasan eksplisit (anotator tunggal, studi kasus simulatif, n kecil) | **Belum** |

## 3. Catatan lingkungan (terbuka)

- **Teratasi 2026-11-18**: `uv.lock` kini memuat `langchain-ollama 1.1.0`
  (149 paket ter-resolve) dan environment `.venv` Python 3.12.14 telah dibuat
  via `uv sync --locked`; suite test lulus di environment tersebut
  (398 passed; 4 kegagalan pra-ada akibat arsip NVD, lihat §1.3).
- Empat test bergantung arsip snapshot NVD publik yang perlu diunduh sekali
  (prosedur di `docs/DEVELOPMENT.md`).
