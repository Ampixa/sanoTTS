# sanoTTS in 1 QR Code (8,979 parameters · 2,795 bytes)

Every learned weight of this **8,979-parameter neural TTS voice** — plus the **80 DSP synthesizer harmonic phases** — fits inside **one standard Version 40-L QR code (`2,795 bytes`, `2.49 bits/param`)**.

![sanoTTS — 8,979-parameter neural TTS voice inside one QR code](sanotts_9k_qr_poster.png)

**Scan with your phone camera** (opens [`https://ampixa.com/Q#<weights>`](https://ampixa.com/Q)) or decode the PNG completely offline with [`qr_to_tts.py`](qr_to_tts.py). Zero bytes are fetched from any server for model weights.

---

## Verify & run

### 1. Phone camera / browser (live verifier & runner)
Point your camera at [`sanotts_9k_qr.png`](sanotts_9k_qr.png) or [`sanotts_9k_qr_poster.png`](sanotts_9k_qr_poster.png). The QR URL puts all `2,795 bytes` in the URL `#fragment` (`HTTPS://AMPIXA.COM/Q#<BASE43>`), which never leaves your browser; [`snq1.js`](snq1.js) reconstructs the exact `18,342-byte` `SNT1` voice blob locally in RAM and drives `tiny_voice.js` + `nano_dsp.js`.

You can also upload [`sanotts_9k_qr.png`](sanotts_9k_qr.png) directly on [`https://ampixa.com/Q`](https://ampixa.com/Q) — including in Airplane Mode using the built-in phoneme samples.

### 2. Offline Python CLI (zero network for weights)

```bash
# Inspect and verify SHA-256 strictly from the QR PNG (or poster PNG)
python3 qr/qr_to_tts.py --inspect qr/sanotts_9k_qr.png

# Synthesize directly from Piper phoneme IDs (pure numpy + sanotts, zero espeak-ng)
pip install sanotts numpy opencv-python-headless
python3 qr/qr_to_tts.py qr/sanotts_9k_qr.png --ids "1,61,15,61,16,32,20,120,25,31,15,51,2" -o out.wav

# Synthesize arbitrary English text (uses Piper espeak-ng frontend)
pip install "sanotts[piper]>=0.7.1" numpy opencv-python-headless
python3 qr/qr_to_tts.py qr/sanotts_9k_qr.png "Every weight of this voice fits inside a single QR code." -o out.wav

# Dump the reconstructed standard 18,342-byte SNT1 float16 voice blob
python3 qr/qr_to_tts.py --dump-snt1 voice_9k.bin qr/sanotts_9k_qr.png
```

### Verification digests
- **QR format:** Version 40-L (`177×177` modules, `4,214` URL chars, verified bit-exact via OpenCV + Node `jsQR` + `snq1.js`)
- **`SNQ1` payload:** `2,795 bytes` (`2.49 bits/param`) — SHA-256 `9159ef7b08205096f17a935fba96da8ab4bfd9dc6f9aa1a8055e1b637da70bbe`
- **Reconstructed `SNT1` blob:** `18,342 bytes` (`8,979` float16 weights + `80` float32 synth phases) — SHA-256 `cb102ca85ebd695099e3c3780ee01c9bc79cf53c838fd51308c1d984c394419c`

---

## 200-sentence benchmark (same held-out English set)

Evaluated end-to-end on the same 200 unseen English sentences with **Qwen3-ASR 1.7B** (WER) and **UTMOS22 strong** (naturalness):

| Model | Params | Stored size | WER (200 EN) | UTMOS22 (mean) | UTMOS22 (med · p10–p90) |
|---|---:|---:|---:|---:|---|
| `en-hfc-nano` (shipped `0.7.0`) | 110,143 | 203 KB (`q8/f16`) | 3.89% | 4.19 | — |
| `en-hfc-26k` (shipped `0.7.1`) | 26,435 | 53.3 KB (`f16`) | 4.23% | 3.69 | 3.69 (3.36–3.99) |
| `9.0k` baseline (16-bit weights) | 8,979 | 18.3 KB (`f16`) | 6.09% | 2.92 | — |
| **`9.0k` in 1 QR (this QR)** | **8,979** | **2,795 B (`V40-L`)** | **11.04%** | **2.46** | **2.45 (2.17–2.79)** |

---

## What is inside the 8,979 weights (+ 80 phases) — and what stays outside

| Component | Params | Stored in QR? | Role |
|---|---:|---|---|
| Phoneme embedding + projection (`emb`, `proj`) | 1,544 | Yes | 69 active English phonemes (97 unused slots skipped via 21 B bitmask) |
| Token encoder (`2×` ConvNeXt-1D blocks, `d=24`) | 2,832 | Yes | Phoneme context & coarticulation |
| Duration predictor (`dur`) | 25 | Yes | Predicts frame length of each phoneme |
| In-phoneme position encoder (`pos`) | 96 | Yes | Progress & log-duration inside each phoneme |
| Acoustic frame network (`2×` ConvNeXt-1D blocks) | 2,832 | Yes | Smooth frame-by-frame acoustic trajectory |
| Acoustic control head (`head`, `24 → 66`) | 1,650 | Yes | Pitch (`f0`), voicing, 40 harmonic bands + 24 noise bands directly |
| Synthesizer harmonic phases (`theta`) | 80 | Yes | Fixed 4-bit initial phases for the DSP synth |
| **Inference runtime & DSP math** | 0 | Outside (`sanoTTS`) | Parameter-free harmonic-plus-noise synthesizer (`tiny_voice.js`, `nano_tiny.py`, `snt_tiny.c`) |
| **Text-to-phoneme frontend** | — | Outside (`espeak-ng`) | Converts raw English spelling to Piper phoneme IDs (`11.6 MB` WASM in browser; not needed in phoneme-ID mode) |

## Files in this folder
- [`sanotts_9k_qr.png`](sanotts_9k_qr.png) — standalone `1480×1480` scannable Version 40-L QR PNG (`26 KB`)
- [`sanotts_9k_qr.svg`](sanotts_9k_qr.svg) — vector QR SVG
- [`sanotts_9k_qr_poster.png`](sanotts_9k_qr_poster.png) — editorial poster card with 1:1 native scannable QR embedded
- [`qr_to_tts.py`](qr_to_tts.py) — standalone offline Python verifier & speech synthesizer CLI
- [`snq1.js`](snq1.js) — zero-dependency JavaScript `SNQ1 → SNT1` decoder (bit-exact SHA-256 parity with Python)

For commercial use or licensing inquiries, please contact Ampixa Labs (`ashish@ampixa.com` / https://ampixa.com).
