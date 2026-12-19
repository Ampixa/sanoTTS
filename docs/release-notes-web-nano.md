# Release notes: sanoTTS 0.7.0, browser demo, and sanotts-web 0.4.0

Date: 2026-12-13.

## Highlights

- **Twelve ~110k-parameter nano voices across ten languages** (~215 KB each, 24 kHz, streaming, harmonic-plus-noise
  decoder): English (`amy-nano`, `hfc-nano`, `kristin-nano`), German (`de-nano` / `german-nano`), French
  (`fr-nano` / `french-nano`), Spanish (`es-nano` / `spanish-nano`), Italian (`it-nano` / `italian-nano`),
  Vietnamese (`vi-nano` / `vietnamese-nano`), Russian (`ru-nano` / `russian-nano`), Hindi (`hi-nano` / `hindi-nano`),
  Indonesian (`id-nano` / `indonesian-nano`), and Nepali (`ne-nano` / `nepali-nano`).
- **`heart` upgraded to 888k parameters** (`heart-dsp/`, 3.44 MB, streaming harmonic-plus-noise decoder, UTMOS 4.05,
  plain WER 2.83% / symbols WER 6.23%); the previous 2.27M voice remains available as `heart-2p27m`.
- **Unified `master` and `release-0.6.0` runtime** into `sanotts 0.7.0` (42 voices in the registry; pure-numpy MIT
  core with optional `piper`, `espeak`, and `all` extras).
- **`sanotts-web 0.4.0` (npm)** ships `dist/` built cleanly from `web/` (including `nano_piper_voice.js`,
  `nano_front.js`, `nano_dsp.js`, `piper_front.js`, and `snt_g2p_piper18.{js,wasm,data}`) and supports all twelve
  nano voices out of the box via `synthesize()` and `synthesizeStream()`.
- **Browser demo (`web/`)** defaults to the 110k nano voice for English (amy/hfc/kristin), German, French, Spanish,
  Italian, Vietnamese, Russian, Hindi, Indonesian, and Nepali, while keeping all classic voices selectable as size
  chips.

## Evaluation (200 held-out sentences per language, Qwen3-ASR-1.7B WER & UTMOS22-strong)

| Voice (Python / Web) | Language | Params | WER plain / symbols | UTMOS plain |
|---|---|---:|---|---:|
| `heart` | English (Heart) | 888,097 | 2.83% / 6.23% | 4.05 |
| `hfc-nano` | English (HFC) | 110,143 | 3.89% / 4.03% | 4.19 |
| `amy-nano` | English (Amy) | 110,143 | 4.06% plain | 4.04 |
| `kristin-nano` | English (Kristin) | 109,630 | 4.57% / 5.14% | 4.12 |
| `de-nano` / `german-nano` | German | 110,143 | 8.33% / 11.41% | – |
| `fr-nano` / `french-nano` | French | 110,143 | 7.13% / 10.54% | 2.74 |
| `es-nano` / `spanish-nano` | Spanish | 110,143 | 5.12% / 8.44% | 2.18 |
| `it-nano` / `italian-nano` | Italian | 110,143 | 4.95% / 6.69% | 2.91 |
| `id-nano` / `indonesian-nano` | Indonesian | 109,858 | 8.27% / 10.79% | 2.18 |
| `vi-nano` / `vietnamese-nano` | Vietnamese | 110,143 | 17.61% / 13.77% | 1.96 |
| `ru-nano` / `russian-nano` | Russian | 109,288 | 10.35% / 9.15% | 2.96 |
| `hi-nano` / `hindi-nano` | Hindi | 109,630 | 10.73% / 14.43% | 3.27 |
| `ne-nano` / `nepali-nano` | Nepali | 110,143 | – | 2.10 |

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).
