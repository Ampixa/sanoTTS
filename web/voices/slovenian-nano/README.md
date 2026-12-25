# Slovenian nano voice (`sl-nano`)

A 109,630-parameter Slovenian voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `sl`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `ee648e6b39bc2d6ad78d60477aafec7d179bdecc0c19ba86beb68de94ca0ff27` |
| `front_q8.bin` | 97,168 | `13c5aa5c6b71afad815fe9d422c31c9ef9c9b5c0e053ed23c2db8369da5a62f9` |
| `meta.json` | 794 | `42277764859b28cd23a92809ffc21004e4e2d517cdabfc34ab256acc06933f03` |
| `nano_q8_meta.h` | 6,374 | `84e8127ee45f248b5b2b085ad0522950e5aab8f17d6233e1057cb4a26c767219` |
| `piper-phoneme-config.json` | 4,970 | `741283430f1fa2be5c61717c6f1fe795a7b9f537491927340dd12f90f3b3cc04` |

## License & Attribution

Source dataset (Artur Studio TTS): CC-BY-4.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice sl-nano`).
