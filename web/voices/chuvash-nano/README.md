# Chuvash nano voice (`cv-nano`)

A 165,021-parameter Chuvash front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-chv`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,184 | `a12ae62c21534bd4fdf45b5231d31f5046dc3cb3df4c510bd0e290830ae9eb60` |
| `meta.json` | 856 | `84302618001065f611cfa88960007f1ac2d649313702a2536fe7c7dbd36b3741` |
| `nano_q8_meta.h` | 6,408 | `8e34199a7440819656cd8ebd360e029e266842fd3c82159e12f32f1f2b3f20cb` |
| `vocab.json` | 894 | `eaf22802f45dbae8d16cefd1e38ed9f81b88018c10dc59a03482faaca16ee656` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-chv`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice cv-nano`).
