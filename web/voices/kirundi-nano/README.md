# Kirundi nano voice (`rn-nano`)

A 164,281-parameter Kirundi front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-run`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,224 | `35810bf3516257850d584116c8c42c737c441cbbe612e047e0e0a008a5ec4941` |
| `meta.json` | 856 | `03c20c2a76c3da441a5c73b6da432f6be8c125a70872a4fddffc3313b099c43a` |
| `nano_q8_meta.h` | 6,401 | `659e11a1b839ab2270bb72e219bc4eb8f5c4abe91d3b8b2e79a2ac55085ff7ca` |
| `vocab.json` | 729 | `07d02ece28eca555115496463f77b68f2cf1490624436e16326b9be337ee6d0e` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-run`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice rn-nano`).
