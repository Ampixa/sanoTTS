# Oromo nano voice (`om-nano`)

A 164,281-parameter Oromo front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-orm`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,224 | `a659f45c7dccd59fcdf20242b76f2a7df3438088d7a5d16e6106862a7d51fa48` |
| `meta.json` | 854 | `8633e231f271bc0d2f21baab0537665297aff1d279eae969fa2ac73047922a5d` |
| `nano_q8_meta.h` | 6,401 | `659e11a1b839ab2270bb72e219bc4eb8f5c4abe91d3b8b2e79a2ac55085ff7ca` |
| `vocab.json` | 727 | `3e2279a0526dba8280a3f90722a745343b631027aeff09538325940ae4139f56` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-orm`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice om-nano`).
