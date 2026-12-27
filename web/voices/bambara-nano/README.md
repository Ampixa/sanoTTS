# Bambara nano voice (`bm-nano`)

A 164,799-parameter Bambara front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-bam`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `9bb539f48ef94297eac45e70c66516b9e5fee3c62c958bc5e47a67b17626ff12` |
| `meta.json` | 856 | `df34448a18e142de41650bf27e59c1b7de5aa07383375dbbdbbaf9988bd6cb1c` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 824 | `da56b71d2422ebc976a496fb2c1331213978f3f09ee632aded6d00aa46ee8258` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-bam`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice bm-nano`).
