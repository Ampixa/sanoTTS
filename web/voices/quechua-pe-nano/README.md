# Ayacucho Quechua nano voice (`quy-nano`)

A 164,799-parameter Ayacucho Quechua front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-quy`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `4e42f26d808c7d69217cd05574b6443b6ec44ae81b6fdc4a9409202b4ae8cc5b` |
| `meta.json` | 859 | `202b304ca4ea9e52fe6f451a4f53598355eb23f06d24b94c2a75a021e0b561f7` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 826 | `301798a2afa8795eca48ac78b11e588babb04ce7a56553598e5dfaa509661d1d` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-quy`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice quy-nano`).
