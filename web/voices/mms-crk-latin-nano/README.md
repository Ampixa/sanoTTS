# mms-crk-script_latin-nano (Plains Cree (Latin), 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Plains Cree (Latin)** (`crk-script_latin`), distilled from `facebook/mms-tts-crk-script_latin` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `7cbfe9d1fb9aa8715b746f715c8065e44be8c6b75678255c218765155a4dfe59` |
| `meta.json` | 1,130 | `aa110462e2edbfd471d5a34caf78468940bb2b8b32f48f4a8c43a32b68fcaf14` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 852 | `25ead4ac19914479fede129a37b55811c61b23ac6d04674addd59e5517973fef` |

## License & Attribution

Teacher model `facebook/mms-tts-crk-script_latin` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "easomisk nīmāskwewin ohci, ekīsiw kitāpamisk, emōkāpistāsk" --voice crk-latin-nano`.
