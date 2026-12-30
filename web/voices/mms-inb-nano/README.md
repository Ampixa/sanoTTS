# mms-inb-nano (Inga, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Inga** (`inb`), distilled from `facebook/mms-tts-inb` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `397a3eabdb74aecf69fbea356674a2cd7414f2defeeaafc8d5ed1c7d9f2319c9` |
| `meta.json` | 1,104 | `d986c812877a438c7a8699b2eeb2064fef1cbb9e67c292e9db92b45e3933258c` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 828 | `8b118f58d55b64afe3b7664dfc879c9746da78e587b6b6e60ffcab2505c80bb6` |

## License & Attribution

Teacher model `facebook/mms-tts-inb` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Chi runaka, kimsa awa ialiska sug luarmami apai tukurka." --voice inb-nano`.
