# mms-dah-nano (Gwahatike, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gwahatike** (`dah`), distilled from `facebook/mms-tts-dah` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `1265043b5c98cfcfa8f221186371b7bf956a021335c39483afb76ec325190961` |
| `meta.json` | 1,104 | `0499b434cd64167e392dbedf2e55851ec1deeab3e988bee05040776fbbc1560a` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 821 | `a2fb8dc245178e02d6a4f7c06f8c2207e5c44cae83c1ed5102f778444d35c274` |

## License & Attribution

Teacher model `facebook/mms-tts-dah` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "2 Goyarebe megen niŋ mata buluŋ po gama irde hinhan." --voice dah-nano`.
