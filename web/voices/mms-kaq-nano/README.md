# mms-kaq-nano (Capanahua, 105,443 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Capanahua** (`kaq`), distilled from `facebook/mms-tts-kaq` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `f0e5fb766f0a1860bbb74651af7c5e4a3795fb8ba373ee4936ddde1fafb8ffd4` |
| `meta.json` | 1,104 | `f887e6056c5eb01627d295ab784365b21cc3778e55b06e3b305e6cff1400b81b` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 800 | `26492bba24870789d0965166904bff891e77709891e9649bfc9d74695d49c122` |

## License & Attribution

Teacher model `facebook/mms-tts-kaq` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "2Naiyahpa mai jaríyamanon ta Papa Dios betan jaa joi hihbo janishqui." --voice kaq-nano`.
