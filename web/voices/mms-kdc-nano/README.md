# mms-kdc-nano (Kutu, 104,851 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kutu** (`kdc`), distilled from `facebook/mms-tts-kdc` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,328 | `e3fee68c56edc5eee18b0af233668a74855ee4189992d3fef5e3c55d10210285` |
| `meta.json` | 1,104 | `900bdc57c9d667cd03eb6e040a7cf4841addf525da6565d65f30cdf8ed244275` |
| `nano_q8_meta.h` | 6,401 | `61551fc89c470b5e085f9861cc65010fd5fe0ca4779219f99ed15be94fce2e94` |
| `vocab.json` | 688 | `d60b831358d3d31e530621d1dac586d414c6b277b14395e51978f1d03948b9c2` |

## License & Attribution

Teacher model `facebook/mms-tts-kdc` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "mituka ya kubulula, watumwa na ugima wa wanhu." --voice kdc-nano`.
