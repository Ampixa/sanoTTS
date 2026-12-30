# mms-oss-nano (Iron Ossetic, 105,443 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Iron Ossetic** (`oss`), distilled from `facebook/mms-tts-oss` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `77b37d404f9d481ea78a5bde220b1d07df2e0838ac6faacbdd031e7d3ede6612` |
| `meta.json` | 1,104 | `7ca49f2d90a2de20b3d37731e82e74a38193069cd71e0967b790df06c989f3e7` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 823 | `b8aa03903f34ed22c0a84a3d1647bfdb466f424a456498357d3c12246908a2ec` |

## License & Attribution

Teacher model `facebook/mms-tts-oss` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Сеппӕт дӕр сӕ мулкӕй лӕггад кодтой Йесойӕн ӕмӕ Йӕ ахуыргӕнинӕгтӕн." --voice oss-nano`.
