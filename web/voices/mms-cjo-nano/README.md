# mms-cjo-nano (Ashéninka Pajonal, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ashéninka Pajonal** (`cjo`), distilled from `facebook/mms-tts-cjo` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `3be8a3574c0ddf8e8d8ece58f56bcf1167afeb9894948796ef32dce9774508af` |
| `meta.json` | 1,104 | `1b9f1edcaa42974564da6a23562e148776b5f5f27febbea93a95df33969ff6b7` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 821 | `76a3da81b19c0b108307edacbcfbf22e28452eae54e7646c868e97c7ad052162` |

## License & Attribution

Teacher model `facebook/mms-tts-cjo` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Eejatzi noñaakiri maawaeni piinkaeyawitacharini inkaareki." --voice cjo-nano`.
