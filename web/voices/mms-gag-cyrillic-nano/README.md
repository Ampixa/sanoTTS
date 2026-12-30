# mms-gag-script_cyrillic-nano (Gagauz (Cyrillic), 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gagauz (Cyrillic)** (`gag-script_cyrillic`), distilled from `facebook/mms-tts-gag-script_cyrillic` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `bdd05617c00c157b081259bf55b3a1a5d342f0098191f8b822c4144bf2dfb5d2` |
| `meta.json` | 1,136 | `0df9febad9c986b923f0a4ddde4f291d6632315fc3e653ed40f2bffbd836ddf9` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 883 | `8b66f9fb015a19f0e2723fc2115f215c124c2b3eec88f8c42c93f3d485603b35` |

## License & Attribution

Teacher model `facebook/mms-tts-gag-script_cyrillic` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Христозун хепси клиселери сизӓ селӓм йоллээрлар." --voice gag-cyrillic-nano`.
