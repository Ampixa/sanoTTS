# mms-guh-nano (Guahibo, 106,257 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Guahibo** (`guh`), distilled from `facebook/mms-tts-guh` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,960 | `d916a195b0909293f889785a97298c8286e5dcd7996ce7e7205868daa8341649` |
| `meta.json` | 1,104 | `2e7a6470aa08c50a2dcb202249a31f187340b2f62b35d456c8cf469e5e506667` |
| `nano_q8_meta.h` | 6,409 | `e946c998eb93117882d6d57485256394dd351c4f864f76abc0eb738e579d5dcb` |
| `vocab.json` | 949 | `a6113e1f03cd551170e3b46c13be3c63ea18e6f95b04847e82ca737412232234` |

## License & Attribution

Teacher model `facebook/mms-tts-guh` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Pëtsa namuxunaevetame pecuaicuaijaivi natsiquejemalivaisixi." --voice guh-nano`.
