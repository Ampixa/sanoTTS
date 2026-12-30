# mms-dts-nano (Toro So Dogon, 104,999 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Toro So Dogon** (`dts`), distilled from `facebook/mms-tts-dts` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,920 | `fc7947fe2e6393be0a77bc4cf0e5f610882927bad931ab1044756de618593220` |
| `meta.json` | 1,104 | `d90f272f252e5025a9b03c66dac09c26bc7b4cfbfed018ff4f37488e3b8bbcb7` |
| `nano_q8_meta.h` | 6,401 | `ea752ff2e84877289aa461733dc0e33ec9771814cfabee407ebc87ad43d4658e` |
| `vocab.json` | 718 | `b3d7f680652b4e0597ed182b20cac264369a104641c07347f512749635aa9fdb` |

## License & Attribution

Teacher model `facebook/mms-tts-dts` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Sabu wo Kikinu Pilu gɔnrɔn le bɛrɛ jeɲaa wɔɔ." --voice dts-nano`.
