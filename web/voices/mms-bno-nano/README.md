# mms-bno-nano (Bantoanon, 105,369 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Bantoanon** (`bno`), distilled from `facebook/mms-tts-bno` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,408 | `f16bca48f2aa6f55ef71f857ac0442744eb7506291786485a7d1a8d3734512cb` |
| `meta.json` | 1,104 | `37daf1394f24612a195db5b904993bceebb81b04bda03b131e3e84bac8b20a55` |
| `nano_q8_meta.h` | 6,405 | `83f061f1df48ea6fbca9d7b513eab3f888f52b9ea927f4dc599852d06ba1cf8d` |
| `vocab.json` | 782 | `ea9a4b863d771806aec4b72507a31295043404ce4e29e6bd55e2274332763806` |

## License & Attribution

Teacher model `facebook/mms-tts-bno` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Kaling libro’y imaw kauna-unahang antolohiya it literaturang Asi." --voice bno-nano`.
