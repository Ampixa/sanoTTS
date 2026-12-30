# mms-akb-nano (Batak Angkola, 105,443 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Batak Angkola** (`akb`), distilled from `facebook/mms-tts-akb` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `111ad298f2cd46b250469719fa8d07a7463550a8b72c1fb9f0a1c905ef18dc97` |
| `meta.json` | 1,104 | `858049d585ee5fb0bec33d86489caa49ed0994e60159c312f35801ba907cc58e` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 792 | `726127f43537872657bdf4a21654c85f8cac70954b335f493f98c049d58af625` |

## License & Attribution

Teacher model `facebook/mms-tts-akb` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Hata ni Debata na tarsura di Parjanjian Na Honok dohot Parjanjian Na Imbaru" --voice akb-nano`.
