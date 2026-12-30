# mms-crk-script_syllabics-nano (Plains Cree (Syllabics), 108,773 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Plains Cree (Syllabics)** (`crk-script_syllabics`), distilled from `facebook/mms-tts-crk-script_syllabics` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 195,024 | `2e32156f9780cccea9d544a7b143c3f72d0f7cbf6f1b56a14ac1ef57702a2aca` |
| `meta.json` | 1,138 | `6049f22b7038004b6676fb2c4953a65f9dc4be31fc3c36514f36769d7aa6f613` |
| `nano_q8_meta.h` | 6,415 | `91dbe90203b2b6d6fc31ebabd2a5bcf316399d6225088b84c1e8d49d7462a32c` |
| `vocab.json` | 1,557 | `544274905028dd687ff36e97bcee11da1a77ce9fe2e2aa89de1bf0bd07292494` |

## License & Attribution

Teacher model `facebook/mms-tts-crk-script_syllabics` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "ᐣᑭᐃᐧᑕᒪᑯᐠ ᐁᑭᐅᒋ ᒋᑭᐡᑲᒪᐊᐧᑲᐧ ᒥᓇ ᐁᑭᐅᒋ ᒥᓀᐧᑕᒧᐊᐧᐨ ᐁᑲ ᐃᐧᓀᑕᐊᐧ ᐅᐁᐧᓂ ᐁᐃᓯᓭᐊᐧᐨ." --voice crk-syllabics-nano`.
