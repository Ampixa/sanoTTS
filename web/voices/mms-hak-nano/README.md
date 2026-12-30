# mms-hak-nano (Hakka Chinese, 106,109 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Hakka Chinese** (`hak`), distilled from `facebook/mms-tts-hak` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,368 | `a09b9ec58f591ef1bbd034a3471fe77a8f7d25e6094d1fd076092a2002cbb1a2` |
| `meta.json` | 1,104 | `17120296a7378a70983933b4e83a6bbc24383ba73c05e6815dd6de91f005740f` |
| `nano_q8_meta.h` | 6,409 | `6c4c414d35d7dab78a0c6d8dca53a302420bddfe0f2380b48cb3d9382cc4fe7e` |
| `vocab.json` | 930 | `61cbc9a503a782806ffd8dacf6ae136b2e19b5119003496dad9ea28bb9fad7b9` |

## License & Attribution

Teacher model `facebook/mms-tts-hak` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Tsûng-su ngièn-lìn khó-yî tha̍t-tó pak-ngièn." --voice hak-nano`.
