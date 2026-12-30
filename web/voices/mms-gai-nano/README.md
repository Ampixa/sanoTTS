# mms-gai-nano (Borei, 105,369 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Borei** (`gai`), distilled from `facebook/mms-tts-gai` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,408 | `367a645d4431c8775fcb49577d7ca76cf8f0764d61024efbb74fb0e91cabaf62` |
| `meta.json` | 1,104 | `62b13c41ce110b4622e8873c81ecac30ca91fd51ec915e895347bf819967173a` |
| `nano_q8_meta.h` | 6,405 | `83f061f1df48ea6fbca9d7b513eab3f888f52b9ea927f4dc599852d06ba1cf8d` |
| `vocab.json` | 781 | `242178c46592db7c929b4155650e2c4cd12157762d4820d50207352ecb98cd9d` |

## License & Attribution

Teacher model `facebook/mms-tts-gai` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "4Na meikramtaɨra aimo tɨpemb ŋgorikta makukara moreke," --voice gai-nano`.
