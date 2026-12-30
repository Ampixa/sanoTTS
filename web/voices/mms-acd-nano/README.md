# mms-acd-nano (Gikyode, 104,999 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gikyode** (`acd`), distilled from `facebook/mms-tts-acd` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,920 | `81ac3036255d51f3b0e0207ab29723ececebc87bf36f1b963b02746ad3ae29b9` |
| `meta.json` | 1,104 | `993479f26ec5b1b639b8d2cbc6fe629e9eea0e7d37048e4ff2398fc32bc1bcc9` |
| `nano_q8_meta.h` | 6,401 | `ea752ff2e84877289aa461733dc0e33ec9771814cfabee407ebc87ad43d4658e` |
| `vocab.json` | 717 | `faa5c891e91066b2309fa409476faf01203c89186c2f1a4015886a31d4e24f0d` |

## License & Attribution

Teacher model `facebook/mms-tts-acd` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ɔtɔ ɔbono ɔ dɛ faa, Wurubuaarɛ Oduduu mɔ ne n yɛgɛ ne ɔ dɛ mɔ." --voice acd-nano`.
