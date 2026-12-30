# mms-gmv-nano (Gamo, 105,221 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gamo** (`gmv`), distilled from `facebook/mms-tts-gmv` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,816 | `2e9163c10787ec7cd11a89c86c5a2bda1635df20f567595fa9c6bcb164b67ee3` |
| `meta.json` | 1,104 | `aa378ac90351de5aa98acbb37dfcc004c22e1b57a7a377acd1b1e10a1b0a53ea` |
| `nano_q8_meta.h` | 6,404 | `fb534e58df766277870e45c51aec76ff14c14e43db3755a27215f19d6f80e947` |
| `vocab.json` | 753 | `650fe77cc972bc3cd4e9e8ed282fec0eeec3cb23a004f96452c60825cf794523` |

## License & Attribution

Teacher model `facebook/mms-tts-gmv` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Hessafe guye hara asara bana ginasonta dishe izi bana ceeqqisizazi demmana." --voice gmv-nano`.
