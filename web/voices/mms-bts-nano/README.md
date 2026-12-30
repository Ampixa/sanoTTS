# mms-bts-nano (Batak Simalungun, 104,999 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Batak Simalungun** (`bts`), distilled from `facebook/mms-tts-bts` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,920 | `bb430ff38ed26a24eaf1b727e9ed0c00cfbbdd8d36e4e8adab9aebe22ac7ac1f` |
| `meta.json` | 1,104 | `7d001a04278735d745b0afc62937c47ff28cd9de6713f332e5916bbefe76f070` |
| `nano_q8_meta.h` | 6,401 | `ea752ff2e84877289aa461733dc0e33ec9771814cfabee407ebc87ad43d4658e` |
| `vocab.json` | 714 | `45e311aa2f7fbdf5ee29ac23709a07855d1a4159f407f1e14347feda51065e95` |

## License & Attribution

Teacher model `facebook/mms-tts-bts` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Pasomal-somal ma dirimu mangkorjahon hadaulaton." --voice bts-nano`.
