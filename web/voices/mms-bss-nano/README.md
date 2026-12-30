# mms-bss-nano (Akoose, 107,293 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Akoose** (`bss`), distilled from `facebook/mms-tts-bss` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 189,104 | `c69c74a55714853baa1d30e1576c16e0d673a20a108b0da2285ea5736895b83c` |
| `meta.json` | 1,104 | `764d6982937d4016b5a9838979cad334952c9851d3c178c1eb3118b75bfda1e4` |
| `nano_q8_meta.h` | 6,409 | `3969fea27a94d760882e092f7b94c61d813106b85bf8a1f8e8805ddcf5e05188` |
| `vocab.json` | 1,149 | `05bda1dfff2642f79e753f7c9b13bc9a151ac54d012c92b3299531ed61456b4a` |

## License & Attribution

Teacher model `facebook/mms-tts-bss` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Dyǒb áhɔ́bé aá mɔ́tēdē bɔ́ nɛ́ɛ ábɛ̄ bǎn, alúmté-ʼɛ bɔ́ éche ehúmé." --voice bss-nano`.
