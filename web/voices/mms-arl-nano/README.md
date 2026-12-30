# mms-arl-nano (Arabela, 105,443 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Arabela** (`arl`), distilled from `facebook/mms-tts-arl` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `d235f92f3eb6f048d6e36b5bbff216a7244265fb03e733b1fad48326fd4423ac` |
| `meta.json` | 1,104 | `19cb89166416665c22cd67da16247cda71ea546b26442e18de448b279dc1d540` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 799 | `ee66a24337c3dc5be6e211ee2251ce16785ab361ec486cf528950977a5c573da` |

## License & Attribution

Teacher model `facebook/mms-tts-arl` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Cuno roshiiri na cajitiajajiniji taquirioosano quijia." --voice arl-nano`.
