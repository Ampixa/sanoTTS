# mms-gog-nano (Gogo, 104,925 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gogo** (`gog`), distilled from `facebook/mms-tts-gog` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,632 | `9458a5d7166244aed086c2eace9f770852afbfdde93eabfcd6022fa21817e413` |
| `meta.json` | 1,104 | `90ed4d9b2ba5c4f0fced57404085e942063d9baa2a46e18df0b439077a225c20` |
| `nano_q8_meta.h` | 6,401 | `537a8399f8846ea8155f2c0f9f485efb7cf0d12e5e1587075c57b2228b1a5563` |
| `vocab.json` | 701 | `27f1e8104272b323cc7d78de780db03081a88046b13d23b3bad59c3ee5aaa3ea` |

## License & Attribution

Teacher model `facebook/mms-tts-gog` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "U Mwene komusikamyenyi kanyhi komudimenyi viswanu kuli ayulya mubi." --voice gog-nano`.
