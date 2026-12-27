# South Bolivian Quechua nano voice (`quh-nano`)

A 165,317-parameter South Bolivian Quechua front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-quh`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,368 | `c4b9e67f2d0013d422d99f0750803beafca6561d39cddcb268ca880c3ed4f0e2` |
| `meta.json` | 859 | `761028e86530f026095ae92ca91754724f7b1e165693061ac22898566e0b5405` |
| `nano_q8_meta.h` | 6,409 | `6c4c414d35d7dab78a0c6d8dca53a302420bddfe0f2380b48cb3d9382cc4fe7e` |
| `vocab.json` | 915 | `5c7f80510dcda182f51e5248f0a45abe70e9ca36e28692286f54674359732580` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-quh`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice quh-nano`).
