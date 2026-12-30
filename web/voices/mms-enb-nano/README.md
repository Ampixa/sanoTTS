# mms-enb-nano (Markweeta, 105,221 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Markweeta** (`enb`), distilled from `facebook/mms-tts-enb` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,816 | `5878ddedb487ad587636da5217fcc664ce9c071a3125d2a2de6514a216cdf189` |
| `meta.json` | 1,104 | `5dc2606ed2e76255b9c2cd6aa0b8621a6891524e8cda523d7f5586840723b472` |
| `nano_q8_meta.h` | 6,404 | `fb534e58df766277870e45c51aec76ff14c14e43db3755a27215f19d6f80e947` |
| `vocab.json` | 757 | `362c3b016bdda8125fd7f42f23db047212e27833374dab837e5fa95bb64122d7` |

## License & Attribution

Teacher model `facebook/mms-tts-enb` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Kisoom :pichoochēē Yēēsu kilē kutiingʼēē ēēruunyiin chiichoonēē sukusop." --voice enb-nano`.
