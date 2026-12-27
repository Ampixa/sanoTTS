# Javanese nano voice (`jv-nano`)

A 164,059-parameter Javanese front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-jav`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,328 | `0d27a6a2ed44c65690c19e88bcdc032a96bae2a10763834add584b3417b9a6a2` |
| `meta.json` | 857 | `1461d5d7ca89cb7a5a45e81981dd44b17796ca2a06b2edb75b11ad4bba257224` |
| `nano_q8_meta.h` | 6,401 | `61551fc89c470b5e085f9861cc65010fd5fe0ca4779219f99ed15be94fce2e94` |
| `vocab.json` | 688 | `45fb0bb87b58d211a5584f3a2e8c5a12bbc37620f8a304b6c22aba78dd18403c` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-jav`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice jv-nano`).
