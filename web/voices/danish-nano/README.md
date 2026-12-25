# Danish nano voice (`da-nano`)

A 109,459-parameter Danish voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `da`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `acf895e228c9a35c71db78a6a5a05b1178a8326d34d39134071f664883ece1ea` |
| `front_q8.bin` | 96,480 | `5b07c3821e721528204b2de37eb8bf2ab4855f305bc30ea2d3f588567e0b84c8` |
| `meta.json` | 791 | `86fa34a12616f914b93b8a658b2bcfb57f8b66916bbf5d511345a0118a3aca57` |
| `nano_q8_meta.h` | 6,374 | `71271ff916895a6e9609b4bf8b4dd8dec1301db2d427030927b3c021fa8ef302` |
| `piper-phoneme-config.json` | 4,878 | `89fe13bd251406cc0088570d103ea7ac35823211d8466faf913268ab8506f41b` |

## License & Attribution

Source dataset (Språkbanken Talesyntese): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice da-nano`).
