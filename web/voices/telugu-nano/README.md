# Telugu nano voice (`telugu-nano`)

A 109,630-parameter Telugu voice at 24 kHz for the browser demo and the `sanotts-web` npm package. Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `te`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `cfd6609b9027c8faa455e9ce1f6d83ac711f01fe3884fe54dfb8dcc5a23ab003` |
| `front_q8.bin` | 97,168 | `d9dcb68b1ccfe52bb5f66765b4de1476a91c1766894e0278b57a0804acaac2b7` |
| `meta.json` | 791 | `d8ebbaadc1daabbcf106d13a9a0131e7996d6c691e14c6a2e8d44e31ba7ae4b8` |
| `nano_q8_meta.h` | 6,374 | `3202d74dc82d38ed38dd997ac3dcb173350d730a9451eebea057afa2713afe1d` |
| `piper-phoneme-config.json` | 4,974 | `6c86e4ee99d379815f78a75f23cdad62ccf50370062dd915c233d6e22de7109f` |

## License & Attribution

Source dataset (AI4Bharat IndicVoices-R): CC-BY-4.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/telugu-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
