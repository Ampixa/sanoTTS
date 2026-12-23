# Polish nano voice (`polish-nano`)

A 110,143-parameter Polish voice at 24 kHz for the browser demo and the `sanotts-web` npm package. `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `pl`), the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `339273b52af5cc7582263657db74ef137659566e40acef1299eaad885d14aadf` |
| `front_q8.bin` | 99,216 | `92c44ce371003dfacb1985c854414ba14ac064180bbb03d7276d3b1811620703` |
| `meta.json` | 791 | `34e62590de60544f29140dd1e4ee0b31a28063869d7e14a1986317e746a40f76` |
| `nano_q8_meta.h` | 6,374 | `69513ed080ed6bd699d8bb8ed988ba8d9b9c6569fe007bfbef1db065d75dc5df` |
| `piper-phoneme-config.json` | 6,131 | `f0cc2f4f53d60274a79bf6ec9d8d17c02e188ae3c7cc170f6d308a97526c351b` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## License & Attribution

Source dataset (OHF-Voice/voice-datasets): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/polish-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
