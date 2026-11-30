# Piper 1.8 browser phonemizer (`snt_g2p_piper18`)

`snt_g2p_piper18.{js,wasm,data}` turns text into the phoneme ids that piper-tts 1.8.0 produces. The nano voices
(`web/voices/*-nano`) use it. It is separate from `snt_g2p.*`, which the other voices keep using.

## What it is built from

- espeak-ng commit `724808c5a83f9ef95fdd0db886ba7ba537ff224a` (2026-04-03), the `GIT_TAG` in piper1-gpl `v1.8.0`'s
  `CMakeLists.txt`, configured with the options Piper uses (`-DBUILD_SHARED_LIBS=OFF -DUSE_ASYNC=OFF -DUSE_MBROLA=OFF
  -DUSE_LIBSONIC=OFF -DUSE_LIBPCAUDIO=OFF -DUSE_KLATT=OFF -DUSE_SPEECHPLAYER=OFF -DEXTRA_cmn=ON -DEXTRA_ru=ON`);
- the `espeak-ng-data` inside the piper-tts 1.8.0 wheel: `phondata`, `phonindex`, `phontab`, `intonations`, all
  `lang/` and `voices/` files, and the dictionaries `de fr es it pt ru cs ro tr pl ar vi id hi ne en el`. Greek is
  there because espeak switches to it for Greek symbols in German and French text;
- Emscripten 3.1.64.

The C shim `mcu/ports/wasm/snt_g2p_wasm_piper18.c` calls `espeak_TextToPhonemesWithTerminator` with
`espeakCHARS_AUTO` and `espeakPHONEMES_IPA`, as Piper's `espeakbridge.c` does. It maps the clause terminators
the way Piper does, adds a space after comma, colon and semicolon, and marks sentence ends. `web/piper_front.js`
then removes language-switch flags, applies Unicode NFD, merges the voice's vowel clusters and frames each
sentence with BOS/EOS. Each voice's `piper-phoneme-config.json` maps phonemes to ids.

## Build

```sh
git clone https://github.com/espeak-ng/espeak-ng.git && git -C espeak-ng checkout 724808c5a83f9ef95fdd0db886ba7ba537ff224a
cmake -S espeak-ng -B espeak-ng/build <the options above>
source <emsdk>/emsdk_env.sh
PIPER18_ESPEAK_SOURCE=$PWD/espeak-ng \
PIPER18_ESPEAK_DATA=<site-packages>/piper/espeak-ng-data \
  bash mcu/ports/wasm/build_g2p_piper18.sh
```

`PIPER18_LANGUAGES` overrides the dictionary list. `tools/gen_piper18_id_tables.py` regenerates
`cp_id_tables_piper18.h` from Piper voice configs. The browser path does not use these tables (it maps ids in JS),
but the shim's legacy `snt_g2p_text_to_ids` does.

| File | Bytes | SHA-256 |
|---|---:|---|
| `snt_g2p_piper18.js` | 93,474 | `7e24c8b9906e68c0745fafc035fcd98981e344f01d17f34cf69bd86e60dbfef8` |
| `snt_g2p_piper18.wasm` | 332,072 | `87b9d88746b3f0034f3891fd901d609d119b7561cf5ae6f21ca7600eb1de7c98` |
| `snt_g2p_piper18.data` | 11,552,661 | `53cbce56f0aa06caae50104865c22e442568a110b37c579db81d278435946158` |

## Checks

Exact ids against piper-tts 1.8.0, on every held-out sentence of each voice's text set (plain and with symbols):

| Voice | Exact |
|---|---:|
| German | 382/382 |
| French | 392/392 |
| Spanish | 357/358 |
| Italian | 386/386 |
| Vietnamese | 390/390 |
| Russian | 363/363 |
| Hindi | 378/382 |

The Spanish miss is an error in the reference: piper-tts 1.8.0 run on that sentence alone gives the JS ids. The
four Hindi misses are real. When Devanagari digits follow a hyphen (`मार्क-२`, `पिनकोड-७८६१२५`, `९१-१८६`,
`१९०४-१५`), the WebAssembly build drops some spaces between the number words. A native build of the same commit
and data does not, under any of the C, C.UTF-8 and en_US.UTF-8 locales. The difference is in the WebAssembly
toolchain or its libc. It is not fixed.

`tools/verify_nano_voice_node.mjs` and `tools/verify_nano_front_node.mjs` run these checks.

## Licence

espeak-ng and its data are GPL-3.0-or-later. Piper is GPL-3.0. Each voice's own licence is in its README.
