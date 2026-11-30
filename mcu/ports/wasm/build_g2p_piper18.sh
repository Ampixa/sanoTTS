#!/usr/bin/env bash
# Build an isolated browser phonemizer from the espeak-ng commit that piper-tts 1.8.0 pins (724808c) and the
# espeak-ng-data shipped inside the piper-tts 1.8.0 wheel. See web/README-piper18.md.
#
#   PIPER18_ESPEAK_SOURCE=<espeak-ng checkout, configured with cmake into ./build> \
#   PIPER18_ESPEAK_DATA=<site-packages>/piper/espeak-ng-data \
#   bash mcu/ports/wasm/build_g2p_piper18.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
src="${PIPER18_ESPEAK_SOURCE:?set PIPER18_ESPEAK_SOURCE to an espeak-ng checkout at 724808c}"
build="${PIPER18_ESPEAK_BUILD:-$src/build}"
data="${PIPER18_ESPEAK_DATA:?set PIPER18_ESPEAK_DATA to the piper-tts 1.8.0 espeak-ng-data directory}"
languages="${PIPER18_LANGUAGES:-de fr es it pt ru cs ro tr pl ar vi id hi ne en el}"
web="$repo/web"
lib="$src/src/libespeak-ng"
ucd="$src/src/ucd-tools/src"
command -v emcc >/dev/null || { echo 'emcc not found'; exit 1; }
test -f "$build/src/libespeak-ng/include/config.h"
test -f "$data/phontab"

LIBESPEAK_SRCS=(common.c mnemonics.c error.c ieee80.c compiledata.c compiledict.c dictionary.c encoding.c intonation.c langopts.c numbers.c phoneme.c phonemelist.c readclause.c setlengths.c soundicon.c spect.c ssml.c synthdata.c synthesize.c tr_languages.c translate.c translateword.c voices.c wavegen.c speech.c espeak_api.c)
UCD_SRCS=(case.c categories.c ctype.c proplist.c scripts.c tostring.c)
srcs=()
for f in "${LIBESPEAK_SRCS[@]}"; do srcs+=("$lib/$f"); done
for f in "${UCD_SRCS[@]}"; do srcs+=("$ucd/$f"); done

subset="$(mktemp -d)"
trap 'rm -rf "$subset"' EXIT
for f in phondata phonindex phontab intonations; do cp "$data/$f" "$subset/$f"; done
cp -a "$data/lang" "$data/voices" "$subset/"
for lang in $languages; do
  test -f "$data/${lang}_dict" && cp "$data/${lang}_dict" "$subset/"
done
# Run from web/ with a relative -o so the generated glue names its data file "snt_g2p_piper18.data", not an
# absolute path; -ffile-prefix-map keeps the build machine's source paths out of the wasm's assert strings.
cd "$web"
emcc -O2 -std=gnu11 -w -DHAVE_CONFIG_H -ffile-prefix-map="$src"=espeak-ng -ffile-prefix-map="$here"=mcu/ports/wasm -DPATH_ESPEAK_DATA='"/espeak"' \
  -I"$build/src/libespeak-ng/include" -I"$src/include" -I"$src/src/include" \
  -I"$src/src/ucd-tools/src/include" -I"$lib" -I"$ucd" \
  "${srcs[@]}" "$here/snt_g2p_wasm_piper18.c" \
  --preload-file "$subset@/espeak" \
  -sMODULARIZE=1 -sEXPORT_NAME=SaanoG2PPiper18 -sINITIAL_MEMORY=33554432 \
  -sEXPORTED_FUNCTIONS='_malloc,_free,_snt_g2p_init,_snt_g2p_set_voice,_snt_g2p_text_to_ids,_snt_g2p_text_to_ipa,_snt_g2p_piper18_text,_espeak_ng_CompileDictionary' \
  -sEXPORTED_RUNTIME_METHODS='cwrap,HEAP32,HEAPU8,stringToUTF8,UTF8ToString,lengthBytesUTF8,FS' \
  -sENVIRONMENT=web,worker,node -o snt_g2p_piper18.js
echo "built Piper 1.8 G2P: $(wc -c <"$web/snt_g2p_piper18.wasm") wasm, $(wc -c <"$web/snt_g2p_piper18.data") data"
