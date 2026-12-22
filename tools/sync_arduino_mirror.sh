#!/usr/bin/env bash
# Copy arduino/ at a given commit into a checkout of Ampixa/sanoTTS-arduino.
#
# Arduino Library Manager needs library.properties at the root of a repository.
# sanoTTS keeps the library in arduino/, so a generated mirror carries it. This
# script is the only thing that writes to the mirror; it commits (and tags) in
# the checkout but never pushes.
#
# Usage: tools/sync_arduino_mirror.sh <sanoTTS-ref> <mirror-checkout> [<version>]
#   <version>  also tag the mirror, e.g. 0.2.1. Must match all three manifests.
set -euo pipefail

die() { echo "sync_arduino_mirror: $*" >&2; exit 1; }

[ $# -ge 2 ] && [ $# -le 3 ] || die "usage: $0 <sanoTTS-ref> <mirror-checkout> [<version>]"
ref=$1
mirror=$(cd "$2" && pwd)
version=${3:-}
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
commit=$(git -C "$root" rev-parse --verify "$ref^{commit}")

# Refuse to wipe anything that is not the root of its own git checkout.
[ "$(git -C "$mirror" rev-parse --show-toplevel)" = "$mirror" ] || die "$mirror is not the root of a git checkout"
[ "$mirror" != "$root" ] || die "the mirror checkout is sanoTTS itself"
[ -z "$(git -C "$mirror" status --porcelain)" ] || die "$mirror has uncommitted changes"

show() { git -C "$root" show "$commit:arduino/$1"; }
v_props=$(show library.properties | sed -n 's/^version=//p')
v_json=$(show library.json | python3 -c 'import json,sys; print(json.load(sys.stdin)["version"])')
v_idf=$(show idf_component.yml | sed -n 's/^version: *"\(.*\)"$/\1/p')
[ "$v_props" = "$v_json" ] && [ "$v_props" = "$v_idf" ] ||
  die "versions differ: library.properties=$v_props library.json=$v_json idf_component.yml=$v_idf"
if [ -n "$version" ]; then
  [ "$version" = "$v_props" ] || die "asked to tag $version but the manifests say $v_props"
  if git -C "$mirror" rev-parse -q --verify "refs/tags/$version" >/dev/null; then
    die "tag $version already exists in the mirror; bump the version"
  fi
fi

git -C "$mirror" rm -rq --ignore-unmatch .
git -C "$root" archive "$commit:arduino" | tar -x -C "$mirror"

readme=$(mktemp)
trap 'rm -f "$readme"' EXIT
{
  echo '> **This repository is generated.** It mirrors [`arduino/`](https://github.com/Ampixa/sanoTTS/tree/master/arduino)'
  echo '> from [Ampixa/sanoTTS](https://github.com/Ampixa/sanoTTS), because Arduino Library Manager needs a library at the'
  echo '> root of its own repository. Please open issues and pull requests in'
  echo '> [Ampixa/sanoTTS](https://github.com/Ampixa/sanoTTS/issues). Paths such as `mcu/` and `tools/` below refer to that repository.'
  echo
  cat "$mirror/README.md"
} > "$readme"
cat "$readme" > "$mirror/README.md"

git -C "$mirror" add -A
if git -C "$mirror" diff --cached --quiet; then
  echo "mirror already matches $commit"
else
  git -C "$mirror" commit -q -m "Sync SanoTTS $v_props from sanoTTS ${commit:0:7}" \
    -m "Source: https://github.com/Ampixa/sanoTTS/tree/$commit/arduino"
  echo "mirror updated to $commit"
fi
if [ -n "$version" ]; then
  git -C "$mirror" tag -a "$version" -m "SanoTTS $version"
  echo "tagged $version"
fi
