"""Text -> Piper phoneme-id frontend.

Mirrors the exact algorithm used by ``piper.phonemize_espeak`` /
``piper.phoneme_ids`` (see the upstream piper1-gpl project) without
depending on the ``piper-tts`` package itself (that package pulls in
onnxruntime as a hard dependency and expects a full ONNX voice to be
loaded before it will phonemize anything).

Instead we drive the same underlying espeak-ng shared library through
``phonemizer-fork`` + ``espeakng-loader``, then apply the exact
NFD-decompose-to-codepoints and ``phonemes_to_ids`` framing rules that
piper uses. This has been verified byte-for-byte against
``piper.voice.PiperVoice.phonemize`` / ``.phonemes_to_ids`` for
representative English sentences (see the package's gate test) -- the
key ingredients are ``with_stress=True``, ``tie=False``,
``preserve_punctuation=True`` (with piper's own punctuation set) and
``language_switch="remove-flags"``, plus a final ``rstrip()`` before
NFD decomposition (phonemizer emits a trailing space that piper does
not).

Known espeakng-loader pitfall (see project memory): some published
``espeakng-loader`` wheels report a data path via
``get_data_path()`` that looks valid on disk but the bundled dylib
silently ignores it and falls back to a baked-in build-time path from
the wheel's CI runner (e.g.
``/Users/runner/work/espeakng-loader/.../espeak-ng-data``), which does
not exist on the end user's machine. We defend against this by
actually trying to construct a working backend for each data-path
candidate (loader path, then common system install locations) instead
of trusting ``os.path.exists`` alone.
"""

from __future__ import annotations

import atexit
import glob
import logging
import shutil
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .mexican_g2p import normalize_mexican_g2p

logger = logging.getLogger("sanotts.frontend")

# Framing ids fixed by the Piper phoneme_id_map convention; every voice's
# piper-phoneme-config.json must agree (checked in load_phoneme_table).
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2

# Piper's own punctuation set (phoneme_id_map keys that are ASCII
# punctuation rather than IPA symbols). Passed to phonemizer so
# preserve_punctuation keeps exactly these and nothing extra.
PUNCTUATION_MARKS = "!'(),-.:;?\""

_DATA_PATH_CANDIDATES: list[str] = [
    # Homebrew (macOS arm64/x86_64) -- versioned Cellar path, resolved via glob.
    "/opt/homebrew/Cellar/espeak-ng/*/share/espeak-ng-data",
    "/opt/homebrew/share/espeak-ng-data",
    "/usr/local/share/espeak-ng-data",
    "/usr/share/espeak-ng-data",
    "/usr/lib/x86_64-linux-gnu/espeak-ng-data",
]


class FrontendError(RuntimeError):
    """Raised when the espeak-ng backend cannot be initialized or used."""


# Piper's own phoneme types, and the two this package can read. ``espeak``
# keys its map on single codepoints; ``pinyin`` keys it on whole initials and
# finals (``zh``, ``ang``), which is why the key-length rule below is gated.
PHONEME_TYPE_ESPEAK = "espeak"
PHONEME_TYPE_PINYIN = "pinyin"
SUPPORTED_PHONEME_TYPES: frozenset[str] = frozenset(
    {PHONEME_TYPE_ESPEAK, PHONEME_TYPE_PINYIN})


@dataclass(frozen=True)
class PhonemeTable:
    """A single voice's phoneme -> Piper phoneme-id map.

    ``phoneme_type`` decides both what the keys look like and which framing
    ``phonemes_to_ids`` a caller must use, so it travels with the map rather
    than being re-derived. It defaults to ``espeak`` so that the many callers
    that build a table by hand keep working unchanged.

    ``vowel_clusters`` (Piper >= 1.5 voice configs): codepoint sequences such as
    ("a", "ɪ") that Piper merges into one phoneme ("aɪ", its own id) before
    mapping; empty for older configs, which are purely per-codepoint.
    """

    espeak_voice: str
    id_map: dict[str, int]
    phoneme_type: str = PHONEME_TYPE_ESPEAK
    vowel_clusters: tuple[tuple[str, ...], ...] = ()


def load_phoneme_table(piper_config_path: Path) -> PhonemeTable:
    """Parse a Piper ``*.onnx.json`` / ``piper-phoneme-config.json`` file.

    Raises FrontendError if the file does not have the exact shape we
    depend on (single-codepoint keys for an espeak voice, single-id values,
    and the pad/bos/eos framing ids piper hardcodes).
    """
    import json

    if not piper_config_path.is_file():
        raise FrontendError(f"phoneme config not found: {piper_config_path}")
    with piper_config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    phoneme_type = config.get("phoneme_type") or PHONEME_TYPE_ESPEAK
    if phoneme_type not in SUPPORTED_PHONEME_TYPES:
        raise FrontendError(f"{piper_config_path}: unsupported phoneme_type={phoneme_type!r}")

    espeak_cfg = config.get("espeak") or {}
    espeak_voice = espeak_cfg.get("voice")
    if not espeak_voice:
        # A pinyin voice does not need espeak at all, and the language block is
        # the authority for it. xiao_ya happens to carry a leftover
        # ``espeak.voice`` of "zh"; a pinyin voice without one must still load.
        if phoneme_type == PHONEME_TYPE_PINYIN:
            espeak_voice = ((config.get("language") or {}).get("family")
                            or (config.get("language") or {}).get("code") or "zh")
        else:
            raise FrontendError(f"{piper_config_path}: missing espeak.voice")

    raw_map = config.get("phoneme_id_map")
    if not isinstance(raw_map, dict) or not raw_map:
        raise FrontendError(f"{piper_config_path}: missing/empty phoneme_id_map")

    raw_clusters = config.get("vowel_clusters") or []
    if not isinstance(raw_clusters, list) or not all(isinstance(c, list) and len(c) >= 2 for c in raw_clusters):
        raise FrontendError(f"{piper_config_path}: vowel_clusters must be a list of codepoint lists")
    clusters = tuple(tuple(str(x) for x in c) for c in raw_clusters)
    cluster_keys = {"".join(c) for c in clusters}

    id_map: dict[str, int] = {}
    for key, ids in raw_map.items():
        if not key:
            raise FrontendError(f"{piper_config_path}: empty map key")
        if phoneme_type == PHONEME_TYPE_ESPEAK and len(key) != 1 and key not in cluster_keys:
            raise FrontendError(
                f"{piper_config_path}: multi-codepoint map key {key!r} is not a declared vowel cluster"
            )
        if not isinstance(ids, list) or len(ids) != 1:
            raise FrontendError(f"{piper_config_path}: multi-id map value {key!r} -> {ids!r}")
        id_map[key] = int(ids[0])

    for sym, want in (("_", PAD_ID), ("^", BOS_ID), ("$", EOS_ID)):
        got = id_map.get(sym)
        if got != want:
            raise FrontendError(
                f"{piper_config_path}: framing symbol {sym!r} maps to {got}, expected {want}"
            )

    for key in cluster_keys:
        if key not in id_map:
            raise FrontendError(f"{piper_config_path}: vowel cluster {key!r} has no id in phoneme_id_map")

    return PhonemeTable(espeak_voice=str(espeak_voice), id_map=id_map,
                        phoneme_type=str(phoneme_type), vowel_clusters=clusters)


def merge_vowel_clusters(phonemes: list[str], clusters: tuple[tuple[str, ...], ...]) -> list[str]:
    """piper.phonemize_espeak._merge_known_vowel_clusters: greedy, longest cluster first, left to right."""
    if not clusters:
        return phonemes
    known = set(clusters)
    max_len = max(len(c) for c in clusters)
    out: list[str] = []
    i = 0
    while i < len(phonemes):
        match = None
        for n in range(min(max_len, len(phonemes) - i), 1, -1):
            cand = tuple(phonemes[i: i + n])
            if cand in known:
                match = cand
                break
        if match is not None:
            out.append("".join(match))
            i += len(match)
        else:
            out.append(phonemes[i])
            i += 1
    return out


_COMPAT_DIR: Path | None = None


def _espeak_compat_data_dir(data_path: str | None) -> str | None:
    """A data directory espeak-ng will accept however it resolves the path.

    espeakng-loader ships working data, and espeak still refuses it: handed
    the data directory it falls back to the path compiled into the wheel --
    which points at the CI machine that built it
    (/Users/runner/work/espeakng-loader/...) -- and handed the parent it looks
    for `<parent>/phontab`, one level above where phontab actually is. Either
    way espeak prints "Error processing file ... phontab" and calls exit(),
    so the probe loop below cannot catch it: the process simply dies. That is
    why text input failed on an otherwise correct install.

    Rather than guess which reading a given espeak build uses, this makes both
    true at once. A directory of symlinks where `<dir>/phontab` and every
    other data file resolve, and `<dir>/espeak-ng-data` also resolves to the
    real directory, satisfies whichever one espeak applies. Symlinks, so it
    costs a few hundred inodes and no copied bytes.
    """
    global _COMPAT_DIR
    if _COMPAT_DIR is not None:
        return str(_COMPAT_DIR)
    if not data_path:
        return None
    source = Path(data_path)
    if not source.is_dir() or not (source / "phontab").is_file():
        return None
    try:
        compat = Path(tempfile.mkdtemp(prefix="sanotts-espeak-")) / "espeak-ng-data"
        compat.mkdir(parents=True)
        for entry in source.iterdir():
            (compat / entry.name).symlink_to(entry)
        nested = compat / "espeak-ng-data"
        if not nested.exists():
            nested.symlink_to(source.resolve())
    except OSError as exc:  # a read-only or symlink-hostile filesystem
        logger.debug("could not build the espeak compat data dir: %s", exc)
        return None
    atexit.register(shutil.rmtree, compat.parent, True)
    _COMPAT_DIR = compat
    return str(compat)


class EspeakEngine:
    """Lazily-initialized espeak-ng backend, shared across voices.

    One process-wide instance is enough: phonemizer's EspeakBackend
    takes the target espeak voice as a constructor argument, so we
    cache one backend per requested espeak voice string.
    """

    def __init__(self) -> None:
        self._configured = False
        self._backends: dict[str, Any] = {}

    def _configure_once(self) -> None:
        if self._configured:
            return
        try:
            import espeakng_loader
        except ImportError as exc:  # pragma: no cover - dependency missing
            raise FrontendError(
                "the 'espeakng-loader' package is required for phonemization; "
                "install it with `pip install sanotts[espeak]`. That extra is GPL-3.0 "
                "and is why it is not installed by default; the English, Indonesian "
                "and Vietnamese voices need no espeak at all."
            ) from exc
        try:
            from phonemizer.backend import EspeakBackend
            from phonemizer.backend.espeak.wrapper import EspeakWrapper
        except ImportError as exc:  # pragma: no cover - dependency missing
            raise FrontendError(
                "the 'phonemizer-fork' package is required for phonemization; "
                "install it with `pip install sanotts[espeak]`. That extra is GPL-3.0 "
                "and is why it is not installed by default; the English, Indonesian "
                "and Vietnamese voices need no espeak at all."
            ) from exc

        library_path = espeakng_loader.get_library_path()
        data_candidates = [
            _espeak_compat_data_dir(espeakng_loader.get_data_path()),
            espeakng_loader.get_data_path(),
        ]
        for pattern in _DATA_PATH_CANDIDATES:
            data_candidates.extend(sorted(glob.glob(pattern)))

        last_error: Exception | None = None
        for data_path in data_candidates:
            if not data_path or not Path(data_path).is_dir():
                continue
            try:
                EspeakWrapper.set_library(library_path)
                EspeakWrapper.set_data_path(data_path)
                # Constructing a throwaway backend exercises espeak_Initialize
                # end to end; a bad data path raises here rather than later
                # inside phonemize(), matching the documented loader pitfall.
                probe = EspeakBackend(
                    "en-us",
                    preserve_punctuation=True,
                    with_stress=True,
                    tie=False,
                    language_switch="remove-flags",
                )
                probe.phonemize(["a"], strip=False, separator=None)
            except Exception as exc:  # noqa: BLE001 - probing many candidates on purpose
                last_error = exc
                logger.debug("espeak data path candidate failed: %s (%s)", data_path, exc)
                continue
            logger.info("sanotts: using espeak-ng data path %s", data_path)
            self._configured = True
            return

        raise FrontendError(
            "could not initialize espeak-ng: no working espeak-ng-data directory found. "
            "Tried the espeakng-loader bundled path plus common system locations "
            f"({', '.join(_DATA_PATH_CANDIDATES)}). This is a known espeakng-loader "
            "packaging issue where the wheel's compiled-in default path does not match "
            "the data it ships. Fix: `brew install espeak-ng` (macOS) or "
            "`apt-get install espeak-ng` (Debian/Ubuntu), then retry."
        ) from last_error

    def backend(self, espeak_voice: str) -> Any:
        self._configure_once()
        cached = self._backends.get(espeak_voice)
        if cached is not None:
            return cached
        from phonemizer.backend import EspeakBackend

        # Some older voice packages (e.g. kristin) were trained against an
        # espeak-ng version where a bare language code like "en" was a
        # directly selectable voice. Newer espeak-ng only exposes regional
        # variants (en-us, en-gb, ...) as primary voices -- "en" now only
        # appears as a secondary/"other language" tag, so EspeakBackend("en")
        # raises. Retry with a regional variant rather than failing outright;
        # this is a voice-*selection* compatibility shim only (it changes
        # which accent espeak uses), not a phoneme-table substitution.
        def _build(name: str) -> Any:
            return EspeakBackend(
                name,
                preserve_punctuation=True,
                punctuation_marks=PUNCTUATION_MARKS,
                with_stress=True,
                tie=False,
                language_switch="remove-flags",
            )

        # Try the voice the config actually names, FIRST and on its own. Every
        # shipped voice but a couple of old ones resolves here, and asking
        # espeak to enumerate its 140 languages before trying costs 0.43 s of
        # first-call latency to answer a question that was not asked -- which
        # is every new language's first impression.
        direct_error: Exception | None = None
        try:
            backend = _build(espeak_voice)
        except Exception as exc:  # noqa: BLE001 - fall through to the shim below
            # Rebind: Python unbinds the `as` name at the end of the except
            # block, so referring to it later is a NameError, not a None.
            direct_error = exc
        else:
            self._backends[espeak_voice] = backend
            return backend

        # Only now pay for discovery. Some older voice packages (kristin) were
        # trained against an espeak-ng where a bare code like "en" was directly
        # selectable; newer builds expose only regional variants, so "en" now
        # raises. Ask espeak what it has rather than guessing suffixes -- the
        # old guesses were ["-us", "-gb"], right only for English, so a French
        # voice whose config said "fr" failed with fr-fr sitting right there.
        # This is a voice-SELECTION shim, not a phoneme-table substitution.
        candidates: list[str] = []
        if "-" not in espeak_voice:
            try:
                supported = set(EspeakBackend.supported_languages())
            except Exception:  # noqa: BLE001 - discovery is best-effort
                supported = set()
            regional = sorted(v for v in supported if v.startswith(f"{espeak_voice}-"))
            preferred = f"{espeak_voice}-{espeak_voice}"
            if preferred in regional:
                regional.remove(preferred)
                regional.insert(0, preferred)
            candidates += regional
            candidates += [f"{espeak_voice}-us", f"{espeak_voice}-gb"]
        seen: set[str] = set()
        candidates = [c for c in candidates if not (c in seen or seen.add(c))]
        last_error = direct_error

        for candidate in candidates:
            try:
                backend = _build(candidate)
            except Exception as exc:  # noqa: BLE001 - trying multiple voice-name spellings
                last_error = exc
                continue
            if candidate != espeak_voice:
                logger.warning(
                    "sanotts: espeak voice %r unavailable in this espeak-ng build, "
                    "using %r instead (phoneme/accent may differ slightly from training)",
                    espeak_voice, candidate,
                )
            self._backends[espeak_voice] = backend
            return backend
        raise FrontendError(
            f"espeak-ng has no voice matching {espeak_voice!r} (tried {candidates})"
        ) from last_error

    def phonemize(self, text: str, espeak_voice: str) -> str:
        backend = self.backend(espeak_voice)
        out = backend.phonemize([text], strip=False, separator=None)
        if not out or not out[0]:
            raise FrontendError(f"espeak-ng produced no phonemes for text: {text!r}")
        # phonemizer appends a trailing separator space that piper's own
        # clause-based espeakbridge does not emit at true end-of-input.
        return out[0].rstrip()


_ENGINE = EspeakEngine()


def phonemes_to_ids(phonemes: list[str], table: PhonemeTable) -> list[int]:
    """Reproduce piper.phoneme_ids.phonemes_to_ids exactly:

    bos, pad, then (id, pad) per phoneme, then eos. Phonemes missing from
    the table are skipped with a warning, matching piper's behavior.
    """
    ids: list[int] = [BOS_ID, PAD_ID]
    missing = 0
    for phoneme in phonemes:
        pid = table.id_map.get(phoneme)
        if pid is None:
            missing += 1
            continue
        ids.append(pid)
        ids.append(PAD_ID)
    if missing:
        logger.warning("sanotts: %d phoneme(s) missing from the voice's phoneme_id_map, skipped", missing)
    ids.append(EOS_ID)
    return ids


def text_to_phoneme_ids(text: str, table: PhonemeTable) -> np.ndarray:
    """Full text -> Piper phoneme-id array, matching PiperVoice exactly."""
    if table.phoneme_type != PHONEME_TYPE_ESPEAK:
        # espeak-ng is not a fallback for a pinyin voice: it would emit IPA
        # this voice has no id for and the caller would get silence with a
        # warning. sanotts.zh_g2p is the front end these weights answer to.
        raise FrontendError(
            f"this voice's phoneme_type is {table.phoneme_type!r}, not "
            f"{PHONEME_TYPE_ESPEAK!r}; espeak-ng cannot produce its phonemes. "
            f"Use sanotts.piper_g2p.text_to_phoneme_ids instead."
        )
    clean_text = text.strip()
    if not clean_text:
        raise FrontendError("text is empty")
    # Gated on the voice: a no-op for everything except espeak's es-419.
    clean_text = normalize_mexican_g2p(clean_text, table.espeak_voice)
    phonemized = _ENGINE.phonemize(clean_text, table.espeak_voice)
    phonemes = merge_vowel_clusters(list(unicodedata.normalize("NFD", phonemized)), table.vowel_clusters)
    ids = phonemes_to_ids(phonemes, table)
    if len(ids) <= 3:
        raise FrontendError(f"phonemization produced no usable phonemes for: {text!r}")
    return np.asarray(ids, dtype=np.int64)
