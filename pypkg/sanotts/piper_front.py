"""Piper/espeak front end for nano voices whose meta.json says `"frontend": {"type": "piper-espeak"}`.

These voices read Piper's phoneme ids, so their text front end has to reproduce Piper's phonemization exactly.
That is Piper's own espeak-ng build (the `piper-tts` package, 1.8 or later: 1.4.2 phonemizes 151 of 400 Russian
and 3 of 400 French held-out sentences differently), not the upstream
espeak-ng that sanotts.frontend drives through phonemizer: the two disagree on most German sentences ("r" vs "ɾ",
hyphens), and such a voice fed other ids reads noticeably worse.

Per sentence (Piper's own sentence split):
  espeak phonemes -> NFD codepoints -> Piper >= 1.5 vowel clusters ("a" "ɪ" -> "aɪ", config "vowel_clusters")
  -> ids from the voice's phoneme_id_map, framed BOS ... EOS, without Piper's interleaved pad id.

`piper-tts` (GPL-3.0-or-later) is an optional dependency: `pip install "sanotts[piper]"`. It is imported only
when such a voice is used, and `require_piper()` lets a caller fail early with that instruction.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

from .frontend import BOS_ID, EOS_ID, PAD_ID, FrontendError, merge_vowel_clusters

logger = logging.getLogger(__name__)

PIPER_INSTALL_HINT = 'install the optional extra with `pip install "sanotts[piper]"` (piper-tts, GPL-3.0-or-later)'


MIN_PIPER_VERSION = (1, 8)


def _version_tuple(text: str) -> tuple[int, ...]:
    parts = []
    for piece in text.split("."):
        digits = ""
        for ch in piece:
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        parts.append(int(digits))
        if len(digits) < len(piece):  # "2rc1": a pre-release suffix ends the numeric part
            break
    return tuple(parts)


def require_piper(what: str = "this voice") -> None:
    """Raise FrontendError with the install command when piper-tts is not importable.

    An installed piper-tts older than MIN_PIPER_VERSION is only warned about: it runs, but its espeak-ng data
    phonemize some sentences differently (151 of 400 Russian held-out sentences with 1.4.2), so the voice reads
    ids it was not built for.
    """
    if importlib.util.find_spec("piper") is None:
        raise FrontendError(f"{what} phonemizes with Piper's espeak-ng, and piper-tts is not installed; "
                            f"{PIPER_INSTALL_HINT}")
    try:
        version = importlib.metadata.version("piper-tts")
    except importlib.metadata.PackageNotFoundError:
        logger.warning("sanotts: a 'piper' module is importable but the piper-tts distribution is not installed; "
                       "%s", PIPER_INSTALL_HINT)
        return
    if _version_tuple(version) < MIN_PIPER_VERSION:
        logger.warning("sanotts: piper-tts %s is older than %s; %s phonemizes some text differently from the "
                       "voice's ids. Upgrade with `pip install -U \"sanotts[piper]\"`.",
                       version, ".".join(map(str, MIN_PIPER_VERSION)), what)


class PiperFront:
    """Text -> per-sentence phoneme ids, exactly as Piper produces them (pads removed)."""

    def __init__(self, config_path: Path) -> None:
        config_path = Path(config_path)
        if not config_path.is_file():
            raise FrontendError(f"phoneme config not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as handle:
            config: dict[str, Any] = json.load(handle)
        if config.get("phoneme_type") == "mms" or ("vocab" in config and "bos_id" in config and "eos_id" in config):
            self.phoneme_type = "mms"
            self.espeak_voice = str(config.get("iso") or (config.get("espeak") or {}).get("voice") or "")
            self.id_map = {}
            self.vowel_clusters = []
            self._mms_vocab: dict[str, int] = {str(k): int(v) for k, v in dict(config["vocab"]).items()}
            self._mms_bos = int(config["bos_id"])
            self._mms_eos = int(config["eos_id"])
            self._mms_offset = int(config.get("id_offset", 1))
            self._mms_is_uroman = bool(config.get("is_uroman", False))
            self._mms_iso = self.espeak_voice.split("-")[0]
            self._phonemizer: Any = None
            self._tashkeel: Any = None
            return
        self.phoneme_type = str(config.get("phoneme_type", "espeak"))
        if self.phoneme_type not in ("espeak", "pinyin", "hebrew", "japanese", "thai", "lithuanian", "rules", "uroman"):
            raise FrontendError(f"{config_path}: unsupported phoneme_type {self.phoneme_type!r}")
        self.espeak_voice = str((config.get("espeak") or {}).get("voice") or "")
        if self.phoneme_type == "espeak" and not self.espeak_voice:
            raise FrontendError(f"{config_path}: missing espeak.voice")
        raw = config.get("phoneme_id_map")
        if not isinstance(raw, dict) or not raw:
            raise FrontendError(f"{config_path}: missing/empty phoneme_id_map")
        self.id_map: dict[str, int] = {}
        for key, ids in raw.items():
            if not isinstance(ids, list) or len(ids) != 1:
                raise FrontendError(f"{config_path}: multi-id map value {key!r} -> {ids!r}")
            self.id_map[key] = int(ids[0])
        for sym, want in (("_", PAD_ID), ("^", BOS_ID), ("$", EOS_ID)):
            if self.id_map.get(sym) != want:
                raise FrontendError(f"{config_path}: framing symbol {sym!r} maps to {self.id_map.get(sym)}, expected {want}")
        self.vowel_clusters = tuple(tuple(str(x) for x in c) for c in (config.get("vowel_clusters") or []))
        for c in self.vowel_clusters:
            if "".join(c) not in self.id_map:
                raise FrontendError(f"{config_path}: vowel cluster {''.join(c)!r} has no id")
        self._phonemizer: Any = None
        self._tashkeel: Any = None

    def _espeak(self) -> Any:
        if self._phonemizer is None:
            try:
                from piper.phonemize_espeak import EspeakPhonemizer  # noqa: PLC0415
            except ImportError as exc:
                raise FrontendError(
                    f"this voice phonemizes with Piper's espeak-ng, and piper-tts is not installed; {PIPER_INSTALL_HINT}"
                ) from exc
            self._phonemizer = EspeakPhonemizer()
        return self._phonemizer

    def ids_for_phonemes(self, phonemes: list[str]) -> list[int]:
        """One sentence's codepoints (Piper's phonemize output) -> BOS ids EOS, clusters merged, no pads."""
        if self.phoneme_type == "pinyin":
            try:
                from piper.phonemize_chinese import phonemes_to_ids
            except ImportError as exc:
                raise FrontendError(f"this voice uses Piper's Chinese phonemizer; {PIPER_INSTALL_HINT}") from exc
            return [pid for pid in phonemes_to_ids(phonemes, {k: [v] for k, v in self.id_map.items()}) if pid != PAD_ID]
        merged = merge_vowel_clusters([unicodedata.normalize("NFD", p) for p in phonemes], self.vowel_clusters)
        ids = [BOS_ID]
        missing = 0
        for p in merged:
            pid = self.id_map.get(p)
            if pid is None:
                missing += 1
                continue
            if pid != PAD_ID:
                ids.append(pid)
        if missing:
            logger.warning("sanotts: %d phoneme(s) missing from the voice's phoneme_id_map, skipped", missing)
        ids.append(EOS_ID)
        return ids

    def sentences(self, text: str) -> list[list[int]]:
        clean = text.strip()
        if not clean:
            raise FrontendError("text is empty")
        if self.phoneme_type == "pinyin":
            import sys as _sys  # noqa: PLC0415
            g2pw_dir = Path.home() / ".local/share/piper/g2pW"
            use_piper_zh = False
            if g2pw_dir.is_dir() or "piper.phonemize_chinese" in _sys.modules:
                try:
                    from piper.phonemize_chinese import ChinesePhonemizer  # noqa: PLC0415
                    if self._phonemizer is None:
                        self._phonemizer = ChinesePhonemizer(g2pw_dir)
                    phoneme_sentences = self._phonemizer.phonemize(clean)
                    use_piper_zh = True
                except (ImportError, FileNotFoundError, OSError):
                    use_piper_zh = False
            if not use_piper_zh:
                from . import frontend as _fe, zh_g2p  # noqa: PLC0415
                table = _fe.PhonemeTable(
                    id_map=self.id_map,
                    espeak_voice=self.espeak_voice or "zh",
                    phoneme_type="pinyin",
                )
                out_zh: list[list[int]] = []
                for sent in zh_g2p.split_sentences(clean.replace('"', "").replace("“", "").replace("”", "")):
                    expanded = zh_g2p.numbers_to_words(sent)
                    syls = zh_g2p.sentence_syllables(expanded)
                    phs = zh_g2p.sentence_phonemes(expanded, syls, table)
                    ids = [pid for pid in zh_g2p.phonemes_to_ids(phs, table) if pid != PAD_ID]
                    if len(ids) > 2:
                        out_zh.append(ids)
                if not out_zh:
                    raise FrontendError(f"phonemization produced no usable phonemes for: {text!r}")
                return out_zh
        elif self.phoneme_type == "hebrew":
            if self._phonemizer is None:
                try:
                    from piper.phonemize_hebrew import HebrewPhonemizer  # noqa: PLC0415
                except ImportError as exc:
                    raise FrontendError(f"Hebrew Piper voices need piper-tts>=1.8; {PIPER_INSTALL_HINT}") from exc
                self._phonemizer = HebrewPhonemizer()
            phoneme_sentences = self._phonemizer.phonemize(clean)
        elif self.phoneme_type == "japanese":
            if self._phonemizer is None:
                try:
                    from piper.phonemize_japanese import JapanesePhonemizer  # noqa: PLC0415
                except ImportError as exc:
                    raise FrontendError(
                        'Japanese Piper voices need piper-tts>=1.8 and pyopenjtalk-plus: '
                        'install with `pip install "sanotts[ja]"`'
                    ) from exc
                self._phonemizer = JapanesePhonemizer()
            phoneme_sentences = self._phonemizer.phonemize(clean)
        elif self.phoneme_type == "thai":
            if self._phonemizer is None:
                try:
                    from piper.phonemize_thai import ThaiPhonemizer  # noqa: PLC0415
                except ImportError as exc:
                    raise FrontendError(
                        'Thai Piper voices need piper-tts>=1.8 and tltk: '
                        'install with `pip install "sanotts[th]"`'
                    ) from exc
                self._phonemizer = ThaiPhonemizer()
            phoneme_sentences = self._phonemizer.phonemize(clean)
        elif self.phoneme_type == "lithuanian":
            if self._phonemizer is None:
                try:
                    from piper_tts.phonemize_lithuanian import LithuanianPhonemizer  # noqa: PLC0415
                except ImportError:
                    try:
                        from piper.phonemize_lithuanian import LithuanianPhonemizer  # noqa: PLC0415
                    except ImportError as exc:
                        raise FrontendError(
                            'Lithuanian Piper voices need piper-tts>=1.9.2: '
                            'upgrade with `pip install -U "sanotts[piper]"`'
                        ) from exc
                self._phonemizer = LithuanianPhonemizer()
            phoneme_sentences = self._phonemizer.phonemize(clean)
        elif self.phoneme_type == "rules":
            if self._phonemizer is None:
                try:
                    from piper_tts.phonemize_rules import RulesPhonemizer  # noqa: PLC0415
                except ImportError:
                    try:
                        from piper.phonemize_rules import RulesPhonemizer  # noqa: PLC0415
                    except ImportError as exc:
                        raise FrontendError(
                            'Rule-based Piper voices need piper-tts>=1.9.2: '
                            'upgrade with `pip install -U "sanotts[piper]"`'
                        ) from exc
                self._phonemizer = RulesPhonemizer(self.espeak_voice)
            phoneme_sentences = self._phonemizer.phonemize(clean)
        elif self.phoneme_type == "uroman":
            if self._phonemizer is None:
                try:
                    import uroman as _uroman  # noqa: PLC0415
                except ImportError as exc:
                    raise FrontendError(
                        'This voice uses uroman romanization: '
                        'install the optional extra with `pip install "sanotts[uroman]"`'
                    ) from exc
                self._phonemizer = _uroman.Uroman()
            parts = [p.strip() for p in re.split(r"(?<=[.?!।])\s+", clean) if p.strip()]
            if not parts:
                parts = [clean]
            out_u: list[list[int]] = []
            space_id = self.id_map.get(" ")
            comma_id = self.id_map.get(",", space_id)
            period_id = self.id_map.get(".", space_id)
            for part in parts:
                rom = self._phonemizer.romanize_string(part, lcode=self.espeak_voice or None).lower()
                raw_toks = rom.split()
                words: list[tuple[str, str]] = []
                for rt in raw_toks:
                    punc = ""
                    if any(c in rt for c in ",;:—–"):
                        punc = ","
                    elif any(c in rt for c in ".?!।"):
                        punc = "."
                    w = re.sub(r"[^a-z']", "", rt)
                    if w:
                        words.append((w, punc))
                if not words:
                    continue
                ids_u = [BOS_ID]
                for wi, (w, punc) in enumerate(words):
                    for ch in w:
                        pid = self.id_map.get(ch)
                        if pid is not None and pid != PAD_ID:
                            ids_u.append(pid)
                    if wi < len(words) - 1:
                        sep = comma_id if punc == "," else (period_id if punc == "." else space_id)
                        if sep is not None and sep != PAD_ID:
                            ids_u.append(sep)
                ids_u.append(EOS_ID)
                if len(ids_u) > 2:
                    out_u.append(ids_u)
            if not out_u:
                raise FrontendError(f"uroman produced no usable tokens for: {text!r}")
            return out_u
        elif self.phoneme_type == "mms":
            parts = [p.strip() for p in re.split(r"(?<=[.?!।؟።။។])\s+|\n+", clean) if p.strip()]
            if not parts:
                parts = [clean]
            if self._mms_is_uroman and self._phonemizer is None:
                try:
                    import uroman as _uroman  # noqa: PLC0415
                except ImportError as exc:
                    raise FrontendError(
                        'This voice uses uroman romanization: '
                        'install the optional extra with `pip install "sanotts[uroman]"`'
                    ) from exc
                self._phonemizer = _uroman.Uroman()
            out_m: list[list[int]] = []
            sp_key = " " if " " in self._mms_vocab else ("|" if "|" in self._mms_vocab else None)
            for part in parts:
                s = self._phonemizer.romanize_string(part, lcode=self._mms_iso or None).strip() if self._mms_is_uroman else part
                ids_m = [self._mms_bos]
                for ch in s.lower():
                    if ch in self._mms_vocab:
                        ids_m.append(self._mms_vocab[ch] + self._mms_offset)
                    elif ch.isspace() and sp_key is not None:
                        ids_m.append(self._mms_vocab[sp_key] + self._mms_offset)
                ids_m.append(self._mms_eos)
                if len(ids_m) > 2:
                    out_m.append(ids_m)
            if not out_m:
                raise FrontendError(f"mms vocab produced no usable tokens for: {text!r}")
            return out_m
        else:
            if self.espeak_voice == "ar":
                try:
                    from piper.tashkeel import TashkeelDiacritizer
                except ImportError as exc:
                    raise FrontendError(f"Arabic Piper voices need piper-tts with libtashkeel; {PIPER_INSTALL_HINT}") from exc
                if self._tashkeel is None:
                    self._tashkeel = TashkeelDiacritizer()
                clean = self._tashkeel(clean, taskeen_threshold=0.8)
            phoneme_sentences = self._espeak().phonemize(self.espeak_voice, clean)
        out = [self.ids_for_phonemes(s) for s in phoneme_sentences]
        out = [ids for ids in out if len(ids) > 2]
        if not out:
            raise FrontendError(f"phonemization produced no usable phonemes for: {text!r}")
        return out
