"""sanotts.piper_front: piper-espeak nano voices read Piper's own phoneme ids.

Checked here without piper-tts installed (a stub stands in for Piper's EspeakPhonemizer):

* Piper >= 1.5 vowel clusters are merged before mapping ("a" "ɪ" -> "aɪ"), greedily from the left.
* Ids are framed BOS ... EOS with Piper's interleaved pad id removed.
* Sentences come out one id list each, empty ones dropped.
* A config whose cluster has no id, or whose framing ids are not Piper's, is refused.

Run:  python3 -m pytest pypkg/tests/test_piper_front.py -v
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pypkg"))

from sanotts import piper_front  # noqa: E402
from sanotts.frontend import FrontendError  # noqa: E402

MAP = {"_": [0], "^": [1], "$": [2], " ": [3], ".": [10], "a": [14], "n": [26], "s": [31], "ɪ": [74],
       "ʊ": [100], "h": [20], "ˈ": [120], "aɪ": [161], "aʊ": [162]}


def _config(tmp_path, **over):
    cfg = {"phoneme_type": "espeak", "espeak": {"voice": "de"}, "phoneme_id_map": MAP,
           "vowel_clusters": [["a", "ɪ"], ["a", "ʊ"]]}
    cfg.update(over)
    p = tmp_path / "piper-phoneme-config.json"
    p.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    return p


class _Stub:
    def __init__(self, out):
        self.out, self.calls = out, []

    def phonemize(self, voice, text):
        self.calls.append((voice, text))
        return self.out


def test_clusters_merged_and_pads_dropped(tmp_path):
    f = piper_front.PiperFront(_config(tmp_path))
    # "aɪn haʊs." as Piper's espeak bridge returns it: one codepoint per item
    ph = ["a", "ɪ", "n", " ", "h", "ˈ", "a", "ʊ", "s", "."]
    assert f.ids_for_phonemes(ph) == [1, 161, 26, 3, 20, 120, 162, 31, 10, 2]


def test_without_clusters_codepoints_map_one_to_one(tmp_path):
    f = piper_front.PiperFront(_config(tmp_path, vowel_clusters=[]))
    assert f.ids_for_phonemes(["a", "ɪ"]) == [1, 14, 74, 2]


def test_sentences_one_list_each(tmp_path):
    f = piper_front.PiperFront(_config(tmp_path))
    f._phonemizer = _Stub([["a", "n", "."], [], ["h", "a", "ɪ", "."]])
    assert f.sentences("An. Hai.") == [[1, 14, 26, 10, 2], [1, 20, 161, 10, 2]]
    assert f._phonemizer.calls == [("de", "An. Hai.")]


def test_empty_text_refused(tmp_path):
    with pytest.raises(FrontendError):
        piper_front.PiperFront(_config(tmp_path)).sentences("  ")


def test_cluster_without_id_refused(tmp_path):
    with pytest.raises(FrontendError, match="vowel cluster"):
        piper_front.PiperFront(_config(tmp_path, vowel_clusters=[["n", "s"]]))


def test_bad_framing_refused(tmp_path):
    bad = dict(MAP); bad["^"] = [5]
    with pytest.raises(FrontendError, match="framing"):
        piper_front.PiperFront(_config(tmp_path, phoneme_id_map=bad))


def test_arabic_tashkeel_precedes_piper_espeak(tmp_path, monkeypatch):
    f = piper_front.PiperFront(_config(tmp_path, espeak={"voice": "ar"}))
    seen = []
    class Diacritizer:
        def __init__(self): pass
        def __call__(self, text, taskeen_threshold=None):
            seen.append((text, taskeen_threshold))
            return "diacritized"
    monkeypatch.setitem(sys.modules, "piper", types.ModuleType("piper"))
    tash = types.ModuleType("piper.tashkeel")
    tash.TashkeelDiacritizer = Diacritizer
    monkeypatch.setitem(sys.modules, "piper.tashkeel", tash)
    stub = _Stub([["a", "n", "."]])
    f._phonemizer = stub
    assert f.sentences("Arabic") == [[1, 14, 26, 10, 2]]
    assert seen == [("Arabic", 0.8)]
    assert stub.calls == [("ar", "diacritized")]


def test_pinyin_uses_piper_converter_and_removes_pads(tmp_path, monkeypatch):
    f = piper_front.PiperFront(_config(tmp_path, phoneme_type="pinyin", espeak={}))
    pkg = types.ModuleType("piper")
    pkg.__path__ = []
    chinese = types.ModuleType("piper.phonemize_chinese")
    def to_ids(phonemes, id_map):
        assert phonemes == ["ni3", "好"]
        assert id_map["_"] == [0]
        return [1, 20, 0, 21, 0, 2]
    chinese.phonemes_to_ids = to_ids
    class PinyinStub:
        def __init__(self, model_dir): pass
        def phonemize(self, text): return [["ni3", "好"]]
    chinese.ChinesePhonemizer = PinyinStub
    monkeypatch.setitem(sys.modules, "piper", pkg)
    monkeypatch.setitem(sys.modules, "piper.phonemize_chinese", chinese)
    assert f.sentences("你好") == [[1, 20, 21, 2]]


def test_require_piper_names_the_extra_when_missing(monkeypatch):
    real = piper_front.importlib.util.find_spec
    monkeypatch.setattr(piper_front.importlib.util, "find_spec",
                        lambda name, *a: None if name == "piper" else real(name, *a))
    with pytest.raises(FrontendError, match=r'pip install "sanotts\[piper\]"'):
        piper_front.require_piper("voice 'de-nano'")


def test_require_piper_passes_when_installed(monkeypatch, caplog):
    monkeypatch.setattr(piper_front.importlib.util, "find_spec", lambda name, *a: object())
    monkeypatch.setattr(piper_front.importlib.metadata, "version", lambda name: "1.8.0")
    with caplog.at_level("WARNING", logger=piper_front.logger.name):
        piper_front.require_piper()
    assert not caplog.records


def test_require_piper_warns_on_an_old_piper(monkeypatch, caplog):
    monkeypatch.setattr(piper_front.importlib.util, "find_spec", lambda name, *a: object())
    monkeypatch.setattr(piper_front.importlib.metadata, "version", lambda name: "1.4.2")
    with caplog.at_level("WARNING", logger=piper_front.logger.name):
        piper_front.require_piper("voice 'ru-nano'")
    assert "older than 1.8" in caplog.text


@pytest.mark.parametrize("text,want", [("1.8.0", (1, 8, 0)), ("1.10.2rc1", (1, 10, 2)), ("2", (2,)), ("1.x", (1,))])
def test_version_tuple(text, want):
    assert piper_front._version_tuple(text) == want

def test_uroman_phonemizer_builds_ids_without_piper(tmp_path, monkeypatch):
    vocab = ["_", "^", "$", " ", ",", "."] + [chr(c) for c in range(ord("a"), ord("z") + 1)] + ["'"]
    cfg = tmp_path / "uroman.json"
    cfg.write_text(json.dumps({
        "phoneme_type": "uroman",
        "espeak": {"voice": "pan"},
        "phoneme_id_map": {ch: [i] for i, ch in enumerate(vocab)},
    }), encoding="utf-8")
    mod = types.ModuleType("uroman")
    class FakeUroman:
        def romanize_string(self, text, lcode=None):
            assert lcode == "pan"
            return "sat sri, akaal."
    mod.Uroman = FakeUroman
    monkeypatch.setitem(sys.modules, "uroman", mod)
    f = piper_front.PiperFront(cfg)
    sents = f.sentences("ਸਤ ਸ੍ਰੀ, ਅਕਾਲ।")
    assert len(sents) == 1
    assert sents[0][0] == 1 and sents[0][-1] == 2
    assert 4 in sents[0]  # comma separator preserved
