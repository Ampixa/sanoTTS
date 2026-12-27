"""The bundled voice registry (sanotts/tables/voices.json).

Since 0.5.7 the name heart-nano means the streaming 104k voice with the harmonic-plus-noise decoder; since
0.5.8 it is the same voice with float16 decoder weights and no neural decoder blob (heartnano-f16/; 0.5.7 read
heartnano-dsp/). 0.5.6 pointed it at heartnanos/ (263k, neural decoder); heart-nano-s is kept as an alias so
0.5.5 scripts keep working. The first heart-nano (heartnano/, 294k) is no longer in the registry.

Since 0.7.0 heart is the 888k voice with the harmonic-plus-noise decoder (heart-dsp/); the 2.27M voice of 0.5.x
stays as heart-2p27m (heart/). The twelve voices-v3 nano voices (*-nano) need the piper extra.

Run:  python3 -m pytest pypkg/tests/test_voice_registry.py -v
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pypkg"))

from sanotts import voicepack  # noqa: E402


def _voices():
    with voicepack.KNOWN_VOICES_TABLE.open(encoding="utf-8") as fh:
        return json.load(fh)["voices"]


def test_heart_nano_is_the_streaming_voice():
    e = voicepack._registry_entry("heart-nano")
    assert e["package"] == "heartnano-f16"
    assert e["parameters"] == 104_215
    assert e["archive"] == "heartnano-f16-s48k65"
    assert voicepack.voice_runtime("heart-nano") == "nano"


def test_heart_nano_s_is_an_alias():
    a, b = voicepack._registry_entry("heart-nano-s"), voicepack._registry_entry("heart-nano")
    assert a.pop("alias_of") == "heart-nano"
    assert a == b


def test_first_heart_nano_is_gone():
    assert all(v["package"] != "heartnano" for v in _voices().values())


def test_aliases_point_at_real_entries():
    voices = _voices()
    for name, v in voices.items():
        target = v.get("alias_of")
        if target is None:
            continue
        assert target in voices and "alias_of" not in voices[target], name
        same = {k: x for k, x in v.items() if k != "alias_of"}
        assert same == voices[target], name


def test_unknown_voice_lists_names():
    with pytest.raises(voicepack.VoicePackError, match="heart-nano"):
        voicepack._registry_entry("heart-nanoo")


def test_dsp_voice_has_its_own_cache_directory():
    assert voicepack._registry_entry("heart-nano")["package"] not in ("heartnanos", "heartnano-dsp")


NANO_V3 = {
    "de-nano": "de_DE",
    "fr-nano": "fr_FR",
    "es-nano": "es_ES",
    "it-nano": "it_IT",
    "vi-nano": "vi_VN",
    "ru-nano": "ru_RU",
    "hi-nano": "hi_IN",
    "id-nano": "id_ID",
    "ne-nano": "ne_NP",
    "amy-nano": "en_US",
    "hfc-nano": "en_US",
    "kristin-nano": "en_US",
}


def test_heart_is_the_dsp_voice_and_the_old_one_stays():
    new, old = voicepack._registry_entry("heart"), voicepack._registry_entry("heart-2p27m")
    assert (new["package"], new["parameters"], new["release"]) == ("heart-dsp", 888_097, "voices-v3")
    assert (old["package"], old["parameters"], old["archive"]) == ("heart", 2_272_145, "heart-r227f32")
    assert new["package"] != old["package"]


def test_v3_nano_voices_are_registered():
    voices = _voices()
    for name, lang in NANO_V3.items():
        e = voices[name]
        assert e["language"] == lang and e["runtime"] == "nano" and e["release"] == "voices-v3", name
        assert e["requires_extra"] == "piper" and e["sample_rate"] == 24000, name
        assert 100_000 < e["parameters"] < 120_000 and 200_000 < e["size_bytes"] < 230_000, name


def test_every_package_has_one_name_or_an_alias():
    seen = {}
    for name, e in _voices().items():
        if "alias_of" in e:
            continue
        assert e["package"] not in seen, (name, seen.get(e["package"]))
        seen[e["package"]] = name


def test_old_names_are_kept():
    voices = _voices()
    for name, package in {
        "amy": "amy-en-1p46m",
        "vi": "vi-vais1000-1p46m",
        "id": "id-newstts-1p46m",
        "zh": "zh-xiaoya-1p55m",
        "heart-nano": "heartnano-f16",
        "kristin": "kristin-en-1p4m",
        "hfc": "hfc-en-1p8m",
    }.items():
        assert voices[name]["package"] == package, name


def test_tiny_voice_is_registered():
    e = voicepack._registry_entry("en-hfc-26k")
    assert (e["package"], e["runtime"], e["release"], e["parameters"]) == ("en-hfc-26k", "tiny", "voices-v3", 26_435)
    assert e["requires_extra"] == "piper" and e["sample_rate"] == 24000
    assert voicepack.voice_runtime("en-hfc-26k") == "tiny"


NANO_V4 = {
    "pt-nano": ("pt_BR", "piper"),
    "cs-nano": ("cs_CZ", "piper"),
    "ro-nano": ("ro_RO", "piper"),
    "tr-nano": ("tr_TR", "piper"),
    "pl-nano": ("pl_PL", "piper"),
    "ar-nano": ("ar_JO", "piper"),
    "zh-nano": ("zh_CN", None),
}


def test_v4_nano_voices_are_registered():
    voices = _voices()
    for name, (lang, extra) in NANO_V4.items():
        e = voices[name]
        assert e["language"] == lang and e["runtime"] == "nano" and e["release"] == "voices-v4", name
        assert e.get("requires_extra") == extra and e["sample_rate"] == 24000, name
        assert 100_000 < e["parameters"] < 120_000 and 180_000 < e["size_bytes"] < 230_000, name

NANO_V5 = {
    "nl-nano": ("nl_NL", "piper"),
    "ta-nano": ("ta_IN", "piper"),
    "bn-nano": ("bn_BD", "piper"),
    "te-nano": ("te_IN", "piper"),
    "uk-nano": ("uk_UA", "piper"),
    "ja-nano": ("ja_JP", "piper"),
    "el-nano": ("el_GR", "piper"),
    "mr-nano": ("mr_IN", "piper"),
    "he-nano": ("he_IL", "piper"),
    "ko-nano": ("ko_KR", "piper"),
    "sv-nano": ("sv_SE", "piper"),
    "ur-nano": ("ur_PK", "piper"),
    "fa-nano": ("fa_IR", "piper"),
}


def test_v5_nano_voices_are_registered():
    voices = _voices()
    for name, (lang, extra) in NANO_V5.items():
        e = voices[name]
        assert e["language"] == lang and e["runtime"] == "nano" and e["release"] == "voices-v5", name
        assert e.get("requires_extra") == extra and e["sample_rate"] == 24000, name
        assert 100_000 < e["parameters"] < 120_000 and 175_000 < e["size_bytes"] < 230_000, name

NANO_V6 = {
    "af-nano": ("af_ZA", "piper"),
    "hu-nano": ("hu_HU", "piper"),
    "lv-nano": ("lv_LV", "piper"),
    "sq-nano": ("sq_AL", "piper"),
    "fi-nano": ("fi_FI", "piper"),
    "ml-nano": ("ml_IN", "piper"),
    "th-nano": ("th_TH", "piper"),
    "da-nano": ("da_DK", "piper"),
    "kn-nano": ("kn_IN", "piper"),
    "gu-nano": ("gu_IN", "piper"),
    "sl-nano": ("sl_SI", "piper"),
    "si-nano": ("si_LK", "piper"),
    "eu-nano": ("eu_ES", "piper"),
    "bg-nano": ("bg_BG", "piper"),
    "ca-nano": ("ca_ES", "piper"),
    "et-nano": ("et_EE", "piper"),
    "kk-nano": ("kk_KZ", "piper"),
    "sw-nano": ("sw_CD", "piper"),
    "no-nano": ("no_NO", "piper"),
    "sk-nano": ("sk_SK", "piper"),
}


def test_v6_nano_voices_are_registered():
    voices = _voices()
    for name, (lang, extra) in NANO_V6.items():
        e = voices[name]
        assert e["language"] == lang and e["runtime"] == "nano" and e["release"] == "voices-v6", name
        assert e.get("requires_extra") == extra and e["sample_rate"] == 24000, name
        assert 100_000 < e["parameters"] < 120_000 and 175_000 < e["size_bytes"] < 230_000, name

NANO_V7 = {
    "lt-nano": ("lt_LT", "piper"),
    "xh-nano": ("xh_ZA", "piper"),
    "hy-nano": ("hy_AM", "piper"),
    "tt-nano": ("tt_RU", "piper"),
    "is-nano": ("is_IS", "piper"),
    "tn-nano": ("tn_ZA", "piper"),
    "st-nano": ("st_ZA", "piper"),
    "lb-nano": ("lb_LU", "piper"),
    "ku-nano": ("ku_TR", "piper"),
    "cy-nano": ("cy_GB", "piper"),
    "pa-nano": ("pa_IN", "uroman"),
    "doi-nano": ("doi_IN", "uroman"),
    "sd-nano": ("sd_IN", "uroman"),
    "sa-nano": ("sa_IN", "uroman"),
    "or-nano": ("or_IN", "uroman"),
    "as-nano": ("as_IN", "uroman"),
    "kok-nano": ("kok_IN", "uroman"),
    "ks-nano": ("ks_IN", "uroman"),
    "mai-nano": ("mai_IN", "uroman"),
}


def test_v7_nano_voices_are_registered():
    voices = _voices()
    for name, (lang, extra) in NANO_V7.items():
        e = voices[name]
        assert e["language"] == lang and e["runtime"] == "nano" and e["release"] == "voices-v7", name
        assert e.get("requires_extra") == extra and e["sample_rate"] == 24000, name
        assert 100_000 < e["parameters"] < 120_000 and 140_000 < e["size_bytes"] < 230_000, name

NANO_V7_MMS = {
    "ms-nano": ("ms_MY", None),
    "tl-nano": ("tl_PH", None),
    "jv-nano": ("jv_ID", None),
    "su-nano": ("su_ID", None),
    "ceb-nano": ("ceb_PH", None),
    "my-nano": ("my_MM", None),
    "km-nano": ("km_KH", None),
    "lo-nano": ("lo_LA", None),
    "mn-nano": ("mn_MN", None),
    "bo-nano": ("bo_CN", None),
    "az-nano": ("az_AZ", None),
    "tg-nano": ("tg_TJ", None),
    "ky-nano": ("ky_KG", None),
    "ba-nano": ("ba_RU", None),
    "cv-nano": ("cv_RU", None),
    "am-nano": ("am_ET", 'uroman'),
    "yo-nano": ("yo_NG", None),
    "ha-nano": ("ha_NG", None),
    "so-nano": ("so_SO", None),
    "om-nano": ("om_ET", None),
    "rw-nano": ("rw_RW", None),
    "rn-nano": ("rn_BI", None),
    "mg-nano": ("mg_MG", None),
    "ny-nano": ("ny_MW", None),
    "sn-nano": ("sn_ZW", None),
    "lg-nano": ("lg_UG", None),
    "ts-nano": ("ts_ZA", None),
    "ki-nano": ("ki_KE", None),
    "bem-nano": ("bem_ZM", None),
    "ee-nano": ("ee_GH", None),
    "ak-nano": ("ak_GH", None),
    "fon-nano": ("fon_BJ", None),
    "bm-nano": ("bm_ML", None),
    "dyu-nano": ("dyu_CI", None),
    "mos-nano": ("mos_BF", None),
    "ff-nano": ("ff_SN", None),
    "ach-nano": ("ach_UG", None),
    "teo-nano": ("teo_UG", None),
    "sg-nano": ("sg_CF", None),
    "ht-nano": ("ht_HT", None),
    "gn-nano": ("gn_PY", None),
    "quh-nano": ("quh_BO", None),
    "quy-nano": ("quy_PE", None),
    "ay-nano": ("ay_BO", None),
    "tpi-nano": ("tpi_PG", None),
    "fj-nano": ("fj_FJ", None),
    "sm-nano": ("sm_WS", None),
    "ilo-nano": ("ilo_PH", None),
    "war-nano": ("war_PH", None),
    "bcl-nano": ("bcl_PH", None),
    "hil-nano": ("hil_PH", None),
    "min-nano": ("min_ID", None),
    "ace-nano": ("ace_ID", None),
    "ban-nano": ("ban_ID", None),
    "mad-nano": ("mad_ID", None),
}


def test_v7_mms_voices_are_registered():
    voices = _voices()
    for name, (lang, extra) in NANO_V7_MMS.items():
        e = voices[name]
        assert e["language"] == lang and e["runtime"] == "nano" and e["release"] == "voices-v7", name
        assert e.get("requires_extra") == extra and e["sample_rate"] == 24000, name
        assert 140_000 < e["parameters"] < 170_000 and 130_000 < e["size_bytes"] < 210_000, name
