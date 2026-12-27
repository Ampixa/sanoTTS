"""Constants for the sanoTTS integration."""

from __future__ import annotations

from typing import Final

DOMAIN: Final = "sanotts"

# Config-entry keys.
CONF_VOICE: Final = "voice"
CONF_VOICE_DIR: Final = "voice_dir"

# Per-call TTS option key. There is no core constant for speaking rate, so the
# name is ours; the voice option uses homeassistant.components.tts.ATTR_VOICE.
OPT_LENGTH_SCALE: Final = "length_scale"


class VoiceInfo:
    """One selectable voice: its sanotts alias, a label, and its HA language."""

    __slots__ = ("alias", "label", "language")

    def __init__(self, alias: str, label: str, language: str) -> None:
        """Store the alias the sanotts package knows and how to present it."""
        self.alias = alias
        self.label = label
        self.language = language


# Sizes here are the MEASURED parameter counts, which for three voices differ
# from the figure baked into their package name: vi-vais1000-1p46m is actually
# 1,565,484 and id-newstts-1p46m 1,562,124, and amy is 1,454,284. Deriving the
# label from the package name reproduces the stale number the README was
# corrected away from.
# Mirrors pypkg/sanotts/tables/voices.json in this repository, converted to the
# hyphenated language tags Home Assistant uses (the package writes en_US).
# tools/check_sanotts_ha_voices.py asserts the two stay in step, so a voice
# added to the package but not here is a test failure rather than a surprise.
VOICES: Final[tuple[VoiceInfo, ...]] = (
    VoiceInfo("ar", "Arabic (1.57M)", "ar-JO"),
    VoiceInfo("ar-nano", "Arabic nano (110k)", "ar-JO"),
    VoiceInfo("cs", "Czech (1.57M)", "cs-CZ"),
    VoiceInfo("cs-tiny", "Czech small (510k)", "cs-CZ"),
    VoiceInfo("cs-nano", "Czech nano (110k)", "cs-CZ"),
    VoiceInfo("de", "German (1.57M)", "de-DE"),
    VoiceInfo("de-tiny", "German small (510k)", "de-DE"),
    VoiceInfo("de-nano", "German nano (110k)", "de-DE"),
    VoiceInfo("amy", "Amy — English (1.45M)", "en-US"),
    VoiceInfo("amy-1p1m", "Amy small — English (1.1M)", "en-US"),
    VoiceInfo("amy-1p8m", "Amy large — English (1.8M)", "en-US"),
    VoiceInfo("amy-nano", "Amy nano — English (110k)", "en-US"),
    VoiceInfo("heart", "Heart — English (888k)", "en-US"),
    VoiceInfo("heart-2p27m", "Heart classic — English (2.27M)", "en-US"),
    VoiceInfo("heart-nano", "Heart nano — English (104k)", "en-US"),
    VoiceInfo("heart-nano-s", "Heart nano streaming — English (104k)", "en-US"),
    VoiceInfo("hfc", "HFC — English (1.8M)", "en-US"),
    VoiceInfo("hfc-nano", "HFC nano — English (110k)", "en-US"),
    VoiceInfo("en-hfc-26k", "HFC 26k — English (26k)", "en-US"),
    VoiceInfo("hfc-26k", "HFC 26k — English (26k, alias of en-hfc-26k)", "en-US"),
    VoiceInfo("kristin", "Kristin — English (1.4M)", "en-US"),
    VoiceInfo("kristin-nano", "Kristin nano — English (110k)", "en-US"),
    VoiceInfo("es", "Spanish (1.56M)", "es-ES"),
    VoiceInfo("es-tiny", "Spanish small (510k)", "es-ES"),
    VoiceInfo("es-nano", "Spanish nano (110k)", "es-ES"),
    VoiceInfo("fr", "French (1.57M)", "fr-FR"),
    VoiceInfo("fr-nano", "French nano (110k)", "fr-FR"),
    VoiceInfo("hi-nano", "Hindi nano (110k)", "hi-IN"),
    VoiceInfo("id", "Indonesian (1.56M)", "id-ID"),
    VoiceInfo("id-nano", "Indonesian nano (110k)", "id-ID"),
    VoiceInfo("it", "Italian (1.57M)", "it-IT"),
    VoiceInfo("it-tiny", "Italian small (510k)", "it-IT"),
    VoiceInfo("it-nano", "Italian nano (110k)", "it-IT"),
    VoiceInfo("ne-nano", "Nepali nano (110k)", "ne-NP"),
    VoiceInfo("pl-nano", "Polish nano (110k)", "pl-PL"),
    VoiceInfo("pt", "Portuguese (1.57M)", "pt-BR"),
    VoiceInfo("pt-tiny", "Portuguese small (510k)", "pt-BR"),
    VoiceInfo("pt-nano", "Portuguese nano (110k)", "pt-BR"),
    VoiceInfo("ro", "Romanian (1.57M)", "ro-RO"),
    VoiceInfo("ro-tiny", "Romanian small (510k)", "ro-RO"),
    VoiceInfo("ro-nano", "Romanian nano (110k)", "ro-RO"),
    VoiceInfo("ru", "Russian (1.57M)", "ru-RU"),
    VoiceInfo("ru-tiny", "Russian small (510k)", "ru-RU"),
    VoiceInfo("ru-nano", "Russian nano (109k)", "ru-RU"),
    VoiceInfo("tr", "Turkish (1.56M)", "tr-TR"),
    VoiceInfo("tr-tiny", "Turkish small (510k)", "tr-TR"),
    VoiceInfo("tr-nano", "Turkish nano (110k)", "tr-TR"),
    VoiceInfo("vi", "Vietnamese (1.57M)", "vi-VN"),
    VoiceInfo("vi-nano", "Vietnamese nano (110k)", "vi-VN"),
    VoiceInfo("zh", "Chinese (1.55M)", "zh-CN"),
    VoiceInfo("zh-nano", "Chinese nano (105k)", "zh-CN"),
    VoiceInfo("bn-nano", "Bengali nano (110k)", "bn-BD"),
    VoiceInfo("el-nano", "Greek nano (110k)", "el-GR"),
    VoiceInfo("fa-nano", "Persian nano (110k)", "fa-IR"),
    VoiceInfo("he-nano", "Hebrew nano (110k)", "he-IL"),
    VoiceInfo("ja-nano", "Japanese nano (110k)", "ja-JP"),
    VoiceInfo("ko-nano", "Korean nano (110k)", "ko-KR"),
    VoiceInfo("mr-nano", "Marathi nano (110k)", "mr-IN"),
    VoiceInfo("nl-nano", "Dutch nano (110k)", "nl-NL"),
    VoiceInfo("sv-nano", "Swedish nano (108k)", "sv-SE"),
    VoiceInfo("ta-nano", "Tamil nano (110k)", "ta-IN"),
    VoiceInfo("te-nano", "Telugu nano (110k)", "te-IN"),
    VoiceInfo("uk-nano", "Ukrainian nano (109k)", "uk-UA"),
    VoiceInfo("ur-nano", "Urdu nano (110k)", "ur-PK"),
    VoiceInfo("af-nano", "Afrikaans nano (110k)", "af-ZA"),
    VoiceInfo("bg-nano", "Bulgarian nano (110k)", "bg-BG"),
    VoiceInfo("ca-nano", "Catalan nano (110k)", "ca-ES"),
    VoiceInfo("da-nano", "Danish nano (109k)", "da-DK"),
    VoiceInfo("et-nano", "Estonian nano (110k)", "et-EE"),
    VoiceInfo("eu-nano", "Basque nano (110k)", "eu-ES"),
    VoiceInfo("fi-nano", "Finnish nano (110k)", "fi-FI"),
    VoiceInfo("gu-nano", "Gujarati nano (110k)", "gu-IN"),
    VoiceInfo("hu-nano", "Hungarian nano (110k)", "hu-HU"),
    VoiceInfo("kk-nano", "Kazakh nano (108k)", "kk-KZ"),
    VoiceInfo("kn-nano", "Kannada nano (110k)", "kn-IN"),
    VoiceInfo("lv-nano", "Latvian nano (110k)", "lv-LV"),
    VoiceInfo("ml-nano", "Malayalam nano (110k)", "ml-IN"),
    VoiceInfo("no-nano", "Norwegian nano (110k)", "no-NO"),
    VoiceInfo("si-nano", "Sinhala nano (110k)", "si-LK"),
    VoiceInfo("sk-nano", "Slovak nano (110k)", "sk-SK"),
    VoiceInfo("sl-nano", "Slovenian nano (110k)", "sl-SI"),
    VoiceInfo("sq-nano", "Albanian nano (110k)", "sq-AL"),
    VoiceInfo("sw-nano", "Swahili nano (110k)", "sw-CD"),
    VoiceInfo("th-nano", "Thai nano (110k)", "th-TH"),
    VoiceInfo("as-nano", "Assamese nano (103k)", "as-IN"),
    VoiceInfo("cy-nano", "Welsh nano (110k)", "cy-GB"),
    VoiceInfo("doi-nano", "Dogri nano (103k)", "doi-IN"),
    VoiceInfo("hy-nano", "Armenian nano (110k)", "hy-AM"),
    VoiceInfo("is-nano", "Icelandic nano (108k)", "is-IS"),
    VoiceInfo("kok-nano", "Konkani nano (103k)", "kok-IN"),
    VoiceInfo("ks-nano", "Kashmiri nano (103k)", "ks-IN"),
    VoiceInfo("ku-nano", "Kurdish nano (110k)", "ku-TR"),
    VoiceInfo("lb-nano", "Luxembourgish nano (110k)", "lb-LU"),
    VoiceInfo("lt-nano", "Lithuanian nano (110k)", "lt-LT"),
    VoiceInfo("mai-nano", "Maithili nano (103k)", "mai-IN"),
    VoiceInfo("or-nano", "Odia nano (103k)", "or-IN"),
    VoiceInfo("pa-nano", "Punjabi nano (103k)", "pa-IN"),
    VoiceInfo("sa-nano", "Sanskrit nano (103k)", "sa-IN"),
    VoiceInfo("sd-nano", "Sindhi nano (103k)", "sd-IN"),
    VoiceInfo("st-nano", "Southern Sotho nano (110k)", "st-ZA"),
    VoiceInfo("tn-nano", "Tswana nano (110k)", "tn-ZA"),
    VoiceInfo("tt-nano", "Tatar nano (110k)", "tt-RU"),
    VoiceInfo("xh-nano", "Xhosa nano (110k)", "xh-ZA"),
    VoiceInfo("ace-nano", "Acehnese nano (165k MMS)", "ace-ID"),
    VoiceInfo("ach-nano", "Acholi nano (164k MMS)", "ach-UG"),
    VoiceInfo("ak-nano", "Akan nano (164k MMS)", "ak-GH"),
    VoiceInfo("am-nano", "Amharic nano (164k MMS)", "am-ET"),
    VoiceInfo("ay-nano", "Aymara nano (165k MMS)", "ay-BO"),
    VoiceInfo("az-nano", "Azerbaijani nano (165k MMS)", "az-AZ"),
    VoiceInfo("ba-nano", "Bashkir nano (166k MMS)", "ba-RU"),
    VoiceInfo("ban-nano", "Balinese nano (164k MMS)", "ban-ID"),
    VoiceInfo("bcl-nano", "Central Bikol nano (164k MMS)", "bcl-PH"),
    VoiceInfo("bem-nano", "Bemba nano (165k MMS)", "bem-ZM"),
    VoiceInfo("bm-nano", "Bambara nano (165k MMS)", "bm-ML"),
    VoiceInfo("bo-nano", "Tibetan nano (167k MMS)", "bo-CN"),
    VoiceInfo("ceb-nano", "Cebuano nano (165k MMS)", "ceb-PH"),
    VoiceInfo("cv-nano", "Chuvash nano (165k MMS)", "cv-RU"),
    VoiceInfo("dyu-nano", "Dyula nano (165k MMS)", "dyu-CI"),
    VoiceInfo("ee-nano", "Ewe nano (166k MMS)", "ee-GH"),
    VoiceInfo("ff-nano", "Fula nano (165k MMS)", "ff-SN"),
    VoiceInfo("fj-nano", "Fijian nano (165k MMS)", "fj-FJ"),
    VoiceInfo("fon-nano", "Fon nano (166k MMS)", "fon-BJ"),
    VoiceInfo("gn-nano", "Guaraní nano (166k MMS)", "gn-PY"),
    VoiceInfo("ha-nano", "Hausa nano (165k MMS)", "ha-NG"),
    VoiceInfo("hil-nano", "Hiligaynon nano (165k MMS)", "hil-PH"),
    VoiceInfo("ht-nano", "Haitian Creole nano (165k MMS)", "ht-HT"),
    VoiceInfo("ilo-nano", "Ilocano nano (165k MMS)", "ilo-PH"),
    VoiceInfo("jv-nano", "Javanese nano (164k MMS)", "jv-ID"),
    VoiceInfo("ki-nano", "Kikuyu nano (165k MMS)", "ki-KE"),
    VoiceInfo("km-nano", "Khmer nano (168k MMS)", "km-KH"),
    VoiceInfo("ky-nano", "Kyrgyz nano (165k MMS)", "ky-KG"),
    VoiceInfo("lg-nano", "Luganda nano (164k MMS)", "lg-UG"),
    VoiceInfo("lo-nano", "Lao nano (166k MMS)", "lo-LA"),
    VoiceInfo("mad-nano", "Madurese nano (165k MMS)", "mad-ID"),
    VoiceInfo("mg-nano", "Malagasy nano (164k MMS)", "mg-MG"),
    VoiceInfo("min-nano", "Minangkabau nano (165k MMS)", "min-ID"),
    VoiceInfo("mn-nano", "Mongolian nano (167k MMS)", "mn-MN"),
    VoiceInfo("mos-nano", "Mossi nano (165k MMS)", "mos-BF"),
    VoiceInfo("ms-nano", "Malay nano (165k MMS)", "ms-MY"),
    VoiceInfo("my-nano", "Burmese nano (166k MMS)", "my-MM"),
    VoiceInfo("ny-nano", "Chichewa nano (165k MMS)", "ny-MW"),
    VoiceInfo("om-nano", "Oromo nano (164k MMS)", "om-ET"),
    VoiceInfo("quh-nano", "South Bolivian Quechua nano (165k MMS)", "quh-BO"),
    VoiceInfo("quy-nano", "Ayacucho Quechua nano (165k MMS)", "quy-PE"),
    VoiceInfo("rn-nano", "Kirundi nano (164k MMS)", "rn-BI"),
    VoiceInfo("rw-nano", "Kinyarwanda nano (165k MMS)", "rw-RW"),
    VoiceInfo("sg-nano", "Sango nano (165k MMS)", "sg-CF"),
    VoiceInfo("sm-nano", "Samoan nano (164k MMS)", "sm-WS"),
    VoiceInfo("sn-nano", "Shona nano (165k MMS)", "sn-ZW"),
    VoiceInfo("so-nano", "Somali nano (164k MMS)", "so-SO"),
    VoiceInfo("su-nano", "Sundanese nano (165k MMS)", "su-ID"),
    VoiceInfo("teo-nano", "Ateso nano (164k MMS)", "teo-UG"),
    VoiceInfo("tg-nano", "Tajik nano (165k MMS)", "tg-TJ"),
    VoiceInfo("tl-nano", "Tagalog nano (165k MMS)", "tl-PH"),
    VoiceInfo("tpi-nano", "Tok Pisin nano (165k MMS)", "tpi-PG"),
    VoiceInfo("ts-nano", "Tsonga nano (164k MMS)", "ts-ZA"),
    VoiceInfo("war-nano", "Waray nano (165k MMS)", "war-PH"),
    VoiceInfo("yo-nano", "Yoruba nano (165k MMS)", "yo-NG"),
)

VOICES_BY_ALIAS: Final[dict[str, VoiceInfo]] = {v.alias: v for v in VOICES}

# Deterministic order, so the entity's language list is stable across restarts.
SUPPORTED_LANGUAGES: Final[list[str]] = sorted({v.language for v in VOICES})

DEFAULT_VOICE: Final = "amy"
