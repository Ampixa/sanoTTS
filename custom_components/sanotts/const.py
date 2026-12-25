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
)

VOICES_BY_ALIAS: Final[dict[str, VoiceInfo]] = {v.alias: v for v in VOICES}

# Deterministic order, so the entity's language list is stable across restarts.
SUPPORTED_LANGUAGES: Final[list[str]] = sorted({v.language for v in VOICES})

DEFAULT_VOICE: Final = "amy"
