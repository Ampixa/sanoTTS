#!/usr/bin/env python3
"""Generate the isolated Piper 1.8 codepoint-to-ID header for browser G2P."""
import argparse
import json
from pathlib import Path


def table(name: str, config_path: Path) -> list[str]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    voice = config.get("espeak", {}).get("voice", name)
    entries = sorted(
        (ord(symbol), int(ids[0]))
        for symbol, ids in config["phoneme_id_map"].items()
        if len(symbol) == 1 and ids
    )
    lines = [f"static const cp_id_t CP_ID_{name.upper()}[{len(entries)}] = {{"]
    lines.extend(f"  {{0x{cp:X},{phoneme_id}}}," for cp, phoneme_id in entries)
    lines.append("};")
    lines.append(f"#define SNT_{name.upper()}_VOICE \"{voice}\"")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--de-config", type=Path, required=True)
    parser.add_argument("--fr-config", type=Path, required=True)
    parser.add_argument("--es-config", type=Path)
    parser.add_argument("--it-config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("mcu/ports/wasm/cp_id_tables_piper18.h"))
    args = parser.parse_args()
    configs = [("de", args.de_config), ("fr", args.fr_config)]
    configs.extend((name, path) for name, path in (("es", args.es_config), ("it", args.it_config)) if path)
    lines = [
        "/* Generated from Piper voice inference configs; do not hand edit. */",
        "#ifndef CP_ID_TABLES_PIPER18_H",
        "#define CP_ID_TABLES_PIPER18_H",
        "typedef struct { unsigned int cp; unsigned char id; } cp_id_t;",
        *(line for name, path in configs for line in table(name, path)),
        "typedef struct { const char *name; const char *espeak_voice; const cp_id_t *tab; int n; } snt_voice_tab_t;",
        f"static const snt_voice_tab_t SNT_VOICE_TABS[{len(configs)}] = {{",
        *(f'  {{"{name}", SNT_{name.upper()}_VOICE, CP_ID_{name.upper()}, (int)(sizeof(CP_ID_{name.upper()}) / sizeof(CP_ID_{name.upper()}[0]))}},' for name, _ in configs),
        "};",
        f"#define SNT_NUM_VOICE_TABS {len(configs)}",
        "#endif",
    ]
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
