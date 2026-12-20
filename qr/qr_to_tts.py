#!/usr/bin/env python3
"""Decode an 8,979-parameter sanoTTS neural voice directly from ONE QR code image (or QR URL) into 24 kHz speech.

Zero network fetches for model weights — every single neural weight and harmonic phase constant is
extracted strictly from the scanned QR payload (Base43 -> SNQ1 -> standard SNT1 float16 blob).

Requirements:
  pip install "sanotts[piper]>=0.7.1" numpy opencv-python-headless
  (or pass --url "HTTPS://AMPIXA.COM/Q#..." with no OpenCV needed)

Usage:
  python3 qr_to_tts.py sanotts_9k_qr.png "Hello from inside one single QR code." out.wav
  python3 qr_to_tts.py --inspect sanotts_9k_qr.png
  python3 qr_to_tts.py --dump-snt1 voice.bin sanotts_9k_qr.png
"""
from __future__ import annotations

import argparse
import hashlib
import math
import struct
import sys
import wave
from pathlib import Path
import numpy as np

SNQ1_MAGIC = b"SNQ1"
ALPH43 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ$*+-./:"
ALPH43_IDX = {c: i for i, c in enumerate(ALPH43)}
RANS_L = 1 << 16


def base43_decode(s: str) -> bytes:
    s = s.strip().upper()
    out = bytearray()
    i, n = 0, len(s)
    while i + 2 < n:
        v = ALPH43_IDX[s[i]] + 43 * ALPH43_IDX[s[i + 1]] + 1849 * ALPH43_IDX[s[i + 2]]
        if v > 0xFFFF:
            raise ValueError(f"Base43 overflow at index {i}")
        out.append((v >> 8) & 0xFF)
        out.append(v & 0xFF)
        i += 3
    if i + 1 < n:
        v = ALPH43_IDX[s[i]] + 43 * ALPH43_IDX[s[i + 1]]
        if v > 0xFF:
            raise ValueError(f"Base43 tail overflow at index {i}")
        out.append(v & 0xFF)
    elif i < n:
        raise ValueError("Truncated Base43 string")
    return bytes(out)


def _tensor_plan(n_tok: int, n_frm: int):
    plan = [("emb.weight", 2, False), ("proj.weight", 2, False), ("proj.bias", 4, False)]
    for i in range(n_tok):
        plan += [
            (f"tok.{i}.dw.weight", 2, False), (f"tok.{i}.dw.bias", 4, False),
            (f"tok.{i}.n.weight", 4, True), (f"tok.{i}.n.bias", 4, False),
            (f"tok.{i}.p1.weight", 0, False), (f"tok.{i}.p1.bias", 4, False),
            (f"tok.{i}.p2.weight", 0, False), (f"tok.{i}.p2.bias", 4, False),
            (f"tok.{i}.gamma", 4, False),
        ]
    plan += [("dur.weight", 4, False), ("pos.weight", 2, False), ("pos.bias", 4, False)]
    for i in range(n_frm):
        plan += [
            (f"frm.{i}.dw.weight", 2, False), (f"frm.{i}.dw.bias", 4, False),
            (f"frm.{i}.n.weight", 4, True), (f"frm.{i}.n.bias", 4, False),
            (f"frm.{i}.p1.weight", 1, False), (f"frm.{i}.p1.bias", 4, False),
            (f"frm.{i}.p2.weight", 1, False), (f"frm.{i}.p2.bias", 4, False),
            (f"frm.{i}.gamma", 4, False),
        ]
    plan += [
        ("head.weight:0:1", 3, False), ("head.weight:1:2", 3, False),
        ("head.weight:2:42", 3, False), ("head.weight:42:66", 3, False),
    ]
    return plan


def _rans_decode(data: bytes, group_specs: list[tuple[int, np.ndarray]]) -> list[np.ndarray]:
    state = (data[0] << 24) | (data[1] << 16) | (data[2] << 8) | data[3]
    pos, end = 4, len(data)
    out = []
    for count, freqs in group_specs:
        cum = np.zeros(len(freqs), dtype=np.int32)
        cum[1:] = np.cumsum(freqs[:-1])
        lut = np.empty(256, dtype=np.uint8)
        for s, f in enumerate(freqs):
            if f > 0:
                lut[cum[s]:cum[s] + f] = s
        arr = np.empty(count, dtype=np.uint8)
        for i in range(count):
            slot = state & 0xFF
            sym = int(lut[slot])
            arr[i] = sym
            state = int(freqs[sym]) * (state >> 8) + (slot - int(cum[sym]))
            while state < RANS_L and pos < end:
                state = (state << 8) | data[pos]
                pos += 1
        out.append(arr)
    return out


def unpack_snq1_to_snt1(data: bytes) -> tuple[bytes, dict]:
    if data[:4] != SNQ1_MAGIC:
        raise ValueError(f"Expected SNQ1 magic, got {data[:4]!r}")
    pos = 4
    ver, flags, V, e, d, n_tok, n_frm, kern, mult, n_out, hb, nb, theta_bits, nfft = struct.unpack_from("<BB11BH", data, pos)
    pos += struct.calcsize("<BB11BH")
    if ver != 1:
        raise ValueError(f"Unsupported SNQ1 version {ver}")
    max_q = struct.unpack_from("<5B", data, pos); pos += 5

    mask_len = (V + 7) // 8
    mask = data[pos:pos + mask_len]; pos += mask_len
    active_ids = [i for i in range(V) if (mask[i >> 3] >> (i & 7)) & 1]

    t_nbytes = (80 * theta_bits + 7) // 8
    tbytes = data[pos:pos + t_nbytes]; pos += t_nbytes
    lv, tmask = 1 << theta_bits, (1 << theta_bits) - 1
    bitbuf = nbits = bi = 0
    theta = np.empty(80, dtype=np.float32)
    for i in range(80):
        while nbits < theta_bits:
            bitbuf |= tbytes[bi] << nbits; bi += 1; nbits += 8
        theta[i] = -math.pi + ((bitbuf & tmask) + 0.5) / lv * (2.0 * math.pi)
        bitbuf >>= theta_bits; nbits -= theta_bits

    dur_b = float(np.frombuffer(data, "<f2", 1, pos)[0]); pos += 2
    hlo, hhi = [float(v) for v in np.frombuffer(data, "<f2", 2, pos)]; pos += 4
    hb_q = np.frombuffer(data, np.uint8, n_out, pos); pos += n_out
    head_b = (hlo + (hb_q.astype(np.float64) / 255.0) * (hhi - hlo)).astype(np.float16)

    plan = _tensor_plan(n_tok, n_frm)
    scales = np.frombuffer(data, "<f2", len(plan), pos).astype(np.float64); pos += 2 * len(plan)
    dm = d * mult

    def t_count(name: str) -> int:
        if name == "emb.weight": return len(active_ids) * e
        if name == "proj.weight": return d * e
        if name == "pos.weight": return d * 3
        if name.endswith("dw.weight"): return d * kern
        if name.endswith("p1.weight"): return dm * d
        if name.endswith("p2.weight"): return d * dm
        if name.endswith("p1.bias"): return dm
        if name.startswith("head.weight:"):
            _, r0, r1 = name.split(":"); return (int(r1) - int(r0)) * d
        return d

    group_counts = [0] * 5
    for name, gid, _ in plan:
        group_counts[gid] += t_count(name)
    group_specs = []
    for gid in range(5):
        n_syms = 2 * max_q[gid] + 1
        freqs = np.frombuffer(data, np.uint8, n_syms, pos).astype(np.int32).copy(); pos += n_syms
        if int(freqs.sum()) != 256:
            raise ValueError(f"Bad rANS table sum in group {gid}")
        group_specs.append((group_counts[gid], freqs))

    decoded_groups = _rans_decode(data[pos:], group_specs)
    gpos = [0] * 5
    tensors = {}
    for (name, gid, is_nw), s in zip(plan, scales):
        cnt = t_count(name)
        syms = decoded_groups[gid][gpos[gid]:gpos[gid] + cnt]; gpos[gid] += cnt
        vals = (syms.astype(np.float64) - max_q[gid]) * s + (1.0 if is_nw else 0.0)
        if name == "emb.weight":
            full = np.zeros((V, e), dtype=np.float64)
            full[active_ids] = vals.reshape(len(active_ids), e)
            tensors[name] = full.reshape(-1)
        else:
            tensors[name] = vals

    head_w = np.concatenate([tensors[f"head.weight:{a}:{b}"] for a, b in ((0, 1), (1, 2), (2, 42), (42, 66))])
    blk = ["dw.weight", "dw.bias", "n.weight", "n.bias", "p1.weight", "p1.bias", "p2.weight", "p2.bias", "gamma"]
    parts = [tensors["emb.weight"], tensors["proj.weight"], tensors["proj.bias"]]
    for i in range(n_tok):
        for k in blk: parts.append(tensors[f"tok.{i}.{k}"])
    parts += [tensors["dur.weight"], np.asarray([dur_b]), tensors["pos.weight"], tensors["pos.bias"]]
    for i in range(n_frm):
        for k in blk: parts.append(tensors[f"frm.{i}.{k}"])
    parts += [head_w, head_b]
    flat = np.concatenate([p.astype(np.float16) for p in parts])

    snt1_hdr = b"SNT1" + struct.pack("<HH", 1, 64) + struct.pack("<8H", V, e, d, n_tok, n_frm, kern, mult, n_out)
    snt1_hdr += struct.pack("<4H", hb, nb, nfft, flags) + struct.pack("<If", flat.size, 0.0)
    snt1_hdr += bytes(64 - len(snt1_hdr))
    snt1_blob = snt1_hdr + theta.astype("<f4").tobytes() + flat.astype("<f2").tobytes()
    return snt1_blob, {
        "snq1_bytes": len(data),
        "snt1_bytes": len(snt1_blob),
        "n_weights": int(flat.size),
        "active_phonemes": len(active_ids),
        "max_q": list(max_q),
        "theta_bits": theta_bits,
        "snq1_sha256": hashlib.sha256(data).hexdigest(),
        "snt1_sha256": hashlib.sha256(snt1_blob).hexdigest(),
    }


def decode_qr_image(path: Path) -> str:
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    det = cv2.QRCodeDetector()
    text, _, _ = det.detectAndDecode(img)
    if not text and img.shape[0] == 1640 and img.shape[1] == 2640:
        # Editorial poster card embeds the exact 1480x1480 QR at (80, 80)
        text, _, _ = det.detectAndDecode(np.ascontiguousarray(img[80:1560, 80:1560]))
    if not text:
        raise ValueError(f"No QR code decoded from {path}")
    return text


def extract_snq1_from_qr_text(text: str) -> bytes:
    payload = text.split("#", 1)[1] if "#" in text else text.rsplit("/", 1)[-1]
    return base43_decode(payload)


def main() -> int:
    ap = argparse.ArgumentParser(description="Decode & run a sanoTTS neural voice stored in one QR code.")
    ap.add_argument("source", help="Path to QR PNG image (or raw QR URL/Base43 string with --url)")
    ap.add_argument("text", nargs="?", help="English text to speak")
    ap.add_argument("out_wav", nargs="?", help="Output 24 kHz WAV path")
    ap.add_argument("--url", action="store_true", help="Treat source argument as QR URL or Base43 string")
    ap.add_argument("-o", "--out", dest="out_flag", help="Output 24 kHz WAV path")
    ap.add_argument("--ids", help="Comma-separated Piper phoneme IDs (runs with zero espeak-ng / zero network)")
    ap.add_argument("--phoneme-config", type=Path, help="Optional Piper phoneme config JSON path")
    ap.add_argument("--inspect", action="store_true", help="Print decoded QR / SNQ1 / SNT1 verification info only")
    ap.add_argument("--dump-snt1", type=Path, help="Write reconstructed standard SNT1 float16 blob to file")
    args = ap.parse_args()

    qr_text = args.source if args.url else decode_qr_image(Path(args.source))
    snq_bytes = extract_snq1_from_qr_text(qr_text)
    snt1_blob, info = unpack_snq1_to_snt1(snq_bytes)

    print(f"QR payload chars  : {len(qr_text):,}")
    print(f"SNQ1 binary bytes : {info['snq1_bytes']:,} B ({info['snq1_bytes']*8/info['n_weights']:.2f} bits/param)")
    print(f"SNQ1 SHA-256      : {info['snq1_sha256']}")
    print(f"SNT1 binary bytes : {info['snt1_bytes']:,} B ({info['n_weights']:,} weights + 80 synth phases)")
    print(f"SNT1 SHA-256      : {info['snt1_sha256']}")
    print(f"Active phonemes   : {info['active_phonemes']} / 166 | max_q={info['max_q']} | theta={info['theta_bits']}-bit")

    if args.dump_snt1:
        args.dump_snt1.write_bytes(snt1_blob)
        print(f"Wrote standard SNT1 blob -> {args.dump_snt1}")

    if args.inspect or (not args.text and not args.ids):
        return 0

    from sanotts import nano_tiny
    model = nano_tiny.parse_blob(snt1_blob)
    if args.ids:
        id_seq = [int(x.strip()) for x in args.ids.split(",") if x.strip()]
        segs = [np.clip(nano_tiny.synthesize_ids(model, id_seq), -1.0, 1.0)]
    else:
        import tempfile
        from sanotts import piper_front
        if args.phoneme_config:
            front = piper_front.PiperFront(args.phoneme_config)
            sent_ids = front.sentences(args.text)
        else:
            with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=True) as tf:
                tf.write(EN_US_PIPER_CONFIG_JSON)
                tf.flush()
                front = piper_front.PiperFront(Path(tf.name))
                sent_ids = front.sentences(args.text)
        segs = [np.clip(nano_tiny.synthesize_ids(model, ids), -1.0, 1.0) for ids in sent_ids]
    audio = np.concatenate(segs) if segs else np.zeros(0, dtype=np.float32)
    out_wav = Path(args.out_flag or args.out_wav or "qr_voice_out.wav")
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000)
        wf.writeframes((audio * 32767.0).astype("<i2").tobytes())
    print(f"Synthesized {len(audio)/24000:.2f}s @ 24 kHz -> {out_wav}")
    return 0


EN_US_PIPER_CONFIG_JSON = '{"phoneme_type":"espeak","espeak":{"voice":"en-us"},"vowel_clusters":[["a","ɪ"],["a","ʊ"],["e","ɪ"],["o","ʊ"],["ɔ","ɪ"]],"phoneme_id_map":{"_":[0],"^":[1],"$":[2]," ":[3],"!":[4],"\'":[5],"(":[6],")":[7],",":[8],"-":[9],".":[10],":":[11],";":[12],"?":[13],"a":[14],"b":[15],"c":[16],"d":[17],"e":[18],"f":[19],"h":[20],"i":[21],"j":[22],"k":[23],"l":[24],"m":[25],"n":[26],"o":[27],"p":[28],"q":[29],"r":[30],"s":[31],"t":[32],"u":[33],"v":[34],"w":[35],"x":[36],"y":[37],"z":[38],"æ":[39],"ç":[40],"ð":[41],"ø":[42],"ħ":[43],"ŋ":[44],"œ":[45],"ǀ":[46],"ǁ":[47],"ǂ":[48],"ǃ":[49],"ɐ":[50],"ɑ":[51],"ɒ":[52],"ɓ":[53],"ɔ":[54],"ɕ":[55],"ɖ":[56],"ɗ":[57],"ɘ":[58],"ə":[59],"ɚ":[60],"ɛ":[61],"ɜ":[62],"ɞ":[63],"ɟ":[64],"ɠ":[65],"ɡ":[66],"ɢ":[67],"ɣ":[68],"ɤ":[69],"ɥ":[70],"ɦ":[71],"ɧ":[72],"ɨ":[73],"ɪ":[74],"ɫ":[75],"ɬ":[76],"ɭ":[77],"ɮ":[78],"ɯ":[79],"ɰ":[80],"ɱ":[81],"ɲ":[82],"ɳ":[83],"ɴ":[84],"ɵ":[85],"ɶ":[86],"ɸ":[87],"ɹ":[88],"ɺ":[89],"ɻ":[90],"ɽ":[91],"ɾ":[92],"ʀ":[93],"ʁ":[94],"ʂ":[95],"ʃ":[96],"ʄ":[97],"ʈ":[98],"ʉ":[99],"ʊ":[100],"ʋ":[101],"ʌ":[102],"ʍ":[103],"ʎ":[104],"ʏ":[105],"ʐ":[106],"ʑ":[107],"ʒ":[108],"ʔ":[109],"ʕ":[110],"ʘ":[111],"ʙ":[112],"ʛ":[113],"ʜ":[114],"ʝ":[115],"ʟ":[116],"ʡ":[117],"ʢ":[118],"ʲ":[119],"ˈ":[120],"ˌ":[121],"ː":[122],"ˑ":[123],"˞":[124],"β":[125],"θ":[126],"χ":[127],"ᵻ":[128],"ⱱ":[129],"0":[130],"1":[131],"2":[132],"3":[133],"4":[134],"5":[135],"6":[136],"7":[137],"8":[138],"9":[139],"̧":[140],"̃":[141],"̪":[142],"̯":[143],"̩":[144],"ʰ":[145],"ˤ":[146],"ε":[147],"↓":[148],"#":[149],"\\"":[150],"↑":[151],"̺":[152],"̻":[153],"g":[154],"ʦ":[155],"X":[156],"̝":[157],"̊":[158],"ɝ":[159],"ʷ":[160],"aɪ":[161],"aʊ":[162],"ɔɪ":[163],"eɪ":[164],"oʊ":[165]}}'


if __name__ == "__main__":
    raise SystemExit(main())
