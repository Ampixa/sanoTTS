#!/usr/bin/env python3
"""Create compact text-to-audio golden arrays for an inference-only nano voice."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--manifest', type=Path, required=True)
p.add_argument('--voice-dir', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--package-dir', type=Path, required=True, help='directory containing the sanotts package to verify')
p.add_argument('--audio-ids', default='', help='comma-separated row ids that get mel + audio arrays (default: every row)')
a = p.parse_args()
audio_ids = set(x for x in a.audio_ids.split(',') if x)
sys.path.insert(0, str(a.package_dir))
from sanotts import nano, nano_dsp
from sanotts.engine import DEFAULT_NANO_SEED, NANO_FIRST_CHUNK_FRAMES
rows_in = [json.loads(x) for x in a.manifest.read_text(encoding='utf8').splitlines() if x.strip()]
meta = nano.parse_meta_header(a.voice_dir / 'nano_q8_meta.h')
fw = nano.NanoWeights((a.voice_dir / 'front_q8.bin').read_bytes(), None, meta)
dw = nano_dsp.DspWeights.load_npz(a.voice_dir / 'dsp_decoder.npz')
rows, parts, arrays, cases, offset = [], [], {}, {}, 0

def add(name, arr):
    global offset
    b = np.ascontiguousarray(arr, dtype='<f4').tobytes()
    arrays[name] = {'dtype':'float32','shape':list(arr.shape),'offset':offset,'bytes':len(b)}
    parts.append(b); offset += len(b)

for r in rows_in:
    ids = [int(i) for i in r['phoneme_ids'] if int(i) != 0]
    d = nano.duration_forward(fw, np.asarray(ids, dtype=np.int64)).astype(np.int64)
    row = {'id':r['id'], 'text':r['text'], 'ids':ids, 'durations':d.tolist(), 'frames':int(d.sum())}
    rows.append(row)
    if audio_ids and r['id'] not in audio_ids:
        continue
    mel = nano.acoustic_frames(fw, nano.acoustic_plan(fw, np.asarray(ids), d), 0, int(d.sum())).astype(np.float32)
    pcs = [np.clip(x,-1,1).astype(np.float32) for x in nano_dsp.stream_local(fw,dw,None,lambda:ids,seed=DEFAULT_NANO_SEED,length_scale=1.,first_chunk_frames=NANO_FIRST_CHUNK_FRAMES,chunk_frames=128)]
    audio = np.concatenate(pcs)
    add(f"{r['id']}.mel", mel); add(f"{r['id']}.stream", audio)
    cases[r['id']] = {'frames':int(d.sum()),'samples':int(audio.size),'first_piece':int(pcs[0].size),'pieces':len(pcs),'rms':float(np.sqrt(np.mean(audio.astype(np.float64)**2))),'peak':float(np.abs(audio).max())}
missing = audio_ids - set(cases)
if missing:
    sys.exit(f'--audio-ids not found in the manifest: {sorted(missing)}')
a.out.mkdir(parents=True, exist_ok=True)
blob=b''.join(parts)
(a.out/'golden.bin').write_bytes(blob)
(a.out/'rows.json').write_text(json.dumps(rows,ensure_ascii=False)+'\n',encoding='utf8')
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
info={'generator':'tools/dump_nano_voice_golden.py','manifest':a.manifest.name,'manifest_sha256':sha(a.manifest),'package_path':str(a.package_dir),'numpy':np.__version__,'seed':str(DEFAULT_NANO_SEED),'first_chunk_frames':NANO_FIRST_CHUNK_FRAMES,'chunk_frames':128,'front_sha256':sha(a.voice_dir/'front_q8.bin'),'header_sha256':sha(a.voice_dir/'nano_q8_meta.h'),'dsp_sha256':sha(a.voice_dir/'dsp_decoder.npz'),'nano_py_sha256':sha(a.package_dir/'sanotts/nano.py'),'nano_dsp_py_sha256':sha(a.package_dir/'sanotts/nano_dsp.py'),'golden_bin_sha256':hashlib.sha256(blob).hexdigest(),'rows':len(rows),'cases':cases,'arrays':arrays}
(a.out/'index.json').write_text(json.dumps(info,indent=1)+'\n',encoding='utf8')
print(f'{len(rows)} rows; {len(blob)} golden bytes')
for k,v in cases.items(): print(k,v)
