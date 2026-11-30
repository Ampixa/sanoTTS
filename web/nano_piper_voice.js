/*
 * A nano voice that speaks a Piper voice's phoneme ids, end to end: text -> Piper 1.8 ids (snt_g2p_piper18 + piper_front.js)
 * -> int8 local-feature duration + acoustic front (nano_front.js) -> mel-100 -> harmonic-plus-noise decoder
 * (nano_dsp.js) -> 24 kHz audio, streamed sentence by sentence.
 *
 * Mirrors sanotts.engine for such a voice (meta.json frontend.type "piper-espeak" plus a dsp_decoder):
 * Engine.synthesize_stream -> _piper_stream -> per Piper sentence synthesize_ids_stream -> nano_dsp.stream_local
 * (prefix None, seed DEFAULT_NANO_SEED, first chunk 4 frames, then doubling to 128), each piece clipped to [-1, 1].
 *
 * Everything model-specific comes from the voice folder's meta.json (file names, sizes, sha256, espeak voice), so
 * another language is a new folder, not new code. ES module, no dependencies; browser and Node >= 18.
 */

import { DspWeights, stream_local } from './nano_dsp.js';
import { NanoWeights, parse_meta_header, is_local } from './nano_front.js';
import { createPiperFrontend } from './piper_front.js';

/** sanotts.engine.DEFAULT_NANO_SEED (needs BigInt: it is above 2^53). */
export const DEFAULT_NANO_SEED = 2236265385529901705n;
export const NANO_FIRST_CHUNK_FRAMES = 4;
export const NANO_CHUNK_FRAMES = 128;

/** True for a meta.json this module can play. */
export function isPiperNanoMeta(meta) {
  return !!meta && typeof meta.dsp_decoder === 'string' && !!meta.frontend && meta.frontend.type === 'piper-espeak';
}

async function sha256Hex(bytes) {
  const subtle = globalThis.crypto && globalThis.crypto.subtle;
  if (!subtle) return null; // insecure browser origin: only the byte length can be checked
  const d = await subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(d), (b) => b.toString(16).padStart(2, '0')).join('');
}

async function checked(bytes, name, size, sha) {
  if (size !== undefined && bytes.length !== size) {
    throw new Error(`nano voice: ${name} is ${bytes.length} bytes, meta.json says ${size}`);
  }
  if (sha) {
    const got = await sha256Hex(bytes);
    if (got !== null && got !== sha) throw new Error(`nano voice: ${name} sha256 ${got} != meta.json ${sha}`);
  }
  return bytes;
}

/**
 * Build a playable voice.
 *   meta     the voice's parsed meta.json
 *   readFile async (fileName) -> Uint8Array, a file of the same voice folder
 *   g2p      an instantiated snt_g2p_piper18 Emscripten module (SaanoG2PPiper18)
 */
export async function loadPiperNanoVoice({ meta, readFile, g2p }) {
  if (!isPiperNanoMeta(meta)) throw new Error('nano voice: meta.json is not a piper-espeak voice with a dsp_decoder');
  for (const k of ['front', 'offsets_header', 'dsp_decoder']) {
    if (typeof meta[k] !== 'string') throw new Error(`nano voice: meta.json lacks "${k}"`);
  }
  if (!meta.frontend.phoneme_config || !meta.frontend.espeak_voice) {
    throw new Error('nano voice: meta.json frontend needs phoneme_config and espeak_voice');
  }
  if (!g2p || typeof g2p.cwrap !== 'function') throw new Error('nano voice: a snt_g2p_piper18 module is required');
  const [front, header, dsp, cfg] = await Promise.all([
    readFile(meta.front).then((b) => checked(b, meta.front, meta.front_bytes, meta.front_sha256)),
    readFile(meta.offsets_header).then((b) => checked(b, meta.offsets_header, undefined, meta.offsets_header_sha256)),
    readFile(meta.dsp_decoder).then((b) => checked(b, meta.dsp_decoder, meta.dsp_decoder_bytes, meta.dsp_decoder_sha256)),
    readFile(meta.frontend.phoneme_config),
  ]);
  const offsets = parse_meta_header(new TextDecoder().decode(header));
  if (meta.local_features !== undefined && Boolean(meta.local_features) !== is_local(offsets)) {
    throw new Error('nano voice: meta.json local_features disagrees with NANO_LOCAL_FEATURES in the header');
  }
  if (meta.vocab_size !== undefined && meta.vocab_size !== offsets.NANO_VOCAB) {
    throw new Error(`nano voice: meta.json vocab_size ${meta.vocab_size} != header NANO_VOCAB ${offsets.NANO_VOCAB}`);
  }
  const frontW = new NanoWeights(front, offsets);
  const dspW = await DspWeights.load_npz(dsp);
  const config = JSON.parse(new TextDecoder().decode(cfg));
  if (typeof g2p._snt_g2p_init === 'function') {
    const rc = g2p._snt_g2p_init();
    if (rc !== 0) throw new Error(`nano voice: snt_g2p_init failed (${rc})`);
  }
  const setVoice = g2p.cwrap('snt_g2p_set_voice', 'number', ['string', 'number']);
  const espeakVoice = meta.frontend.espeak_voice, slot = Number(meta.frontend.g2p_voice_slot ?? 0);
  const front_end = createPiperFrontend({ module: g2p, config });
  const sampleRate = meta.sample_rate || 24000;

  /** Piper's sentences of `text` -> one id array per sentence (pads removed, BOS ... EOS). */
  function sentences(text) {
    const rc = setVoice(espeakVoice, slot); // the g2p module may be shared with other voices: select ours each time
    if (rc !== 0) throw new Error(`nano voice: snt_g2p_set_voice("${espeakVoice}", ${slot}) failed (${rc})`);
    return front_end.sentences(text);
  }

  /** Engine.synthesize_ids_stream: ids -> clipped Float32Array pieces. */
  function* streamIds(ids, { seed = DEFAULT_NANO_SEED, lengthScale = 1.0, firstChunkFrames = NANO_FIRST_CHUNK_FRAMES,
    chunkFrames = NANO_CHUNK_FRAMES } = {}) {
    if (!(lengthScale > 0)) throw new Error(`duration length scale must be positive, got ${lengthScale}`);
    for (const piece of stream_local(frontW, dspW, null, ids, { seed, length_scale: lengthScale,
      first_chunk_frames: firstChunkFrames, chunk_frames: chunkFrames })) {
      for (let i = 0; i < piece.length; i++) piece[i] = Math.min(1, Math.max(-1, piece[i]));
      yield piece;
    }
  }

  /** Engine.synthesize_stream: text -> pieces, sentence by sentence ({ samples, sentence, sentences }). */
  function* stream(text, opts = {}) {
    const all = sentences(text);
    for (let s = 0; s < all.length; s++) {
      for (const samples of streamIds(all[s], opts)) yield { samples, sentence: s, sentences: all.length, ids: all[s] };
    }
  }

  /** The stream concatenated (Engine.synthesize). */
  function synthesize(text, opts = {}) {
    const parts = [];
    let n = 0, ids = 0, last = -1;
    for (const p of stream(text, opts)) {
      parts.push(p.samples); n += p.samples.length;
      if (p.sentence !== last) { ids += p.ids.length; last = p.sentence; }
    }
    const samples = new Float32Array(n);
    let o = 0;
    for (const p of parts) { samples.set(p, o); o += p.length; }
    return { samples, sampleRate, phonemeCount: ids };
  }

  return { meta, sampleRate, frontWeights: frontW, dspWeights: dspW, sentences, streamIds, stream, synthesize,
    dispose() { front_end.dispose(); } };
}
