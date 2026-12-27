/*
 * A nano voice that speaks a Piper voice's phoneme ids, end to end: text -> Piper 1.8 ids (snt_g2p_piper18 + piper_front.js,
 * with tashkeel diacritization for Arabic or zh_g2p pinyin lexicon for Chinese) -> int8 local-feature duration + acoustic
 * front (nano_front.js) -> mel-100 -> harmonic-plus-noise decoder (nano_dsp.js) -> 24 kHz audio, streamed sentence by sentence.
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
 *   meta      the voice's parsed meta.json
 *   readFile  async (fileName) -> Uint8Array, a file of the same voice folder
 *   g2p       an instantiated snt_g2p_piper18 Emscripten module (required for espeak voices; omitted for pinyin voices)
 *   tashkeel  optional TashkeelDiacritizer for Arabic (espeak_voice === "ar")
 *   zhG2P     optional ZhG2P lexicon frontend for Chinese pinyin voices (phoneme_type === "pinyin")
 */
export async function loadPiperNanoVoice({ meta, readFile, g2p = null, tashkeel = null, zhG2P = null, readEspeakDict = null, readSharedFile = null }) {
  if (!isPiperNanoMeta(meta)) throw new Error('nano voice: meta.json is not a piper-espeak voice with a dsp_decoder');
  for (const k of ['front', 'offsets_header', 'dsp_decoder']) {
    if (typeof meta[k] !== 'string') throw new Error(`nano voice: meta.json lacks "${k}"`);
  }
  if (!meta.frontend.phoneme_config || !meta.frontend.espeak_voice) {
    throw new Error('nano voice: meta.json frontend needs phoneme_config and espeak_voice');
  }
  const [front, header, dsp, cfg] = await Promise.all([
    readFile(meta.front).then((b) => checked(b, meta.front, meta.front_bytes, meta.front_sha256)),
    readFile(meta.offsets_header).then((b) => checked(b, meta.offsets_header, undefined, meta.offsets_header_sha256)),
    (meta.shared_vocoder && typeof readSharedFile === 'function' ? readSharedFile(meta.shared_vocoder, meta.dsp_decoder) : readFile(meta.dsp_decoder)).then((b) => checked(b, meta.dsp_decoder, meta.dsp_decoder_bytes, meta.dsp_decoder_sha256)),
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
  const sampleRate = meta.sample_rate || 24000;
  const isPinyin = config.phoneme_type === 'pinyin';
  const isMms = config.phoneme_type === 'mms' || (config.vocab && config.bos_id !== undefined && config.eos_id !== undefined);

  let sentences;
  let dispose = () => {};

  if (isMms) {
    if (config.is_uroman) throw new Error('nano voice: uroman MMS voices are not yet supported in browser');
    const vocab = config.vocab || {};
    const bosId = Number(config.bos_id), eosId = Number(config.eos_id), offset = Number(config.id_offset ?? 1);
    const spKey = Object.prototype.hasOwnProperty.call(vocab, ' ') ? ' ' : (Object.prototype.hasOwnProperty.call(vocab, '|') ? '|' : null);
    sentences = (text) => {
      const clean = String(text).trim();
      if (!clean) throw new Error('text is empty');
      const parts = clean.split(/(?<=[.?!।؟።။។])\s+|\n+/).map((s) => s.trim()).filter(Boolean);
      const out = [];
      for (const part of (parts.length ? parts : [clean])) {
        const ids = [bosId];
        for (const ch of part.toLowerCase()) {
          if (Object.prototype.hasOwnProperty.call(vocab, ch)) ids.push(vocab[ch] + offset);
          else if (/\s/.test(ch) && spKey !== null) ids.push(vocab[spKey] + offset);
        }
        ids.push(eosId);
        if (ids.length > 2) out.push(ids);
      }
      if (!out.length) throw new Error(`nano voice: mms vocab produced no usable ids for ${JSON.stringify(text)}`);
      return out;
    };
  } else if (isPinyin) {
    if (!zhG2P || typeof zhG2P.textToIds !== 'function') {
      throw new Error('nano voice: a zhG2P lexicon frontend is required for pinyin voices');
    }
    const flatIdMap = Object.fromEntries(
      Object.entries(config.phoneme_id_map || {}).map(([k, ids]) => [k, Array.isArray(ids) ? ids[0] : ids]),
    );
    const padId = flatIdMap._ ?? 0;
    sentences = (text) => {
      const clean = String(text).trim();
      if (!clean) throw new Error('text is empty');
      const parts = clean.match(/[^。？！.?!]+[。？！.?!]*/gu) || [clean];
      const out = [];
      for (const part of parts) {
        const s = part.trim();
        if (!s) continue;
        try {
          const ids = Array.from(zhG2P.textToIds(s, flatIdMap).ids).filter((id) => id !== padId);
          if (ids.length > 2) out.push(ids);
        } catch {
          // skip punctuation-only fragments
        }
      }
      if (!out.length) {
        const ids = Array.from(zhG2P.textToIds(clean, flatIdMap).ids).filter((id) => id !== padId);
        if (ids.length > 2) out.push(ids);
      }
      if (!out.length) throw new Error(`nano voice: pinyin produced no usable ids for ${JSON.stringify(text)}`);
      return out;
    };
  } else {
    if (!g2p || typeof g2p.cwrap !== 'function') throw new Error('nano voice: a snt_g2p_piper18 module is required');
    if (typeof g2p._snt_g2p_init === 'function') {
      const rc = g2p._snt_g2p_init();
      if (rc !== 0) throw new Error(`nano voice: snt_g2p_init failed (${rc})`);
    }
    const setVoice = g2p.cwrap('snt_g2p_set_voice', 'number', ['string', 'number']);
    const espeakVoice = meta.frontend.espeak_voice, slot = Number(meta.frontend.g2p_voice_slot ?? 0);
    const ESPEAK_DICT_ALIAS = { nb: 'no', ltg: 'lv', hyw: 'hy' };
    const baseLang = String(espeakVoice).split(/[-_]/)[0];
    const dictLang = ESPEAK_DICT_ALIAS[baseLang] || baseLang;
    if (g2p.FS && dictLang) {
      const dictPath = `/espeak/${dictLang}_dict`;
      let hasDict = false;
      try { g2p.FS.stat(dictPath); hasDict = true; } catch {}
      if (!hasDict) {
        if (typeof readEspeakDict !== 'function') {
          throw new Error(`nano voice: ${dictPath} is not bundled in snt_g2p_piper18 and no readEspeakDict loader was supplied`);
        }
        const dictBytes = await readEspeakDict(`${dictLang}_dict`);
        g2p.FS.writeFile(dictPath, dictBytes instanceof Uint8Array ? dictBytes : new Uint8Array(dictBytes));
      }
    }
    const front_end = createPiperFrontend({ module: g2p, config });
    sentences = (text) => {
      let input = String(text).trim();
      if (!input) throw new Error('text is empty');
      if (espeakVoice === 'ar' && tashkeel && typeof tashkeel.diacritize === 'function') {
        input = tashkeel.diacritize(input);
      }
      const rc = setVoice(espeakVoice, slot);
      if (rc !== 0) throw new Error(`nano voice: snt_g2p_set_voice("${espeakVoice}", ${slot}) failed (${rc})`);
      return front_end.sentences(input);
    };
    dispose = () => front_end.dispose();
  }

  function* streamIds(ids, { seed = DEFAULT_NANO_SEED, lengthScale = 1.0, firstChunkFrames = NANO_FIRST_CHUNK_FRAMES,
    chunkFrames = NANO_CHUNK_FRAMES } = {}) {
    if (!(lengthScale > 0)) throw new Error(`duration length scale must be positive, got ${lengthScale}`);
    for (const piece of stream_local(frontW, dspW, null, ids, { seed, length_scale: lengthScale,
      first_chunk_frames: firstChunkFrames, chunk_frames: chunkFrames })) {
      for (let i = 0; i < piece.length; i++) piece[i] = Math.min(1, Math.max(-1, piece[i]));
      yield piece;
    }
  }

  function* stream(text, opts = {}) {
    const all = sentences(text);
    for (let s = 0; s < all.length; s++) {
      for (const samples of streamIds(all[s], opts)) yield { samples, sentence: s, sentences: all.length, ids: all[s] };
    }
  }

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

  return { meta, sampleRate, frontWeights: frontW, dspWeights: dspW, sentences, streamIds, stream, synthesize, dispose };
}
