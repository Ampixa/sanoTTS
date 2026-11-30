/* Piper >= 1.5 phoneme ID post-processing for browser G2P output. */

/**
 * Build a Piper front end around an espeak G2P WASM module. Its codepoint IDs
 * must match the supplied voice config. The frontend normalizes decomposed
 * symbols, merges configured vowel clusters, and frames each sentence once.
 * Clause punctuation and sentence boundaries come from espeak's Piper 1.8
 * terminator API, so the wrapper never guesses them from the input text.
 */
export function createPiperFrontend({ module, config }) {
  if (!module || !config?.phoneme_id_map) throw new TypeError('module and Piper phoneme config are required');
  const idMap = Object.fromEntries(Object.entries(config.phoneme_id_map).map(([key, ids]) => [key, ids[0]]));
  const clusterIds = (config.vowel_clusters || []).map((parts) => parts.map((part) => part.normalize('NFD')))
    .sort((a, b) => b.length - a.length)
    .map((parts) => ({ ids: parts.map((part) => idMap[part]), merged: idMap[parts.join('')] }));
  const call = module.cwrap('snt_g2p_piper18_text', 'number', ['number', 'number', 'number']);
  const maxBytes = 32768;
  const outPtr = module._malloc(maxBytes);

  function rawIds(text) {
    const size = module.lengthBytesUTF8(text) + 1;
    const textPtr = module._malloc(size);
    try {
      module.stringToUTF8(text, textPtr, size);
      const n = call(textPtr, outPtr, maxBytes);
      if (n < 0) throw new Error(`espeak G2P failed (${n})`);
      return module.UTF8ToString(outPtr, n);
    } finally {
      module._free(textPtr);
    }
  }

  function postprocess(raw) {
    const normalized = String(raw).replace(/\([^)]+\)/gu, '').normalize('NFD');
    const tokens = Array.from(normalized, (symbol) => idMap[symbol]).filter((id) => id !== undefined);
    const merged = [];
    for (let i = 0; i < tokens.length;) {
      const match = clusterIds.find((c) => c.merged !== undefined && c.ids.every((id, j) => tokens[i + j] === id));
      if (match) {
        merged.push(match.merged);
        i += match.ids.length;
      } else {
        merged.push(tokens[i++]);
      }
    }
    return merged;
  }

  function idsForSentence(ipa) { return [idMap['^'], ...postprocess(ipa), idMap['$']]; }

  function sentences(text) {
    const clean = String(text).trim();
    if (!clean) throw new Error('text is empty');
    return rawIds(clean).split('\n').filter(Boolean).map(idsForSentence);
  }

  return { sentences, idsForSentence, postprocess, dispose() { module._free(outPtr); } };
}
