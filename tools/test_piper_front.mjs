import assert from 'node:assert/strict';
import { createPiperFrontend } from '../web/piper_front.js';

const config = {
  phoneme_id_map: { _: [0], '^': [1], $: [2], a: [10], 'ɪ': [11], aɪ: [12], b: [13] },
  vowel_clusters: [['a', 'ɪ']],
};
const module = {
  cwrap: () => () => 0,
  _malloc: () => 4,
  _free: () => {},
  lengthBytesUTF8: (s) => Buffer.byteLength(s),
  stringToUTF8: () => {},
  UTF8ToString: () => '',
};
const front = createPiperFrontend({ module, config });
assert.deepEqual(front.postprocess('aɪb'), [12, 13]);
assert.deepEqual(front.postprocess('a(flag)b'), [10, 13]);
front.dispose();
console.log('Piper frontend post-processing: PASS');
