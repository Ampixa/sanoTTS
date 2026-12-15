# English (hfc) Piper 1.8 ids fixture

| File | Role | Bytes | SHA-256 |
|---|---|---:|---|
| `rows.json` | 388 held-out English rows (199 plain, 189 symbols): `id`, `text`, `ids` (Piper 1.8.0 ids for `en-us`, pads removed, all sentences of the row concatenated) | 183,812 | `24f54c87db1bf54c119c617b12a39ff8bbef1d68ae28dae242444c9fb7e57834` |

Purpose: the text -> ids parity gate of `npmpkg/test/tiny.test.mjs` for the English Piper front in the browser (`snt_g2p_piper18` + `web/piper_front.js`, espeak voice `en-us`); the reference ids come from Piper 1.8.0 with the config in `web/voices/en-hfc-26k/piper-phoneme-config.json`. Result 2026-12-13: 388/388 exact.

Row texts come from Wikipedia (20231101.en, CC-BY-SA-4.0) and the repo's evaluation sets. Evaluation material only.
