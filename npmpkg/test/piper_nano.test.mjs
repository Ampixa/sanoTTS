// Node test of the npm package's nano voice path, through the public API of the BUILT package (dist/, what npm
// ships): SanoTTS.synthesize / synthesizeStream route each voice from its meta.json to nano_piper_voice.js, and
// check synthesis, streaming equivalence, non-silent finite audio, sha256 verification, and Python golden parity
// whenever golden.bin fixtures are present.
//
//   npm test                                      (builds dist/ first)
//   node npmpkg/test/piper_nano.test.mjs [--src]  (--src: test src/, the in-repo re-exports, instead)

import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const PKG = join(dirname(fileURLToPath(import.meta.url)), '..');
const ROOT = join(PKG, '..');
const useSrc = process.argv.includes('--src');
const ENTRY = join(PKG, useSrc ? 'src' : 'dist', 'index.js');
const RUNTIME_DIR = useSrc ? join(ROOT, 'web') : join(PKG, 'dist');
if (!existsSync(ENTRY)) throw new Error(`${ENTRY} is missing: run \`npm run build\` first`);
const { SanoTTS, synthesizeStream, isPiperNanoMeta, KNOWN_VOICES } = await import(pathToFileURL(ENTRY));

const BASE = 'https://voices.test/';
globalThis.fetch = async (url) => {
  const u = String(url);
  if (!u.startsWith(BASE)) return new Response('not found', { status: 404 });
  const path = join(ROOT, 'web', decodeURIComponent(u.slice(BASE.length)));
  if (!existsSync(path)) return new Response('not found', { status: 404 });
  return new Response(readFileSync(path));
};

const { default: SaanoG2PPiper18 } = await import(pathToFileURL(join(ROOT, 'web', 'snt_g2p_piper18.js')));
const { loadTashkeel } = await import(pathToFileURL(join(ROOT, 'web', 'tashkeel', 'tashkeel.mjs')));
const { loadZhG2P } = await import(pathToFileURL(join(ROOT, 'web', 'g2p-lazy', 'zh', 'zh_g2p.mjs')));
const piperG2P = await SaanoG2PPiper18({ locateFile: (n) => join(RUNTIME_DIR, n), print: () => {}, printErr: () => {} });
const tashkeel = await loadTashkeel(BASE + 'tashkeel/', (u, o) => fetch(u, o));
const zhG2P = await loadZhG2P(BASE + 'g2p-lazy/zh/', (u, o) => fetch(u, o));
const tts = new SanoTTS({ G2P: null, Voice: null, assetBase: BASE, piperG2P, tashkeel, zhG2P });

const VOICES = [
  ['german-nano', 'nano_front_golden', 'Hallo! Ich bin eine winzige Stimme in deinem Browser.'],
  ['french-nano', 'french_nano_golden', 'Bonjour ! Je suis une toute petite voix dans votre navigateur.'],
  ['spanish-nano', 'spanish_nano_golden', '¡Hola! Soy una voz diminuta que vive en tu navegador.'],
  ['italian-nano', 'italian_nano_golden', 'Ciao! Sono una vocina che vive nel tuo browser.'],
  ['vietnamese-nano', 'vietnamese_nano_golden', 'Xin chào! Hôm nay trời đẹp quá.'],
  ['russian-nano', 'russian_nano_golden', 'Привет! Я крошечный голос в вашем браузере.'],
  ['hindi-nano', 'hindi_nano_golden', 'नमस्ते! आज मौसम बहुत अच्छा है।'],
  ['indonesian-nano', null, 'Selamat pagi! Hari ini cuaca sangat cerah.'],
  ['nepali-nano', null, 'नमस्ते! आज मौसम धेरै राम्रो छ।'],
  ['amy-nano', null, 'Hello! I am a tiny voice living in your browser.'],
  ['hfc-nano', null, 'Hello! I am a tiny voice living in your browser.'],
  ['kristin-nano', null, 'Hello! I am a tiny voice living in your browser.'],
  ['portuguese-nano', null, 'Olá! Sou uma vozinha que mora no seu navegador.'],
  ['czech-nano', null, 'Ahoj! Jsem malý hlas ve tvém prohlížeči.'],
  ['romanian-nano', null, 'Salut! Sunt o voce mică ce trăiește în browserul tău.'],
  ['turkish-nano', null, 'Merhaba! Tarayıcınızda yaşayan küçük bir sesim.'],
  ['polish-nano', null, 'Cześć! Jestem małym głosem żyjącym w twojej przeglądarce.'],
  ['arabic-nano', null, 'مرحبا! أنا صوت صغير يعيش في متصفحك.'],
  ['chinese-nano', null, '你好！今天天气很好。'],
  ['dutch-nano', null, "Hallo! Ik ben een piepkleine stem die in je browser leeft."],
  ['tamil-nano', null, "வணக்கம்! இன்று வானிலை மிகவும் நன்றாக உள்ளது."],
  ['bengali-nano', null, "নমস্কার! আজ আবহাওয়া খুব ভালো।"],
  ['telugu-nano', null, "నమస్కారం! ఈ రోజు వాతావరణం చాలా బాగుంది."],
  ['ukrainian-nano', null, "Привіт! Я крихітний голос у твоєму браузері."],
  ['greek-nano', null, "Γεια σας! Είμαι μια μικροσκοπική φωνή στον περιηγητή σας."],
  ['marathi-nano', null, "नमस्कार! आज हवामान खूप छान आहे."],
  ['korean-nano', null, "안녕하세요! 저는 브라우저에서 동작하는 작은 음성입니다."],
  ['swedish-nano', null, "Hej! Jag är en liten röst som lever i din webbläsare."],
  ['urdu-nano', null, "سلام! میں آپ کے براؤزر میں چلنے والی ایک چھوٹی آواز ہوں۔"],
  ['persian-nano', null, "سلام! من یک صدای کوچک هستم که در مرورگر شما اجرا می‌شوم."],
  ['afrikaans-nano', null, "Hallo! Ek is 'n klein stem wat in jou blaaier leef."],
  ['hungarian-nano', null, "Szia! Egy apró hang vagyok, amely a böngésződben él."],
  ['latvian-nano', null, "Sveiki! Es esmu maza balss, kas dzīvo tavā pārlūkprogrammā."],
  ['albanian-nano', null, "Përshëndetje! Unë jam një zë i vogël në shfletuesin tuaj."],
  ['finnish-nano', null, "Hei! Olen pieni ääni, joka asuu selaimessasi."],
  ['malayalam-nano', null, "നമസ്കാരം! ഇന്ന് കാലാവസ്ഥ വളരെ നല്ലതാണ്."],
  ['danish-nano', null, "Hej! Jeg er en lille stemme, der bor i din browser."],
  ['kannada-nano', null, "ನಮಸ್ಕಾರ! ಇಂದು ಹವಾಮಾನ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ."],
  ['gujarati-nano', null, "નમસ્તે! આજે હવામાન ખૂબ સરસ છે."],
  ['slovenian-nano', null, "Živjo! Sem majhen glas, ki živi v tvojem brskalniku."],
  ['sinhala-nano', null, "ආයුබෝවන්! අද කාලගුණය ඉතා හොඳයි."],
  ['basque-nano', null, "Kaixo! Zure nabigatzailean bizi den ahots txiki bat naiz."],
  ['bulgarian-nano', null, "Здравей! Аз съм малък глас, който живее в браузъра ти."],
  ['catalan-nano', null, "Hola! Soc una petita veu que viu al teu navegador."],
  ['estonian-nano', null, "Tere! Olen väike hääl, mis elab sinu brauseris."],
  ['kazakh-nano', null, "Сәлем! Мен сіздің браузеріңізде жұмыс істейтін шағын дауыспын."],
  ['swahili-nano', null, "Habari! Mimi ni sauti ndogo inayoishi kwenye kivinjari chako."],
  ['norwegian-nano', null, "Hei! Jeg er en liten stemme som bor i nettleseren din."],
  ['slovak-nano', null, "Ahoj! Som malý hlas, ktorý žije v tvojom prehliadači."],
  ['armenian-nano', null, "Բարև։ Ես փոքրիկ ձայն եմ քո դիտարկիչում։"],
  ['tatar-nano', null, "Сәлам! Мин синең браузерда яшәүче кечкенә тавыш."],
  ['icelandic-nano', null, "Halló! Ég er lítil rödd sem býr í vafranum þínum."],
  ['luxembourgish-nano', null, "Moien! Ech sinn eng kleng Stëmm an dengem Browser."],
  ['kurdish-nano', null, "Silav! Ez dengekî biçûk im di geroka te de."],
  ['welsh-nano', null, "Helo! Llais bach sy'n byw yn dy borwr ydw i."],
  ['malay-nano', null, "halo saya adalah suara kecil yang hidup dalam pelayar anda"],
  ['tagalog-nano', null, "kumusta ako ay isang maliit na boses na nakatira sa iyong browser"],
  ['javanese-nano', null, "halo aku swara cilik sing urip ing browser sampeyan"],
  ['sundanese-nano', null, "halo abdi sora leutik anu hirup dina browser anjeun"],
  ['cebuano-nano', null, "kumusta ako usa ka gamay nga tingog nga nagpuyo sa imong browser"],
  ['burmese-nano', null, "မင်္ဂလာပါ ဒီနေ့ရာသီဥတု အရမ်းကောင်းပါတယ်"],
  ['khmer-nano', null, "សួស្តី ថ្ងៃនេះអាកាសធាតុល្អណាស់"],
  ['lao-nano', null, "ສະບາຍດີ ມື້ນີ້ອາກາດດີຫຼາຍ"],
  ['mongolian-nano', null, "сайн байна уу өнөөдөр цаг агаар маш сайхан байна"],
  ['tibetan-nano', null, "བཀྲ་ཤིས་བདེ་ལེགས དེ་རིང་གནམ་གཤིས་ཡག་པོ་འདུག"],
  ['azerbaijani-nano', null, "salam mən sənin brauzerində yaşayan kiçik bir səsəm"],
  ['tajik-nano', null, "салом ман овози хурде ҳастам дар браузери шумо"],
  ['kyrgyz-nano', null, "салам мен сенин браузериңде жашаган кичинекей үнмүн"],
  ['bashkir-nano', null, "сәләм мин һинең браузерыңда йәшәгән бәләкәй тауыш"],
  ['chuvash-nano', null, "салам эпӗ сирӗн браузерта пурӑнакан пӗчӗк сасӑ"],
  ['yoruba-nano', null, "bawo ni emi ni ohun kekere kan ninu aṣawakiri rẹ"],
  ['hausa-nano', null, "sannu ni karamar murya ce da ke rayuwa a cikin burauzarka"],
  ['somali-nano', null, "salaan waxaan ahay cod yar oo ku nool biraawsarkaaga"],
  ['oromo-nano', null, "akkam ani sagalee xiqqaa biraawuzarii kee keessa jiraatu dha"],
  ['kinyarwanda-nano', null, "muraho ndi ijwi rito riba muri mushakisha yawe"],
  ['kirundi-nano', null, "bwakeye ndi ijwi rito riba mu buhinga bwawe"],
  ['malagasy-nano', null, "salama feo kely mipetraka ao amin ny navigateur anao aho"],
  ['chichewa-nano', null, "moni ndine mawu aangono omwe amakhala mu browser yanu"],
  ['shona-nano', null, "mhoro ndiri izwi diki rinogara mubhurawuza rako"],
  ['luganda-nano', null, "wasuze otya ndi ddoboozi ttono eribeera mu browser yo"],
  ['tsonga-nano', null, "avuxeni ndzi rito leritsongo leri tshamaka eka browser ya wena"],
  ['kikuyu-nano', null, "wĩ mwega ndĩ mũgambo mũnini ũrĩa ũikaraga thĩinĩ wa browser yaku"],
  ['bemba-nano', null, "muli shani nine ishiwi ilinono ilikala mu browser yenu"],
  ['ewe-nano', null, "ŋdi menye gbe sue aɖe si le wò nyatakakadzraɖoƒe me"],
  ['akan-nano', null, "akwaaba meyɛ nne ketewa bi a ɛte wo browser mu"],
  ['fon-nano', null, "kwabo un nyi gbe kpɛvi ɖe ɖo azɔwanu towe mɛ"],
  ['bambara-nano', null, "i ni ce ne ye kumakan fitini ye min bɛ i ka ɔridinatɛri kɔnɔ"],
  ['dyula-nano', null, "i ni ce ne ye kan fitini ye min be i ka baro la"],
  ['mossi-nano', null, "ne y yibeogo mam yaa koeeg bilfu sen be fo masin puge"],
  ['fula-nano', null, "jam waali miin ko daande tokosere wonnde e nokku maa"],
  ['acholi-nano', null, "kop ango an dwan matidi ma bedo i kompiuta meri"],
  ['ateso-nano', null, "yoga eong erai eporoto loedit loiboi kotoma kompiuta kon"],
  ['sango-nano', null, "bara ala mbi yeke kete go so aduti na ya ti masini ti mo"],
  ['haitian-nano', null, "bonjou mwen se yon ti vwa ki abite nan navigatè ou a"],
  ['guarani-nano', null, "mba eichapa che ha e peteĩ ñe ẽ michĩva oikóva ne navegadórpe"],
  ['quechua-bo-nano', null, "allillanchu ñuqaqa juch uy kunka kani qampa computadoraykipi"],
  ['quechua-pe-nano', null, "allinllachu ñuqaqa uchuy kunka kani qampa computadoraykipi"],
  ['aymara-nano', null, "kamisaki nayax mä jisk a aruwa jumana computadoramana"],
  ['tokpisin-nano', null, "gude mi wanpela liklik nek i stap insait long brausa bilong yu"],
  ['fijian-nano', null, "bula vinaka o au e dua na domo lailai e tiko ena nomu brausa"],
  ['samoan-nano', null, "talofa o au o se leo laititi e nofo i lau browser"],
  ['ilocano-nano', null, "naimbag nga aldaw siak ket maysa a bassit a timek iti browser mo"],
  ['waray-nano', null, "maupay nga adlaw ako in usa nga gutiay nga tingog ha imo browser"],
  ['bikol-nano', null, "marhay na aldaw ako sarong sadit na boses sa saimong browser"],
  ['hiligaynon-nano', null, "maayong adlaw ako isa ka gamay nga tingog sa imo browser"],
  ['minangkabau-nano', null, "salam ambo adolah suaro ketek nan hiduik di browser ang"],
  ['acehnese-nano', null, "saleum lon saboh su ubeut nyang udep lam browser gata"],
  ['balinese-nano', null, "om swastiastu tiang puniki suara alit ring browser semeton"],
  ['madurese-nano', null, "salam engko reya sowara kene se odep e browser ba na"],
];

for (const [key, fixture, sampleText] of VOICES) {
  const meta = JSON.parse(readFileSync(join(ROOT, 'web/voices', key, 'meta.json'), 'utf8'));
  assert.ok(isPiperNanoMeta(meta), `${key} meta.json is a piper-espeak + dsp_decoder voice`);
  assert.ok(KNOWN_VOICES.some((v) => v.key === key), `${key} is in KNOWN_VOICES`);

  // End-to-end synthesize + stream parity on every shipped nano voice
  const r = await tts.synthesize(sampleText, { voice: key, voiceBase: BASE, maxSeconds: 30 });
  assert.equal(r.sampleRate, 24000, `${key}: sampleRate`);
  assert.ok(r.samples.length > 4800, `${key}: audio length ${r.samples.length}`);
  let sumSq = 0;
  for (let i = 0; i < r.samples.length; i++) {
    const x = r.samples[i];
    assert.ok(Number.isFinite(x) && x >= -1 && x <= 1, `${key}: finite [-1,1]`);
    sumSq += x * x;
  }
  const rms = Math.sqrt(sumSq / r.samples.length);
  assert.ok(rms > 0.01, `${key}: non-silent rms=${rms}`);
  const parts = [];
  for await (const p of synthesizeStream(tts, sampleText, { voice: key, voiceBase: BASE })) parts.push(p.samples);
  assert.ok(parts.length > 1 && parts[0].length === 768, `${key}: streamed in pieces (first=${parts[0]?.length})`);
  const cat = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0;
  for (const p of parts) { cat.set(p, o); o += p.length; }
  assert.deepEqual(cat, r.samples, `${key}: stream == synthesize`);

  // Optional golden parity check against Python when git-ignored golden.bin is present
  let goldenMsg = 'synth+stream ok';
  const fixDir = fixture ? join(ROOT, 'tools/fixtures', fixture) : null;
  if (fixDir && existsSync(join(fixDir, 'golden.bin'))) {
    const index = JSON.parse(readFileSync(join(fixDir, 'index.json'), 'utf8'));
    const rows = new Map(JSON.parse(readFileSync(join(fixDir, 'rows.json'), 'utf8')).map((row) => [row.id, row]));
    const blob = readFileSync(join(fixDir, 'golden.bin'));
    let worst = 0;
    for (const id of Object.keys(index.cases)) {
      const a = index.arrays[`${id}.stream`];
      const want = new Float32Array(blob.buffer.slice(blob.byteOffset + a.offset, blob.byteOffset + a.offset + a.bytes));
      const { text } = rows.get(id);
      const rg = await tts.synthesize(text, { voice: key, voiceBase: BASE, maxSeconds: 30 });
      assert.equal(rg.samples.length, want.length, `${key} ${id}: length`);
      let d = 0;
      for (let i = 0; i < want.length; i++) d = Math.max(d, Math.abs(rg.samples[i] - want[i]));
      assert.ok(d < 1e-3, `${key} ${id}: max |diff| ${d} vs Python`);
      worst = Math.max(worst, d);
    }
    goldenMsg = `${Object.keys(index.cases).length} golden rows, max |diff| ${worst.toExponential(2)}`;
  }
  console.log(`npm ${key} (${useSrc ? 'src' : 'dist'}): PASS (${(r.samples.length / 24000).toFixed(2)}s, rms=${rms.toFixed(3)}, ${goldenMsg})`);
}

// a wrong sha256 in meta.json is refused rather than played
const meta = JSON.parse(readFileSync(join(ROOT, 'web/voices/german-nano/meta.json'), 'utf8'));
const bad = new SanoTTS({ G2P: null, Voice: null, assetBase: BASE, piperG2P });
const realFetch = globalThis.fetch;
globalThis.fetch = async (url) => {
  if (String(url).endsWith('german-nano/meta.json')) return new Response(JSON.stringify({ ...meta, front_sha256: '0'.repeat(64) }));
  return realFetch(url);
};
await assert.rejects(bad.synthesize('Hallo.', { voice: 'german-nano', voiceBase: BASE }), /sha256/);
globalThis.fetch = realFetch;
console.log('npm sha256 refusal: PASS');
