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
  ["mms-aca-nano", null, "Náa'a chóniwenai máashiinica sátenai áabai señal jiní éenaa limédaca"],
  ["mms-acd-nano", null, "Ɔtɔ ɔbono ɔ dɛ faa, Wurubuaarɛ Oduduu mɔ ne n yɛgɛ ne ɔ dɛ mɔ."],
  ["mms-acf-nano", null, "Marisule sé un plas an Sent Lisi ven minit nò di kapital-la, Kastwi."],
  ["mms-acn-nano", null, "There is still need for more spellcheck and hyperlinks."],
  ["mms-acr-nano", null, "Ma rike jela' kaki'ano xew cha' kayak kiq'ij."],
  ["mms-acu-nano", null, "Nu aarmauka aints ainau mash ausarti tusar ju papinum aarmawaitai."],
  ["mms-ade-nano", null, "Âwô n di Nkpa Wotolâ gâtâ Wurubwarâ â dõ â sæ alâ âã bã ba fô."],
  ["mms-adj-nano", null, "Ɛtŋ jam ɛsɛl a ot ekpr a eke wal es a as luku, ɛtŋ ow iy mulu lɛw yony."],
  ["mms-aeu-nano", null, "Yaqkov nail yaq neq, Yuldav khi mail aivq nail mailnail juq ngaol."],
  ["mms-agd-nano", null, "3Yuda maen Peresin nú Seran nú afóe ifo míkan iyampon anóe maen Tamari ino."],
  ["mms-agg-nano", null, "2 Sɨhamumbo ai-babɨdɨmbo rotumbo yowanɨ mbɨsɨmboemo."],
  ["mms-agn-nano", null, "5 Mga matoman na ra ngani, mambeng tanandiang agtakanen nang golik."],
  ["mms-agr-nano", null, "Nuigtush Apajuí jutiin wají sujabaunashkam jukichagtinai."],
  ["mms-agu-nano", null, "Nin qui't na katzan tan chisuble'n wunak chi kasajle'n."],
  ["mms-agx-nano", null, "Малайикди Захарияйис акьуна идже хабар, пайгъамбар ЯхІъя хасе пуна"],
  ["mms-ahk-nano", null, "Ka li ngaˬ-euˬ la ̭ k'oeˇ deh ̭ lu ̭-eu jeˬ pyeu ̭-eu ma."],
  ["mms-aia-nano", null, "Ia Meri inana Jisas, ra durua tanaa i mwane na atana 'ia Josep."],
  ["mms-akb-nano", null, "Hata ni Debata na tarsura di Parjanjian Na Honok dohot Parjanjian Na Imbaru"],
  ["mms-ake-nano", null, "to' asakɨrɨ'pano esi'pʉ imisimɨ arinta kasa."],
  ["mms-akp-nano", null, "Noa gɔ lopɛ sibɔlɔlɔ imomo gu maturi ikɔdzɛ mama pɛ lona iɖi."],
  ["mms-alp-nano", null, "Au hlaleke loko Kristuse Yesuse rame roma meije peneka."],
  ["mms-alt-nano", null, "Кемди де тууразынаҥ олјолоорго, тударга эмезе сӱрерге јарабас."],
  ["mms-alz-nano", null, "kum kwaru migi timo kumeno ba jubila mi ndra."],
  ["mms-ame-nano", null, "ASSAMBLEA GENERAL ñeñt̃ara Naciones Unidas arrpa' orrtatenet"],
  ["mms-amf-nano", null, "Kalaa wonin maatayno Barjo Imbaabee Naasa kintea Yesus Kiristoosbesanane."],
  ["mms-ami-nano", null, "O pisatapagho nagra konini a midmak to dadmaken nagra."],
  ["mms-amk-nano", null, "Tuti Mariai nini dino dawingno Yesusi mano ahui we Kristusifoi ne."],
  ["mms-apb-nano", null, "Tataroha Diana I Sulie A Jisas Kraes Nge A"],
  ["mms-apr-nano", null, "Rau Yo Paulu Iwode Pang Di Korin I, In Ru Ki"],
  ["mms-arl-nano", null, "Cuno roshiiri na cajitiajajiniji taquirioosano quijia."],
  ["mms-ata-nano", null, "Vaivaikala maumautunu ane ane'i ivivikala no anu ne vilesisi kalumo."],
  ["mms-atb-nano", null, "Haunyi mai je laso zo wui pung chung hi lo e ngvut le ga."],
  ["mms-atg-nano", null, "Ighọ eni iyẹmhẹ ọkphaghiẹ e ti wẹ gbili ashini a ri ẹlẹmhi Iburu ẹ lui Amagẹdọ."],
  ["mms-ati-nano", null, "Watchtower Bible and Tract Society of New York, Inc."],
  ["mms-ava-nano", null, "Гьезул байбихьи уна хӀатта анцӀила лъабабилеб гӀасруялде щвезегӀан."],
  ["mms-avu-nano", null, "9 Gólâ îcâ trá lôsĩ tãndí Ôvârí kâ ʼẽlé dódó ngbá rû îzã tíbê gólâ rî ʼẽ ʼbá rî sĩ."],
  ["mms-awa-nano", null, "1उहइ दिन ईसू उ घरवा क छोड़िके झिलिया क किनारे उपदेस देइ जाइ बइठा।"],
  ["mms-awb-nano", null, "Wehukení wenáwíq Ánáníási wene ahre áwíq Sapairae."],
  ["mms-azb-nano", null, "سئوینیرم کی من گئجیکسم ده بو گون باشلاییرام ."],
  ["mms-azg-nano", null, "Condui jon tsjan David na jndyocahan' ndo' mantyi ntyja 'naan' Abraham."],
  ["mms-azj-cyrillic-nano", null, "Полис Загаталада етираз аксијасына иҹазә вермир"],
  ["mms-azz-nano", null, "Huan Jesucristo catca teconeu de rey David, huan no teconeu den Abraham."],
  ["mms-bao-nano", null, "Ñañarã peere jʉogʉ doogʉ yʉ doowʉ —cʉ̃jare ĩiupi."],
  ["mms-bba-nano", null, "Na tirenu mwa ben nɔman di ni ba Yuuba yorua be ba wãa Damasiɔ."],
  ["mms-bbb-nano", null, "Ijadufuo no vua fuone abena e boeje kuarianoekinu ro ja kuariave."],
  ["mms-bbc-nano", null, "Parsaurangan dope nian sae hira naung matua."],
  ["mms-bdh-nano", null, "ꞌYị komokenzị e ogụnɨ́ sɨmɨ Beteléme"],
  ["mms-bdv-nano", null, "ସେମଃନ୍ ସେ ତାରାକେ ଦଃକି ବଃଡେ ସଃର୍ଦା ଅୟଃଲାୟ୍‌ ।"],
  ["mms-bfz-nano", null, "ये यीशु मसीह रे पुर्वजा रे नाओं ए जो राजा दाऊद और अब्राहमो रे वंशो रे थे।"],
  ["mms-bgc-nano", null, "वो राजा दाऊद का वंशज था, अर राजा दाऊद अब्राहम का वंशज था।"],
  ["mms-bgr-nano", null, "Zûn lingnei lakah grep rah an kawih dah tâwn mazei?"],
  ["mms-bgt-nano", null, "lesbiaka gamisia mana me kori free porn tube videos"],
  ["mms-bht-nano", null, "करी बाबेल पुजाणे दे बकते ला लेईकरी मसीह दीकर चौदा पीढ़ियां होईयां।"],
  ["mms-bib-nano", null, "Lɛɛm bɩ, gʋaa bɩ gannɔ kan a gankʋyɛrɔ wɔɔ kɩ a bɔ kʋ zi."],
  ["mms-bim-nano", null, "anne din teen ki kpanbar na ki gbiint niib nba loon linba na."],
  ["mms-bis-nano", null, "Evri man mo woman i defren, mo i gat wan defren wok blong mekem."],
  ["mms-biv-nano", null, "5 Nãaŋmɩn den nie ir sɩ ka sɩ ɩ a wʋ bibiir tu a Yesu Kɩrɩsɩto 'yɔ̃ɔ."],
  ["mms-bjr-nano", null, "Mi-afeeka ufara foorá Yísufa Ánutuna faqa márinau."],
  ["mms-bjv-nano", null, "1 Mi Pol kɨ nje kaw kɨlə lə Jəju Kɨrɨsɨ kɨ go ndɨgɨ tɨ lə Luwə."],
  ["mms-bjz-nano", null, "Númane enembo oruaruabe eto-bato karajeva mangosa vitia aghago desaita rousue."],
  ["mms-bkd-nano", null, "Kagi hi Jesus “Sa paglikù ku harì agkatun-an iling hu takaw."],
  ["mms-blh-nano", null, "Dɔ̀ɔ̀ Jisɛ̀ júwadí jijíɔ̀ wɔ bawo wɔ̀, wɔ ti dɔ̀ɔ̀ dè wɔ bɛ̀."],
  ["mms-blz-nano", null, "Alia sian mangangga'i sa'angu'po anak morio'."],
  ["mms-bmr-nano", null, "Tollɨro bu seejɨcotamiya seejɨbadɨ uco omoonɨugoco."],
  ["mms-bmu-nano", null, "Miaŋgöra mönö malmal sarakŋi mala kopa malmal aka uruyahöt mi andö qeme."],
  ["mms-bno-nano", null, "Kaling libro’y imaw kauna-unahang antolohiya it literaturang Asi."],
  ["mms-bnp-nano", null, "1 A bakovi tara i made na tanga dagi e Sisaria, a rana e Kornelius."],
  ["mms-boa-nano", null, "Aaméhjáa téijyu caatúnú 30-neva mɨ́amúnaa maávyejúúlléíyonéhjɨ."],
  ["mms-boj-nano", null, "1Endi Yesus Kristus aqa moma naŋgo ñam kalil."],
  ["mms-box-nano", null, "O ton-sá kohó na hácírí wi wàhiire"],
  ["mms-bpr-nano", null, "1 Ani i katbù i Fye Tulen gablà ku Dyisas Krayst, dunan Ngà i Dwata."],
  ["mms-bps-nano", null, "Kakelgu gambet kakel i to tmaku, du landè gmadè ku tan i duh dun."],
  ["mms-bqc-nano", null, "Zia maa'i kɛ́wa má ń na Isailiↄnɛ ń ↄzĩ aa ń dɛdɛɛ."],
  ["mms-bqp-nano", null, "10 Yã kũ à gↄ̃̀n dí: Àgↄ̃ gbãna Dikiri gũn kũ a iko gbãna zↄ̃kↄ̃ↄo."],
  ["mms-bru-nano", null, "luon ao uoc duoc lam quen va khong khoi ban long."],
  ["mms-bsq-nano", null, "Sepóɛɖé wa nì ɖé à dyí-poìn-poìn vɛ̀nɛ̀ ɓěɔ̀ ɖò mú muɛń jè."],
  ["mms-bss-nano", null, "Dyǒb áhɔ́bé aá mɔ́tēdē bɔ́ nɛ́ɛ ábɛ̄ bǎn, alúmté-ʼɛ bɔ́ éche ehúmé."],
  ["mms-btd-nano", null, "23 Ruah kènè mo kalak si nibagasen api lako paluahken kalak i."],
  ["mms-bts-nano", null, "Pasomal-somal ma dirimu mangkorjahon hadaulaton."],
  ["mms-btx-nano", null, "3 Jenari inangkihi Jesus sada uruk; i je kundul Ia ras ajar-ajarNa."],
  ["mms-bud-nano", null, "5 U yaa kánní-uee niinee an mɔ́ɔkíǹ-u ní ú dū-u kí bùkun̄ní."],
  ["mms-bus-nano", null, "Gurↄↄ pì é ń kpata ń píngi, aↄ̃ kãsãa ke aↄ̃ ↄnɛ é gↄ̃ro."],
  ["mms-bvz-nano", null, "Lo, oho etei Eba lab gagoho bak lam ohomo imbo bak ab gagoham bak."],
  ["mms-bwu-nano", null, "Wa kokpiesaa meena po, ka naawa Deevid jam le wa kokpie kpak."],
  ["mms-byr-nano", null, "Kɨraazɨtɨyai Gotɨyare dɨragɨnaangei sɨmunyavɨ yune aaya kaavɨlyarɨnesɨ."],
  ["mms-bzh-nano", null, "Yesu Luho Nikodemus Devengwënġ"],
  ["mms-bzj-nano", null, "It haz bin brawt 2 owr attenshun dat teh videoh haz a sekrit ending!"],
  ["mms-caa-nano", null, "1 Pues jax era tunor uc'ab'ob' utata viejob'irob' Cawinquirar Jesucristo."],
  ["mms-cab-nano", null, "Subúsewati giñe luagu megeiwa lan lahimeidun umádaguaü lidan sun ubau;"],
  ["mms-cac-sanmateoixtatan-nano", null, "13 Yujto a Dios Syal Yuj Smasanil, max scha yab' comon lolonel syal eb'."],
  ["mms-cac-sansebastiancoatan-nano", null, "13 Yujto a Dios Syal Yuj Smasanil, max scha yab' comon lolonel syal eb'."],
  ["mms-cak-central-nano", null, "31 Chirij ri' k'o k'a jun sacerdote xulan-pe chuqa' chupan ri bey ri'."],
  ["mms-cak-santamariadejesus-nano", null, "Can chupan c'a ri Luz quix'in-ve, mientras c'a c'o iviq'uin."],
  ["mms-cak-santodomingoxenacoj-nano", null, "Ri ka-cuerpo can richin ri Ajaf Dios y jaja' can richin ri ka-cuerpo."],
  ["mms-cak-southcentral-nano", null, "Can chupan c'a ri Luz quix'in-ve, mientras c'a c'o iviq'uin."],
  ["mms-cak-western-nano", null, "Can chupan c'a ri Luz quix'in-ve, mientras c'a c'o iviq'uin."],
  ["mms-cak-yepocapa-nano", null, "Can chupan c'a ri Luz quix'in-ve, mientras c'a c'o iviq'uin."],
  ["mms-cap-nano", null, "Niźaśa ućhumnakki śiśśa ti xañchichiś qamkanaki Yöś Tatźkiśtan aźkinź qamćha."],
  ["mms-car-nano", null, "Iwo'my'san moro Simosu wota'nano'to'kon auto taka."],
  ["mms-cas-nano", null, "Chime'dye yụ jam jeñejtyity uts tsim'tety querec̣ha."],
  ["mms-cax-nano", null, "Ui axɨna sane isamutema yarusɨrɨx nomɨnantɨ uimia."],
  ["mms-cbc-nano", null, "Ti yeri pũna pu̶ame marĩ mena nicõã ninucũgaro tocãnacã rũ̶mu̶a."],
  ["mms-cbi-nano", null, "manen bene ya' chunu tusha maanu tya' bain tsainu deechu detave."],
  ["mms-cbr-nano", null, "A ÑUCAMA SINANXUN CA AXA ANU TIMËCË UNICAMAN ËSAQUIN CAXA:"],
  ["mms-cbs-nano", null, "11 Nuitapaibu matube jiweabu man jatu duawapaketiduki."],
  ["mms-cbt-nano", null, "Cancanëma quëran Yosë anitotarinquëma huachi."],
  ["mms-cbu-nano", null, "Pachidkinarich -Ancha yotarita -atiniya ichigoroní."],
  ["mms-cbv-nano", null, "Nihat ñi yéej chãjíhat jenah joyátdihbʉt ñi cádahaá."],
  ["mms-cce-nano", null, "Mhaka ya hombe ngu kuhunduluka hi maha txivangwa txa txiphya."],
  ["mms-cco-nano", null, "Jo̱ i̱ dseaˋ íbˋ i̱ siiˋ Jesús i̱ seengˋ fɨˊ Nazaret i̱ lɨ́ɨngˊ jó̱o̱ˊ Séˆ."],
  ["mms-ceg-nano", null, "Uje sakahachɨs hn ɨr akɨle hn erze yewo uje shish õya ɨre otĩ̵r ɨre."],
  ["mms-cek-nano", null, "angmacae ih angraeng lumuek to angraeng tangkhang hmaa ah vah o moe,"],
  ["mms-cfm-nano", null, "Curuangah Kawlpawl cun Ne Win hnenah lungkimlonak thu an thlen."],
  ["mms-cgc-nano", null, "as promised, here are some pix from the Suzuki motorshow."],
  ["mms-che-nano", null, "Дукха нахана хазахетар хир ду иза дуьнен чу валарна."],
  ["mms-chf-nano", null, "La Palabra de Dios hecha hombre"],
  ["mms-chz-nano", null, "Jwë̱ë̱ꜘ griego hi̱ˉ maˊ hnaahˉ Dio gaꜙhe̱e̱hˉ."],
  ["mms-cjo-nano", null, "Eejatzi noñaakiri maawaeni piinkaeyawitacharini inkaareki."],
  ["mms-cjp-nano", null, "7 Iwa rä je ka ka̱wei dälätsäk kuna ktei blelewa̱ wao̱rte kja."],
  ["mms-cjs-nano", null, "Пирда кижи ээде ле туттырған полбазын, ноо-ноо чердең шығара сӱрӱлбезин."],
  ["mms-cko-nano", null, "Yiri gusu ti u niwa bo Kristo wuuri i dɛɛ ti wɔ."],
  ["mms-cle-nano", null, "1 Dxa² mɨ²ja̱³ gá⁴laá⁴ rey Herodes ja̱³ mɨ³caayh³² diáh⁴ hi³ ca³dsa³taáy³ chiáh² Jesús ja̱³."],
  ["mms-cme-nano", null, "A ne da Yosɛfu saa naa hi suɔ-yo ciɛŋo yogo."],
  ["mms-cmo-khmer-nano", null, "Bài viết sau đây sẽ hướng dẫn bạn cách làm món tôm xóc tỏi hấp dẫn."],
  ["mms-cmo-latin-nano", null, "Con buon nhug cung hanh phuc vj co ma va tuj no."],
  ["mms-cnh-nano", null, "Ceencerh cite phulh te ceo khi a ei khawh mi a rak si."],
  ["mms-cni-nano", null, "Oneapaatiiro jocanaja mapi yashitacotanteevetacariri."],
  ["mms-cnl-nano", null, "Download the FREE Bible.is app for your iPhone, iPad, or Android device.View in the"],
  ["mms-cnt-nano", null, "Download the FREE Bible.is app for your iPhone, iPad, or Android device.View in the"],
  ["mms-coe-nano", null, "Repa tochasi'ere ñani masijanaa'me mʉsanʉkona."],
  ["mms-cof-nano", null, "Junni jerale puyaca junla ya chudinun caquele wiruralarae."],
  ["mms-cok-nano", null, "Pablo pu jujapuá huatanyúj aꞌɨ́jcɨ jimi ɨ Félix"],
  ["mms-con-nano", null, "cavayoi'ccu qquitssaqque'su caro, a'i semasundeccu'qque."],
  ["mms-cot-nano", null, "Iriraquea trestapojatsica caquintevorovaetaque."],
  ["mms-cpa-nano", null, "Download the FREE Bible.is app for your iPhone, iPad, or Android device.View in the"],
  ["mms-cpb-nano", null, "Jatake romanatyaari itsipa otomipaini jiroka tsinane."],
  ["mms-cpu-nano", null, "Jatake irovayirityaari pashine otomiite iroka tsinane."],
  ["mms-crh-nano", null, "Даа якъында адлие назирлигинден бу къанун лейхасы боюнджа мектюп алдым."],
  ["mms-crk-latin-nano", null, "easomisk nīmāskwewin ohci, ekīsiw kitāpamisk, emōkāpistāsk"],
  ["mms-crk-syllabics-nano", null, "ᐣᑭᐃᐧᑕᒪᑯᐠ ᐁᑭᐅᒋ ᒋᑭᐡᑲᒪᐊᐧᑲᐧ ᒥᓇ ᐁᑭᐅᒋ ᒥᓀᐧᑕᒧᐊᐧᐨ ᐁᑲ ᐃᐧᓀᑕᐊᐧ ᐅᐁᐧᓂ ᐁᐃᓯᓭᐊᐧᐨ."],
  ["mms-crn-nano", null, "A'ɨ́ɨ pu ajta huatajé a'ɨ́jna ɨ́ juutzeájra'an ɨ́ Simón."],
  ["mms-crs-nano", null, "PREZIDAN MICHEL KANDIDA ELEKSYON PREZIDANSYEL PARTI LEPEP"],
  ["mms-cso-nano", null, "LOS HECHOS DE LOS APÓSTOLES 3"],
  ["mms-ctd-nano", null, "Hih hun laitakin kumpi khua ahi Susa khuapi sunga kumpi tokhom tungah amah tu hi."],
  ["mms-cto-nano", null, "Maʉ̃ra ara oseabʉ wãrĩnu Daizeze bed’earadebemaba jarabʉ obʉde."],
  ["mms-ctu-nano", null, "Junchajp jach i t'an winicob ti pejtelel pañimil."],
  ["mms-cuc-nano", null, "Download the FREE Bible.is app for your iPhone, iPad, or Android device.View in the"],
  ["mms-cui-nano", null, "1Meje barapo diwese Jesucristo pia pamo susatopiwi tatsi yabara."],
  ["mms-cuk-nano", null, "Ar Pedro weyob-ibmar-gusad geger dake, negse nade-gusad."],
  ["mms-cwe-nano", null, "Weka makombelo yawo haulongozi ha ichigoda cha chifalume na walonga,"],
  ["mms-cwt-nano", null, "Náami ésunduk ehaŋa énuutin te mo iŋi hásufa hu, abe n'elajo t'emoŋio."],
  ["mms-cya-nano", null, "Lo' ñi a tca ljuin que na 'in quiya' na: A sca cha' 'ni 'ñan lo'o."],
  ["mms-daa-nano", null, "Ŋuur kuuk gidiy ɓerrina wala gee kuuk ŋu obtu maala gasaaɗo pey waan ka gidiyco."],
  ["mms-dah-nano", null, "2 Goyarebe megen niŋ mata buluŋ po gama irde hinhan."],
  ["mms-dar-nano", null, "Илини чебиахъули саби хъалибаргунала ургабси ванадешра."],
  ["mms-ded-nano", null, "7Ngeni fingec fingec gboriau fingecgecdeac edeguba mi kpidohona."],
  ["mms-des-nano", null, "Yʉ eropa arĩ werecʉ̃ peenique mʉa yʉre dohpaguere."],
  ["mms-dga-nano", null, "TENDAA NENSAABA ZAA YƐLƐSOOBO SOBIE MOƆLOO"],
  ["mms-dgi-nano", null, "Ʋlɛ n'ʋ a Naaŋmɩn ƴãw k'ʋ ír bom za ɛ so bom za."],
  ["mms-dgr-nano", null, "Ededı̨ wet'à ts'eedaa sìı dǫ gha dzęh nı̨ı̨dı̨ı̨ lanì."],
  ["mms-dig-nano", null, "Kula Daudi hadi Ayahudi kuhalwa kuphiya Babeli ni vivyazi kumi na vine."],
  ["mms-dik-nano", null, "Kɔn kä cike gät në waragɛk yic deetic ku ba jal thaany"],
  ["mms-div-nano", null, "އިގިރޭސި ބަހަށް މިބަސް ނެގިފައިވަނީ މިމައުސޯލިއަމް އަށް ނިސްބަތް ކޮށެވެ."],
  ["mms-djk-nano", null, "Ne di a kon, ne mi anga den taa apaiti bosikopuman yee a taki fi en."],
  ["mms-dnj-blowowest-nano", null, "Bhii 'kpongtaadhɛ 'dhiötoyi ꞊ya yö ꞊klöö'."],
  ["mms-dnj-gweetaawueast-nano", null, "Bhii 'kpongtaadhɛ 'dhiötoyi ꞊ya yö ꞊klöö'."],
  ["mms-dop-nano", null, "2 Ɩsɔ sɛɛlaa kpekəle nyə́ma mpa mɛ ɩ́ wɛ Kɔlɛntɩ taa tɔɣɔ tə ŋmaa-kɛ."],
  ["mms-dso-nano", null, "ମୁଇ ସେ ଜାଗା ଚାଡା ବଲି ନ କଇବା ଜାକ ତେଇସେ ରୁଆ ।"],
  ["mms-dtp-nano", null, "Minaganu ikoi do iso oh timpu do minamanau doid iso kampung ponguranan kg."],
  ["mms-dts-nano", null, "Sabu wo Kikinu Pilu gɔnrɔn le bɛrɛ jeɲaa wɔɔ."],
  ["mms-dug-nano", null, "Na vivi usegere mukono wa kulume wa chihi cha utawali cha Mulungu."],
  ["mms-dwr-nano", null, "Kaatiyaa Daawite, Ooriyaa machchattippe Solomona yeleedda."],
  ["mms-dyi-nano", null, "Wunlunaŋa Dariyusi wìla yɔn sogomɔ sɛnrɛ nda yo"],
  ["mms-dyo-nano", null, "Nan áriiŋubomi, di kújeetumoomi bee di kalimbisak kammi di fatiyenaay."],
  ["mms-dzo-nano", null, "ཧོང་ཀོང་ནང་མང་གཙོའི་བསྒྱུར་བཅོས་བཀག་འགོག་བྱས་མེད་ཅེས་བརྗོད་པ།"],
  ["mms-emp-nano", null, "Mãwãnacarea dewara nezocarãda zocãrã diabuesia."],
  ["mms-enb-nano", null, "Kisoom :pichoochēē Yēēsu kilē kutiingʼēē ēēruunyiin chiichoonēē sukusop."],
  ["mms-ese-nano", null, "Eseya Eyacuiñajji ba meeya Jesosa Quito meshi yasijje poeyanaje ese jayojja yamijji"],
  ["mms-eza-nano", null, "Unu nọdulekwawho l’ẹka Ume-Dụ-Nsọ kfuje nụ Chileke nteke nteke."],
  ["mms-fal-nano", null, "Ngam un tâage jàk ticèngsunum tèem mum a gin Nitcoorra."],
  ["mms-fao-nano", null, "Ídnaðarlondini eru í høvuðsheitinum tey ríku londini í Vesturheiminum."],
  ["mms-far-nano", null, "I ta'ena na lofaa 'i Esia ta te bali ana kula kera saea ana 'i Turkey."],
  ["mms-frd-nano", null, "Sir ramtoran kumal dalam ma rafyafin nir fuat."],
  ["mms-gag-cyrillic-nano", null, "Христозун хепси клиселери сизӓ селӓм йоллээрлар."],
  ["mms-gag-latin-nano", null, "Türkan Şoray taa küçüklüktän göstermiş çekilmesini kinoya."],
  ["mms-gai-nano", null, "4Na meikramtaɨra aimo tɨpemb ŋgorikta makukara moreke,"],
  ["mms-gam-nano", null, "Yene ami una nambane ge solwara okup merke moro mal embe moi."],
  ["mms-gbi-nano", null, "La ma ngale ngone dede ona pomakangaho ma orasi ona o dodoto itotiai yodoto."],
  ["mms-gbo-nano", null, "Ɔɔ be wǒa kòkǒwɛ̀ɛ be plě ɔɔ wun wǒa sàa wun."],
  ["mms-gde-nano", null, "Ha'ə makə ətsə əsə kadə nə majirakinə ŋga ənji dzəgunənə a shigi ahadoonə."],
  ["mms-geb-nano", null, "Nza ntigem wom mba buni ga suanga tuk fhuvara."],
  ["mms-gil-nano", null, "21 Bwa maiuu bon ibukini Kristo, ao mateu boni kakabwaiau."],
  ["mms-gkn-nano", null, "Sõò kọ̀láá nu e a dã́ ní e a é kọ́ é, vaá à é kọ́ nu e a gé dú sĩ́ nèi."],
  ["mms-glk-nano", null, "هر چی کی شومأن اَ نمایشنامه میأن ایشنویدی جٚه تورات ایسه."],
  ["mms-gmv-nano", null, "Hessafe guye hara asara bana ginasonta dishe izi bana ceeqqisizazi demmana."],
  ["mms-gnd-nano", null, "I lìwiŋ gà mburma ata ka, wele duwa a riŋ makùlà ahər ŋa."],
  ["mms-gng-nano", null, "Ti li tien ma bo fiiba wà tongreh tigbɛnɛnt ki gbiekeh ki kpaabe ibenwiɛn nnɔ la cuo tɛ"],
  ["mms-gof-latin-nano", null, "Higgey issi asi paxa de7iya wode ubban iya haarees."],
  ["mms-gog-nano", null, "U Mwene komusikamyenyi kanyhi komudimenyi viswanu kuli ayulya mubi."],
  ["mms-gor-nano", null, "Ti nabi Dawud tilumumula tou ti nabi Musa ma lohihewo yilate."],
  ["mms-gqr-nano", null, "Ta kɨ dɔ makitu’tɨ kɨ dɔkete kɨ Piyər ndangɨ"],
  ["mms-grc-nano", null, "27 εἰς δὲ τὴν γῆν ἣν αὐτοὶ εὔχονται ταῖς ψυχαῖς αὐτῶν οὐ μὴ ἀποστρέψωσιν"],
  ["mms-grt-nano", null, "সেগিবা জেখো গালজক ইন্দাকগিবা মিচিকখো খিমগিবাবা থি·ল্লেকা।"],
  ["mms-gso-nano", null, "Hapata a kɛatɛ nɛ mbwa, nɛ a baa wal nɛ ha kandɔnu Masedoane."],
  ["mms-gub-nano", null, "1Ywy iapo 'ym mehe we Zaneruwihawete wiko a'e."],
  ["mms-guc-nano", null, "Washatüin nukuwaʼipa Jesucristo otta kojutsü wamüin anoujüshii wamünüin."],
  ["mms-guh-nano", null, "Pëtsa namuxunaevetame pecuaicuaijaivi natsiquejemalivaisixi."],
  ["mms-gum-nano", null, "Chabguen yu pøn gwalømguen naba warøwa, yandø chi mamig chigar gøn cha."],
  ["mms-guo-nano", null, "Japon nalaelsaxael Espíritu Santo pejpamamaxtat."],
  ["mms-gux-nano", null, "Li ŋanbili leni mi yanduanma n yaa pugidi yipo boncianla."],
  ["mms-gvc-nano", null, "Ticorore noari suhtiro wete marieni suhtirore wahre."],
  ["mms-gvl-nano", null, "Nè girkoje le de in ra Nube’t ke njè kade de kebe ke kige."],
  ["mms-gwi-nano", null, "Below is a sample from a collection of stories told by Belle Herbert."],
  ["mms-gym-nano", null, "12 Juta Damascote yete abko ni iti kädian nämane Ananías nämane nüne."],
  ["mms-gyr-nano", null, "Ipare opa omonuha mborerecuareta hebreo ñehe pɨpe serer Armagedón ve."],
  ["mms-hag-nano", null, "Taaru zaa Naawunni yi ti seesi o n moligira la zoo n paasira."],
  ["mms-hak-nano", null, "Tsûng-su ngièn-lìn khó-yî tha̍t-tó pak-ngièn."],
  ["mms-hay-nano", null, "2 Abegesibwa ba Lisitira na Ikonio bakaba nibamugambage."],
  ["mms-heh-nano", null, "2 Yesu na avanyigendo vakwe vave vikong'ana valye ikilyo cha pamihye."],
  ["mms-hif-nano", null, "Meray Aaqa Madinay ka Agar Dedaar Ho Jaye"],
  ["mms-hig-nano", null, "Təmburi waá nda pətləshə dagwama-ranjə Kayinu ri?"],
  ["mms-hlt-nano", null, "He tonghma ol, olka aka ya rhoek boeih taengah ka phong."],
  ["mms-hnn-nano", null, "Kay anak maan ni Dabid si Sulumun sa kay asawa ni Uryas pag babayi."],
  ["mms-hns-nano", null, "Oe Parmeswar ke saath rahat raha aur oe Parmeswar raha."],
  ["mms-hoy-nano", null, "इक पोहचुस्कु आगा समय टु मसीह ताका चौदा पीढ़ी आदव."],
  ["mms-hto-nano", null, "Afe izoide comecɨ fáitate raa jóoneñega comue pan izoide."],
  ["mms-hub-nano", null, "Turasha Joséka Marían jukisha iwairin jureatsaigkika tsanigka kanarchauwaiti."],
  ["mms-hui-nano", null, "1 I̱ Pida Yasu Kerisonaga kogoni howa bi ogoni gilibu wia haro."],
  ["mms-hus-centralveracruz-nano", null, "No tiene la intención de ofrecer prescripciones médicas."],
  ["mms-hus-westernpotosino-nano", null, "Tejwa tam u yáwl u'knal madhab ani tam in t'ajal an kidhabtalab yab alwa'."],
  ["mms-huu-nano", null, "Naiñaiño ɨniroina oni dotatajanona, naiñaiño taɨñaiñona iite."],
  ["mms-huv-nano", null, "16 mesajan wüx meáwan nipilan nguineay alndom mawüw wüx asoetiw."],
  ["mms-hvn-nano", null, "Noo lema he dèu ti telora mone hèpo kewèlu pa dꞌara agama Jahudi."],
  ["mms-hwc-nano", null, "Da prince welcum everybody tu wit me mii fam n mii queen nicki minaj."],
  ["mms-iba-nano", null, "Udah nya sakit meh Keling kenu, nadai utai ngemalat nya."],
  ["mms-icr-nano", null, "Di sinigag ehn de ina wahn sekshan a di toun we singk dong ina di sii."],
  ["mms-ifb-nano", null, "Ya maphod hi unmu idat di mahapuldah nan punle'le'danda ti diday puntamuon Apo Dios."],
  ["mms-ifk-nano", null, "Hituwen gaga-ihon tagu ya mipaeh impierno ta munholholtap hidi ta inggana."],
  ["mms-ifu-nano", null, "Ja chin nun-apechoy ja nun-apilay ja temmenong cha."],
  ["mms-ify-nano", null, "Ey heni imbiklag mu hu kabunyan et heni tuldah hu ang-ang tu."],
  ["mms-ign-nano", null, "Eta nacaicuñaiyahi eta táijurequene yucu, táetiraraisina eta tamuruira."],
  ["mms-ikk-nano", null, "Osolobuẹ wụ Onyẹ-nzụọpụha ẹnyi lẹ Kristi wụ Jesu onyẹ ẹnyi gi dọn ẹnya tumẹ m."],
  ["mms-imo-nano", null, "Imbo awininga ulu pulu kerima kamukumu mainye pupili Goteni altopa naa."],
  ["mms-inb-nano", null, "Chi runaka, kimsa awa ialiska sug luarmami apai tukurka."],
  ["mms-iou-nano", null, "1 Jon 11Manbiŋam, irit kehäromi nikek unitäŋo mebärini yäŋahäk täkamäŋ."],
  ["mms-ipi-nano", null, "Tene okonena, nambato yame waka wandakali yakama pii mindi langeyo."],
  ["mms-iqw-nano", null, "Ume Nchileke eruphelephu l'eli mini ono ẹge ono."],
  ["mms-irk-nano", null, "I baraá dákw doó /iyáy oo kudá' aa iwiit gawaá kitangwduú aleesleemu."],
  ["mms-itv-nano", null, "Hinnian dudduma kan ira nay nga neturak na nga nararriat nga mantindian."],
  ["mms-ixl-sangasparchajul-nano", null, "As jik chit la kunima ve't Aak techal la kukameb'e."],
  ["mms-ixl-sanjuancotzal-nano", null, "7 As ye'lik chit me'al ik'aol cha'ma, tan ye'l u Elisabet nik talane'."],
  ["mms-ixl-santamarianebaj-nano", null, "As a' tzaanalkat u tixqele' xo'l unq'a tiaal u Aarón."],
  ["mms-izr-nano", null, "10 Nizen agwmna'me t nk aBulus iren nong a ta f kut kufu."],
  ["mms-izz-nano", null, "Unu pfuje-kpọekwapho nụ Chileke gẹ Unme-dụ-Nsọ edu unu."],
  ["mms-jac-nano", null, "Mach cheyak' yub istx'ojal choche henimanil."],
  ["mms-jam-nano", null, "Its a wonderful translation, and the story behind it is fascinating."],
  ["mms-jbu-nano", null, "3 Ki cin waa ko Yesu Kiristi ba dia ma tsaa abu waa ku fo vya dia ba."],
  ["mms-jic-nano", null, "Pajal pülücj tucutsja yupj vender lajay mpes."],
  ["mms-jiv-nano", null, "Tuma asamtai nukap aents tuakar, jú chichaman yajá nunka."],
  ["mms-juy-nano", null, "ଆମ୍ୱେଞ୍ଜି ଇସ୍ୱରନ୍‌ ଡ ତଙ୍କାନ୍‌ ବାଗୁଞ୍ଜି ଆ କମ୍ୱାରିମର୍‌ ଡେଲେ ଏଃର୍ରପ୍ତିଏ ।"],
  ["mms-jvn-nano", null, "Wujuté ya bangsa Israèl sing diaku anak karo Gusti Allah."],
  ["mms-kaa-nano", null, "Даўыт пенен бурын Урияның жубайы болған ҳаялдан Сулайман туўылды."],
  ["mms-kab-nano", null, "Tamurt n Iṭij i d t-yexttar-ren di yal zzman."],
  ["mms-kac-nano", null, "Simsa lam tam ai gaw myu sha yawng myit hkrum ai lam rai kun?"],
  ["mms-kao-nano", null, "Alu xana i lo silo to x'alu be moxo xontonna."],
  ["mms-kaq-nano", null, "2Naiyahpa mai jaríyamanon ta Papa Dios betan jaa joi hihbo janishqui."],
  ["mms-kbp-nano", null, "TIITI 1:99Pʋwɛɛ se ɛ́ɖɔ́kɩ tɔm kɩbandʋ ndʋ́ ɖɩwɩlɩɣ yɔ nesi naalɛ kpam."],
  ["mms-kbq-nano", null, "Poli'a Timoti Ese Avonkremi'nea Naneke"],
  ["mms-kbr-nano", null, "1 Ebiyee gub, Phawuloosi Ateeni Katamoochee kechiqqi Qorontoos hammiye."],
  ["mms-kca-nano", null, "ЙИСАТ УLА, АРТНАТ УLА, ХАНТЫ МИРЭВ НУПТАH ЯСАH!"],
  ["mms-kcg-nano", null, "Di sisak ji Agwaza wa n-fak ada 'nzit ani!"],
  ["mms-kdc-nano", null, "mituka ya kubulula, watumwa na ugima wa wanhu."],
  ["mms-kde-nano", null, "Lilove alino lihumile baada ya chilambo chohechohe kupanyana ding’ondo ding’ulu dimbili."],
  ["mms-lat-nano", null, "Die quodam gregi Nazarenorum nihil est quod agant."],
  ["mms-mhr-nano", null, "Лач тиде тасмамак спортсмен-влак икте весыжын кӱрлын налшаш улыт."],
  ["mms-myv-nano", null, "Ушоды цециявтомо аштемковсто саезь умарьковонь видс."],
  ["mms-new-nano", null, "सत्ताय् केन्द्रीत जूगुलिं सार्वभौम संविधानसभा विघटन जूगु : राष्ट्रपति"],
  ["mms-oss-nano", null, "Сеппӕт дӕр сӕ мулкӕй лӕггад кодтой Йесойӕн ӕмӕ Йӕ ахуыргӕнинӕгтӕн."],
  ["mms-pam-nano", null, "Chronic osteoarticular diseases: rheumatoid arthritis, osteoarthritis"],
  ["mms-pap-nano", null, "Presente na e ocasion aki tabata tambe lider di MEP, sra."],
  ["mms-pcm-nano", null, "E se ibi te ti bere e se ibi ti e ba de mo dupe o jesu ni ibi ti e mu mi lo"],
  ["mms-pis-nano", null, "For 30-fala day finis king no talem Esther for kam lukim hem"],
  ["mms-quz-nano", null, "6 Paykuna chaypi kashaqtinkutaq wachakunan killaqa hunt'akurqan."],
  ["mms-sah-nano", null, "Ол иhин кинилэр микропроцессор диэн ааттаналлар."],
  ["mms-srn-nano", null, "Ini disi yari o ben a Imperium Romanum wan kondre Meditarranee."],
  ["mms-taq-nano", null, "ⵍⵍⴰ ⵉⴳⴳⴰⵔ ⵜⵉⴼⴰⵡⵜ ⵅⴼ ⵜⵎⵥⵕⴰ ⴷ ⵉⵎⵏⴰⴷⵏ ⵏⵏⴰ ⵓⵔ ⵉⵙⵙⵉⵏ ⵢⴰⵏ, ⴰⵎ ⵓⵙⵓⴷⵙ ⴰⵏⴰⵎⵓⵏ ⴰⵇⴱⵓⵔ ⵏ ⴰⵢⵜ ⵃⴷⵉⴷⴷⵓ ⴷ ⵓⵣⵔⴼ"],
  ["mms-udm-nano", null, "Азьланьтӥськом шаерысьтымы сӥё-дано артистъёслэн семьяенызы тодматсконмес."],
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
