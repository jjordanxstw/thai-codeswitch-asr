# Transcription guidelines

These rules are for everyone who writes or checks transcripts: the `text`
field of the dataset manifest ([dataset-format.md](dataset-format.md)).
Every transcript becomes a reference that model outputs are scored against,
so two annotators who hear the same audio should write text that scores the
same.

Before scoring, references and model outputs both go through the same
normalization ([metrics.md](metrics.md)). Some differences therefore do not
matter, and others count as recognition errors. These guidelines follow from
that: they ask for consistency exactly where normalization cannot provide
it.

## Principles

1. **Write what was said**, not what should have been said. For read speech,
   start from the prompt and change it to match the audio.
2. **Write it the way a Thai colleague would type it in a work chat:** Thai
   words in Thai script, English words in Latin script, numbers as digits.
3. **Only spoken words.** No tags, notes, placeholders or symbols that stand
   for words.
4. **If you cannot tell what was said, do not guess.** Leave the utterance
   out of the release (see [Unclear speech](#unclear-speech-noise-and-overlap)).

## What normalization already handles

You do not need to be consistent about these, because they are normalized
away before scoring:

| Difference | Example | Scored as |
|---|---|---|
| Letter case | `Deploy`, `deploy` | the same |
| Punctuation | `ok, thanks`, `ok thanks` | the same |
| Spaces between Thai words, and between Thai and English | `ไปกินข้าว`, `ไป กิน ข้าว` | the same |
| Thai or ASCII digits | `๙ โมง`, `9 โมง` | the same |
| Thousands separators | `1,500`, `1500` | the same |
| Thai typing variants that look identical | `เเก้` (two SARA E), `แก้` | the same |
| Invisible characters such as zero-width spaces | | removed |

Everything else counts. In particular, these are scored as different:

| Difference | Example | Why |
|---|---|---|
| Script of an English word | `deploy`, `ดีพลอย` | English is scored per word, in Latin script |
| Word boundaries in English | `JavaScript`, `Java Script` | two words instead of one |
| Numbers and number words | `100`, `ร้อย` | numbers are not verbalized |
| Symbols read aloud | `50%`, `50 เปอร์เซ็นต์` | `%` is removed, the spoken word is not |
| Repetition mark and repeated word | `ดี ๆ`, `ดีดี` | the mark is kept as written |

## English words

**Script follows the word, not the accent.** An English word spoken as
English is written in Latin script, even when it is pronounced the Thai way:
`deploy` (not `ดีพลอย`), `server` (not `เซิร์ฟเวอร์`), `meeting` (not
`มีตติ้ง`).

**Established loanwords stay in Thai script.** A few loanwords are almost
always typed in Thai script, and are written that way in transcripts:

| Thai script | Not |
|---|---|
| กาแฟ | coffee |
| คอมพิวเตอร์ | computer |
| อินเทอร์เน็ต | internet |
| โอเค | OK |
| เปอร์เซ็นต์ | percent |
| กิโล, กิโลกรัม, กิโลเมตร | kilo, kilogram, kilometre |
| แท็กซี่ | taxi |
| ฟุตบอล | football |

Every other word spoken as English is written in Latin script. The list is
deliberately short. When annotators disagree about a word, the word and the
decision are added to this table before the next release, so every
transcript uses the same form.

**Spelling:**

- Use the usual spelling of the word, or the official spelling of a name:
  `GitHub`, `JavaScript`, `iPhone`. Letter case does not matter.
- Write compounds the way they are usually written: `JavaScript`, `setup`
  (as a noun), `follow-up`. A space or hyphen inside a term splits it into
  two words.
- Write acronyms and initialisms as one word, without dots or spaces, even
  when they are spelled out letter by letter: `API`, `PR`, `AWS`, `KPI`
  (not `A.P.I.` or `เอพีไอ`).
- Write what the speaker said, not the grammatical form. If a speaker says
  "two server", write `2 server`, not `2 servers`.
- Names made of symbols are written as they are said: `C plus plus`,
  `C sharp` (normalization would turn both `C++` and `C#` into `c`).
- Words from other languages written in Latin script, such as brand names
  (`Toyota`, `Zara`), follow the same rules as English. The metrics treat
  every Latin-script word as English.

## Numbers

**Write numbers as digits**, whatever language they are spoken in:
`ประชุม 9 โมง`, `3 คน`, `version 2`, `Q3`, `3.5`.

| Spoken | Write | Not |
|---|---|---|
| สองพันห้าร้อย | `2500` | `2 พัน 500`, `สองพันห้าร้อย` |
| ล้านห้า, หนึ่งจุดห้าล้าน | `1.5 ล้าน` | `1500000` |
| สองล้าน | `2 ล้าน` | `2000000` |
| three million | `3 million` | `3000000` |
| ห้าสิบเปอร์เซ็นต์ | `50 เปอร์เซ็นต์` | `50%` |
| หนึ่งร้อยบาท | `100 บาท` | `฿100` |
| สิบโมงครึ่ง | `10 โมงครึ่ง` | `10:30`, `10.30 น.` |
| บ่ายสองโมง | `บ่าย 2 โมง` | `14:00` |
| ปีสองห้าหกเก้า | `ปี 2569` | `ปี ๒๕๖๙` (allowed, but prefer ASCII) |
| ครั้งที่สอง | `ครั้งที่ 2` | `ครั้งที่สอง` |

- Write a whole number as one number. Keep `ล้าน` and larger magnitude
  words (and `million`, `billion`) as words after a number, the way Thai
  news writes them.
- Keep spoken units and symbols as words: `เปอร์เซ็นต์`, `บาท`,
  `องศา`, `plus`. Normalization removes symbols such as `%`, `฿` and `+`,
  so a reference that uses them no longer matches what was said.
- Write times as they are spoken. `10:30` becomes two separate numbers
  after normalization, and speakers rarely say it that way.
- English ordinals spoken as words stay words: `first`, `second`.
- Numbers inside fixed expressions keep their usual spelling:
  `หนึ่งในนั้น`, `one-on-one`.
- Phone numbers, ID numbers and other personal numbers are never written;
  see [Personal information](#personal-information).

## Fillers, particles and disfluencies

| Situation | Rule | Example |
|---|---|---|
| Hesitation sounds | Leave out | `เอ่อ`, `อ่า`, `อืม`, `เอิ่ม`, `uh`, `um`, `hmm` |
| Particles and discourse words | Keep | `นะ`, `ครับ`, `ค่ะ`, `คะ`, `อะ`, `เนอะ`, `ล่ะ`, `so`, `like`, `actually` |
| Repeated whole words | Keep, as spoken | `ไป ไป ไปกันเลย` |
| Self-corrections | Keep both | `deploy ไป staging เอ้ย production` |
| Cut-off word fragments | Leave out | "pro- production" → `production` |

A sound that only fills a pause is a hesitation. A sound that ends a phrase
the way a particle does (`อะ`, `อ่ะ`) is a word and is kept.

## Unclear speech, noise and overlap

**Never use tags or brackets.** Normalization removes the brackets but keeps
the words inside: `[noise]` would be scored as the English word `noise`,
and `(หัวเราะ)` as Thai text.

- **Background noise, laughter, coughs and breathing** are not transcribed.
- **Unintelligible words:** if you cannot tell what a word is, do not guess
  and do not mark it. Leave the utterance out of the release, or, for read
  speech, record it again. Note the utterance ID and the reason in the
  review sheet, which stays outside the dataset.
- **Overlapping speech** from another person: cut it out of the audio if
  the speaker's words stay clear, otherwise leave the utterance out.
- **Other languages:** a few words in another language that uses Latin
  script are written like English (see [English words](#english-words)).
  Leave out utterances with longer stretches of other languages.
- **Thai dialect words** are written in Thai script as pronounced.

## Read speech

- Start from the prompt text, then change it to match the audio: words the
  speaker changed, skipped, added or repeated.
- Reading hints in the prompt's `notes` field are never part of the
  transcript.
- If the speaker misreads more than a few words, record the prompt again.
- `prompt_id` names the prompt that was read, even when the transcript
  differs from it.

## Personal information

If a speaker says a name, phone number, address, ID number or other personal
information (in spontaneous speech, or by mistake), cut it out of the audio
and the transcript, or leave the utterance out. Do not replace it with a
placeholder: a placeholder would be scored as words. See
[data-collection.md](data-collection.md).

## Spacing, punctuation and abbreviations

- Put spaces between Thai phrases as in normal writing. Spaces are not
  scored.
- Punctuation is optional; it is removed before scoring.
- Use `ๆ` where Thai doubles a word as part of the language, as in normal
  writing: `เด็ก ๆ`, `ดี ๆ`, not `เด็กเด็ก`. A word that the speaker
  repeats while hesitating is written out (see
  [Fillers, particles and disfluencies](#fillers-particles-and-disfluencies)).
- **Thai abbreviations:** write what was said. If the speaker says the full
  word, write it in full: `กรกฎาคม`, not `ก.ค.`. If the speaker reads the
  letters ("พอศอ"), the abbreviation is fine: `พ.ศ.` and `พศ` score the
  same, because dots and spaces are not scored in Thai.
- `ฯลฯ` and `กรุงเทพฯ`: write the words that were said, for example
  `และอื่น ๆ`, `กรุงเทพ` or `กรุงเทพมหานคร`.

## Quick reference

| Situation | Write | Not |
|---|---|---|
| English term | `deploy ขึ้น production` | `ดีพลอยขึ้นโปรดักชั่น` |
| Loanword on the list | `กาแฟ` | `coffee` |
| Acronym | `API` | `A.P.I.`, `เอพีไอ` |
| Number | `9 โมง` | `เก้าโมง` |
| Percentage | `50 เปอร์เซ็นต์` | `50%` |
| Hesitation | (nothing) | `เอ่อ` |
| Noise or laughter | (nothing) | `[noise]`, `(หัวเราะ)` |
| Unintelligible word | leave the utterance out | `[unclear]`, a guess |
| Name in spontaneous speech | cut it out | `[name]`, `คุณ X` |
| Repetition mark | `ดี ๆ` | `ดีดี` |

## Checks

`thai-codeswitch-asr validate-dataset` checks that every transcript is a
non-empty string after normalization, and flags the written forms these
guidelines rule out:

| Check | Example | Fix |
|---|---|---|
| Tag or brackets | `[noise]`, `(หัวเราะ)` | Write only the words that were said |
| Symbol read aloud | `50%`, `฿100`, `C++`, `R&D` | Write the word: `50 เปอร์เซ็นต์`, `100 บาท` |
| Time with a colon | `10:30` | `10 โมงครึ่ง` |
| Abbreviation with dots | `ก.ค.`, `10.30 น.`, `U.S.` | Thai words in full, initialisms without dots |
| PAIYANNOI | `ฯลฯ`, `กรุงเทพฯ` | `และอื่น ๆ`, `กรุงเทพ` |
| Hesitation written as a word | `เอ่อ`, `อืม`, `um` | Leave it out |

The checks cannot judge everything: the script of an English word, numbers
written as words, fillers inside Thai words and unclear speech still need a
person.

- The same conventions apply to prompts, and `check-prompts` runs the same
  checks ([prompts.md](prompts.md)), so that read-speech transcripts usually
  need no changes beyond what the speaker actually said.
- A second person should check every test-split transcript against its
  audio before release.

The reasons behind the normalization rules, and their known limitations,
are in [ADR 0004](adr/0004-text-normalization-rules.md).
