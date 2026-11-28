# Timing test 2026-11-28: three courses uploaded at once

Worker only (`watch`, 8 documents and 16 LLM calls in parallel, Haiku 5.5, eu-central-1); the test script removed the
earlier results of these documents, put all 24 files into the queue within 0.3 s at 12:41:17 UTC and then only read
MongoDB `jobs` / `runs`.

| Course | Uploaded |
|---|---|
| Maschinelles Lernen | 8 lectures, exam `solution-5 - a b.pdf`, reading `cs229-linalg.pdf` |
| I2DL | 6 lectures, exam `SS_2024_Solutions_anon.pdf` (solution file only), reading `I2DL-student-lecture-notes.pdf` |
| Datenbanksysteme | 6 lectures `dbs1_01`–`dbs1_06` (course not in the wiki) |

**Result: all 24 documents done after 245 s; 760 LLM calls, all ok; 8.5 M input / 747 k output tokens.**

Columns: times in seconds after the upload (`… done`) or duration of the single LLM calls (`… call(s)`, min–max over
sections). `stats` = page audit ∥ concept audit, then notes. Exams and reading have no lecture statistics.

| doc | kind | pages | sections | ingest | summary_calls | summaries_done | mapping_calls | mapping_done | stats_pages | stats_concepts | stats_notes | stats_done | concepts_call | concepts_done | done | calls | in_tokens | out_tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| datenbanksysteme/dbs1-01 | lecture | 53 | 53 | 3.0 | 1.4–6.8 | 54.7 | 0.5–2.8 | 54.7 | 10.2 | 27.8 | 8.0 | 41.0 | 14.4 | 69.3 | 69.3 | 110 | 568184 | 48075 |
| datenbanksysteme/dbs1-02 | lecture | 32 | 32 | 3.0 | 1.5–5.3 | 96.4 | 1.1–2.3 | 96.4 | 8.4 | 13.7 | 6.6 | 91.3 | 10.4 | 106.9 | 106.9 | 68 | 361479 | 33401 |
| datenbanksysteme/dbs1-03 | lecture | 57 | 57 | 3.0 | 1.5–9.3 | 39.9 | 0.6–3.0 | 39.9 | 14.5 | 14.8 | 9.0 | 29.0 | 15.0 | 55.0 | 55.0 | 118 | 629243 | 58339 |
| datenbanksysteme/dbs1-04 | lecture | 54 | 54 | 3.0 | 1.6–8.9 | 77.1 | 1.0–2.6 | 77.0 | 10.6 | 16.5 | 4.6 | 71.8 | 6.5 | 83.6 | 83.6 | 112 | 605429 | 60611 |
| datenbanksysteme/dbs1-05 | lecture | 33 | 33 | 3.0 | 1.2–6.1 | 108.6 | 0.6–2.4 | 108.6 | 6.0 | 13.8 | 1.8 | 108.2 | 22.8 | 131.4 | 131.4 | 70 | 368813 | 32010 |
| datenbanksysteme/dbs1-06 | lecture | 26 | 26 | 3.0 | 1.5–7.1 | 87.0 | 1.1–2.1 | 87.0 | 5.3 | 25.4 | 7.8 | 104.0 | 13.9 | 100.9 | 104.0 | 56 | 288560 | 32322 |
| i2dl/exercise/ss-2024-solutions-anon | exercise | 16 | 4 | 3.0 | 10.2–24.1 | 150.5 | 5.9–7.7 | 150.5 | – | – | – | – | – | – | 150.5 | 8 | 62843 | 25100 |
| i2dl/1 | lecture | 79 | 3 | 3.0 | 2.2–22.7 | 33.5 | 2.6–6.8 | 33.4 | 17.5 | 26.4 | 8.4 | 38.9 | 15.5 | 49.0 | 49.0 | 10 | 372729 | 21226 |
| i2dl/2 | lecture | 85 | 5 | 3.0 | 6.1–12.6 | 19.2 | 2.0–4.4 | 19.2 | 16.1 | 18.2 | 2.0 | 25.4 | 20.7 | 40.1 | 40.1 | 14 | 487925 | 21169 |
| i2dl/3 | lecture | 70 | 5 | 3.0 | 6.2–14.4 | 121.0 | 1.1–4.8 | 121.0 | 14.1 | 18.7 | 2.1 | 124.0 | 18.7 | 139.8 | 139.8 | 14 | 415284 | 21068 |
| i2dl/4 | lecture | 80 | 3 | 3.0 | 11.9–18.4 | 128.9 | 1.1–4.4 | 128.9 | 22.9 | 19.4 | 1.8 | 130.7 | 25.4 | 154.4 | 154.4 | 10 | 474461 | 23369 |
| i2dl/5 | lecture | 70 | 3 | 3.0 | 12.2–18.0 | 126.2 | 1.3–2.0 | 126.2 | 19.0 | 18.6 | 6.2 | 131.7 | 24.1 | 150.3 | 150.3 | 10 | 417517 | 24064 |
| i2dl/6 | lecture | 70 | 4 | 3.0 | 9.1–17.1 | 139.7 | 1.4–5.4 | 139.7 | 13.9 | 16.1 | 5.3 | 130.0 | 19.9 | 159.9 | 159.9 | 12 | 392677 | 22518 |
| i2dl/reading/i2dl-student-lecture-notes | reading | 97 | 18 | 3.0 | 2.8–50.0 | 195.4 | 0.8–7.5 | 195.4 | – | – | – | – | 12.9 | 208.4 | 208.4 | 37 | 445637 | 105882 |
| ml/exercise/solution-5-a-b | exercise | 16 | 4 | 3.0 | 12.1–30.2 | 227.4 | 3.5–5.4 | 227.4 | – | – | – | – | – | – | 227.4 | 8 | 73842 | 24002 |
| ml/1 | lecture | 27 | 2 | 3.0 | 11.3–26.9 | 175.6 | 4.2–4.5 | 175.6 | 21.1 | 27.0 | 5.8 | 173.6 | 15.9 | 191.6 | 191.6 | 8 | 151675 | 14644 |
| ml/2.1 | lecture | 34 | 4 | 3.0 | 3.8–13.4 | 163.6 | 2.0–3.8 | 163.6 | 6.5 | 13.8 | 5.9 | 166.4 | 22.0 | 185.6 | 185.6 | 12 | 219064 | 16683 |
| ml/2.2 | lecture | 56 | 5 | 3.0 | 6.8–14.9 | 175.4 | 1.1–3.7 | 175.3 | 10.2 | 18.9 | 2.1 | 173.0 | 17.2 | 192.6 | 192.6 | 14 | 351508 | 24493 |
| ml/3 | lecture | 68 | 5 | 3.0 | 6.4–10.0 | 181.4 | 1.9–2.8 | 181.4 | 12.0 | 17.7 | 1.9 | 179.7 | 17.4 | 198.9 | 198.9 | 14 | 417910 | 20656 |
| ml/4 | lecture | 53 | 5 | 3.0 | 8.2–16.9 | 195.0 | 1.6–4.3 | 195.0 | 11.3 | 17.0 | 2.1 | 190.3 | 20.0 | 215.0 | 215.0 | 14 | 347053 | 27380 |
| ml/5 | lecture | 45 | 4 | 3.0 | 10.1–13.5 | 190.9 | 1.6–3.7 | 190.9 | 8.5 | 17.9 | 6.8 | 199.4 | 22.7 | 213.6 | 213.6 | 12 | 296363 | 24780 |
| ml/6 | lecture | 53 | 5 | 3.0 | 5.6–12.7 | 195.8 | 0.8–3.5 | 195.8 | 10.8 | 18.0 | 6.5 | 204.8 | 25.6 | 221.4 | 221.4 | 14 | 340447 | 23768 |
| ml/7 | lecture | 48 | 3 | 3.0 | 9.9–19.9 | 211.0 | 1.6–5.1 | 211.0 | 13.9 | 16.4 | 7.2 | 211.1 | 11.0 | 222.0 | 222.0 | 10 | 308901 | 22844 |
| ml/reading/cs229-linalg | reading | 26 | 2 | 3.0 | 14.6–39.2 | 234.7 | 1.5–3.5 | 234.7 | – | – | – | – | 9.3 | 244.1 | 244.1 | 5 | 110108 | 18844 |


## Findings

- **Ingest:** every file was in the Raw DB 3.0 s after the upload.
- **Single calls:** section summaries 1–27 s (reading chapters of 20 pages up to 50 s), mapping 1–8 s, page audit
  5–23 s, concept audit 14–28 s, notes 2–9 s, glossary call 6–26 s.
- **Own work vs. waiting:** a lecture needs ~40–50 s of its own (e.g. ML 2.1: summary 13 s + mapping 4 s + glossary
  22 s ≈ 39 s; stats 14 s + 6 s). In this batch it finished at 186 s because 24 documents shared 16 call slots; the
  documents submitted first (Datenbanksysteme, I2DL 1/2) finished after 40–70 s, the last ones after 220–245 s.
- **Datenbanksysteme is split into one section per slide** (53 sections for 53 pages, 110 calls for dbs1_01): the wiki
  has no `§` sections for this course, so the PDF bookmarks are used, and these slides have one bookmark per slide.
  That costs 3–4× the calls of a wiki lecture of the same length and fills the shared pool, which slowed down every
  other document. Fix: merge bookmark sections of unknown lectures into sections of ~8–15 pages.
- **Reading:** the 18 sections of the I2DL notes take up to 50 s per call (20-page chapters, long outputs); cs229
  has 2 sections of 13 pages (15–39 s).
