# Cleaning & Preprocessing Pipeline

The data cleaning pipeline was used to produce the final `train/val/test` splits for both Hindi and Nepali corpora. The same pipeline (`hindi-cleaning-final1.ipynb`, `nepali-cleaning-final.ipynb`) was run.

---

## Pipeline Overview

The pipeline is structured as 6 sequential stages (A → F). Intermediate stages are deleted after use to manage disk space. All I/O is done in `.jsonl.gz` format.

**Key libraries:** `xxhash`, `datasketch` (MinHash)

---

## Stage A — Fused Preprocessing

All per-document cleaning is done in a **single parallel pass**. Each document is passed through a series of rule-based filters in order. A document is dropped the moment it fails any filter.

### 1. Unicode Normalization
A custom class (using Python's built-in `unicodedata.normalize`) applies NFC normalization. It also:
- Strips HTML tags via regex (`<[^>]+`)
- Strips URLs (`https?://\S+`, `www.\S+`)
- Collapses horizontal whitespace (spaces, tabs, `\u00A0`, zero-width spaces) to a single space
- Collapses excess blank lines to at most two newlines

### 2. Length Filter
Drops the document if word count < 3 or > 100,000.

### 3. Devanagari Ratio Filter
Drops the document if `Devanagari_chars / (Devanagari_chars + Latin_chars) < 0.50`. Removes romanized or mixed-language content.

### 4. Symbol Ratio Filter
Drops the document if `symbol_count / (letter_count + 1) > 0.15`. Removes navigation menus and table-heavy pages.

### 5. Bad Line Structure Filter
Drops the document if more than 85% of its non-empty lines are shorter than 10 characters. Removes list/menu artifacts from scraped pages.

### 6. Repetition Filter
Drops the document if the most frequent 4-gram accounts for more than 50% of all 4-grams. Removes boilerplate repeated text.

### 7. Garbage/Noise Filter
Drops the document if more than 40% of characters are unrecognized (i.e. not word chars, whitespace, common punctuation, or Devanagari).

### 8. Personal Data Anonymization
Regex-replaces email addresses with `[EMAIL]` and Indian phone numbers with `[PHONE]`.

### 9. Fasttext language detection
FastText language detection is used to identify the language of the document. If the language is not Hindi or Nepali, the document is dropped.

---

## Stage B — Within-Source Exact Dedup

For each source independently: computes SHA-256 hash of each document's text. Duplicates within the same chunk are dropped using an in-memory `set`.

---

## Stage C — Cross-Source Exact Dedup

A single global SHA-256 `set` is built across **all** sources. Removes any document that already appeared in another source (e.g. a Wikipedia article reposted on a news site).

> Stage A is deleted after Stage B completes. Stage B is deleted after Stage C completes.

---

## Stage D — Near-Dedup Within-Shard (MinHash, parallel)

Per chunk, MinHash signatures are computed (64 permutations, 5-gram word shingles) and near-duplicates with Jaccard ≥ 0.80 are dropped. Catches syndicated articles with minor edits.

**Optimization:** Uses `xxhash.xxh32` instead of SHA-1; the permutations matrix is generated once from a template `MinHash` and reused across all documents via `permutations=SHARED_PERMUTATIONS`.

---

## Stage E — Near-Dedup Cross-Shard (MinHash LSH, batched)

All chunks are grouped into batches (up to 20 shards/batch) and a single MinHash LSH index is built and queried across all sources to remove cross-shard near-duplicates (Jaccard ≥ 0.80).

---

## Stage F — Train / Val / Test Split (two-pass, stratified per source)

A **two-pass streaming** strategy is used to avoid loading all docs into memory:
- **Pass 1:** Count documents per source
- **Pass 2:** Assign each document to train/val/test using a deterministically seeded `random.sample` on the index range (O(k) memory, not O(n))

Sources with fewer than 50 documents are assigned entirely to train.

| Split | Fraction | Format |
|-------|----------|--------|
| `train.jsonl.gz` | 98% | gzip-compressed JSONL |
| `val.jsonl.gz` | 1% | gzip-compressed JSONL |
| `test.jsonl.gz` | 1% | gzip-compressed JSONL |

---

## Results

### Hindi (`hindi-cleaning-final1.ipynb`)

**Sources:** 34 chunks across 6 sources (5 manual Wikimedia + IndicMonoDoc public)

| Stage | Public Words | Manual Words | Total Words | Manual % |
|-------|-------------|--------------|-------------|----------|
| Raw | 597,860,859 | 121,654,245 | 719,515,104 | 16.91% |
| After Near-Dedup (D+E) | 539,175,742 | 116,190,780 | 655,366,522 | 17.73% |

**Final split (docs):**

| Source | Post-clean | Train | Val | Test |
|--------|-----------|-------|-----|------|
| hi_wikibooks | 2,729 | 2,675 | 27 | 27 |
| hi_wikipedia | 167,929 | 164,571 | 1,679 | 1,679 |
| hi_wikiquote | 1,531 | 1,501 | 15 | 15 |
| hi_wikisource | 164,270 | 160,984 | 1,643 | 1,643 |
| hi_wiktionary | 154,074 | 150,992 | 1,541 | 1,541 |
| indicmonodoc | 22,515,162 | 22,064,858 | 225,152 | 225,152 |
| **Total** | **23,005,695** | **22,545,581** | **230,057** | **230,057** |

**Final word counts:** Train = 642.2M | Val = 6.6M | Test = 6.6M  
**Cross-shard near-dedup removed:** 39,453 documents

---

### Nepali (`nepali-cleaning-final.ipynb`)

**Sources:** 70 chunks across 16 sources (13 manual + IndicCorp v2 + FineWeb2)

| Stage | Public Words | Manual Words | Total Words | Manual % |
|-------|-------------|--------------|-------------|----------|
| Raw | 625,000,309 | 77,963,997 | 702,964,306 | 11.09% |
| After Near-Dedup (D+E) | 616,704,626 | 71,118,417 | 687,823,043 | 10.34% |

**Final split (docs):**

| Source | Post-clean | Train | Val | Test |
|--------|-----------|-------|-----|------|
| 16news | 14,232 | 13,948 | 142 | 142 |
| wikibooks | 223 | 219 | 2 | 2 |
| wikipedia | 35,713 | 34,999 | 357 | 357 |
| wiktionary | 15,453 | 15,143 | 155 | 155 |
| ekantipur_business | 7,017 | 6,877 | 70 | 70 |
| ekantipur_entertainment | 1,339 | 1,313 | 13 | 13 |
| ekantipur_feature | 329 | 323 | 3 | 3 |
| ekantipur_interview | 407 | 399 | 4 | 4 |
| ekantipur_politics | 4,896 | 4,798 | 49 | 49 |
| ekantipur_sports | 7,314 | 7,168 | 73 | 73 |
| ekantipur_technology | 329 | 323 | 3 | 3 |
| ekantipur_world | 2,863 | 2,805 | 29 | 29 |
| incremental_crawler_data | 126,302 | 123,776 | 1,263 | 1,263 |
| ia_books | 9 | 9 | 0 | 0 |
| nepali_fineweb2 | 360,627 | 353,415 | 3,606 | 3,606 |
| nepali_indiccorp_v2 | 14,340,216 | 14,053,412 | 143,402 | 143,402 |
| **Total** | **14,917,269** | **14,618,927** | **149,171** | **149,171** |

**Final word counts:** Train = 674.1M | Val = 6.9M | Test = 6.8M  
