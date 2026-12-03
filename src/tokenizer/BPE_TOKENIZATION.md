# Tokenizer Training & Methodology

---

## 1. What We Did
We trained custom **Byte-Pair Encoding (BPE)** tokenizers from scratch for both the Hindi and Nepali corpora. Because the final datasets are extremely large, the training was done using a **streaming iterator** approach. This allowed the tokenizer to train on the data chunk-by-chunk without loading the entire dataset into RAM, which would cause an Out-Of-Memory crash.

We performed a **Grid Search** over three vocabulary sizes to find the optimal balance between token compression and vocabulary efficiency:
- 5,000 tokens
- 8,000 tokens
- 10,000 tokens

The models were evaluated on the held-out `val.jsonl.gz` dataset to measure metrics like **Fertility**, **Characters per Token**, and **Unknown (UNK) Rate**.

---

## 2. Pre-Tokenizer Data Cleaning (Regex Filtering)

Even though our documents were cleaned in the main pipeline, we applied a strict, character-level Regex filter right before feeding the text into the tokenizer:
```python
_NOISE = re.compile(r'[^\u0900-\u097F\x20-\x7E\s]')
```
**Why do this?** 
The main data pipeline works at the *document level* (dropping documents that are >40% noise). However, a perfectly clean 500-word Hindi news article might still contain a random emoji or a stray Korean character in a username. If we feed that to the tokenizer, it has to account for those characters. By stripping out emojis, CJK (Chinese/Japanese/Korean) characters, and other foreign scripts at the *character level*, we guarantee that our tokenizer's vocabulary is strictly limited to Devanagari and basic English/Punctuation. I also learned that this was standard industry practice.

---

## 3. Key Hyperparameters Explained

### `limit_alphabet = 1000`
BPE begins by creating a base vocabulary of all individual characters present in the dataset. A large web corpus contains many outliers: Russian Cyrillic, Arabic, corrupted mojibake, etc. 
- **The Justification:** The essential Devanagari block (~128 chars), basic English/Latin block (~128 chars), and standard punctuation/numbers take up roughly 350-400 slots. 
- By capping the initial alphabet at exactly `1000`, we provide enough buffer space for valid common symbols (like the Rupee symbol `₹` or standard math signs), while aggressively blocking thousands of rare, isolated junk characters. Any character outside the top 1000 most frequent characters is automatically mapped to `<unk>`. This prevents our small vocabulary from being wasted on rare, foreign characters.

### `min_frequency = 2`
This parameter drops any character sequence that appears fewer than 2 times in the entire corpus.
- **The Justification:** In a web-scraped corpus, there will always be completely random, one-off typos (e.g., `"aksdjfhg"`). If a sequence appears exactly once in the entire corpus, it is mathematically useless to give it a dedicated slot in the tokenizer. This forces the tokenizer to only spend precious vocabulary slots on subwords that are actually repeated and useful for compression.

---

## 4. Results (BPE Grid Search)

### Hindi BPE Results
*Data source: `hindi-bpe-training.ipynb`*

| Config | Vocab Size | Chars/Token | Fertility (Tokens/Word) | UNK % | Training Time |
|--------|------------|-------------|-------------------------|-------|---------------|
| BPE-5000 | 5,000 | 3.453 | 1.474 | 0.000000% | ~12.8 mins |
| BPE-8000 | 8,000 | 3.698 | 1.376 | 0.000000% | ~11.5 mins |
| **BPE-10000** | **10,000** | **3.803** | **1.338** | **0.000000%** | **~11.6 mins** |

**Conclusion (Hindi):** `BPE-10000` is the best configuration. It provides the highest compression (3.8 characters per token) and the best fertility (1.338 tokens per word). The UNK rate is 0.0% due to our strict regex cleaning and sufficient alphabet buffer and split of data.

**Tokenization Examples:**
```text
Sample: विषय-सूची /मौद्रिक नीति और मुद्रास्फीति/

BPE-5000:  ['विषय', '-', 'सूची', '/', 'मौ', 'द्र', 'िक', 'नीति', 'और', 'मुद्रा', 'स्', 'फी', 'ति', '/']
BPE-8000:  ['विषय', '-', 'सूची', '/', 'मौ', 'द्र', 'िक', 'नीति', 'और', 'मुद्रा', 'स्', 'फी', 'ति', '/']
BPE-10000: ['विषय', '-', 'सूची', '/', 'मौ', 'द्र', 'िक', 'नीति', 'और', 'मुद्रा', 'स्', 'फी', 'ति', '/']
```

### Nepali BPE Results
*Data source: `nepali-bpe-training.ipynb`*

| Config | Vocab Size | Chars/Token | Fertility (Tokens/Word) | UNK % | Training Time |
|--------|------------|-------------|-------------------------|-------|---------------|
| BPE-5000 | 5,000 | 3.330 | 1.522 | 0.000000% | ~14.9 mins |
| BPE-8000 | 8,000 | 3.602 | 1.414 | 0.000000% | ~12.8 mins |
| **BPE-10000** | **10,000** | **3.719** | **1.361** | **0.000000%** | **~13.3 mins** |

**Conclusion (Nepali):** `BPE-10000` is the best configuration. Despite Nepali being a low-resource language, we still achieve 3.7 characters per token and fertility of 1.361. This indicates that the tokenizer effectively compresses the Nepali script (which has a smaller character set compared to Hindi) without generating unknown tokens. The 0.0% UNK rate again validates our aggressive pre-cleaning strategy and data splits.

**Tokenization Examples (Notice how the words merge at higher vocab sizes):**
```text
Sample: फेन्टा द कोका-कोला कम्पनीबाट निर्मित एक तरल पेय पदार्थ हो ।

BPE-5000:  ['फे', 'न्टा', 'द', 'को', 'का', '-', 'को', 'ला', 'कम्पनी', 'बाट', 'निर्', 'मित', 'एक', 'तर', 'ल', 'पे', 'य', 'पदार्थ', 'हो', '।']
BPE-8000:  ['फे', 'न्टा', 'द', 'को', 'का', '-', 'को', 'ला', 'कम्पनी', 'बाट', 'निर्मित', 'एक', 'तरल', 'पे', 'य', 'पदार्थ', 'हो', '।']
BPE-10000: ['फे', 'न्टा', 'द', 'को', 'का', '-', 'को', 'ला', 'कम्पनी', 'बाट', 'निर्मित', 'एक', 'तरल', 'पेय', 'पदार्थ', 'हो', '।']
```
