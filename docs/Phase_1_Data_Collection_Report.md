# Phase 1: Data Collection Report

The data collection phase for building a 25M-parameter multilingual language model in Hindi and Nepali is as follows: In accordance to the project requirements, we collected large-scale public datasets and supplemented them with curated manual collections. 


## 1. Overall Corpus Statistics

| Language | Total Documents | Public Words | Manual Words | Total Whitespace Words | % Manual |
|----------|-----------------|--------------|--------------|------------------------|----------|
| **Hindi** | 32,139,646 (~32.14 M) | 600,000,013 (~600.00 M) | 121,654,245 (~121.65 M) | **721,654,258 (~721.65 M)** | **16.8%** |
| **Nepali** | 15,400,209 (~15.40 M) | 625,000,309 (~625.00 M) | 77,760,600 (~77.76 M) | **702,760,909 (~702.76 M)** | **11.1%** |

---

## 2. Hindi Collection Details

The Hindi corpus relies on IndicMonoDoc dataset for public data and supplements it with Wikimedia dumps for high-quality manual data.

### 2.1 Public Sources (High Resource)

| Source | Documents | Whitespace Words | Collection Script | Resource Link |
|--------|-----------|------------------|-------------------|---------------|
| **IndicMonoDoc (hi)** | 31,525,490 (~31.53 M) | 600,000,013 (~600.00 M) | `src/collection/collect_indicmonodoc_parallel.py` | [AI4Bharat IndicMonoDoc](https://huggingface.co/datasets/ai4bharat/IndicMonoDoc) |
| *Public Subtotal* | *31,525,490 (~31.53 M)* | *600,000,013 (~600.00 M)* | | |

### 2.2 Manual Sources (Scraped / Extracted)

| Source | Documents | Whitespace Words | Collection Script | Resource Link |
|--------|-----------|------------------|-------------------|---------------|
| **Hindi Wikipedia** | 245,326 (~0.25 M) | 56,611,591 (~56.61 M) | `src/collection/collect_hindi_manual.py` | [hi.wikipedia.org](https://dumps.wikimedia.org) |
| **Hindi Wikisource** | 166,739 (~0.17 M) | 53,411,679 (~53.41 M) | `src/collection/collect_hindi_manual.py` | [hi.wikisource.org](https://dumps.wikimedia.org) |
| **Hindi Wiktionary** | 197,360 (~0.20 M) | 6,964,238 (~6.96 M) | `src/collection/collect_hindi_manual.py` | [hi.wiktionary.org](https://dumps.wikimedia.org) |
| **Hindi Wikibooks** | 2,931 (~0.003 M) | 3,326,331 (~3.33 M) | `src/collection/collect_hindi_manual.py` | [hi.wikibooks.org](https://dumps.wikimedia.org) |
| **Hindi Wikiquote** | 1,800 (~0.002 M) | 1,340,406 (~1.34 M) | `src/collection/collect_hindi_manual.py` | [hi.wikiquote.org](https://dumps.wikimedia.org) |
| *Manual Subtotal* | *614,156 (~0.61 M)* | *121,654,245 (~121.65 M)* | | |

---

## 3. Nepali Collection Details

Nepali is a low-resource language. We combined IndicCorp v2 and FineWeb2 for the public base, and wrote custom multi-threaded scrapers targeting Nepali news portals alongside Wikimedia extractions for the manual portion.

### 3.1 Public Sources (Low Resource)

| Source | Documents | Whitespace Words | Collection Script | Resource Link |
|--------|-----------|------------------|-------------------|---------------|
| **IndicCorp v2 (ne)** | 14,797,886 (~14.80 M) | 500,000,017 (~500.00 M) | `src/collection/collect_nepali_public.py` | [AI4Bharat IndicCorp](https://huggingface.co/datasets/ai4bharat/IndicCorp-v2) |
| **FineWeb2 (ne)** | 360,734 (~0.36 M) | 125,000,292 (~125.00 M) | `src/collection/collect_nepali_public.py` | [HuggingFace FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) |
| *Public Subtotal* | *15,158,620 (~15.16 M)* | *625,000,309 (~625.00 M)* | | |

### 3.2 Manual Sources (Scraped / Extracted)

| Source | Documents | Whitespace Words | Collection Script | Resource Link |
|--------|-----------|------------------|-------------------|---------------|
| **Nepali Wikipedia** | 42,447 (~0.04 M) | 7,676,248 (~7.68 M) | `src/collection/collect_nepali_manual.py` | [ne.wikipedia.org](https://dumps.wikimedia.org) |
| **Nepali Wiktionary** | 15,744 (~0.02 M) | 1,449,531 (~1.45 M) | `src/collection/collect_nepali_manual.py` | [ne.wiktionary.org](https://dumps.wikimedia.org) |
| **Nepali Wikibooks** | 242 (~0.0002 M) | 499,905 (~0.50 M) | `src/collection/collect_nepali_manual.py` | [ne.wikibooks.org](https://dumps.wikimedia.org) |
| **16 Nepali News Corpus** | 14,268 (~0.01 M) | 4,456,308 (~4.46 M) | `src/collection/collect_nepali_manual.py` | [OdiaNLP/16NepaliNews](https://github.com/oya163/16NepaliNews) |
| **eKantipur Business** | 7,032 (~0.01 M) | 1,199,199 (~1.20 M) | `src/collection/nepali_scrapers/scrape_news_portal.py` | [ekantipur.com/business](https://ekantipur.com/business) |
| **eKantipur Sports** | 7,321 (~0.01 M) | 1,124,830 (~1.12 M) | `src/collection/nepali_scrapers/scrape_news_portal.py` | [ekantipur.com/sports](https://ekantipur.com/sports) |
| **eKantipur Politics** | 4,899 (~0.005 M) | 776,361 (~0.78 M) | `src/collection/nepali_scrapers/scrape_news_portal.py` | [ekantipur.com/news](https://ekantipur.com/news) |
| **eKantipur World** | 2,863 (~0.003 M) | 455,702 (~0.46 M) | `src/collection/nepali_scrapers/scrape_news_portal.py` | [ekantipur.com/world](https://ekantipur.com/world) |
| **eKantipur Entertainment** | 1,339 (~0.001 M) | 208,253 (~0.21 M) | `src/collection/nepali_scrapers/scrape_news_portal.py` | [ekantipur.com/entertainment](https://ekantipur.com/entertainment) |
| **eKantipur Interview** | 407 (~0.0004 M) | 78,989 (~0.08 M) | `src/collection/nepali_scrapers/scrape_news_portal.py` | [ekantipur.com/opinion](https://ekantipur.com/opinion) |
| **eKantipur Feature/Tech** | 658 (~0.0007 M) | 136,653 (~0.14 M) | `src/collection/nepali_scrapers/scrape_news_portal.py` | [ekantipur.com](https://ekantipur.com/) |
| **Incremental Web Crawl** | 144,369 (~0.14 M) | 59,698,621 (~59.70 M) | `incremental_crawler.py` | [setopati.com](https://setopati.com), [onlinekhabar.com](https://onlinekhabar.com), [ratopati.com](https://ratopati.com), [annapurnapost.com](https://annapurnapost.com) |
| *Manual Subtotal* | *241,589 (~0.24 M)* | *77,760,600 (~77.76 M)* | | |

---

## 4. Methodology & Output Files

### 4.1 Storage & Formats
All raw data were formatted as `JSONL` and chunked, then heavily compressed using `.gz` streams to prevent I/O disk space exhaustion as I was having less space in laptop. Total uncompressed text was over 30 GB (spanning both languages), while the compressed storage remained under 10 GB combined.

### 4.2 Output File Structure
The raw dataset is stored in the following directory structure alongside detailed `.csv` statistical breakdowns:
- `metadata/statistics/hindi/public_collection.csv`
- `metadata/statistics/hindi/manual_collection.csv`
- `metadata/statistics/nepali/public_collection.csv`
- `metadata/statistics/nepali/manual_collection.csv`
- `data/hindi/raw/public/indicmonodoc/chunk_*.jsonl.gz`
- `data/hindi/raw/manual/*/chunk_*.jsonl.gz`
- `data/nepali/raw/public/*/chunk_*.jsonl.gz`
- `data/nepali/raw/manual/*/chunk_*.jsonl.gz`

### 4.3 Web Scraping
For eKantipur and other news websites, we wrote custom Python scripts using BeautifulSoup to extract the text. To keep the data organized, we scraped articles category by category (like Business, Sports, and Politics). We also added automatic retries and error handling to our scripts so that the websites wouldn't block us for downloading too fast. 

For the general web crawler, we gave it a starting list of top Nepali news websites. It automatically followed links from page to page to discover and download new articles.

### 4.4 Validation
To ensure complete dataset reproducibility, we maintained data integrity by tracking metadata (Source URL, Source Category, Doc ID) directly inside every single extracted JSON object across both languages.
