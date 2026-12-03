# Data Collection Scripts

This directory contains all the scripts used to download, scrape, and format the raw text data for the 25M-parameter Hindi and Nepali language models.

## 1. Hindi Collection (`hindi/`)

- **`collect_public.py`**: Streams and downloads the massive public IndicMonoDoc Hindi dataset from HuggingFace, chunks it, and applies `.gz` compression.
- **`scrape_manual.py`**: Downloads and parses raw XML Wikipedia dumps (Wikipedia, Wikibooks, Wikiquote, Wiktionary, Wikisource) to extract clean Hindi manual text.

## 2. Nepali Collection (`nepali/`)

- **`collect_public.py`**: Downloads public, high-resource Nepali datasets (such as IndicCorp V2 and FineWeb2) from HuggingFace.
- **`scrape_manual_phase1.py`**: Parses the baseline manual Nepali sources, extracting clean text from XML Wikipedia dumps and GitHub cloned corpora (like the 16 Nepali News Corpus).
- **`scrape_manual_phase2.py`**: Supplementary manual collection logic for extended data gathering.
- **`scrape_ekantipur.py`**: A custom, asynchronous BeautifulSoup scraper built specifically to bypass throttling on `ekantipur.com`. It scrapes articles across multiple categories (Business, Sports, Politics) and saves them with metadata tracking.
- **`scrape_archive.py`**: Explored and parsed miscellaneous and historical Nepali text archives.

### `nepali/scrapers/` (Custom Tools)
This sub-folder holds the heavy-duty web crawling infrastructure for Nepali manual data:
- **`incremental_crawler.py`**: A recursive spider seeded with top Nepali news portals. It traverses links to automatically discover and extract new Nepali articles.
- **`scrape_news_portal.py`, `scrape_law_commission.py`, etc.**: Specialized parsers designed to navigate the DOM layout of specific high-value Nepali websites.
- **`common_utils.py`**: Contains shared scraping logic (like automatic retries, timeouts, and `requests` session headers) to prevent our scrapers from being IP-banned.
