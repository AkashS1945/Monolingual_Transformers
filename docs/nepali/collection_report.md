# Nepali Phase 1: Data Collection Report

## 1. PUBLIC COLLECTION
- **IndicCorp v2**: 500,000,017 whitespace words (~500M words) | 14,797,886 documents (~14.8M docs)
- **FineWeb2**: 125,000,292 whitespace words (~125M words) | 360,734 documents (~0.36M docs)
- **Total Public Words**: 625,000,309 (~625M words)
- **Total Public Documents**: 15,158,620 (~15.2M docs)

## 2. MANUAL COLLECTION
- **Nepali Wikipedia**: 7,676,248 whitespace words (~7.7M words) | 42,447 documents (~0.04M docs)
- **16 Nepali News Corpus**: 4,456,308 whitespace words (~4.5M words) | 14,268 documents (~0.01M docs)
- **Nepali Wiktionary**: 1,449,531 whitespace words (~1.4M words) | 15,744 documents (~0.02M docs)
- **Nepali Wikibooks**: 499,905 whitespace words (~0.5M words) | 242 documents (~0.0002M docs)
- **eKantipur Business**: 1,199,199 whitespace words (~1.2M words) | 7,032 documents (~0.01M docs)
- **eKantipur Entertainment**: 208,253 whitespace words (~0.2M words) | 1,339 documents (~0.00M docs)
- **eKantipur Feature**: 78,169 whitespace words (~0.1M words) | 329 documents (~0.00M docs)
- **eKantipur Interview**: 78,989 whitespace words (~0.1M words) | 407 documents (~0.00M docs)
- **eKantipur Politics**: 776,361 whitespace words (~0.8M words) | 4,899 documents (~0.00M docs)
- **eKantipur Sports**: 1,124,830 whitespace words (~1.1M words) | 7,321 documents (~0.01M docs)
- **eKantipur Technology**: 58,484 whitespace words (~0.1M words) | 329 documents (~0.00M docs)
- **eKantipur World**: 455,702 whitespace words (~0.5M words) | 2,863 documents (~0.00M docs)
- **Incremental Crawler Data**: 59,698,621 whitespace words (~59.7M words) | 144,369 documents (~0.14M docs)
- **Total Manual Words**: 77,760,600 (~77.8M words)
- **Total Manual Documents**: 241,589 (~0.24M docs)

*(Note: Other sources like Internet Archive Nepali Books, Bhagwat Mahapuran, Skanda Purana, etc., were skipped or empty).*

## 3. TOTAL NEPALI CORPUS
- **Public words**: 625,000,309 (~625M words)
- **Manual words**: 77,760,600 (~77.8M words)
- **Total raw words**: 702,760,909 (~702.8M words)
- **Manual percentage by words**: ~11.1% 
*(Note: With the addition of incremental crawler data, the manual proportion has successfully exceeded the 10% ideal range).*

## 4. FILES CREATED
- `metadata/statistics/nepali/public_collection.csv`
- `metadata/statistics/nepali/manual_collection.csv`
- `data/nepali/raw/public/nepali_indiccorp_v2/chunk_*.jsonl.gz`
- `data/nepali/raw/public/nepali_fineweb2/chunk_*.jsonl.gz`
- `data/nepali/raw/manual/*/chunk_0000.jsonl.gz`
