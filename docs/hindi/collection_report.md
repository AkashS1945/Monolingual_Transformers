# Hindi Phase 1: Data Collection Report

## 1. PUBLIC COLLECTION
- **IndicMonoDoc Hindi (hi)**: 600,000,013 whitespace words (~600.0M words) | 31,525,490 documents (~31.5M docs)
- **Total Public Words**: 600,000,013 (~600.0M words)
- **Total Public Documents**: 31,525,490 (~31.5M docs)
- **Characters**: 7,486,578,930 (~7.49B chars)
- **Bytes**: 14,278,834,786 (~14.28 GB)

## 2. MANUAL COLLECTION
- **Hindi Wikipedia**: 56,611,591 whitespace words (~56.6M words) | 245,326 documents (~0.25M docs)
- **Hindi Wikisource**: 53,411,679 whitespace words (~53.4M words) | 166,739 documents (~0.17M docs)
- **Hindi Wikibooks**: 3,326,331 whitespace words (~3.33M words) | 2,931 documents (~0.003M docs)
- **Hindi Wikiquote**: 1,340,406 whitespace words (~1.34M words) | 1,800 documents (~0.002M docs)
- **Hindi Wiktionary**: 6,964,238 whitespace words (~6.96M words) | 197,360 documents (~0.20M docs)
- **Total Manual Words**: 121,654,245 (~121.7M words)
- **Total Manual Documents**: 614,156 (~0.61M docs)
- **Bytes**: 1,668,063,026 (~1.67 GB)

## 3. TOTAL HINDI CORPUS (Phase 1 Complete)
- **Public words**: 600,000,013 (~600.0M words)
- **Manual words**: 121,654,245 (~121.7M words)
- **Total words**: 721,654,258 (~721.7M words)
- **Disk usage**: ~15.95 GB uncompressed raw JSONL

## 4. FILES CREATED
- `metadata/statistics/hindi/public_collection.csv`
- `metadata/statistics/hindi/manual_collection.csv`
- `data/hindi/raw/public/indicmonodoc/chunk_*.jsonl.gz`
- `data/hindi/raw/manual/*/chunk_*.jsonl.gz`