import csv

def generate_report():
    csv_path = 'metadata/statistics/nepali/manual_collection.csv'
    report_path = 'reports/nepali_manual/manual_collection_report.md'
    
    total_tokens = 0
    total_docs = 0
    total_bytes = 0
    
    rows = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            docs = int(row['documents'])
            
            size = int(row['bytes'])
            
            total_docs += docs
            
            total_bytes += size
            
            rows.append(row)
            
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Nepali Manual Collection Final Report\n\n")
        f.write("## Collected Sources Summary\n\n")
        f.write("| Source | Documents | Words | Size | Status |\n")
        f.write("|--------|------------|-------|------|--------|\n")
        
        for r in rows:
            size_mb = f"{int(r['bytes']) / 1024 / 1024:.2f} MB" if int(r['bytes']) > 0 else "0 MB"
            f.write(f"| {r['source_name']} | {r['documents']} | {r['whitespace_words']} | {size_mb} | {r['status']} |\n")
            
        f.write("\n## Overall Metrics\n\n")
        f.write(f"**TOTAL DOCUMENTS**: {total_docs}\n")
        f.write(f"**TOTAL DISK USAGE**: {total_bytes / 1024 / 1024:.2f} MB\n\n")
        f.write("> **Note**: Raw collection tracks whitespace-separated word counts. Actual tokenizer token counts will be computed later after the project tokenizer is trained.\n\n")
        
        f.write("## FAILED / EMPTY SOURCES\n")
        for r in rows:
            if int(r['documents']) == 0:
                f.write(f"- {r['source_name']} (Reason: {r['collection_method']})\n")
                
        f.write("\n## DUPLICATE SOURCE WARNINGS\n")
        f.write("- **16 Nepali News Corpus**: May contain overlap with future comprehensive news scraping.\n")
        f.write("- **Wiktionary/Wikibooks**: May share terminology data with standard Wikipedia.\n")
        
        f.write("\n## FILES CREATED\n")
        f.write("- `metadata/statistics/nepali/manual_collection.csv`\n")
        f.write("- `data/nepali/raw/manual/wikipedia/chunk_0000.jsonl.gz`\n")
        f.write("- `data/nepali/raw/manual/16news/chunk_0000.jsonl.gz`\n")
        f.write("- `data/nepali/raw/manual/wiktionary/chunk_0000.jsonl.gz`\n")
        f.write("- `data/nepali/raw/manual/wikibooks/chunk_0000.jsonl.gz`\n")

if __name__ == "__main__":
    generate_report()
    print("Report generated successfully.")
