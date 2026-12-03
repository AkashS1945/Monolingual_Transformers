import os
import json
import gzip
import csv

def scan_jsonl_gz(file_path):
    docs = 0
    chars = 0
    words = 0
    bytes_count = 0
    if not os.path.exists(file_path): return 0, 0, 0, 0
    with gzip.open(file_path, 'rt', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            try:
                data = json.loads(line)
                text = data.get("text", "")
                docs += 1
                chars += len(text)
                words += len(text.split())
                bytes_count += len(text.encode('utf-8'))
            except:
                pass
    return docs, chars, words, bytes_count

def generate_report():
    public_dir = "data/hindi/raw/public/indicmonodoc"
    manual_dir = "data/hindi/raw/manual"
    
    pub_docs, pub_chars, pub_words, pub_bytes = 0, 0, 0, 0
    if os.path.exists(public_dir):
        for f in os.listdir(public_dir):
            if f.endswith('.jsonl.gz') or f.endswith('.tmp'):
                path = os.path.join(public_dir, f)
                d, c, w, b = scan_jsonl_gz(path)
                pub_docs += d
                pub_chars += c
                pub_words += w
                pub_bytes += b
                
    man_docs, man_chars, man_words, man_bytes = 0, 0, 0, 0
    if os.path.exists(manual_dir):
        for source in os.listdir(manual_dir):
            s_dir = os.path.join(manual_dir, source)
            if os.path.isdir(s_dir):
                for f in os.listdir(s_dir):
                    if f.endswith('.jsonl.gz') or f.endswith('.tmp'):
                        path = os.path.join(s_dir, f)
                        d, c, w, b = scan_jsonl_gz(path)
                        man_docs += d
                        man_chars += c
                        man_words += w
                        man_bytes += b
                        
    tot_words = pub_words + man_words
    tot_bytes = pub_bytes + man_bytes
    
    report = f"""
# Hindi Phase 1: Data Collection Report

## PUBLIC
- Documents: {pub_docs}
- Characters: {pub_chars}
- Whitespace words: {pub_words}
- Bytes: {pub_bytes}
- Sources: IndicMonoDoc Hindi (hi)

## MANUAL
- Documents: {man_docs}
- Characters: {man_chars}
- Whitespace words: {man_words}
- Bytes: {man_bytes}
- Sources: Hindi Wikipedia, Wikisource, Wikibooks, Wikiquote, Wiktionary (partial)

## TOTAL
- Public words: {pub_words}
- Manual words: {man_words}
- Total words: {tot_words}
- Manual percentage by words: {man_words/tot_words*100:.2f}% if tot_words > 0 else 0%
- Disk usage: {tot_bytes / (1024*1024):.2f} MB
    """
    
    os.makedirs("reports/hindi", exist_ok=True)
    with open("reports/hindi/collection_report.md", "w", encoding="utf-8") as f:
        f.write(report)
        
    print(report)

if __name__ == "__main__":
    generate_report()
