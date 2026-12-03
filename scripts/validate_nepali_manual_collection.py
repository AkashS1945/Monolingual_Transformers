import os
import json
import gzip
import csv
import glob

def validate_source(source_id, out_dir):
    progress_file = os.path.join(out_dir, f"{source_id}_progress.json")
    if not os.path.exists(progress_file):
        print(f"[{source_id}] ERROR: Progress file {progress_file} not found.")
        return False
        
    with open(progress_file, 'r') as f:
        stats = json.load(f)
        
    expected_docs = stats.get("documents", 0)
    expected_words = stats.get("whitespace_words", 0)
    expected_bytes = stats.get("bytes", 0)
    expected_chars = stats.get("characters", 0)
    expected_chunks = stats.get("chunks", 0)
    
    actual_docs = 0
    actual_words = 0
    actual_bytes = 0
    actual_chars = 0
    actual_chunks = 0
    
    tmp_files = glob.glob(os.path.join(out_dir, "*.tmp"))
    if tmp_files:
        print(f"[{source_id}] Warning: Found incomplete .tmp files. They will not be counted: {tmp_files}")
    
    for i in range(expected_chunks):
        chunk_path = os.path.join(out_dir, f"chunk_{i:04d}.jsonl.gz")
        if not os.path.exists(chunk_path):
            print(f"[{source_id}] ERROR: Expected chunk {chunk_path} is missing.")
            return False
            
        actual_chunks += 1
        
        try:
            with gzip.open(chunk_path, 'rt', encoding='utf-8') as f:
                for line in f:
                    doc = json.loads(line)
                    text = doc.get("text", "")
                    actual_docs += 1
                    actual_chars += len(text)
                    words = len(text.split())
                    actual_words += words
                    actual_bytes += len(text.encode('utf-8'))
        except Exception as e:
            print(f"[{source_id}] ERROR: Failed to parse {chunk_path}. Exception: {e}")
            return False
            
    if actual_docs != expected_docs or actual_words != expected_words or actual_bytes != expected_bytes or actual_chars != expected_chars:
        print(f"[{source_id}] ERROR: Data discrepancy found!")
        print(f"Docs: actual={actual_docs}, expected={expected_docs}")
        print(f"Chars: actual={actual_chars}, expected={expected_chars}")
        print(f"Words: actual={actual_words}, expected={expected_words}")
        print(f"Bytes: actual={actual_bytes}, expected={expected_bytes}")
        return False
        
    print(f"[{source_id}] OK: Progress file perfectly matches actual chunk contents ({actual_docs} docs across {actual_chunks} chunks).")
    
    csv_path = 'metadata/statistics/nepali/manual_collection.csv'
    if not os.path.exists(csv_path):
        print(f"[{source_id}] ERROR: CSV ledger {csv_path} not found.")
        return False
        
    csv_matched = False
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['source_id'] == source_id:
                if int(row['documents']) != expected_docs:
                    print(f"[{source_id}] ERROR: CSV ledger does not match progress file. CSV: docs={row['documents']}. Progress: docs={expected_docs}")
                    return False
                csv_matched = True
                
    if not csv_matched:
        print(f"[{source_id}] ERROR: Source not found in CSV ledger.")
        return False
        
    print(f"[{source_id}] OK: CSV ledger matches progress file and chunks.")
    return True

if __name__ == "__main__":
    print("Validating Nepali Manual Collection...")
    sources = [
        ('nepali_wikipedia', 'data/nepali/raw/manual/wikipedia'),
        ('nepali_wiktionary', 'data/nepali/raw/manual/wiktionary'),
        ('nepali_wikibooks', 'data/nepali/raw/manual/wikibooks'),
        ('16news', 'data/nepali/raw/manual/16news'),
        ('ekantipur_business', 'data/nepali/raw/manual/ekantipur_business'),
        ('ekantipur_sports', 'data/nepali/raw/manual/ekantipur_sports'),
        ('ekantipur_politics', 'data/nepali/raw/manual/ekantipur_politics'),
        ('ekantipur_world', 'data/nepali/raw/manual/ekantipur_world'),
        ('ekantipur_entertainment', 'data/nepali/raw/manual/ekantipur_entertainment'),
        ('ekantipur_interview', 'data/nepali/raw/manual/ekantipur_interview'),
        ('ekantipur_feature', 'data/nepali/raw/manual/ekantipur_feature'),
        ('incremental_crawl', 'data/nepali/raw/manual/incremental_crawler_data')
    ]
    
    all_valid = True
    for sid, sdir in sources:
        if not validate_source(sid, sdir):
            all_valid = False
            
    if all_valid:
        print("SUCCESS: All sources are valid and perfectly match the ledger.")
    else:
        print("FAILURE: Discrepancies found in one or more sources.")
        exit(1)
