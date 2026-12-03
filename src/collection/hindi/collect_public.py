import os
import json
import gzip
import requests
import datetime
import csv
from huggingface_hub import hf_hub_url

def update_csv(source_id, source_name, method, docs, chars, words, size, status, csv_path):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    rows = []
    headers = ['source_id', 'source_name', 'manual_or_public', 'source_url', 'license', 'collection_method', 'collection_date', 'documents', 'characters', 'whitespace_words', 'bytes', 'status']
    
    if os.path.exists(csv_path):
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r['source_id'] != source_id:
                    rows.append(r)
                    
    today = datetime.datetime.now().strftime('%Y-%m-%d')
    new_row = {
        'source_id': source_id,
        'source_name': source_name,
        'manual_or_public': 'public',
        'source_url': 'https://huggingface.co/datasets/cfilt/IITB-IndicMonoDoc',
        'license': 'Unknown/Research',
        'collection_method': method,
        'collection_date': today,
        'documents': docs,
        'characters': chars,
        'whitespace_words': words,
        'bytes': size,
        'status': status
    }
    rows.append(new_row)
    
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

def load_progress(progress_file):
    if os.path.exists(progress_file):
        with open(progress_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {
        "documents": 0, "characters": 0, "whitespace_words": 0, "bytes": 0,
        "current_shard_idx": 0, "chunks": 0, "status": "collecting"
    }

def save_progress(progress_file, stats):
    with open(progress_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)

def collect_indicmonodoc_hindi():
    repo_id = "cfilt/IITB-IndicMonoDoc"
    source_id = "hi_indicmonodoc"
    out_dir = "data/hindi/raw/public/indicmonodoc"
    csv_path = "metadata/statistics/hindi/public_collection.csv"
    os.makedirs(out_dir, exist_ok=True)
    
    progress_file = os.path.join(out_dir, f"{source_id}_progress.json")
    stats = load_progress(progress_file)
    
    if stats["status"] == "completed":
        print("IndicMonoDoc Hindi already completed.")
        return stats
        
    TARGET_WORDS = 600_000_000
    WORDS_PER_CHUNK = 25_000_000
    
    current_chunk_idx = stats["chunks"]
    current_shard_idx = stats.get("current_shard_idx", 0)
    
    # HF shards are 0 to 73
    shards = [f"hi/shard-{i}.txt" for i in range(74)]
    
    chunk_path = os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz")
    tmp_chunk_path = chunk_path + ".tmp"
    
    # We don't have partial chunk resume logic here, so if a .tmp exists, it's discarded 
    # and we restart from the beginning of current_shard_idx (this is a simplification).
    # Since each shard is ~30M words, it's ok.
    if os.path.exists(tmp_chunk_path):
        os.remove(tmp_chunk_path)
        
    chunk_file = gzip.open(tmp_chunk_path, 'wt', encoding='utf-8')
    current_chunk_words = 0
    
    completed = False
    
    for s_idx in range(current_shard_idx, len(shards)):
        shard = shards[s_idx]
        url = hf_hub_url(repo_id, shard, repo_type="dataset")
        print(f"Streaming {shard}...")
        
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line: continue
                
                text = line.strip()
                words = len(text.split())
                
                if words == 0: continue
                
                doc = {
                    "text": text,
                    "meta": {
                        "source": source_id,
                        "shard": shard
                    }
                }
                
                chunk_file.write(json.dumps(doc, ensure_ascii=False) + "\n")
                
                stats["documents"] += 1
                stats["characters"] += len(text)
                stats["whitespace_words"] += words
                stats["bytes"] += len(text.encode('utf-8'))
                
                current_chunk_words += words
                
                if current_chunk_words >= WORDS_PER_CHUNK:
                    chunk_file.close()
                    os.replace(tmp_chunk_path, chunk_path)
                    
                    stats["chunks"] += 1
                    current_chunk_idx = stats["chunks"]
                    chunk_path = os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz")
                    tmp_chunk_path = chunk_path + ".tmp"
                    chunk_file = gzip.open(tmp_chunk_path, 'wt', encoding='utf-8')
                    current_chunk_words = 0
                    
                    stats["current_shard_idx"] = s_idx
                    save_progress(progress_file, stats)
                    update_csv(source_id, "IndicMonoDoc Hindi", "hf_stream", stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], "collecting", csv_path)
                
                if stats["whitespace_words"] >= TARGET_WORDS:
                    completed = True
                    break
                    
        if completed:
            break
            
        # Update progress after each shard
        stats["current_shard_idx"] = s_idx + 1
        save_progress(progress_file, stats)
        
    chunk_file.close()
    if current_chunk_words > 0:
        os.replace(tmp_chunk_path, chunk_path)
        stats["chunks"] += 1
    elif os.path.exists(tmp_chunk_path):
        os.remove(tmp_chunk_path)
        
    stats["status"] = "completed"
    save_progress(progress_file, stats)
    update_csv(source_id, "IndicMonoDoc Hindi", "hf_stream", stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], "completed", csv_path)
    
    print("\nFINAL REPORT - PUBLIC DATA (IndicMonoDoc Hindi)")
    print(f"Target: {TARGET_WORDS} whitespace words")
    print(f"Collected: {stats['whitespace_words']} whitespace words")
    print(f"Documents: {stats['documents']}")
    print(f"Characters: {stats['characters']}")
    print(f"Disk size (raw bytes): {stats['bytes']}")
    print(f"Chunks: {stats['chunks']}")

if __name__ == "__main__":
    collect_indicmonodoc_hindi()
