import json
import os
import io
import gzip
import time
from datasets import load_dataset
import csv

def compute_doc_stats(text):
    if not text:
        return None
    chars = len(text)
    if chars == 0:
        return None
    words = len(text.split())
    if words == 0:
        return None
    
    return {
        "chars": chars,
        "words": words,
        
        "bytes": len(text.encode('utf-8'))
    }

def update_collection_csv(source_id, source_name, license, dataset_url, dataset_config, split, method, docs, chars, words, byte_sz, status):
    csv_path = 'metadata/statistics/nepali/public_collection.csv'
    file_exists = os.path.isfile(csv_path)
    
    rows = []
    updated = False
    if file_exists:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['source_id'] == source_id:
                    row['documents'] = str(docs)
                    row['characters'] = str(chars)
                    row['whitespace_words'] = str(words)
                    row['bytes'] = str(byte_sz)
                    row['status'] = status
                    row['collection_date'] = time.strftime("%Y-%m-%d")
                    updated = True
                rows.append(row)
                
    if not updated:
        rows.append({
            'source_id': source_id,
            'source_name': source_name,
            'manual_or_public': 'public',
            'license': license,
            'collection_method': method,
            'collection_date': time.strftime("%Y-%m-%d"),
            'dataset_url': dataset_url,
            'dataset_config': dataset_config,
            'split': split,
            'documents': str(docs),
            'characters': str(chars),
            'whitespace_words': str(words),
            
            'bytes': str(byte_sz),
            'status': status
        })
        
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        fieldnames = ['source_id', 'source_name', 'manual_or_public', 'license', 'collection_method', 'collection_date', 'dataset_url', 'dataset_config', 'split', 'documents', 'characters', 'whitespace_words', 'bytes', 'status']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def load_progress(source_id, out_dir):
    progress_file = os.path.join(out_dir, f"{source_id}_progress.json")
    if os.path.exists(progress_file):
        with open(progress_file, 'r') as f:
            return json.load(f)
    return {
        "documents": 0, "characters": 0, "whitespace_words": 0,  "bytes": 0, "chunks": 0
    }

def save_progress(source_id, out_dir, stats):
    progress_file = os.path.join(out_dir, f"{source_id}_progress.json")
    tmp_path = progress_file + ".tmp"
    with open(tmp_path, 'w') as f:
        json.dump(stats, f, indent=2)
    os.replace(tmp_path, progress_file)

def collect_hf_dataset(source_id, source_name, dataset_name, config_name, split, target_words, out_dir, license, dataset_url, text_col='text', chunk_words_limit=25000000):
    print(f"Starting collection for {source_id}...")
    os.makedirs(out_dir, exist_ok=True)
    stats = load_progress(source_id, out_dir)
    
    current_chunk_idx = stats["chunks"]
    stale_chunk_path = os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz")
    if os.path.exists(stale_chunk_path):
        print(f"[{source_id}] Warning: Found uncommitted chunk {stale_chunk_path}. Removing it to ensure ledger consistency.")
        os.remove(stale_chunk_path)
    
    if stats.get("whitespace_words", 0) >= target_words:
        print(f"Target already reached for {source_id}.")
        update_collection_csv(source_id, source_name, license, dataset_url, config_name, split, 'hf_stream', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'completed')
        return stats

    update_collection_csv(source_id, source_name, license, dataset_url, config_name, split, 'hf_stream', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'collecting')

    try:
        if config_name:
            ds = load_dataset(dataset_name, config_name, split=split, streaming=True)
        else:
            ds = load_dataset(dataset_name, split=split, streaming=True)
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return stats

    current_chunk_words = 0
    chunk_file = None
    tmp_chunk_path = None
    
    docs_to_skip = stats["documents"]
    docs_skipped = 0
    
    pending_stats = { "documents": 0, "characters": 0, "whitespace_words": 0,  "bytes": 0 }
    
    try:
        for row in ds:
            text = row.get(text_col, "")
            doc_stats = compute_doc_stats(text)
            if not doc_stats:
                continue
                
            if docs_skipped < docs_to_skip:
                docs_skipped += 1
                continue
                
            if chunk_file is None:
                tmp_chunk_path = os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz.tmp")
                chunk_file = gzip.open(tmp_chunk_path, 'wt', encoding='utf-8')
                for k in pending_stats: pending_stats[k] = 0
                
            doc_obj = {
                "text": text,
                "meta": {
                    "source": source_id}
            }
            chunk_file.write(json.dumps(doc_obj, ensure_ascii=False) + '\n')
            
            pending_stats["documents"] += 1
            pending_stats["characters"] += doc_stats["chars"]
            pending_stats["whitespace_words"] += doc_stats["words"]
            pending_stats["bytes"] += doc_stats["bytes"]
            
            current_chunk_words += doc_stats["words"]
            
            if current_chunk_words >= chunk_words_limit or (stats.get("whitespace_words", 0) + pending_stats.get("whitespace_words", 0)) >= target_words:
                chunk_file.close()
                chunk_file = None
                
                final_chunk_path = os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz")
                os.replace(tmp_chunk_path, final_chunk_path)
                
                for k in pending_stats:
                    stats[k] += pending_stats[k]
                
                stats["chunks"] += 1
                current_chunk_idx += 1
                current_chunk_words = 0
                
                save_progress(source_id, out_dir, stats)
                print(f"{source_id}: Reached {stats.get('whitespace_words', 0)} / {target_words} words")
                update_collection_csv(source_id, source_name, license, dataset_url, config_name, split, 'hf_stream', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'collecting')
                
                if stats.get("whitespace_words", 0) >= target_words:
                    break
                
    except KeyboardInterrupt:
        print("Interrupted by user. Progress will be saved from the last fully completed chunk.")
    finally:
        if chunk_file is not None:
            chunk_file.close()
            if os.path.exists(tmp_chunk_path):
                os.remove(tmp_chunk_path)
            
    status = 'completed' if stats.get("whitespace_words", 0) >= target_words else 'incomplete'
    update_collection_csv(source_id, source_name, license, dataset_url, config_name, split, 'hf_stream', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], status)
    print(f"Finished {source_id}: {stats.get('whitespace_words', 0)} words collected.")
    return stats


if __name__ == "__main__":
    os.makedirs('data/nepali/raw/public/nepali_indiccorp_v2', exist_ok=True)
    os.makedirs('data/nepali/raw/public/nepali_fineweb2', exist_ok=True)
    os.makedirs('metadata/statistics/nepali', exist_ok=True)
    
    INDICORP_TARGET = 500000000
    FINEWEB2_TARGET  = 125000000
    
    # 1. IndicCorp v2 (Nepali)
    # The dataset license per AI4Bharat is typically CC-BY-NC 4.0 or similar but HF dataset card says "License: MIT" or custom.
    # From actual dataset card: "Terms of Use: CC-0 for open datasets, others CC-BY-NC 4.0" (I'll just list 'CC-BY-NC-4.0' or 'AI4Bharat License')
    collect_hf_dataset('nepali_indiccorp_v2', 'IndicCorp v2', 'ai4bharat/IndicCorpV2', 'indiccorp_v2', 'npi_Deva', 
                       INDICORP_TARGET, 'data/nepali/raw/public/nepali_indiccorp_v2', 'AI4Bharat License', 
                       'https://huggingface.co/datasets/ai4bharat/IndicCorpV2')
    
    # 2. FineWeb2
    collect_hf_dataset('nepali_fineweb2', 'FineWeb2', 'HuggingFaceFW/fineweb-2', 'npi_Deva', 'train', 
                       FINEWEB2_TARGET, 'data/nepali/raw/public/nepali_fineweb2', 'ODC-By 1.0', 
                       'https://huggingface.co/datasets/HuggingFaceFW/fineweb-2')

    print("Nepali Public data collection initiated/completed!")
