import os
import json
import gzip
import time
import requests
import csv

def compute_doc_stats(text):
    if not text: return None
    chars = len(text)
    if chars == 0: return None
    words = len(text.split())
    if words == 0: return None
    
    return {
        "chars": chars,
        "words": words,
        
        "bytes": len(text.encode('utf-8'))
    }

def update_manual_collection_csv(source_id, source_name, license, method, docs, chars, words, byte_sz, status):
    csv_path = 'metadata/statistics/nepali/manual_collection.csv'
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
            'manual_or_public': 'manual',
            'license': license,
            'collection_method': method,
            'collection_date': time.strftime("%Y-%m-%d"),
            'documents': str(docs),
            'characters': str(chars),
            'whitespace_words': str(words),
            
            'bytes': str(byte_sz),
            'status': status
        })
        
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        fieldnames = ['source_id', 'source_name', 'manual_or_public', 'license', 'collection_method', 'collection_date', 'documents', 'characters', 'whitespace_words', 'bytes', 'status']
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

def collect_archive_org():
    out_dir = "data/nepali/raw/manual/pd_books"
    source_id = "nepali_archive_org"
    target_tokens = 150000000
    print(f"Starting collection for {source_id}...")
    os.makedirs(out_dir, exist_ok=True)
    
    stats = load_progress(source_id, out_dir)
    if stats.get("status") == "completed": return stats
    
    search_url = "https://archive.org/advancedsearch.php"
    params = {
        'q': 'mediatype:texts AND language:nepali',
        'fl[]': 'identifier,title',
        'rows': '1000',
        'page': '1',
        'output': 'json'
    }
    
    for _ in range(10):
        try:
            res = requests.get(search_url, params=params, timeout=30)
            if res.status_code == 200:
                data = res.json()
                docs = data.get("response", {}).get("docs", [])
                break
            print(f"Archive.org search returned {res.status_code}. Retrying...")
            time.sleep(5)
        except Exception as e:
            print(f"Archive.org search exception: {e}. Retrying...")
            time.sleep(5)
    else:
        print("Failed to fetch search results from Archive.org.")
        return
        
    print(f"Found {len(docs)} documents in search results.")
    
    current_chunk_idx = stats["chunks"]
    stale_chunk_path = os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz")
    if os.path.exists(stale_chunk_path):
        os.remove(stale_chunk_path)
    
    current_chunk_words = 0
    chunk_file = None
    
    docs_skipped = 0
    for doc in docs:
        if stats.get("whitespace_words", 0) >= target_tokens:
            print(f"Reached target {target_tokens} tokens.")
            break
            
        identifier = doc.get("identifier")
        
        if docs_skipped < stats["documents"]:
            docs_skipped += 1
            continue
            
        title = doc.get("title")
        meta_url = f"https://archive.org/metadata/{identifier}"
        try:
            m_res = requests.get(meta_url, timeout=10)
            if m_res.status_code == 200:
                m_data = m_res.json()
                files = m_data.get("files", [])
                txt_file = next((f["name"] for f in files if f["name"].endswith("_djvu.txt")), None)
                if txt_file:
                    txt_url = f"https://archive.org/download/{identifier}/{txt_file}"
                    t_res = requests.get(txt_url, timeout=20)
                    if t_res.status_code == 200:
                        text = t_res.text
                        doc_stats = compute_doc_stats(text)
                        if doc_stats and doc_stats.get("whitespace_words", 0) > 100:
                            if chunk_file is None:
                                chunk_file = gzip.open(os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz.tmp"), 'wt', encoding='utf-8')
                            doc_obj = {
                                "text": text,
                                "meta": {
                                    "source": source_id,
                                    "title": title,
                                    "url": txt_url}
                            }
                            chunk_file.write(json.dumps(doc_obj, ensure_ascii=False) + '\n')
                            stats["documents"] += 1
                            stats["characters"] += doc_stats["chars"]
                            stats["whitespace_words"] += doc_stats["words"]
                                                        stats["bytes"] += doc_stats["bytes"]
                            current_chunk_words += doc_stats["words"]
                            
                            print(f"Downloaded {identifier}: {doc_stats.get("whitespace_words", 0)} tokens. Total: {stats.get("whitespace_words", 0)}")
                            
                            if current_chunk_words >= 25000000:
                                chunk_file.close()
                                chunk_file = None
                                os.replace(os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz.tmp"), os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz"))
                                current_chunk_idx += 1
                                current_chunk_words = 0
                                stats["chunks"] = current_chunk_idx
                                save_progress(source_id, out_dir, stats)
                                update_manual_collection_csv(source_id, "Archive.org", "Public Domain", 'api_scrape', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'collecting')
        except Exception as e:
            print(f"Error fetching {identifier}: {e}")

    if chunk_file is not None:
        chunk_file.close()
        if current_chunk_words > 0:
            os.replace(os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz.tmp"), os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz"))
            stats["chunks"] = current_chunk_idx + 1
        else:
            os.remove(os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz.tmp"))
        
    stats["status"] = "completed"
    save_progress(source_id, out_dir, stats)
    update_manual_collection_csv(source_id, "Archive.org", "Public Domain", 'api_scrape', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'completed')
    print(f"Finished {source_id}: {stats.get("whitespace_words", 0)} tokens collected.")
    return stats

if __name__ == "__main__":
    collect_archive_org()
