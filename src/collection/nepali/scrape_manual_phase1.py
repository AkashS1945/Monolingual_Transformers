import os
import json
import gzip
import time
import requests
import bz2
import xml.etree.ElementTree as ET
import mwparserfromhell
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

def parse_wikimedia_dump(dump_url, source_id, source_name, out_dir, license, chunk_words_limit=25000000):
    print(f"Starting collection for {source_id}...")
    os.makedirs(out_dir, exist_ok=True)
    stats = load_progress(source_id, out_dir)
    
    if stats.get("status") == "completed":
        print(f"Target already reached for {source_id}.")
        return stats

    update_manual_collection_csv(source_id, source_name, license, 'xml_dump_parse', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'collecting')

    current_chunk_idx = stats["chunks"]
    stale_chunk_path = os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz")
    if os.path.exists(stale_chunk_path):
        os.remove(stale_chunk_path)

    headers = {'User-Agent': 'Mozilla/5.0 LMA-Agent/1.0'}
    response = requests.get(dump_url, stream=True, headers=headers)
    response.raise_for_status()
    decompressor = bz2.BZ2Decompressor()
    
    def read_bz2_stream():
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                try:
                    dec = decompressor.decompress(chunk)
                    if dec:
                        yield dec
                except EOFError:
                    break
    
    class StreamAdapter:
        def __init__(self, gen):
            self.gen = gen
            self.buf = b''
        def read(self, size=-1):
            if size < 0:
                return b''.join(list(self.gen))
            while len(self.buf) < size:
                try:
                    self.buf += next(self.gen)
                except StopIteration:
                    break
            ret = self.buf[:size]
            self.buf = self.buf[size:]
            return ret

    stream_adapter = StreamAdapter(read_bz2_stream())
    
    context = ET.iterparse(stream_adapter, events=("start", "end"))
    context = iter(context)
    event, root = next(context)
    
    def strip_ns(tag):
        if '}' in tag:
            return tag.split('}', 1)[1]
        return tag

    docs_to_skip = stats["documents"]
    docs_skipped = 0
    current_chunk_words = 0
    chunk_file = None
    tmp_chunk_path = None
    
    pending_stats = { "documents": 0, "characters": 0, "whitespace_words": 0,  "bytes": 0 }
    
    for event, elem in context:
        if event == "end" and strip_ns(elem.tag) == "page":
            title_elem = elem.find(f".//{{*}}title")
            ns_elem = elem.find(f".//{{*}}ns")
            text_elem = elem.find(f".//{{*}}text")
            
            if title_elem is not None and text_elem is not None and ns_elem is not None:
                if ns_elem.text == "0": # Main namespace only
                    raw_text = text_elem.text
                    if raw_text:
                        # parse wiki markup
                        wikicode = mwparserfromhell.parse(raw_text)
                        plain_text = wikicode.strip_code()
                        
                        doc_stats = compute_doc_stats(plain_text)
                        if doc_stats:
                            if docs_skipped < docs_to_skip:
                                docs_skipped += 1
                            else:
                                if chunk_file is None:
                                    tmp_chunk_path = os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz.tmp")
                                    chunk_file = gzip.open(tmp_chunk_path, 'wt', encoding='utf-8')
                                    for k in pending_stats: pending_stats[k] = 0
                                    
                                doc_obj = {
                                    "text": plain_text,
                                    "meta": {
                                        "source": source_id,
                                        "title": title_elem.text}
                                }
                                chunk_file.write(json.dumps(doc_obj, ensure_ascii=False) + '\n')
                                
                                pending_stats["documents"] += 1
                                pending_stats["characters"] += doc_stats["chars"]
                                pending_stats["whitespace_words"] += doc_stats["words"]
                                pending_                                pending_stats["bytes"] += doc_stats["bytes"]
                                
                                current_chunk_words += doc_stats["words"]
                                
                                if current_chunk_words >= chunk_words_limit:
                                    chunk_file.close()
                                    chunk_file = None
                                    
                                    final_chunk_path = os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz")
                                    os.replace(tmp_chunk_path, final_chunk_path)
                                    
                                    for k in pending_stats:
                                        stats[k] += pending_stats[k]
                                    
                                    stats["chunks"] += 1
                                    current_chunk_idx += 1
                                    current_chunk_words = 0
                                    stats["status"] = "collecting"
                                    
                                    save_progress(source_id, out_dir, stats)
                                    update_manual_collection_csv(source_id, source_name, license, 'xml_dump_parse', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'collecting')
                                    print(f"{source_id}: Reached {stats.get("whitespace_words", 0)} tokens")
                                
            # clear element to save memory
            elem.clear()
            root.clear()
            
    if chunk_file is not None:
        chunk_file.close()
        final_chunk_path = os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz")
        os.replace(tmp_chunk_path, final_chunk_path)
        for k in pending_stats:
            stats[k] += pending_stats[k]
        stats["chunks"] += 1
        
    stats["status"] = "completed"
    save_progress(source_id, out_dir, stats)
    update_manual_collection_csv(source_id, source_name, license, 'xml_dump_parse', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'completed')
    print(f"Finished {source_id}: {stats.get("whitespace_words", 0)} tokens collected.")
    return stats

def collect_archive_org(out_dir, target_tokens=150000000):
    source_id = "nepali_archive_org"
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
    
    try:
        res = requests.get(search_url, params=params)
        data = res.json()
        docs = data.get("response", {}).get("docs", [])
        print(f"Found {len(docs)} documents in search results.")
        
        current_chunk_idx = stats["chunks"]
        stale_chunk_path = os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz")
        if os.path.exists(stale_chunk_path):
            os.remove(stale_chunk_path)
        
        current_chunk_words = 0
        chunk_file = gzip.open(os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz.tmp"), 'wt', encoding='utf-8')
        
        docs_skipped = 0
        for doc in docs:
            if stats.get("whitespace_words", 0) >= target_tokens:
                print(f"Reached target {target_tokens} tokens.")
                break
                
            identifier = doc.get("identifier")
            
            # Simple resume logic: skip documents already processed (assuming fixed order)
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
                                    os.replace(os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz.tmp"), os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz"))
                                    current_chunk_idx += 1
                                    current_chunk_words = 0
                                    stats["chunks"] = current_chunk_idx
                                    save_progress(source_id, out_dir, stats)
                                    update_manual_collection_csv(source_id, "Archive.org", "Public Domain", 'api_scrape', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'collecting')
                                    chunk_file.close()
                                    chunk_file = None
            except Exception as e:
                print(f"Error fetching {identifier}: {e}")
                
    except Exception as e:
        print(f"Archive.org search error: {e}")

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
    os.makedirs('data/nepali/raw/manual', exist_ok=True)
    os.makedirs('metadata/statistics/nepali', exist_ok=True)
    
    parse_wikimedia_dump(
        "https://dumps.wikimedia.org/newiki/latest/newiki-latest-pages-articles.xml.bz2",
        "nepali_wikipedia", "Nepali Wikipedia", "data/nepali/raw/manual/wikipedia", "CC-BY-SA-4.0"
    )
    
    # We will skip Wikisource (not existing independently for Nepali)
    # Collect Archive.org books
    collect_archive_org("data/nepali/raw/manual/pd_books", target_tokens=150000000)
    
    print("Manual data collection initiated/completed!")
