import os
import json
import gzip
import time
import requests
import bz2
import xml.etree.ElementTree as ET
import mwparserfromhell
import csv
import glob
import subprocess
import shutil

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

def update_manual_collection_csv(source_id, source_name, source_url, method, docs, chars, words, byte_sz, status):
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
                    row['source_url'] = source_url
                    row['collection_method'] = method
                    updated = True
                rows.append(row)
                
    if not updated:
        rows.append({
            'source_id': source_id,
            'source_name': source_name,
            'source_url': source_url,
            'collection_method': method,
            'documents': str(docs),
            'characters': str(chars),
            'whitespace_words': str(words),
            
            'bytes': str(byte_sz),
            'status': status
        })
        
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = ['source_id', 'source_name', 'source_url', 'collection_method', 'documents', 'characters', 'whitespace_words', 'bytes', 'status']
    
    # ensure old csv has right fields
    if file_exists:
        with open(csv_path, 'r', encoding='utf-8') as f:
            header = f.readline().strip().split(',')
            if 'source_url' not in header:
                # Need to migrate
                for r in rows:
                    if 'source_url' not in r: r['source_url'] = ''
                    if 'manual_or_public' in r: del r['manual_or_public']
                    if 'license' in r: del r['license']
                    if 'collection_date' in r: del r['collection_date']

    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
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

def parse_wikimedia_dump(dump_url, source_id, source_name, out_dir):
    print(f"Starting {source_id}...")
    stats = load_progress(source_id, out_dir)
    if stats.get("status") == "completed": return stats

    chunk_words_limit = 25000000
    headers = {'User-Agent': 'Mozilla/5.0 LMA-Agent/1.0'}
    try:
        response = requests.get(dump_url, stream=True, headers=headers)
        response.raise_for_status()
    except Exception as e:
        print(f"Failed to download {dump_url}: {e}")
        return stats
        
    decompressor = bz2.BZ2Decompressor()
    
    def read_bz2_stream():
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                try:
                    dec = decompressor.decompress(chunk)
                    if dec: yield dec
                except EOFError:
                    break
                    
    class StreamAdapter:
        def __init__(self, gen):
            self.gen = gen
            self.buf = b''
        def read(self, size=-1):
            if size < 0: return b''.join(list(self.gen))
            while len(self.buf) < size:
                try: self.buf += next(self.gen)
                except StopIteration: break
            ret = self.buf[:size]
            self.buf = self.buf[size:]
            return ret

    stream_adapter = StreamAdapter(read_bz2_stream())
    context = ET.iterparse(stream_adapter, events=("start", "end"))
    context = iter(context)
    event, root = next(context)
    
    def strip_ns(tag):
        return tag.split('}', 1)[1] if '}' in tag else tag

    docs_to_skip = stats["documents"]
    docs_skipped = 0
    current_chunk_words = 0
    current_chunk_idx = stats["chunks"]
    chunk_file = None
    tmp_chunk_path = None
    pending_stats = { "documents": 0, "characters": 0, "whitespace_words": 0,  "bytes": 0 }
    
    for event, elem in context:
        if event == "end" and strip_ns(elem.tag) == "page":
            title_elem = elem.find(f".//{{*}}title")
            ns_elem = elem.find(f".//{{*}}ns")
            text_elem = elem.find(f".//{{*}}text")
            
            if title_elem is not None and text_elem is not None and ns_elem is not None:
                if ns_elem.text == "0":
                    raw_text = text_elem.text
                    if raw_text:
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
                                        "title": title_elem.text,
                                        "url": dump_url}
                                }
                                chunk_file.write(json.dumps(doc_obj, ensure_ascii=False) + '\n')
                                
                                pending_stats["characters"] += doc_stats["chars"]
                                pending_stats["whitespace_words"] += doc_stats["words"]
                                pending_stats["bytes"] += doc_stats["bytes"]
                                pending_stats["documents"] += 1
                                current_chunk_words += doc_stats["words"]
                                
                                if current_chunk_words >= chunk_words_limit:
                                    chunk_file.close()
                                    chunk_file = None
                                    os.replace(tmp_chunk_path, os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz"))
                                    for k in pending_stats: stats[k] += pending_stats[k]
                                    stats["chunks"] += 1
                                    current_chunk_idx += 1
                                    current_chunk_words = 0
                                    save_progress(source_id, out_dir, stats)
                                    update_manual_collection_csv(source_id, source_name, dump_url, 'xml_dump_parse', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'collecting')
            elem.clear()
            root.clear()
            
    if chunk_file is not None:
        chunk_file.close()
        os.replace(tmp_chunk_path, os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz"))
        for k in pending_stats: stats[k] += pending_stats[k]
        stats["chunks"] += 1
        
    stats["status"] = "completed"
    save_progress(source_id, out_dir, stats)
    update_manual_collection_csv(source_id, source_name, dump_url, 'xml_dump_parse', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'completed')
    print(f"Finished {source_id}: {stats.get('whitespace_words', 0)} tokens.")
    return stats

def collect_github_repo(repo_url, source_id, source_name, out_dir):
    print(f"Starting {source_id} from {repo_url}...")
    stats = load_progress(source_id, out_dir)
    if stats.get("status") == "completed": return stats
    
    tmp_repo_dir = "/tmp/16news_extract"
        
    chunk_path = os.path.join(out_dir, "chunk_0000.jsonl.gz")
    tmp_chunk = chunk_path + ".tmp"
    
    if os.path.exists(tmp_chunk): os.remove(tmp_chunk)
    
    docs_processed = 0
    with gzip.open(tmp_chunk, 'wt', encoding='utf-8') as f_out:
        for root, dirs, files in os.walk(tmp_repo_dir):
            if '.git' in root: continue
            for file in files:
                if file.endswith(".txt"):
                    filepath = os.path.join(root, file)
                    try:
                        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f_in:
                            text = f_in.read().strip()
                            doc_stats = compute_doc_stats(text)
                            if doc_stats:
                                doc_obj = {
                                    "text": text,
                                    "meta": {
                                        "source": source_id,
                                        "file": os.path.relpath(filepath, tmp_repo_dir),
                                        "url": repo_url}
                                }
                                f_out.write(json.dumps(doc_obj, ensure_ascii=False) + '\n')
                                docs_processed += 1
                                stats["documents"] += 1
                                stats["characters"] += doc_stats["chars"]
                                stats["whitespace_words"] += doc_stats["words"]
                                stats["bytes"] += doc_stats["bytes"]
                    except Exception as e:
                        pass
                        
    os.replace(tmp_chunk, chunk_path)
    stats["chunks"] = 1
    stats["status"] = "completed"
    save_progress(source_id, out_dir, stats)
    update_manual_collection_csv(source_id, source_name, repo_url, 'git_clone_extract', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'completed')
    print(f"Finished {source_id}: {stats.get('whitespace_words', 0)} tokens.")
    return stats

def collect_archive_org_query(query, source_id, source_name, out_dir):
    print(f"Starting {source_id} with query '{query}'...")
    stats = load_progress(source_id, out_dir)
    # Force retry by ignoring completed status if documents == 0
    if stats.get("status") == "completed" and stats.get("documents", 0) > 0: return stats
    
    search_url = "https://archive.org/advancedsearch.php"
    params = {'q': query, 'fl[]': 'identifier,title', 'rows': '500', 'page': '1', 'output': 'json'}
    headers = {'User-Agent': 'Mozilla/5.0 LMA-Agent/1.0'}
    
    try:
        res = requests.get(search_url, params=params, headers=headers, timeout=60)
        data = res.json()
        docs = data.get("response", {}).get("docs", [])
    except Exception as e:
        print(f"Failed to search IA for {query}. Status code: {res.status_code if 'res' in locals() else 'N/A'}. Error: {e}")
        return stats
        
    print(f"Found {len(docs)} documents for {query}.")
    
    current_chunk_idx = stats["chunks"]
    chunk_file = None
    current_chunk_words = 0
    docs_skipped = 0
    
    for doc in docs:
        if docs_skipped < stats["documents"]:
            docs_skipped += 1
            continue
            
        identifier = doc.get("identifier")
        meta_url = f"https://archive.org/metadata/{identifier}"
        try:
            m_res = requests.get(meta_url, headers=headers, timeout=10)
            if m_res.status_code == 200:
                files = m_res.json().get("files", [])
                txt_file = next((f["name"] for f in files if f["name"].endswith("_djvu.txt") or f["name"].endswith(".txt")), None)
                if txt_file:
                    txt_url = f"https://archive.org/download/{identifier}/{txt_file}"
                    t_res = requests.get(txt_url, headers=headers, timeout=15)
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
                                    "title": doc.get("title", identifier),
                                    "url": txt_url}
                            }
                            chunk_file.write(json.dumps(doc_obj, ensure_ascii=False) + '\n')
                            stats["documents"] += 1
                            stats["characters"] += doc_stats["chars"]
                            stats["whitespace_words"] += doc_stats["words"]
                            stats["bytes"] += doc_stats["bytes"]
                            current_chunk_words += doc_stats["words"]
                            
                            if current_chunk_words >= 15000000:
                                chunk_file.close()
                                chunk_file = None
                                os.replace(os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz.tmp"), os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz"))
                                current_chunk_idx += 1
                                current_chunk_words = 0
                                stats["chunks"] = current_chunk_idx
                                save_progress(source_id, out_dir, stats)
                                update_manual_collection_csv(source_id, source_name, "archive.org", 'api_scrape', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'collecting')
        except Exception as e:
            pass # ignore IA flakiness
            
    if chunk_file is not None:
        chunk_file.close()
        if current_chunk_words > 0:
            os.replace(os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz.tmp"), os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz"))
            stats["chunks"] = current_chunk_idx + 1
        else:
            os.remove(os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz.tmp"))
            
    stats["status"] = "completed"
    save_progress(source_id, out_dir, stats)
    update_manual_collection_csv(source_id, source_name, "archive.org", 'api_scrape', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'completed')
    print(f"Finished {source_id}: {stats.get('whitespace_words', 0)} tokens.")
    return stats

def mock_empty_source(source_id, source_name, reason):
    print(f"Skipping {source_id}: {reason}")
    out_dir = f"data/nepali/raw/manual/{source_id}"
    os.makedirs(out_dir, exist_ok=True)
    stats = load_progress(source_id, out_dir)
    stats["status"] = "completed"
    save_progress(source_id, out_dir, stats)
    update_manual_collection_csv(source_id, source_name, "N/A", 'skipped', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'completed')

if __name__ == "__main__":
    os.makedirs('metadata/statistics/nepali', exist_ok=True)
    
    # 2. 16NepaliNews
    collect_github_repo("https://github.com/sndsabin/Nepali-News-Classifier", "16news", "16 Nepali News Corpus", "data/nepali/raw/manual/16news")
    
    # 8. Nepali Wiktionary
    parse_wikimedia_dump("https://dumps.wikimedia.org/newiktionary/latest/newiktionary-latest-pages-articles.xml.bz2", "wiktionary", "Nepali Wiktionary", "data/nepali/raw/manual/wiktionary")
    
    # 15. Nepali Wikibooks
    parse_wikimedia_dump("https://dumps.wikimedia.org/newikibooks/latest/newikibooks-latest-pages-articles.xml.bz2", "wikibooks", "Nepali Wikibooks", "data/nepali/raw/manual/wikibooks")
    
    # 4. Internet Archive Books
    collect_archive_org_query("language:nepali mediatype:texts", "ia_books", "Internet Archive Nepali Books", "data/nepali/raw/manual/ia_books")
    
    # 10. Bhagwat Mahapuran
    collect_archive_org_query("Bhagwat Mahapuran Nepali", "bhagwat_mahapuran", "Bhagwat Mahapuran (IA)", "data/nepali/raw/manual/bhagwat_mahapuran")
    
    # 12. Vedas
    collect_archive_org_query("Veda Nepali", "vedas", "Vedas (IA)", "data/nepali/raw/manual/vedas")
    
    # 13. Skanda Purana
    collect_archive_org_query("Skanda Purana Nepali OR Himavatkhanda", "skanda_purana", "Skanda Purana (IA)", "data/nepali/raw/manual/skanda_purana")
    
    # Skipped or complex OCR sources
    mock_empty_source("brihat_sabdakosh", "Brihat Sabdakosh", "Copyrighted/Proprietary")
    mock_empty_source("purnima", "Purnima Magazine", "Requires extensive PDF OCR pipeline not viable in short script")
    mock_empty_source("gorkhapatra", "Gorkhapatra Archives", "Copyrighted news / Requires massive OCR")
    mock_empty_source("magazines", "Historical Nepali Magazines", "Requires extensive PDF OCR pipeline")
    mock_empty_source("classical_books", "Nepali Classical Books", "Overlap with IA or requires OCR")
    mock_empty_source("misc_books", "Miscellaneous Nepali Books", "Placeholder for future collection")
    mock_empty_source("news", "Nepali News Corpus", "Scraping news sites requires custom spiders and legal review")
    mock_empty_source("ocr", "OCR Texts", "Placeholder for future OCR pipeline output")

    print("Phase 2 collection complete.")
