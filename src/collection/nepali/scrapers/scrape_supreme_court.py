import os
from bs4 import BeautifulSoup
from common import get_session, fetch, polite_sleep, ChunkWriter, SeenUrlStore

BASE = "https://nkp.gov.np/full_detail/"
OUT_DIR = "data/nepali/raw/manual/np_supreme_court"
CKPT_DB = "data/nepali/raw/manual/np_supreme_court/_seen_urls.sqlite"

def extract_html_text(session, article_url):
    resp = fetch(session, article_url)
    if resp is None:
        return None
    soup = BeautifulSoup(resp.text, "html.parser")
    
    # Supreme court judgements are usually in these divs
    container = soup.find("div", class_="col-md-12 decorebtm") or soup.find("div", class_="article-entry")
    
    if container:
        # Extract all paragraphs or text directly
        paragraphs = [p.get_text(" ", strip=True) for p in container.find_all(["p", "div", "span"])]
        text = "\n".join(p for p in paragraphs if p)
        if len(text.split()) >= 30:
            return text
    return None

def main():
    session = get_session()
    writer = ChunkWriter(OUT_DIR)
    seen = SeenUrlStore(CKPT_DB)

    print("Stage 1: Iterating through Supreme Court Judgement IDs...")
    
    n_new, n_skipped, n_failed = 0, 0, 0
    # Judgement IDs typically range from 1 to around 12000
    for doc_id_num in range(1, 15000):
        url = f"{BASE}{doc_id_num}"
        
        if seen.is_seen(url):
            n_skipped += 1
            continue
            
        text = extract_html_text(session, url)
        polite_sleep()
        
        if not text:
            n_failed += 1
            seen.mark_seen(url, -1)
            continue
            
        doc_id = f"np_supreme_court:{doc_id_num}"
        chunk_idx = writer.add(doc_id=doc_id, text=text)
        seen.mark_seen(url, chunk_idx)
        n_new += 1
        
        if n_new % 25 == 0:
            print(f"  ... {n_new} new judgments extracted, {n_skipped} skipped, {n_failed} failed/empty")

    writer.close()
    seen.close()
    print(f"\nDone. {n_new} new, {n_skipped} already done, {n_failed} failed/empty.")
    print(f"Output: {OUT_DIR}")

if __name__ == "__main__":
    main()
