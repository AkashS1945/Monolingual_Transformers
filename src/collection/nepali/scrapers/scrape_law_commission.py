import os
import re
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from common import get_session, fetch, polite_sleep, ChunkWriter, SeenUrlStore

BASE = "https://lawcommission.gov.np"
LISTING_PATHS = [
    "/np/category/laws/",
    "/np/category/rules-and-regulation/",
]
OUT_DIR = "data/nepali/raw/manual/np_law_commission"
CKPT_DB = "data/nepali/raw/manual/np_law_commission/_seen_urls.sqlite"


def find_pdf_links_on_listing(session, listing_url):
    resp = fetch(session, listing_url)
    if resp is None:
        return [], None
    soup = BeautifulSoup(resp.text, "html.parser")

    pdf_links = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.lower().endswith(".pdf"):
            pdf_links.append(urljoin(BASE, href))

    next_link = None
    next_a = soup.find("a", string=re.compile(r"(next|अर्को|पछिल्लो)", re.I))
    if next_a and next_a.get("href"):
        next_link = urljoin(BASE, next_a["href"])
    return pdf_links, next_link


def crawl_all_pdf_links(session, start_paths, max_pages_per_section=200):
    all_links = set()
    for path in start_paths:
        url = urljoin(BASE, path)
        pages_visited = 0
        while url and pages_visited < max_pages_per_section:
            links, next_url = find_pdf_links_on_listing(session, url)
            all_links.update(links)
            print(f"  listing page {pages_visited+1}: +{len(links)} pdf links ({url})")
            polite_sleep()
            url = next_url
            pages_visited += 1
    return sorted(all_links)


def extract_pdf_text(session, pdf_url):
    import fitz  # pymupdf
    resp = fetch(session, pdf_url)
    if resp is None or not resp.content:
        return None
    try:
        doc = fitz.open(stream=resp.content, filetype="pdf")
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        return text.strip()
    except Exception as e:
        print(f"  [WARN] failed to extract {pdf_url}: {e}")
        return None


def main():
    session = get_session()
    writer = ChunkWriter(OUT_DIR)
    seen = SeenUrlStore(CKPT_DB)

    print("Stage 1: crawling listing pages for PDF links...")
    pdf_links = crawl_all_pdf_links(session, LISTING_PATHS)
    print(f"Found {len(pdf_links)} unique PDF links.\n")

    print("Stage 2: downloading + extracting text...")
    n_new, n_skipped, n_failed = 0, 0, 0
    for pdf_url in pdf_links:
        if seen.is_seen(pdf_url):
            n_skipped += 1
            continue
        text = extract_pdf_text(session, pdf_url)
        polite_sleep()
        if not text or len(text.split()) < 50:
            n_failed += 1
            seen.mark_seen(pdf_url, -1)
            continue
        doc_id = "np_law:" + os.path.basename(pdf_url)
        chunk_idx = writer.add(doc_id=doc_id, text=text)
        seen.mark_seen(pdf_url, chunk_idx)
        n_new += 1
        if n_new % 25 == 0:
            print(f"  ... {n_new} new PDFs extracted, {n_skipped} skipped, {n_failed} failed")

    writer.close()
    seen.close()
    print(f"\nDone. {n_new} new, {n_skipped} already done, {n_failed} failed/empty.")
    print(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
