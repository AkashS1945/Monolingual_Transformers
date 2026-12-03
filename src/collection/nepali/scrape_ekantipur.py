"""
eKantipur Scraper - resumable, chunked JSONL.GZ output.

Run locally:
    python src/collection/collect_nepali_ekantipur.py

Output layout (matches the project's manual source format):
    data/nepali/raw/manual/ekantipur_<category>/chunk_0000.jsonl.gz
    data/nepali/raw/manual/ekantipur_<category>/chunk_0001.jsonl.gz
    ...
    data/nepali/raw/manual/ekantipur_<category>/_progress.json   <- resume state
"""

import os
import json
import gzip
import requests
from bs4 import BeautifulSoup
import concurrent.futures
from datetime import datetime

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
# Updated to match our raw manual data directory
OUTPUT_ROOT = "data/nepali/raw/manual"
CATEGORIES = [
    "https://ekantipur.com/business",
    "https://ekantipur.com/sports",
    "https://ekantipur.com/entertainment",
    "https://ekantipur.com/technology",
    "https://ekantipur.com/world",
    "https://ekantipur.com/interview",
    "https://ekantipur.com/feature",
    "https://ekantipur.com/politics",
]
TARGET_ARTICLES_PER_CATEGORY = 10000
MAX_THREADS = 8            # keep moderate — polite to the source, avoids IP bans
REQUEST_TIMEOUT = 15
CHUNK_SIZE = 1000          # articles per output chunk file
MIN_ARTICLE_CHARS = 50

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

# ---------------------------------------------------------------------------
# LINK COLLECTION (via eKantipur's internal category API)
# ---------------------------------------------------------------------------
def _is_valid_article_link(href, cat_slug):
    if "ekantipur.com" not in href:
        return False
    if f"/{cat_slug}/" not in href.lower():
        return False
    parts = href.rstrip("/").split("/")
    if len(parts) < 6:
        return False
    if any(p in href for p in ("/author/", "/tag/", "/page/")):
        return False
    return True


def get_article_links(category_url, target_count, links_path):
    """Collects article links, checkpointing to disk after every API page so a
    stopped run can resume link collection without starting over."""
    cat_slug = category_url.rstrip("/").split("/")[-1]

    links = set()
    if os.path.exists(links_path):
        with open(links_path, "r", encoding="utf-8") as f:
            links = set(json.load(f))
        print(f"  Resuming link collection: {len(links):,} links already saved.")
        if len(links) >= target_count:
            return list(links)[:target_count]

    resp = requests.get(category_url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    if resp.status_code != 200:
        print(f"  ERROR: could not fetch {category_url} (status {resp.status_code})")
        return list(links)

    soup = BeautifulSoup(resp.text, "html.parser")
    request_date_tag = soup.find("input", {"id": "hdnRequestDate"})
    last_news_date_tag = soup.find("input", {"id": "hdnLastNewsDate"})
    offset_tag = soup.find("input", {"id": "hdnCurrentOffset"})

    request_date = request_date_tag["value"] if request_date_tag else datetime.now().strftime("%Y/%m/%d")
    last_news_date = last_news_date_tag["value"] if last_news_date_tag else request_date
    offset = int(offset_tag["value"]) if offset_tag else 30

    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.startswith("/"):
            href = f"https://ekantipur.com{href}"
        if _is_valid_article_link(href, cat_slug):
            links.add(href)

    api_url = "https://api.ekantipur.com/kantipur/v4/web/category"
    api_headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Origin": "https://ekantipur.com",
        "Referer": category_url,
        "User-Agent": HEADERS["User-Agent"],
    }

    consecutive_failures, max_failures = 0, 5
    pages_since_save = 0

    while len(links) < target_count:
        post_data = {
            "json": "true", "deviceSource": "desktop", "currentslug": cat_slug,
            "offset": str(offset), "requestDate": request_date,
            "requestLastNewsDate": last_news_date, "enNews": "", "hdnLN": "",
        }
        try:
            resp = requests.post(api_url, data=post_data, headers=api_headers, timeout=REQUEST_TIMEOUT)
            if resp.status_code != 200:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    print(f"  API failed {max_failures}x. Stopping link collection.")
                    break
                continue

            data = resp.json()
            consecutive_failures = 0
            html_content = data.get("html", "")
            if not html_content:
                print("  No more content from API. Done collecting links.")
                break

            page_soup = BeautifulSoup(html_content, "html.parser")
            new_links = 0
            for a in page_soup.find_all("a", href=True):
                href = a["href"]
                if href.startswith("/"):
                    href = f"https://ekantipur.com{href}"
                if _is_valid_article_link(href, cat_slug) and href not in links:
                    links.add(href)
                    new_links += 1

            next_offset = data.get("nextOffset")
            if next_offset:
                offset = next_offset
            else:
                print("  Reached end of archive.")
                break
            if data.get("lastNewsDate"):
                last_news_date = data["lastNewsDate"]
            if data.get("date") or data.get("lastDate"):
                request_date = data.get("date") or data.get("lastDate")

            if new_links == 0:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    print("  No new links found repeatedly. Stopping.")
                    break

            print(f"  -> {len(links):,} / {target_count:,} links (offset={offset})")

            pages_since_save += 1
            if pages_since_save >= 5:   # checkpoint link list periodically
                with open(links_path, "w", encoding="utf-8") as f:
                    json.dump(list(links), f, ensure_ascii=False)
                pages_since_save = 0

        except requests.exceptions.Timeout:
            consecutive_failures += 1
            if consecutive_failures >= max_failures:
                break
        except Exception as e:
            consecutive_failures += 1
            print(f"  Warning: {e}")
            if consecutive_failures >= max_failures:
                break

    with open(links_path, "w", encoding="utf-8") as f:
        json.dump(list(links), f, ensure_ascii=False)

    return list(links)[:target_count]


# ---------------------------------------------------------------------------
# ARTICLE SCRAPING
# ---------------------------------------------------------------------------
def scrape_article(url, session):
    try:
        resp = session.get(url, timeout=REQUEST_TIMEOUT)
        if resp.status_code != 200:
            return None

        soup = BeautifulSoup(resp.content, "html.parser")

        title_tag = soup.find("h1") or soup.find("h2", class_="headline")
        title = title_tag.get_text(strip=True) if title_tag else ""

        content_div = (
            soup.find("div", class_="news-section-wrap")
            or soup.find("div", class_="news-inner-wrapper")
            or soup.find("div", class_="description")
            or soup.find("div", class_="story-content")
        )

        text_content = ""
        if content_div:
            paras = content_div.find_all("p")
            text_content = "\n".join(p.get_text(strip=True) for p in paras if p.get_text(strip=True))

        if not text_content:
            paras = soup.find_all("p")
            text_content = "\n".join(
                p.get_text(strip=True) for p in paras if len(p.get_text(strip=True)) > 30
            )

        if not text_content or len(text_content) < MIN_ARTICLE_CHARS:
            return None

        return {
            "id": url,
            "url": url,
            "title": title,
            "text": text_content,
            "word_count": len(text_content.split()),
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# CHUNKED, RESUMABLE OUTPUT WRITER
# ---------------------------------------------------------------------------
def load_progress(progress_path):
    if os.path.exists(progress_path):
        with open(progress_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"scraped_urls": [], "next_chunk_id": 0, "buffer": []}


def save_progress(progress_path, state):
    with open(progress_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)


def flush_chunk(out_dir, chunk_id, records):
    if not records:
        return
    path = os.path.join(out_dir, f"chunk_{chunk_id:04d}.jsonl.gz")
    tmp_path = path + ".tmp"
    with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


# ---------------------------------------------------------------------------
# PER-CATEGORY PIPELINE
# ---------------------------------------------------------------------------
def process_category(category_url, target_articles=TARGET_ARTICLES_PER_CATEGORY, max_threads=MAX_THREADS):
    cat_name = category_url.rstrip("/").split("/")[-1].lower()
    out_dir = os.path.join(OUTPUT_ROOT, f"ekantipur_{cat_name}")
    os.makedirs(out_dir, exist_ok=True)
    links_path = os.path.join(out_dir, "_links.json")
    progress_path = os.path.join(out_dir, "_progress.json")

    print(f"\n{'='*60}")
    print(f"  CATEGORY: {cat_name.upper()}")
    print(f"  Target: {target_articles:,} articles")
    print(f"{'='*60}")

    links = get_article_links(category_url, target_articles, links_path)
    if not links:
        print(f"  No links found for {cat_name}. Skipping.\n")
        return 0, 0

    state = load_progress(progress_path)
    already_scraped = set(state["scraped_urls"])
    remaining_links = [u for u in links if u not in already_scraped]

    print(f"  Already scraped: {len(already_scraped):,} | Remaining: {len(remaining_links):,}")
    if not remaining_links:
        print("  Nothing left to scrape for this category — already complete.")
        return len(already_scraped), 0

    session = requests.Session()
    session.headers.update(HEADERS)
    adapter = requests.adapters.HTTPAdapter(
        pool_connections=max_threads, pool_maxsize=max_threads, max_retries=2
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    buffer = state["buffer"]
    chunk_id = state["next_chunk_id"]
    scraped_count, total_words = 0, 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_threads) as executor:
        futures = {executor.submit(scrape_article, url, session): url for url in remaining_links}

        for future in concurrent.futures.as_completed(futures):
            url = futures[future]
            try:
                result = future.result()
            except Exception:
                result = None

            already_scraped.add(url)  # mark attempted even on failure, so we don't retry forever

            if result:
                result["source"] = f"ekantipur_{cat_name}"
                result["doc_type"] = "manual"
                buffer.append(result)
                scraped_count += 1
                total_words += result["word_count"]

            if len(buffer) >= CHUNK_SIZE:
                flush_chunk(out_dir, chunk_id, buffer)
                print(f"    [{cat_name.upper()}] wrote chunk_{chunk_id:04d}.jsonl.gz "
                      f"({len(buffer)} articles)")
                chunk_id += 1
                buffer = []
                # checkpoint progress after every flushed chunk
                save_progress(progress_path, {
                    "scraped_urls": list(already_scraped),
                    "next_chunk_id": chunk_id,
                    "buffer": buffer,
                })

            if scraped_count % 100 == 0 and scraped_count > 0:
                print(f"    [{cat_name.upper()}] {scraped_count:,} scraped this run | "
                      f"{total_words:,} words this run")

    # flush any remainder and save final progress
    if buffer:
        flush_chunk(out_dir, chunk_id, buffer)
        chunk_id += 1
        buffer = []
    save_progress(progress_path, {
        "scraped_urls": list(already_scraped),
        "next_chunk_id": chunk_id,
        "buffer": buffer,
    })
    session.close()

    print(f"\n  DONE: {cat_name.upper()}")
    print(f"    Scraped this run: {scraped_count:,} articles | {total_words:,} words")
    print(f"    Total in category so far: {len(already_scraped):,} attempted / links collected")
    print(f"    Output dir: {out_dir}")
    print(f"{'='*60}\n")
    return scraped_count, total_words


def main():
    grand_articles, grand_words = 0, 0
    print("\n" + "=" * 60)
    print("  eKantipur Scraper (resumable, chunked output)")
    print("=" * 60)

    for category in CATEGORIES:
        try:
            articles, words = process_category(category)
        except KeyboardInterrupt:
            print("\nInterrupted — progress has been saved. Rerun the script to resume.")
            return
        grand_articles += articles
        grand_words += words

    print("\n" + "=" * 60)
    print("  SCRAPING COMPLETE")
    print(f"  Articles this run: {grand_articles:,}")
    print(f"  Words this run:    {grand_words:,}")
    print(f"  Output root:       {OUTPUT_ROOT}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
