#!/bin/bash
echo "Starting all Nepali manual scrapers..."

# Run Wikisource
echo "============================="
echo "Running Wikisource Scraper"
echo "============================="
python src/collection/nepali_scrapers/scrape_wikisource.py

# Run Law Commission (Requires PyMuPDF)
echo "============================="
echo "Running Law Commission Scraper"
echo "============================="
python src/collection/nepali_scrapers/scrape_law_commission.py

# Run Supreme Court (Requires PyMuPDF)
echo "============================="
echo "Running Supreme Court Scraper"
echo "============================="
python src/collection/nepali_scrapers/scrape_supreme_court.py

# Run OnlineKhabar via the generic news portal scraper
echo "============================="
echo "Running OnlineKhabar Scraper"
echo "============================="
python src/collection/nepali_scrapers/scrape_news_portal.py --domain https://www.onlinekhabar.com --name onlinekhabar

echo "All scrapers finished!"
