"""
utils/scraper.py — Web scraping for movie reviews (#7)

Supports:
  - IMDb reviews page
  - Letterboxd reviews page
  - Generic fallback (extracts any paragraph text)

Install dependency:
    pip install beautifulsoup4 requests
"""

import re
import requests
from typing import Optional

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}
TIMEOUT = 10


def _get_soup(url: str):
    """Fetch a URL and return a BeautifulSoup object, or None on failure."""
    try:
        from bs4 import BeautifulSoup
        r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        if r.status_code == 200:
            return BeautifulSoup(r.text, 'html.parser')
    except Exception:
        pass
    return None


def scrape_imdb(url: str) -> list:
    """
    Scrape user reviews from an IMDb reviews page.
    Expected URL format: https://www.imdb.com/title/ttXXXXXXX/reviews
    Returns list of review text strings.
    """
    soup = _get_soup(url)
    if not soup:
        return []
    reviews = []
    for container in soup.select('div.text.show-more__control'):
        text = container.get_text(strip=True)
        if len(text) > 30:
            reviews.append(text)
    # Fallback selector for newer IMDb layout
    if not reviews:
        for container in soup.select('[data-testid="review-overflow"]'):
            text = container.get_text(strip=True)
            if len(text) > 30:
                reviews.append(text)
    return reviews[:50]


def scrape_letterboxd(url: str) -> list:
    """
    Scrape reviews from a Letterboxd film page.
    Expected URL format: https://letterboxd.com/film/MOVIE-SLUG/reviews/
    Returns list of review text strings.
    """
    soup = _get_soup(url)
    if not soup:
        return []
    reviews = []
    for block in soup.select('div.body-text'):
        text = block.get_text(separator=' ', strip=True)
        if len(text) > 30:
            reviews.append(text)
    return reviews[:50]


def scrape_generic(url: str) -> list:
    """
    Generic scraper — extracts all substantial paragraph text from any URL.
    Useful as a fallback for other review sites.
    """
    soup = _get_soup(url)
    if not soup:
        return []
    reviews = []
    for p in soup.find_all('p'):
        text = p.get_text(strip=True)
        if len(text) > 80:
            reviews.append(text)
    return reviews[:50]


def detect_and_scrape(url: str) -> tuple:
    """
    Auto-detect site type from URL and scrape accordingly.
    Returns (site_name, list_of_reviews).
    """
    url = url.strip()
    if 'imdb.com' in url:
        # Ensure we're on the reviews page
        if '/reviews' not in url:
            url = url.rstrip('/') + '/reviews'
        return 'IMDb', scrape_imdb(url)
    elif 'letterboxd.com' in url:
        if '/reviews' not in url:
            url = url.rstrip('/') + '/reviews/'
        return 'Letterboxd', scrape_letterboxd(url)
    else:
        return 'Web page', scrape_generic(url)