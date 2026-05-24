import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import re

# ─────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────

# Base websites to crawl for article links
SITES = [
    {
        "base_url": "https://bhaangarbhuin.com",
        "article_tag": "a",          # tag that wraps article links
        "article_class": None,       # CSS class of article links (None = any)
    },
    {
        "base_url": "https://www.prudentmedia.in",
        "article_tag": "a",
        "article_class": None,
    },
    {
        "base_url": "https://www.daijiworld.com",
        "article_tag": "a",
        "article_class": None,
    },
    {
        "base_url": "https://goanews.com",
        "article_tag": "a",
        "article_class": None,
    },
    {
        "base_url": "https://raknno.com",
        "article_tag": "a",
        "article_class": None,
    },
    {
        "base_url": "https://livenewsgoa.com",
        "article_tag": "a",
        "article_class": None,
    },
]

MAX_ARTICLES_PER_SITE = 30   # how many article links to follow per site
MIN_TEXT_LENGTH       = 30   # minimum characters for a paragraph to be kept
KONKANI_RATIO         = 0.40 # at least 40% of chars must be Konkani script
DELAY_SECONDS         = 1.5  # polite delay between requests

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

# ─────────────────────────────────────────────────────────────────
# KONKANI SCRIPT DETECTION
# Devanagari  → U+0900–U+097F  (Goa)
# Kannada     → U+0C80–U+0CFF  (Mangalore / Udupi)
# ─────────────────────────────────────────────────────────────────

DEVANAGARI = re.compile(r'[\u0900-\u097F]')
KANNADA    = re.compile(r'[\u0C80-\u0CFF]')

def is_konkani(text):
    deva  = len(DEVANAGARI.findall(text))
    kann  = len(KANNADA.findall(text))
    total = len(text.replace(" ", ""))
    if total == 0:
        return False
    return (deva + kann) / total >= KONKANI_RATIO

def get_script(text):
    if DEVANAGARI.search(text):
        return "Devanagari"
    elif KANNADA.search(text):
        return "Kannada"
    return "Unknown"

# ─────────────────────────────────────────────────────────────────
# HELPER: safe HTTP GET
# ─────────────────────────────────────────────────────────────────

def safe_get(url):
    try:
        r = requests.get(url, headers=HEADERS, timeout=12)
        if r.status_code == 200:
            return r
        else:
            print(f"    ⚠️  HTTP {r.status_code} — {url}")
    except requests.exceptions.ConnectionError:
        print(f"    ❌ Dead domain / DNS failed — {url}")
    except requests.exceptions.Timeout:
        print(f"    ❌ Timeout — {url}")
    except requests.exceptions.RequestException as e:
        print(f"    ❌ Request error — {url} | {e}")
    return None

# ─────────────────────────────────────────────────────────────────
# STEP 1: Collect article URLs from homepage
# ─────────────────────────────────────────────────────────────────

def collect_article_links(site):
    base = site["base_url"]
    print(f"\n🌐 Collecting article links from: {base}")

    response = safe_get(base)
    if not response:
        return []

    soup = BeautifulSoup(response.text, "html.parser")
    links = set()

    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"].strip()

        # Convert relative URLs to absolute
        if href.startswith("/"):
            href = base.rstrip("/") + href
        elif not href.startswith("http"):
            continue

        # Only keep links from the same domain
        if base.split("//")[-1].split("/")[0] not in href:
            continue

        # Skip homepage, anchors, images, PDFs, social links
        skip_patterns = ["#", "javascript", "mailto", ".jpg", ".png",
                         ".pdf", "facebook", "twitter", "instagram",
                         "youtube", "whatsapp", "tel:"]
        if any(p in href.lower() for p in skip_patterns):
            continue

        # Prefer links that look like articles (have path depth > 1)
        path = href.replace(base, "").strip("/")
        if len(path) > 5:
            links.add(href)

    article_links = list(links)[:MAX_ARTICLES_PER_SITE]
    print(f"  📎 Found {len(article_links)} article links")
    return article_links

# ─────────────────────────────────────────────────────────────────
# STEP 2: Scrape Konkani text from each article page
# ─────────────────────────────────────────────────────────────────

def scrape_article(url):
    response = safe_get(url)
    if not response:
        return []

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove noise
    for tag in soup(["script", "style", "nav", "footer",
                     "header", "aside", "form", "button"]):
        tag.decompose()

    # Extract text from all meaningful tags
    elements = soup.find_all(["p", "h1", "h2", "h3", "h4", "li", "blockquote"])

    results = []
    for el in elements:
        text = el.get_text(separator=" ", strip=True)

        # ✅ Keep ONLY Konkani script text
        if len(text) >= MIN_TEXT_LENGTH and is_konkani(text):
            results.append({
                "text":   text,
                "source": url,
                "script": get_script(text)
            })

    return results

# ─────────────────────────────────────────────────────────────────
# MAIN: Crawl all sites → collect links → scrape articles
# ─────────────────────────────────────────────────────────────────

all_data = []

for site in SITES:
    article_links = collect_article_links(site)

    if not article_links:
        print(f"  ⚠️  No article links found for {site['base_url']}")
        continue

    site_total = 0
    for i, link in enumerate(article_links, 1):
        print(f"  📄 [{i}/{len(article_links)}] Scraping: {link}")
        rows = scrape_article(link)
        all_data.extend(rows)
        site_total += len(rows)
        time.sleep(DELAY_SECONDS)

    print(f"  ✅ Total Konkani lines from this site: {site_total}")

# ─────────────────────────────────────────────────────────────────
# SAVE DATASET
# ─────────────────────────────────────────────────────────────────

if all_data:
    df = pd.DataFrame(all_data)

    before = len(df)
    df.drop_duplicates(subset=["text"], inplace=True)
    after = len(df)

    # utf-8-sig renders Devanagari/Kannada correctly in Excel
    df.to_csv("konkani_dataset.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 55)
    print("✅  Dataset saved to: konkani_dataset.csv")
    print(f"📊  Total Konkani lines  : {after}")
    print(f"🧹  Duplicates removed   : {before - after}")
    print(f"🌐  Unique sources       : {df['source'].nunique()}")
    print("\n📝  Script breakdown:")
    print(df["script"].value_counts().to_string())
    print("=" * 55)

    # Preview first 5 rows
    print("\n🔎 Sample rows:")
    print(df[["text", "script"]].head(5).to_string(index=False))

else:
    print("\n⚠️  No Konkani text collected.")
    print("    Possible reasons:")
    print("    • Sites may block scrapers — try adding more delay")
    print("    • Homepage has no article links in <a> tags")
    print("    • Articles are loaded via JavaScript (need Selenium)")