import requests
import re
import json
import os
import time
from html import unescape
from tqdm import tqdm

API = "https://naruto.fandom.com/api.php"

SAVE_DIR     = "data/jutsu_db/processed"
RAW_DIR      = "data/jutsu_db/raw"       # raw wikitext cache — re-parse without hitting API again
RATE_DELAY   = 0.35              # seconds between requests

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(RAW_DIR,  exist_ok=True)


# ======================
# Seal name normalization
# ======================
# Maps Narutopedia variants → canonical names used by SEAL_CATALOG

SEAL_ALIASES: dict[str, str] = {
    "hebi":          "snake",
    "snake seal":    "snake",
    "ushi":          "ox",
    "ox seal":       "ox",
    "tora":          "tiger",
    "tiger seal":    "tiger",
    "u":             "hare",
    "hare seal":     "hare",
    "tatsu":         "dragon",
    "dragon seal":   "dragon",
    "mi":            "snake",
    "uma":           "horse",
    "horse seal":    "horse",
    "hitsuji":       "ram",
    "ram seal":      "ram",
    "saru":          "monkey",
    "monkey seal":   "monkey",
    "tori":          "bird",
    "bird seal":     "bird",
    "inu":           "dog",
    "dog seal":      "dog",
    "i":             "boar",
    "boar seal":     "boar",
    "nezumi":        "rat",
    "rat seal":      "rat",
    "ne":            "rat",
    "clap":          "confrontation",
    "tiger (one-handed)": "confrontation",
}

def normalize_seal(raw: str) -> str:
    cleaned = raw.strip().lower()
    return SEAL_ALIASES.get(cleaned, cleaned)


# ======================
# Get all jutsu pages
# ======================

def get_all_jutsu() -> list[str]:
    jutsu_pages = []
    cmcontinue = None

    while True:
        params = {
            "action":  "query",
            "list":    "categorymembers",
            "cmtitle": "Category:Jutsu",
            "cmlimit": "500",
            "format":  "json",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue

        r = requests.get(API, params=params, timeout=15).json()

        for m in r["query"]["categorymembers"]:
            jutsu_pages.append(m["title"])

        # Handle all MediaWiki continue token shapes
        cont = r.get("continue") or r.get("query-continue", {}).get("categorymembers", {})
        if not cont:
            break
        cmcontinue = cont.get("cmcontinue")
        if not cmcontinue:
            break

    return jutsu_pages


# ======================
# Get page wikitext
# ======================

def get_wikitext(title: str) -> str | None:
    # Check raw cache first
    cache_path = os.path.join(RAW_DIR, _cache_name(title))
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return f.read()

    params = {
        "action": "parse",
        "page":   title,
        "prop":   "wikitext",
        "format": "json",
    }
    try:
        r = requests.get(API, params=params, timeout=15).json()
        text = r["parse"]["wikitext"]["*"]
    except (KeyError, TypeError, requests.RequestException):
        return None

    # Cache raw wikitext for future re-parses
    with open(cache_path, "w", encoding="utf-8") as f:
        f.write(text)

    return text


def _cache_name(title: str) -> str:
    safe = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return safe + ".txt"


# ======================
# Parse infobox field
# ======================

def extract_field(text: str, field: str) -> str | None:
    # Matches |field = value  up to next pipe, closing brace, or newline
    pattern = rf"\|{re.escape(field)}\s*=\s*([^|\n}}]+)"
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


# ======================
# Parse hand seals
# ======================

def _clean_markup(text: str) -> str:
    """Strip wiki markup from a seal string."""
    text = unescape(text)                                      # &rarr; → →
    text = re.sub(r"\{\{Seal\|(.*?)\}\}", r"\1", text)        # {{Seal|Snake}} → Snake
    text = re.sub(r"\{\{[^}]*\}\}", "", text)                  # strip other templates
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)  # [[Snake|label]] → label
    return text


def _split_to_list(raw: str) -> list[str]:
    """Split a cleaned seal string on common separators and normalise each name."""
    for sep in ("→", ">", "→", "&#8594;", "⇒"):
        raw = raw.replace(sep, ",")
    seals = [normalize_seal(s) for s in raw.split(",") if s.strip()]
    return [s for s in seals if s]   # drop empties after normalize


def parse_seals(text: str) -> list[list[str]] | list[str]:
    """
    Returns a list of seal sequences.
    Most jutsu have one sequence → [[seal1, seal2, ...]].
    Jutsu with alternate routes (split by 'or') return multiple sequences.
    """
    raw = None
    for field in ("hand seals", "hand_seals", "seals"):
        raw = extract_field(text, field)
        if raw:
            break

    if not raw:
        return []

    raw = _clean_markup(raw)

    # Split on "or" / "/" to capture alternate sequences
    alternatives = re.split(r"\s+or\s+|(?<!\w)/(?!\w)", raw, flags=re.IGNORECASE)

    sequences = [_split_to_list(alt) for alt in alternatives if alt.strip()]
    sequences = [s for s in sequences if s]   # drop empties

    if not sequences:
        return []

    # Single sequence → return flat list for backwards-compat; multiple → nested
    return sequences[0] if len(sequences) == 1 else sequences


# ======================
# Normalize filename
# ======================

def slugify(name: str) -> str:
    name = name.lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


# ======================
# Main scrape
# ======================

def main():
    print("Fetching jutsu list...")
    jutsu_pages = get_all_jutsu()
    print(f"Found {len(jutsu_pages)} jutsu\n")

    scraped   = 0
    skipped   = 0
    redirects = 0
    failed    = 0

    for page in tqdm(jutsu_pages):
        filename = slugify(page) + ".json"
        out_path = os.path.join(SAVE_DIR, filename)

        # Resume: skip already saved
        if os.path.exists(out_path):
            skipped += 1
            continue

        time.sleep(RATE_DELAY)

        text = get_wikitext(page)
        if not text:
            failed += 1
            continue

        # Skip redirect pages
        if text.strip().upper().startswith("#REDIRECT"):
            redirects += 1
            continue

        data = {
            "name":           page,
            "rank":           extract_field(text, "rank"),
            "classification": extract_field(text, "classification"),
            "nature":         extract_field(text, "nature"),
            "users":          extract_field(text, "users"),
            "hand_seals":     parse_seals(text),
        }

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        scraped += 1

    print(f"\nDone.  Scraped: {scraped}  |  Skipped (cached): {skipped}  "
          f"|  Redirects skipped: {redirects}  |  Failed: {failed}")


if __name__ == "__main__":
    main()