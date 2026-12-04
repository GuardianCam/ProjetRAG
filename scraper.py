import re
from urllib.parse import urldefrag, urljoin

import requests
from bs4 import BeautifulSoup

from config import URL

HEADERS = {"User-Agent": "Mozilla/5.0 (projet-etudiant-RAG-M1-IA)"}
HEADING_TAGS = ["h1", "h2", "h3", "h4"]
INLINE_TAGS = ["a", "strong", "b", "em", "i", "span", "small", "mark", "u", "code"]
SKIP_EXT = re.compile(r"\.(png|jpe?g|gif|svg|webp|ico|pdf|xml|zip)$", re.I)


def _normalize(url):
    url, _ = urldefrag(url)
    return url.split("?")[0].rstrip("/")


def _get(url):
    r = requests.get(url, headers=HEADERS, timeout=15)
    r.raise_for_status()
    return r.text


def page_name(url):
    """'.../2026' -> 'accueil' ; '.../2026/infos' -> 'infos'"""
    slug = url.rstrip("/").split("/")[-1]
    return "accueil" if slug == URL.rstrip("/").split("/")[-1] else slug


def parse_page(html, url):
    """Transforme le HTML en liste de lignes. Les titres sont marqués '## '."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else url
    has_main = soup.find("main") is not None

    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
        tag.decompose()
    root = soup.find("main") or soup.body or soup

    # Titres : on les marque pour que le chunker les reconnaisse
    for h in root.find_all(HEADING_TAGS):
        h.string = "## " + h.get_text(" ", strip=True)
    # Balises "dans une phrase" : on les retire pour ne pas couper les phrases en lignes
    for t in root.find_all(INLINE_TAGS):
        t.unwrap()
    root.smooth()

    lines = [l.strip() for l in root.get_text("\n", strip=True).split("\n") if l.strip()]

    # Sans <main>, le menu est mélangé au contenu : le contenu commence au 1er titre
    if not has_main:
        first = next((i for i, l in enumerate(lines) if l.startswith("## ")), 0)
        lines = lines[first:]

    return {"url": url, "name": page_name(url), "title": title, "lines": lines}


def scrape_site(start_url=URL):
    """Récupère la page d'accueil, puis toutes les pages /2026/... liées depuis elle."""
    start_url = _normalize(start_url)
    home_html = _get(start_url)

    urls = [start_url]
    for a in BeautifulSoup(home_html, "html.parser").find_all("a", href=True):
        u = _normalize(urljoin(start_url, a["href"]))
        if u.startswith(URL) and u not in urls and not SKIP_EXT.search(u):
            urls.append(u)

    pages = []
    for u in urls:
        try:
            html = home_html if u == start_url else _get(u)
            page = parse_page(html, u)
        except Exception as e:
            print(f"   [ERREUR] {u} : {e}")
            continue
        n_chars = sum(len(l) for l in page["lines"])
        print(f"   {page['name']:<15} {n_chars:>6} caractères")
        pages.append(page)
    return pages
