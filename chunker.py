import re

from config import PAGE_PRIORITY


def _words_split(text, max_len):
    parts, buf = [], ""
    for w in text.split():
        if buf and len(buf) + len(w) + 1 > max_len:
            parts.append(buf)
            buf = w
        else:
            buf = (buf + " " + w).strip()
    if buf:
        parts.append(buf)
    return parts


def _split(text, max_len):
    """Coupe un long paragraphe aux fins de phrases (puis aux mots si besoin)."""
    if len(text) <= max_len:
        return [text]
    parts, buf = [], ""
    for s in re.split(r"(?<=[.!?])\s+", text):
        if len(s) > max_len:
            if buf:
                parts.append(buf)
                buf = ""
            parts += _words_split(s, max_len)
        elif buf and len(buf) + len(s) + 1 > max_len:
            parts.append(buf)
            buf = s
        else:
            buf = (buf + " " + s).strip()
    if buf:
        parts.append(buf)
    return parts


def chunk_page(page, min_len=20, max_len=350):
    """Chunks d'une page. Chaque chunk est préfixé par son contexte :
    [page — titre de section — nom court] texte
    Les lignes trop courtes (ex : un nom de sponsor) ne sont PAS jetées :
    elles deviennent le contexte de la ligne suivante, ou un chunk à elles
    seules si rien ne suit avant le prochain titre."""
    out = []
    state = {"heading": "", "pending": "", "prev": None}

    def emit(piece, label):
        ctx = []
        for x in (page["name"], state["heading"], label):
            if x and x not in ctx:
                ctx.append(x)
        out.append({
            "text": f"[{' — '.join(ctx)}] {piece}",
            "key": f"{state['heading']}|{label}|{piece}".lower(),   # pour repérer les doublons
            "url": page["url"],
        })

    def flush_pending():
        # lignes courtes restées sans suite : on les garde quand même
        if state["pending"]:
            emit(state["pending"], "")
        state["pending"] = ""

    for line in page["lines"]:
        if line.startswith("## "):
            flush_pending()
            state["heading"], state["prev"] = line[3:].strip(), None
            continue
        if line == state["prev"]:             # ligne répétée (ex : nom du sponsor en double)
            continue
        state["prev"] = line
        if len(line) < min_len:
            state["pending"] = (state["pending"] + " " + line).strip()
            continue
        label, state["pending"] = state["pending"], ""
        for piece in _split(line, max_len):
            emit(piece, label)
    flush_pending()
    return out


def build_chunks(pages, min_len=20, max_len=350):
    """Retourne (liste de textes, liste d'URLs), sans doublons entre pages."""
    def order(p):
        if p["name"] in PAGE_PRIORITY:
            return PAGE_PRIORITY.index(p["name"])
        return 999 if p["name"] == "accueil" else 100

    chunks, urls, seen = [], [], set()
    for page in sorted(pages, key=order):
        for c in chunk_page(page, min_len, max_len):
            if c["key"] in seen:
                continue
            seen.add(c["key"])
            chunks.append(c["text"])
            urls.append(c["url"])
    return chunks, urls
