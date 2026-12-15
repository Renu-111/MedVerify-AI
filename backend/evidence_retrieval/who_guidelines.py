"""WHO guidelines collector and local evidence retriever.

Collects publicly accessible guideline metadata and text from the official WHO
publications guidelines portal (https://www.who.int/publications/guidelines)
and indexes retrieved passages for claim-level medical evidence matching.
Never fabricates recommendations; only stores and returns text extracted from
fetched WHO pages/documents.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

WHO_GUIDELINES_URL = "https://www.who.int/publications/guidelines"
DEFAULT_HEADERS = {
    "User-Agent": "MedVerify-AI/1.0 (Academic NLP Hackathon Research; +https://www.who.int/publications/guidelines)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/json;q=0.8,*/*;q=0.7",
}


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _extract_year(date_str: str) -> str:
    match = re.search(r"(19|20)\d{2}", date_str or "")
    return match.group(0) if match else ""


def _extract_pdf_text(pdf_bytes: bytes, max_pages: int = 12) -> str:
    """Extract text from a downloaded WHO PDF when pypdf is installed."""
    try:
        from pypdf import PdfReader
    except ImportError:
        return ""

    try:
        reader = PdfReader(BytesIO(pdf_bytes))
        pages_text = []
        for page in reader.pages[:max_pages]:
            txt = page.extract_text() or ""
            if txt.strip():
                pages_text.append(_clean_text(txt))
        return "\n".join(pages_text)
    except Exception as exc:
        logger.warning("Failed to parse WHO PDF bytes: %s", exc)
        return ""


def _parse_who_item_page(html: str, url: str) -> dict[str, Any]:
    """Extract title, publication date, summary, body text, and PDF links from a WHO page."""
    soup = BeautifulSoup(html, "lxml")

    title = ""
    for selector in ("h1", "meta[property='og:title']", "title"):
        node = soup.select_one(selector)
        if node:
            title = node.get("content", "") if node.name == "meta" else node.get_text(" ", strip=True)
            title = _clean_text(title)
            if title:
                break

    pub_date = ""
    for selector in (
        "meta[name='DC.date.issued']",
        "meta[property='article:published_time']",
        ".sf-publications-wide__date",
        ".timestamp",
        "time",
    ):
        node = soup.select_one(selector)
        if node:
            pub_date = node.get("content", "") if node.name == "meta" else node.get_text(" ", strip=True)
            pub_date = _clean_text(pub_date)
            if pub_date:
                break

    description = ""
    meta_desc = soup.select_one("meta[name='description'], meta[property='og:description']")
    if meta_desc:
        description = _clean_text(meta_desc.get("content", ""))

    # Extract main content paragraphs without navigation/footer boilerplate
    content_root = (
        soup.select_one("article")
        or soup.select_one(".sf-detail-body-wrapper")
        or soup.select_one("main")
        or soup.body
    )
    paragraphs: list[str] = []
    if content_root:
        for tag in content_root.select("p, li"):
            text = _clean_text(tag.get_text(" ", strip=True))
            if len(text.split()) >= 8:
                paragraphs.append(text)

    pdf_links: list[str] = []
    for a_tag in soup.select("a[href]"):
        href = a_tag.get("href", "").strip()
        if not href:
            continue
        full_url = urljoin(url, href)
        if ".pdf" in full_url.lower() or "iris.who.int/bitstream" in full_url.lower():
            if full_url not in pdf_links:
                pdf_links.append(full_url)

    extracted_text = "\n".join(dict.fromkeys(([description] if description else []) + paragraphs))

    return {
        "title": title,
        "publication_date": pub_date,
        "year": _extract_year(pub_date),
        "url": url,
        "pdf_urls": pdf_links[:3],
        "extracted_text": extracted_text,
    }


def _discover_guideline_links(index_html: str, base_url: str) -> list[dict[str, str]]:
    """Find WHO guideline publication links on the official WHO guidelines page."""
    soup = BeautifulSoup(index_html, "lxml")
    candidates: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for a_tag in soup.select("a[href]"):
        href = a_tag.get("href", "").strip()
        if not href:
            continue
        full_url = urljoin(base_url, href).split("#")[0]
        parsed = urlparse(full_url)
        if parsed.netloc and "who.int" not in parsed.netloc:
            continue

        is_guideline_item = any(
            marker in parsed.path
            for marker in ("/publications/i/item/", "/publications/m/item/", "/publications/who-guidelines")
        ) or full_url.lower().endswith(".pdf")

        if not is_guideline_item:
            continue
        if full_url in seen_urls:
            continue
        seen_urls.add(full_url)

        link_text = _clean_text(a_tag.get_text(" ", strip=True))
        candidates.append({"url": full_url, "link_title": link_text})

    return candidates


def _query_who_publications_api(session: requests.Session, limit: int = 20, timeout: int = 20) -> list[dict[str, str]]:
    """Query WHO's public Sitefinity publications search endpoint if available."""
    api_candidates = [
        "https://www.who.int/api/hubs/publications?$top={limit}&$orderby=PublicationDateAndTime%20desc",
        "https://www.who.int/api/publications/guidelines?$top={limit}",
    ]
    found: list[dict[str, str]] = []
    for template in api_candidates:
        url = template.format(limit=limit)
        try:
            resp = session.get(url, headers=DEFAULT_HEADERS, timeout=timeout)
            if resp.status_code != 200 or "json" not in resp.headers.get("content-type", "").lower():
                continue
            payload = resp.json()
            items = payload.get("value") if isinstance(payload, dict) else payload
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                item_url = item.get("ItemDefaultUrl") or item.get("UrlName") or ""
                if item_url and not item_url.startswith("http"):
                    item_url = urljoin("https://www.who.int/publications/i/item/", item_url.lstrip("/"))
                if not item_url:
                    continue
                found.append(
                    {
                        "url": item_url,
                        "link_title": _clean_text(str(item.get("Title", ""))),
                        "publication_date": _clean_text(str(item.get("PublicationDateAndTime", ""))),
                    }
                )
            if found:
                return found
        except Exception:
            continue
    return found


def collect_who_guidelines(
    output_dir: str | Path,
    max_docs: int = 12,
    timeout: int = 20,
    download_pdfs: bool = True,
) -> dict[str, Any]:
    """Retrieve publicly accessible WHO guidelines and save extracted text + metadata.

    Saves:
    - `<output_dir>/guidelines_index.json`: structured list of guidelines and extracted text
    - `<output_dir>/raw/`: saved HTML/PDF payloads for reproducibility
    - `<output_dir>/source_status.json`: fetch status and diagnostic metadata
    """
    out_path = Path(output_dir)
    raw_dir = out_path / "raw"
    out_path.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    status: dict[str, Any] = {
        "source": "World Health Organization (WHO) Guidelines",
        "official_url": WHO_GUIDELINES_URL,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "status": "unknown",
        "documents_saved": 0,
        "errors": [],
    }

    session = requests.Session()
    candidates: list[dict[str, str]] = []

    try:
        resp = session.get(WHO_GUIDELINES_URL, headers=DEFAULT_HEADERS, timeout=timeout)
        resp.raise_for_status()
        (raw_dir / "guidelines_landing.html").write_text(resp.text, encoding="utf-8")
        candidates.extend(_discover_guideline_links(resp.text, WHO_GUIDELINES_URL))
    except Exception as exc:
        status["errors"].append(f"Landing page fetch failed: {exc}")

    if len(candidates) < max_docs:
        api_items = _query_who_publications_api(session, limit=max_docs * 2, timeout=timeout)
        existing_urls = {c["url"] for c in candidates}
        for item in api_items:
            if item["url"] not in existing_urls:
                candidates.append(item)
                existing_urls.add(item["url"])

    documents: list[dict[str, Any]] = []
    for idx, item in enumerate(candidates[:max_docs], start=1):
        doc_url = item["url"]
        try:
            doc_resp = session.get(doc_url, headers=DEFAULT_HEADERS, timeout=timeout)
            doc_resp.raise_for_status()
            content_type = doc_resp.headers.get("content-type", "").lower()

            if "pdf" in content_type or doc_url.lower().endswith(".pdf"):
                pdf_file = raw_dir / f"who_doc_{idx:02d}.pdf"
                pdf_file.write_bytes(doc_resp.content)
                text = _extract_pdf_text(doc_resp.content)
                documents.append(
                    {
                        "id": f"WHO-{idx:02d}",
                        "source": "WHO",
                        "title": item.get("link_title") or f"WHO Guideline {idx}",
                        "publication_date": item.get("publication_date", ""),
                        "year": _extract_year(item.get("publication_date", "")),
                        "url": doc_url,
                        "document_type": "pdf",
                        "local_raw_file": str(pdf_file.relative_to(out_path)),
                        "extracted_text": text,
                    }
                )
            else:
                html_file = raw_dir / f"who_doc_{idx:02d}.html"
                html_file.write_text(doc_resp.text, encoding="utf-8")
                parsed = _parse_who_item_page(doc_resp.text, doc_url)
                if not parsed["title"]:
                    parsed["title"] = item.get("link_title") or f"WHO Guideline {idx}"
                if not parsed["publication_date"] and item.get("publication_date"):
                    parsed["publication_date"] = item["publication_date"]
                    parsed["year"] = _extract_year(item["publication_date"])

                # Optionally enrich with text from linked official WHO PDF if HTML summary is short
                if download_pdfs and parsed["pdf_urls"] and len(parsed["extracted_text"]) < 400:
                    try:
                        pdf_resp = session.get(parsed["pdf_urls"][0], headers=DEFAULT_HEADERS, timeout=timeout)
                        if pdf_resp.status_code == 200 and "pdf" in pdf_resp.headers.get("content-type", "").lower():
                            pdf_file = raw_dir / f"who_doc_{idx:02d}.pdf"
                            pdf_file.write_bytes(pdf_resp.content)
                            pdf_text = _extract_pdf_text(pdf_resp.content)
                            if pdf_text:
                                parsed["extracted_text"] = (parsed["extracted_text"] + "\n" + pdf_text).strip()
                    except Exception as pdf_exc:
                        status["errors"].append(f"PDF enrichment skipped for {doc_url}: {pdf_exc}")

                if parsed["extracted_text"]:
                    documents.append(
                        {
                            "id": f"WHO-{idx:02d}",
                            "source": "WHO",
                            "title": parsed["title"],
                            "publication_date": parsed["publication_date"],
                            "year": parsed["year"],
                            "url": doc_url,
                            "pdf_urls": parsed["pdf_urls"],
                            "document_type": "html",
                            "local_raw_file": str(html_file.relative_to(out_path)),
                            "extracted_text": parsed["extracted_text"],
                        }
                    )
        except Exception as exc:
            status["errors"].append(f"Failed fetching {doc_url}: {exc}")

    index_path = out_path / "guidelines_index.json"
    index_path.write_text(json.dumps(documents, indent=2, ensure_ascii=False), encoding="utf-8")

    status["documents_saved"] = len(documents)
    status["candidates_discovered"] = len(candidates)
    status["status"] = "success" if documents else ("unavailable" if status["errors"] else "empty")
    (out_path / "source_status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
    return status


class WHOGuidelineRetriever:
    """Search locally collected WHO guideline texts using TF-IDF similarity."""

    def __init__(self, guidelines_dir: str | Path | None = None) -> None:
        if guidelines_dir is None:
            guidelines_dir = Path(__file__).resolve().parents[2] / "datasets" / "who_guidelines"
        self.guidelines_dir = Path(guidelines_dir)
        self.passages: list[dict[str, str]] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._load_index()

    def _load_index(self) -> None:
        index_file = self.guidelines_dir / "guidelines_index.json"
        if not index_file.exists():
            return

        try:
            docs = json.loads(index_file.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not load WHO guidelines index %s: %s", index_file, exc)
            return

        for doc in docs:
            text = doc.get("extracted_text", "")
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
                clean = _clean_text(sentence)
                if len(clean.split()) >= 6:
                    self.passages.append(
                        {
                            "id": doc.get("id", "WHO"),
                            "source": "WHO",
                            "title": doc.get("title", "WHO Guideline"),
                            "publication_date": doc.get("publication_date", ""),
                            "year": doc.get("year", ""),
                            "url": doc.get("url", WHO_GUIDELINES_URL),
                            "sentence": clean,
                        }
                    )

        if self.passages:
            self._vectorizer = TfidfVectorizer(stop_words="english", max_features=10000)
            self._matrix = self._vectorizer.fit_transform([p["sentence"] for p in self.passages])

    def search(self, query: str, top_k: int = 3, min_score: float = 0.12) -> list[dict[str, Any]]:
        """Return the top-k matching WHO guideline sentences for a query/claim."""
        if not self.passages or self._vectorizer is None or self._matrix is None or not query.strip():
            return []

        q_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self._matrix).ravel()
        top_indices = scores.argsort()[::-1][:top_k]

        results: list[dict[str, Any]] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score < min_score:
                continue
            passage = dict(self.passages[int(idx)])
            passage["score"] = round(score, 4)
            results.append(passage)
        return results
