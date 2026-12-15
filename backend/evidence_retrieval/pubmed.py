
"""PubMed NCBI E-utilities integration with retries and caching."""

from __future__ import annotations

import os
import re
import time
import xml.etree.ElementTree as ET
from functools import lru_cache
from typing import Any

import requests

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

STOP = set(
    "a an the of to in on for and or is are was were be been can may might should "
    "will with by as at from that this it its not no do does cause causes causing".split()
)

TIMEOUT = (10, 45)
MAX_ATTEMPTS = 3


def _ncbi_params(**extra: Any) -> dict[str, Any]:
    base = {
        "tool": "medverify-ai",
        "email": os.getenv("NCBI_EMAIL", ""),
        "api_key": os.getenv("NCBI_API_KEY", ""),
    }
    return {k: v for k, v in {**base, **extra}.items() if v}


def _get(path: str, **params: Any) -> requests.Response:
    """Perform a PubMed request with limited retries."""
    url = f"{EUTILS}/{path}"

    for attempt in range(MAX_ATTEMPTS):
        try:
            response = requests.get(
                url,
                params=_ncbi_params(**params),
                timeout=TIMEOUT,
            )

            if response.status_code == 429 or response.status_code >= 500:
                response.raise_for_status()

            response.raise_for_status()
            return response

        except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
            if attempt == MAX_ATTEMPTS - 1:
                raise

            time.sleep(2 ** attempt)

    raise RuntimeError("PubMed request failed after retries.")


def keywords(text: str, k: int = 10) -> str:
    words = [
        w for w in re.findall(r"[A-Za-z0-9\-]+", text.lower())
        if w not in STOP and len(w) > 2
    ]
    return " ".join(list(dict.fromkeys(words))[:k])


@lru_cache(maxsize=128)
def _cached_pubmed_search(query: str, n: int) -> tuple:
    """Cache successful PubMed search results."""
    ids = _get(
        "esearch.fcgi",
        db="pubmed",
        term=query,
        retmax=n,
        retmode="json",
        sort="relevance",
    ).json()["esearchresult"]["idlist"]

    if not ids:
        return ()

    root = ET.fromstring(
        _get(
            "efetch.fcgi",
            db="pubmed",
            id=",".join(ids),
            retmode="xml",
        ).content
    )

    articles = []

    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//PMID")
        abstract = " ".join(
            "".join(t.itertext())
            for t in art.findall(".//Abstract/AbstractText")
        ).strip()

        if not abstract:
            continue

        title_node = art.find(".//ArticleTitle")
        title = "".join(title_node.itertext()).strip() if title_node is not None else ""
        journal = art.findtext(".//Journal/Title") or ""

        year = (
            art.findtext(".//JournalIssue/PubDate/Year")
            or (art.findtext(".//JournalIssue/PubDate/MedlineDate") or "")[:4]
        )

        month = art.findtext(".//JournalIssue/PubDate/Month") or ""
        pub_info = f"{journal} ({year})".strip() if journal else year

        articles.append({
            "source": "PubMed",
            "pmid": pmid,
            "title": title,
            "abstract": abstract,
            "journal": journal,
            "year": year,
            "publication_date": f"{year} {month}".strip(),
            "publication_info": pub_info,
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })

    return tuple(articles)


def pubmed_search(query: str, n: int = 5) -> list[dict[str, Any]]:
    """Search PubMed and return articles. Failures are reported to the caller."""
    if not query or not query.strip():
        return []

    try:
        results = _cached_pubmed_search(query.strip(), n)
        return [dict(article) for article in results]
    except (requests.RequestException, ET.ParseError, ValueError, KeyError) as exc:
        print(f"[PubMed warning] Retrieval failed: {exc}")
        return []


def best_sentences(
    claim: str,
    arts: list[dict[str, Any]],
    top: int = 3,
) -> list[tuple[float, str, dict[str, Any]]]:
    """Rank abstract sentences by keyword overlap against a claim."""
    cw = set(keywords(claim, 30).split())
    cands = []

    for art in arts:
        for sent in re.split(r"(?<=[.!?])\s+", art.get("abstract", "")):
            sw = set(keywords(sent, 60).split())
            if sw:
                cands.append((len(cw & sw) / (len(cw) or 1), sent, art))

    return sorted(cands, key=lambda x: -x[0])[:top]
