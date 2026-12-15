
"""Combined medical evidence retriever over PubMed and WHO guidelines."""

from __future__ import annotations

from typing import Any, Callable

from .pubmed import keywords, pubmed_search
from .who_guidelines import WHOGuidelineRetriever


class EvidenceRetriever:
    """Retrieve PubMed and WHO evidence independently."""

    def __init__(
        self,
        pubmed_fn: Callable[[str, int], list[dict[str, Any]]] = pubmed_search,
        who_retriever: WHOGuidelineRetriever | None = None,
    ) -> None:
        self.pubmed_fn = pubmed_fn
        self.who_retriever = who_retriever or WHOGuidelineRetriever()

    def retrieve(
        self,
        question: str,
        claim: str,
        pubmed_n: int = 5,
        who_k: int = 2,
    ) -> dict[str, Any]:

        query = f"{keywords(question, 5)} {keywords(claim, 8)}".strip()

        # Retrieve PubMed evidence independently.
        pubmed_articles = []
        pubmed_error = None

        try:
            pubmed_articles = self.pubmed_fn(query, pubmed_n) or []
        except Exception as exc:
            pubmed_error = str(exc)
            print(f"[WARNING] PubMed unavailable: {exc}")

        # Always attempt WHO retrieval, even if PubMed fails.
        who_passages = []
        who_error = None

        try:
            who_passages = (
                self.who_retriever.search(
                    f"{question} {claim}".strip(),
                    top_k=who_k,
                ) or []
            )
        except Exception as exc:
            who_error = str(exc)
            print(f"[WARNING] WHO retrieval unavailable: {exc}")

        return {
            "pubmed_articles": pubmed_articles,
            "who_passages": who_passages,
            "pubmed_available": bool(pubmed_articles),
            "who_available": bool(who_passages),
            "pubmed_error": pubmed_error,
            "who_error": who_error,
        }
