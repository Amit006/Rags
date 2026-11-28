"""
News dataset loader for RAG pipeline.

Reads data/News_Category_Dataset_v3.json (JSONL, 209K HuffPost articles).
Each article has: link, headline, category, short_description, authors, date.

page_content = "HEADLINE: {headline}\n\n{short_description}"
metadata     = {source, category, authors, date, link}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from langchain_core.documents import Document

_DATA_FILE = Path(__file__).parent / "data" / "News_Category_Dataset_v3.json"


def _iter_articles() -> Iterator[dict]:
    with _DATA_FILE.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_news_documents(
    limit: int = 500,
    categories: list[str] | None = None,
) -> list[Document]:
    """
    Load articles from the HuffPost news dataset as LangChain Documents.

    Args:
        limit:      Max number of articles to return (default 500).
                    Loading all 209K articles is too slow for a live endpoint —
                    use a batch job for full ingestion.
        categories: Optional list of category strings to filter by (case-insensitive).
                    E.g. ["POLITICS", "TECH"] — None means all categories.

    Returns:
        List of Document objects ready for ingest_graph or add_documents().
    """
    if not _DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found at {_DATA_FILE}. "
            "Download News_Category_Dataset_v3.json and place it in data/."
        )

    filter_cats: set[str] | None = (
        {c.upper() for c in categories} if categories else None
    )

    docs: list[Document] = []
    for article in _iter_articles():
        if filter_cats and article.get("category", "").upper() not in filter_cats:
            continue

        content = f"HEADLINE: {article['headline']}\n\n{article.get('short_description', '')}"
        doc = Document(
            page_content=content,
            metadata={
                "source":   "huffpost_news",
                "category": article.get("category", ""),
                "authors":  article.get("authors", ""),
                "date":     article.get("date", ""),
                "link":     article.get("link", ""),
            },
        )
        docs.append(doc)
        if len(docs) >= limit:
            break

    return docs


def available_categories() -> list[str]:
    """Return sorted list of all unique categories in the dataset."""
    cats: set[str] = set()
    for article in _iter_articles():
        cats.add(article.get("category", "UNKNOWN"))
    return sorted(cats)
