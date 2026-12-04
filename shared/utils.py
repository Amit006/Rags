from __future__ import annotations
import hashlib
from langchain_core.documents import Document
from langchain_anthropic import ChatAnthropic
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _extract_text(content) -> str:
    if isinstance(content, list):
        return " ".join(
            block["text"] for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return content


def _rrf_merge(ranked_lists: list[list[Document]], k: int = 60) -> list[Document]:
    scores: dict[str, tuple[float, Document]] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = hashlib.md5(doc.page_content.encode()).hexdigest()
            prev_score, _ = scores.get(key, (0.0, doc))
            scores[key] = (prev_score + 1.0 / (k + rank), doc)
    return [doc for _, doc in sorted(scores.values(), key=lambda x: x[0], reverse=True)]


def _dedup(docs: list[Document]) -> list[Document]:
    seen: set[str] = set()
    unique = []
    for d in docs:
        h = hashlib.md5(d.page_content.encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(d)
    return unique


def _content_hash(doc: Document) -> str:
    return hashlib.md5(doc.page_content.encode()).hexdigest()


def llm() -> ChatAnthropic:
    return ChatAnthropic(model="claude-sonnet-5-5")


def chunk_text(
    raw_text: str,
    metadata: dict,
    size: int = 500,
    overlap: int = 50,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents([Document(page_content=raw_text, metadata=metadata)])
