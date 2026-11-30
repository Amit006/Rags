from langchain_core.documents import Document


def test_extract_text_string():
    from shared.utils import _extract_text
    assert _extract_text("hello") == "hello"


def test_extract_text_blocks():
    from shared.utils import _extract_text
    blocks = [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}]
    assert _extract_text(blocks) == "hello world"


def test_rrf_merge_deduplicates():
    from shared.utils import _rrf_merge
    doc = Document(page_content="same", metadata={})
    result = _rrf_merge([[doc], [doc]])
    assert len(result) == 1


def test_dedup():
    from shared.utils import _dedup
    doc = Document(page_content="same", metadata={})
    result = _dedup([doc, doc])
    assert len(result) == 1


def test_chunk_text_produces_chunks():
    from shared.utils import chunk_text
    chunks = chunk_text("word " * 300, {"source": "test"})
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "test" for c in chunks)
