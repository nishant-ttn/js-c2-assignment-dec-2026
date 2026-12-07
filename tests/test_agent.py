"""Agent graph behaviour: one rewrite at most, and citations must match retrieved excerpts."""

from app.agent.graph import run_agent
from app.config import NOT_FOUND_MESSAGE
from app.ingest.chunker import Chunk
from app.retrieval.search import Hit
from tests.fakes import FakeLLM


def _hit(section: str = "1.1") -> Hit:
    chunk = Chunk(
        chunk_id="c1", doc_id="leave-policy", title="Leave Policy", team="hr",
        date="2026-01-01", version="v2", is_latest=True, section_id=section,
        section_title="1.1 Entitlement", citation="Leave Policy > 1.1 Entitlement",
        text="Employees receive 24 days of annual leave per year.",
    )
    return Hit(chunk=chunk, score=0.9)


def test_rewrite_happens_at_most_once():
    llm = FakeLLM()
    llm.grade_relevant = False  # every grade says "not relevant"
    calls = []

    def retrieve(query):
        calls.append(query)
        return [_hit()]

    result = run_agent(llm, retrieve, "Something unrelated")
    assert len(calls) == 2  # original query + one rewrite
    assert result == {"answer": NOT_FOUND_MESSAGE, "citations": [], "found": False}


def test_citation_must_refer_to_a_retrieved_excerpt():
    llm = FakeLLM()
    llm.answer_citations = ["S9"]  # no such excerpt
    result = run_agent(llm, lambda q: [_hit()], "How many days of annual leave?")
    assert result["found"] is False
    assert result["answer"] == NOT_FOUND_MESSAGE


def test_valid_citation_is_returned_as_doc_and_section_only():
    llm = FakeLLM()
    result = run_agent(llm, lambda q: [_hit()], "How many days of annual leave?")
    assert result["found"] is True
    assert result["citations"] == [
        {"doc_id": "leave-policy", "title": "Leave Policy", "section": "1.1 Entitlement"}
    ]
    assert "text" not in result["citations"][0]


def test_no_hits_refuses_without_answering():
    llm = FakeLLM()
    result = run_agent(llm, lambda q: [], "What is the dress code?")
    assert result == {"answer": NOT_FOUND_MESSAGE, "citations": [], "found": False}
