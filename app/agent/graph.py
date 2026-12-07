"""LangGraph agent: route -> retrieve -> grade -> (rewrite once) -> answer | refuse.

The agent never chooses the team. `retrieve_fn` is bound by the service layer to
the caller's key, so every excerpt the model sees is already access-filtered.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agent.prompts import ANSWER_SYSTEM, GRADE_SYSTEM, REWRITE_SYSTEM, ROUTE_SYSTEM
from app.config import NOT_FOUND_MESSAGE
from app.llm import LLMError, OllamaClient
from app.retrieval.search import Hit, is_recap

MAX_REWRITES = 1
MAX_QUERY_CHARS = 300
EXCERPT_CHARS = 1200


class AgentState(TypedDict, total=False):
    question: str
    query: str
    rewrite_count: int
    hits: list[Hit]
    answerable: bool
    relevant: bool
    answer: str
    citations: list[dict[str, str]]
    found: bool


def _excerpts(hits: list[Hit]) -> str:
    return "\n\n".join(
        f'<excerpt id="S{i}" section="{hit.chunk.citation}">\n'
        f"{hit.chunk.text[:EXCERPT_CHARS]}\n"
        "</excerpt>"
        for i, hit in enumerate(hits, start=1)
    )


def _refusal() -> dict[str, Any]:
    return {"answer": NOT_FOUND_MESSAGE, "citations": [], "found": False}


def build_graph(
    llm: OllamaClient,
    retrieve_fn: Callable[[str], list[Hit]],
):
    def route(state: AgentState) -> dict[str, Any]:
        try:
            answerable = llm.chat_json(ROUTE_SYSTEM, state["question"]).get("answerable") is True
        except LLMError:
            answerable = True  # let retrieval and grading decide
        return {"answerable": answerable, "query": state["question"], "rewrite_count": 0}

    def retrieve(state: AgentState) -> dict[str, Any]:
        return {"hits": retrieve_fn(state["query"])}

    def grade(state: AgentState) -> dict[str, Any]:
        hits = state.get("hits", [])
        if not hits:
            return {"relevant": False}
        user = f"Question: {state['question']}\n\n{_excerpts(hits)}"
        try:
            relevant = llm.chat_json(GRADE_SYSTEM, user).get("relevant") is True
        except LLMError:
            relevant = False
        return {"relevant": relevant}

    def rewrite(state: AgentState) -> dict[str, Any]:
        try:
            new_query = llm.chat_text(REWRITE_SYSTEM, state["question"])
        except LLMError:
            new_query = ""
        query = new_query.strip()[:MAX_QUERY_CHARS] or state["query"]
        return {"query": query, "rewrite_count": state.get("rewrite_count", 0) + 1}

    def answer(state: AgentState) -> dict[str, Any]:
        # Policy text is the authority. FAQ and appendix excerpts only repeat it, so they come last
        # (still available) and the answer cites the policy section first. Stable sort.
        hits = sorted(state.get("hits", []), key=lambda hit: is_recap(hit.chunk))
        labels = {f"S{i}": hit for i, hit in enumerate(hits, start=1)}
        user = f"Question: {state['question']}\n\n{_excerpts(hits)}"
        try:
            data = llm.chat_json(ANSWER_SYSTEM, user)
        except LLMError:
            return _refusal()

        cited = data.get("citations", [])
        text = str(data.get("answer", "")).strip()
        if data.get("answerable") is not True or not text or not isinstance(cited, list):
            return _refusal()

        # Every citation must refer to an excerpt that was actually retrieved.
        chosen: list[dict[str, str]] = []
        for label in cited:
            hit = labels.get(str(label).strip())
            if hit is None:
                return _refusal()
            item = {
                "doc_id": hit.chunk.doc_id,
                "title": hit.chunk.title,
                "section": hit.chunk.section_title,
            }
            if item not in chosen:
                chosen.append(item)
        if not chosen:
            return _refusal()
        return {"answer": text, "citations": chosen, "found": True}

    def refuse(state: AgentState) -> dict[str, Any]:
        return _refusal()

    def after_route(state: AgentState) -> str:
        return "retrieve" if state.get("answerable") else "refuse"

    def after_grade(state: AgentState) -> str:
        if state.get("relevant"):
            return "answer"
        if state.get("rewrite_count", 0) < MAX_REWRITES:
            return "rewrite"
        return "refuse"

    def after_answer(state: AgentState) -> str:
        return "end" if state.get("found") else "refuse"

    graph = StateGraph(AgentState)
    graph.add_node("route", route)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("answer", answer)
    graph.add_node("refuse", refuse)

    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", after_route, {"retrieve": "retrieve", "refuse": "refuse"})
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        after_grade,
        {"answer": "answer", "rewrite": "rewrite", "refuse": "refuse"},
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_conditional_edges("answer", after_answer, {"end": END, "refuse": "refuse"})
    graph.add_edge("refuse", END)
    return graph.compile()


def run_agent(
    llm: OllamaClient,
    retrieve_fn: Callable[[str], list[Hit]],
    question: str,
) -> dict[str, Any]:
    graph = build_graph(llm, retrieve_fn)
    final = graph.invoke({"question": question})
    return {
        "answer": final.get("answer", NOT_FOUND_MESSAGE),
        "citations": final.get("citations", []),
        "found": bool(final.get("found", False)),
    }
