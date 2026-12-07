"""Write the agent's LangGraph diagram (Mermaid) to docs/graph.md."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.agent.graph import build_graph  # noqa: E402


def main() -> int:
    # Graph structure does not call the model, so no client is needed to draw it.
    graph = build_graph(llm=None, retrieve_fn=lambda query: [])  # type: ignore[arg-type]
    mermaid = graph.get_graph().draw_mermaid()
    out = ROOT / "docs" / "graph.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"# Agent graph\n\n```mermaid\n{mermaid}```\n", encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
