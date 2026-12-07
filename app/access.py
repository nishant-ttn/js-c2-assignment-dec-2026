"""Team-to-document access rules. The single choke point for visibility."""

from __future__ import annotations

# Team on the API key -> document team tags that key may see.
TEAM_ACCESS: dict[str, frozenset[str]] = {
    "hr": frozenset({"hr", "all"}),
    "finance": frozenset({"finance", "all"}),
    "general": frozenset({"all"}),
}


def allowed_tags(team: str) -> frozenset[str] | None:
    """Return the document tags a team may see, or None for an unknown team."""
    return TEAM_ACCESS.get(team)
