"""The single source of truth for one turn's reply (DECISIONS.md D25).

The screen text and the writer's prompt used to be built from two different views of the turn, so the model
could deny knowing a price that was printed a line above. Now a TurnContext is built first, and BOTH the reply
the user reads (render) and the bundle the writer receives (writer_bundle) are serialised from it.
"""
from dataclasses import dataclass, field


@dataclass
class BlockContext:
    kind: str
    text: str  # exactly what is shown to the user for this block
    facts: dict | None = None  # extra structured facts for the writer (reasons); present only if the writer should comment
    places: list[str] = field(default_factory=list)  # attraction ids this block used (for citations and the sources line)
    used_weather: bool = False
    used_routing: bool = False


@dataclass
class TurnContext:
    restatement: str
    blocks: list[BlockContext]
    footer: str = ""  # the sources line, built by code
    trailer: str = ""  # a code-written note shown after the commentary (e.g. part of the request is unsupported)
    requested: list[dict] = field(default_factory=list)  # places the user named: {asked_as, resolved_to, status, reason}
    sources: dict[str, str] = field(default_factory=dict)  # source_id -> place name: the only ids that may be cited

    def shown_to_user(self) -> list[str]:
        """The exact strings on screen before the commentary. Both the reply and the writer prompt use these."""
        return [t for t in (self.restatement, *(b.text for b in self.blocks), self.trailer) if t]

    def shown_text(self) -> str:
        return "\n\n".join(self.shown_to_user())

    def wants_prose(self) -> bool:
        return any(b.facts for b in self.blocks)

    def writer_bundle(self, message: str) -> dict:
        return {"USER_MESSAGE": message[:300],
                "SHOWN_TO_USER": self.shown_to_user(),
                "FACTS": {"blocks": [b.facts for b in self.blocks if b.facts], "requested": self.requested, "sources": self.sources}}

    def render(self, commentary: str = "") -> str:
        shown = self.shown_to_user()
        # the trailer belongs after the commentary, everything else before it
        head = [t for t in shown if t != self.trailer]
        return "\n\n".join(p for p in (*head, commentary, self.trailer, self.footer) if p)
