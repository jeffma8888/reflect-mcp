"""Generator stage: LLM call (with configurable retry) -> typed `InvoiceData`."""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from reflect_mcp.parsing import ParseError, complete_parsed, load_prompt
from reflect_mcp.providers import LLMClient
from reflect_mcp.schema import InvoiceData

GENERATOR_SYSTEM = load_prompt("generator.txt")

_AMOUNT_FIELDS = ("subtotal", "tax", "total")

# A model often copies the document's grouping and currency marker into a JSON
# amount. Only unambiguous forms match: a group needs a fraction (`1,234` could
# be EU 1.234) and ASCII digits/spaces only, so anything else still retries.
_NEAR_MISS_AMOUNT_RE = re.compile(
    r"(?P<sign>-)?(?:[$£€¥]|[A-Z]{3} ?)?(?(sign)|(?P<sign2>-)?)"  # one minus, either side
    r"(?P<number>\d{1,3}(?:,\d{3})+\.\d+|\d{1,3}(?: \d{3})+\.\d+|\d+(?:\.\d+)?)"
    r"(?: ?[A-Z]{3})?",
    re.ASCII,
)


def _coerce_amounts(reply: dict[str, Any]) -> dict[str, Any]:
    """Turn near-miss amount strings in a Generator reply into floats.

    Without this, the float schema rejects `"$1,234.50"` and the retry policy
    pays a second full Generator call plus a sleep for a formatting quirk.
    The number is still grounded by the heuristics and graded by the Critic,
    and caller data never passes through here, so `validate` stays strict.
    A reply wrapped in one non-field key (`{"invoice": {...}}`) is read as its
    inner object if that shares a field; `extra="ignore"` would make it all-null.
    """
    fields, inner = InvoiceData.model_fields, next(iter(reply.values())) if len(reply) == 1 else None
    if isinstance(inner, dict) and not reply.keys() & fields and inner.keys() & fields:
        reply = inner  # one level only: a nested wrapper has no field key and stays all-null
    return {**reply, **{f: _near_miss_amount(reply[f]) for f in _AMOUNT_FIELDS if f in reply}}


def _near_miss_amount(value: Any) -> Any:
    """Return the float a near-miss amount string means, else `value` as is."""
    match = _NEAR_MISS_AMOUNT_RE.fullmatch(value.strip()) if isinstance(value, str) else None
    if match is None:
        return value
    number = float(match["number"].replace(",", "").replace(" ", ""))
    return -number if match["sign"] or match["sign2"] else number


class GeneratorError(RuntimeError):
    """Raised when the Generator's output cannot be coerced into InvoiceData."""


class Generator:
    """Extractor with retry. Validates the LLM output against the schema."""

    def __init__(self, client: LLMClient, *, max_retries: int = 1) -> None:
        self.client = client
        self.max_retries = max_retries

    def generate(self, text: str, trace_id: str = "") -> InvoiceData:
        """Extract `text`; `trace_id` tags retry logs so one call stays greppable."""
        user = f"Extract the invoice fields from this document:\n\n{text}"
        try:
            return complete_parsed(
                self.client,
                system=GENERATOR_SYSTEM,
                user=user,
                validate=lambda reply: InvoiceData.model_validate(_coerce_amounts(reply)),
                max_retries=self.max_retries,
                event="generate.retry",
                trace_id=trace_id,
            )
        except (ParseError, ValidationError) as exc:
            raise GeneratorError(
                f"Generator produced invalid extraction: {exc}"
            ) from exc
