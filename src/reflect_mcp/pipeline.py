"""The reflective pipeline: generate -> heuristics -> critique -> decide.

This is the orchestration seam. It is deliberately free of any provider or MCP
import so it can be unit-tested end to end with `ScriptedLLMClient` and zero
network / API keys.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from reflect_mcp.critic import Critic, CriticError
from reflect_mcp.gate import GateConfig, decide
from reflect_mcp.generator import Generator
from reflect_mcp.heuristics import HeuristicReport, run_heuristics
from reflect_mcp.logging_config import log_stage, new_trace_id
from reflect_mcp.providers import LLMClient
from reflect_mcp.schema import (
    EXTRACTION_FIELDS,
    CritiqueResult,
    ExtractionResult,
    FieldVerdict,
    InvoiceData,
)


def salvage(exc: BaseException) -> dict[str, Any]:
    """The extra error-envelope keys for *exc*: ``data`` and/or ``trace_id``.

    Only a `CriticError` raised by `extract` carries the (unverified) Generator
    extraction; `isinstance` keeps any foreign exception that happens to have a
    ``.data`` attribute out of the envelope. ``trace_id`` is present only when a
    run started and tagged the exception (`_tag`), so an error row joins to its
    log lines; the `str` check ignores a foreign attribute of the same name, and
    a read that raises counts as absent so the tools still never raise.
    """
    extra: dict[str, Any] = {}
    if isinstance(exc, CriticError) and exc.data is not None:
        extra["data"] = exc.data
    try:
        trace_id = getattr(exc, "trace_id", None)
    except Exception:  # noqa: BLE001 - a raising trace_id read is treated as absent
        trace_id = None
    if isinstance(trace_id, str):
        extra["trace_id"] = trace_id
    return extra


def _tag(exc: BaseException, trace_id: str) -> None:
    """Best-effort: stamp the run's *trace_id* on an exception escaping a run.

    The caller re-raises the same object, so the library contract (type, call
    count) is untouched; an exception type that refuses attributes (``__slots__``,
    a read-only property) simply stays untagged rather than being masked.
    """
    try:
        exc.trace_id = trace_id  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - an exception type that refuses attributes stays untagged
        pass


class ReflectivePipeline:
    def __init__(
        self,
        generator: Generator | None,
        critic: Critic | None,
        gate_config: GateConfig | None = None,
    ) -> None:
        self.generator = generator
        self.critic = critic
        self.gate_config = gate_config or GateConfig()

    def extract(self, text: str) -> ExtractionResult:
        if self.generator is None:
            # A validate-only pipeline has no Generator; fail loudly before any model call.
            raise RuntimeError("cannot extract: pipeline was built without a Generator")
        trace_id = new_trace_id()
        log_stage("generate.start", trace_id, input_chars=len(text))

        try:
            data = self.generator.generate(text, trace_id=trace_id)
        except Exception as exc:
            _tag(exc, trace_id)
            raise
        log_stage(
            "generate.done",
            trace_id,
            fields={k: v for k, v in data.model_dump().items() if v is not None},
        )

        try:
            return self._verify(text, data, trace_id)
        except Exception as exc:
            if isinstance(exc, CriticError):  # keep the paid extraction: re-verify, don't re-extract
                exc.data = data.model_dump()
            _tag(exc, trace_id)
            raise

    def validate(self, text: str, data: InvoiceData | Mapping[str, Any]) -> ExtractionResult:
        """Verify pre-extracted data, skipping the Generator; a dict/envelope gets the CLI/MCP key check."""
        if not isinstance(data, InvoiceData):  # Rejected before a trace id: no run starts.
            data = InvoiceData.model_validate(data, context={"caller": True})
        trace_id = new_trace_id()
        log_stage("validate.start", trace_id, input_chars=len(text))
        try:
            return self._verify(text, data, trace_id)
        except Exception as exc:
            _tag(exc, trace_id)
            raise

    def _verify(self, text: str, data: InvoiceData, trace_id: str) -> ExtractionResult:
        """Shared path: heuristics → critique, or one ``critic.skipped`` reason → gate.

        Heuristics always run: with the Critic off they are the only check left.
        """
        heuristics = run_heuristics(text, data)
        log_stage("heuristics.done", trace_id, factors=heuristics.factors)

        skip_reason: str | None = None
        if self.critic is None:
            skip_reason = "heuristics_only"
        elif _heuristics_doom_all(heuristics, data, self.gate_config.field_threshold):
            skip_reason = "all_fields_doomed"
        critic_ran = skip_reason is None
        if self.critic is not None and critic_ran:
            critique = self.critic.critique(text, data, trace_id=trace_id)
            log_stage(
                "critique.done",
                trace_id,
                overall_confidence=critique.overall_confidence,
                field_verdicts={v.field: v.confidence for v in critique.field_verdicts},
            )
        else:
            critique = _neutral_critique(data)
            log_stage("critic.skipped", trace_id, reason=skip_reason)

        result = decide(
            data, critique, heuristics, trace_id, self.gate_config, critic_ran=critic_ran
        )
        log_stage(
            "decide.done",
            trace_id,
            status=result.status,
            flagged=[f.field for f in result.flagged_fields],
            overall_confidence=result.overall_confidence,
        )
        return result


def build_default_pipeline(
    gate_config: GateConfig | None = None,
    *,
    max_retries: int = 1,
    critic_enabled: bool = True,
    generator_enabled: bool = True,
    client_factory: Callable[[str], LLMClient] | None = None,
) -> ReflectivePipeline:
    """Wire up a pipeline against real providers (env-configured).

    Imported lazily so tests never touch provider SDKs. ``generator_enabled=False``
    is for validate-only callers: building an unused Generator client costs a
    connection pool per call, and with the Critic also off it would make a
    zero-model heuristics-only check fail when no provider SDK is installed.
    ``client_factory`` lets the MCP tools reuse memoised clients across calls; the
    default builds fresh ones, which suits the one-shot CLI process.
    """
    from reflect_mcp.providers import build_client

    if client_factory is not None:
        build_client = client_factory

    generator: Generator | None = None
    if generator_enabled:
        gen_client: LLMClient = build_client("generator")
        generator = Generator(gen_client, max_retries=max_retries)
    critic: Critic | None = None
    if critic_enabled:
        crit_client: LLMClient = build_client("critic")
        critic = Critic(crit_client, max_retries=max_retries)
    return ReflectivePipeline(generator, critic, gate_config)


def _heuristics_doom_all(
    heuristics: HeuristicReport,
    data: InvoiceData,
    field_threshold: float,
) -> bool:
    """Return True when the Critic cannot change the gate outcome.

    The gate uses ``combined = critic_conf × heuristic_factor`` with
    ``critic_conf ≤ 1.0``. So when *every* non-null field's factor is already
    below ``field_threshold``, even a perfect Critic score cannot lift any field
    above the threshold — the result is ``needs_review`` regardless.

    Empty extractions (all-null) are NOT short-circuited: the Critic's
    ``overall_confidence`` may independently trigger ``needs_review``.
    """
    non_null_fields = [f for f in EXTRACTION_FIELDS if getattr(data, f) is not None]
    if not non_null_fields:
        return False
    return all(
        heuristics.factor_for(f) < field_threshold for f in non_null_fields
    )


def _neutral_critique(data: InvoiceData) -> CritiqueResult:
    """Synthesize a neutral critique for heuristic-only mode.

    Every non-null field gets confidence 1.0, so the gate's multiplicative
    rule degenerates to pure heuristic factors.
    """
    verdicts = [
        FieldVerdict(field=field, confidence=1.0)
        for field in type(data).model_fields
        if getattr(data, field) is not None
    ]
    return CritiqueResult(
        field_verdicts=verdicts,
        overall_confidence=1.0,
        summary="",
    )
