"""Optional trend enrichment stage for merged clip candidates."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from threading import Event
from typing import Any

from clipfinder.context_estimate import context_overflow_message
from clipfinder.llm.base import ContextLengthError, LLMProvider, CandidateClip
from clipfinder.progress import AnalysisCancelled, ProgressCallback, check_cancelled, report_progress

LOGGER = logging.getLogger(__name__)


def run_trends_stage(
    candidates: list[CandidateClip],
    llm_provider: LLMProvider,
    context: str,
    settings: dict[str, Any],
    cache_dir: Path,
    output_path: Path,
    database_path: Path,
    on_progress: ProgressCallback | None = None,
    cancel_event: Event | None = None,
    context_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract and look up trends without changing candidates or their scores."""
    report_progress(on_progress, "trends", 0, "Preparing trend lookup")
    signals: list[dict[str, Any]] = []
    terms_payload: list[dict[str, Any]] = []
    relevance: list[dict[str, Any]] = []
    candidate_payload: list[dict[str, Any]] = []
    warnings: list[str] = []
    active_step = "trend term extraction"

    def warn(message: str) -> None:
        if message not in warnings:
            warnings.append(message)
            LOGGER.warning(message)

    try:
        check_cancelled(cancel_event)
        config = dict(settings)
        prioritized = sorted(candidates, key=lambda item: (-item.score, item.start_seconds))[
            :max(0, int(config.get("max_candidates_for_trends", 30)))
        ]
        signature = _stage_signature(prioritized, context, llm_provider, config)
        if output_path.is_file():
            try:
                cached_payload = json.loads(output_path.read_text(encoding="utf-8"))
                if not _valid_stage_cache(cached_payload):
                    warn(f"Ignoring corrupt or stale trend-stage cache at {output_path}; rebuilding it.")
                elif cached_payload.get("signature") == signature:
                    from clipfinder.trends.cache import TrendCache
                    from clipfinder.trends.registry import cache_provider_key

                    cache = TrendCache(
                        database_path,
                        ttl_hours=float(config.get("cache_ttl_hours", 24)),
                        negative_ttl_hours=float(config.get("negative_ttl_hours", 6)),
                    )
                    cached_terms = cached_payload.get("terms", [])
                    cached_signals = cached_payload.get("signals", [])
                    cache_settings = dict(config)
                    if cached_payload.get("google_anchor_term"):
                        cache_settings["google_anchor_term"] = cached_payload["google_anchor_term"]
                    signals_by_term = {
                        str(item.get("term", "")).casefold(): item for item in cached_signals
                        if isinstance(item, dict)
                    }
                    if (
                        not cached_payload.get("error")
                        and len(signals_by_term) == len(cached_terms)
                        and all(
                        cache.get(
                            str(cached_payload.get("provider", "wikipedia")),
                            str(term.get("term", "")),
                            str(config.get("geo", "US")),
                            str(config.get("language", "en")),
                            str(config.get("timeframe", "7d")),
                            provider_key=cache_provider_key(
                                str(cached_payload.get("provider", "wikipedia")), cache_settings,
                            ),
                        ) is not None
                            for term in cached_terms
                        )
                    ):
                        report_progress(on_progress, "trends", 100, "Loaded cached trend signals")
                        return cached_payload
            except (OSError, ValueError, TypeError, AttributeError) as error:
                warn(f"Ignoring unreadable trend-stage cache at {output_path}; rebuilding it: {error}")

        from clipfinder.trends.extraction import candidate_id, extract_candidate_terms
        from clipfinder.trends.terms import filter_and_dedupe_terms

        extracted = extract_candidate_terms(
            llm_provider,
            prioritized,
            context,
            cache_dir,
            batch_size=int(config.get("extraction_batch_size", 4)),
            excerpt_chars=int(config.get("excerpt_chars", 800)),
            cancel_event=cancel_event,
        )
        candidate_lookup = {candidate_id(item): item for item in prioritized}
        candidate_payload = [
            {
                "candidate_id": identifier,
                "start_seconds": candidate.start_seconds,
                "end_seconds": candidate.end_seconds,
                "score": candidate.score,
                "transcript_excerpt": candidate.transcript_excerpt,
            }
            for identifier, candidate in candidate_lookup.items()
        ]
        proposed = []
        for identifier, candidate_terms in extracted.items():
            candidate = candidate_lookup.get(identifier)
            if candidate is not None:
                proposed.extend((identifier, candidate.score, term) for term in candidate_terms)
        records = filter_and_dedupe_terms(
            proposed,
            int(config.get("max_terms", 40)),
            config.get("term_stoplist", []),
        )
        terms_payload = [record.__dict__ for record in records]
        check_cancelled(cancel_event)

        provider_name = str(config.get("provider", "wikipedia"))
        google_anchor_term: str | None = None
        if records:
            active_step = "trend lookup"
            report_progress(on_progress, "trends", 30, f"Looking up {len(records)} extracted trend terms")
            from clipfinder.trends.cache import TrendCache
            from clipfinder.trends.registry import create_trend_provider

            provider_settings = dict(config)
            if provider_name == "google_trends":
                fallback_anchor = str(config.get("google_anchor_term", "YouTube"))
                google_anchor_term = fallback_anchor
                if config.get("google_auto_anchor", True):
                    active_step = "Google Trends anchor selection"
                    report_progress(on_progress, "trends", 24, "Selecting a content-specific Google Trends anchor")
                    try:
                        from clipfinder.trends.google_anchor import select_google_anchor

                        google_anchor_term, anchor_cached = select_google_anchor(
                            llm_provider,
                            terms_payload,
                            context,
                            cache_dir,
                            fallback_anchor,
                            cancel_event,
                        )
                        report_progress(
                            on_progress, "trends", 28,
                            f"Google Trends anchor: {google_anchor_term} ({'cached' if anchor_cached else 'selected'})",
                        )
                    except AnalysisCancelled:
                        raise
                    except Exception as error:
                        google_anchor_term = fallback_anchor
                        warn(
                            f"Could not generate a Google Trends anchor; using configured fallback "
                            f"'{fallback_anchor}': {error}"
                        )
                provider_settings["google_anchor_term"] = google_anchor_term

            trend_cache = TrendCache(
                database_path,
                ttl_hours=float(config.get("cache_ttl_hours", 24)),
                negative_ttl_hours=float(config.get("negative_ttl_hours", 6)),
            )
            provider = create_trend_provider(provider_name, provider_settings, trend_cache)
            try:
                cached_count = 0

                def lookup_progress(completed: int, total: int, cached: bool, requests_made: int) -> None:
                    nonlocal cached_count
                    cached_count += int(cached)
                    percent = 30 + round(45 * completed / max(1, total))
                    report_progress(
                        on_progress,
                        "trends",
                        percent,
                        f"Terms {completed}/{total}; requests {requests_made}/{int(config.get('max_requests_per_run', 60))}; cache hits {cached_count}",
                    )

                looked_up = provider.lookup(
                    [record.term for record in records],
                    str(config.get("geo", "US")),
                    str(config.get("language", "en")),
                    str(config.get("timeframe", "7d")),
                    cancel_event,
                    on_progress=lookup_progress,
                )
                signals = [signal.model_dump(mode="json") for signal in looked_up]
                for warning in provider.warnings:
                    warn(warning)
            finally:
                provider.close()
            from clipfinder.trends.relevance import judge_relevance

            active_step = "trend relevance judgment"
            terms_by_candidate: dict[str, list[dict[str, Any]]] = {}
            for record in records:
                for identifier in record.clip_ids:
                    terms_by_candidate.setdefault(identifier, []).append({
                        "term": record.term,
                        "normalized_term": record.normalized_term,
                        "surface_forms": record.surface_forms,
                        "is_specific": record.is_specific,
                    })
            relevance = list(judge_relevance(
                llm_provider,
                prioritized,
                terms_by_candidate,
                signals,
                context,
                cache_dir,
                batch_size=int(config.get("extraction_batch_size", 4)),
                excerpt_chars=int(config.get("excerpt_chars", 800)),
                on_progress=on_progress,
                cancel_event=cancel_event,
            ).values())
        result = {
            "version": 2,
            "signature": signature,
            "provider": str(config.get("provider", "wikipedia")),
            "google_anchor_term": google_anchor_term,
            "candidates": candidate_payload,
            "terms": terms_payload,
            "signals": signals,
            "relevance": relevance,
            "warnings": warnings,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        report_progress(on_progress, "trends", 100, f"Collected {len(signals)} trend signals")
        return result
    except AnalysisCancelled:
        raise
    except Exception as error:
        detail = (
            context_overflow_message(error, active_step, context_settings or {"trends": settings})
            if isinstance(error, ContextLengthError)
            else str(error)
        )
        warn(f"Trend stage failed; baseline scores retained: {detail}")
        result = {
            "version": 2,
            "signature": None,
            "provider": str(settings.get("provider", "wikipedia")),
            "candidates": candidate_payload,
            "terms": terms_payload,
            "signals": signals,
            "relevance": relevance,
            "warnings": warnings,
            "error": str(error),
        }
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as write_error:
            warn(f"Could not save trends.json: {write_error}")
        report_progress(on_progress, "trends", 100, "Trend stage skipped after warning; retaining baseline scores")
        return result


def _valid_stage_cache(payload: Any) -> bool:
    """Reject old, corrupt, and structurally incomplete stage-cache documents."""
    return (
        isinstance(payload, dict)
        and payload.get("version") == 2
        and isinstance(payload.get("signature"), (str, type(None)))
        and isinstance(payload.get("candidates"), list)
        and isinstance(payload.get("terms"), list)
        and isinstance(payload.get("signals"), list)
        and isinstance(payload.get("relevance"), list)
        and isinstance(payload.get("warnings", []), list)
    )


def _stage_signature(
    candidates: list[CandidateClip],
    context: str,
    provider: LLMProvider,
    settings: dict[str, Any],
) -> str:
    """Invalidate stage cache when candidate text, prompt context, model, or options change."""
    stable_provider_settings = {
        key: getattr(provider, key, None)
        for key in ("model", "base_url", "max_tokens", "reasoning_effort")
    }
    settings_for_enrichment = {
        key: value for key, value in settings.items()
        if key not in {
            "trend_weight", "trend_max_boost", "min_transcript_score_for_boost", "min_trend_relevance",
        }
    }
    payload = {
        "version": 2,
        "candidates": [item.model_dump(mode="json") for item in candidates],
        "context": context,
        "provider_type": f"{type(provider).__module__}.{type(provider).__qualname__}",
        "provider_settings": stable_provider_settings,
        "settings": settings_for_enrichment,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()