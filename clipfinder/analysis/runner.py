"""Map-reduce transcript analysis with resumable per-window responses."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from clipfinder.analysis.chunking import TranscriptWindow, chunk_transcript
from clipfinder.analysis.merge import deduplicate_snapped_clips, merge_candidates
from clipfinder.analysis.prompts import map_system_prompt, map_user_prompt, reduce_user_prompt
from clipfinder.analysis.snapping import snap_candidate
from clipfinder.context_estimate import context_overflow_message
from clipfinder.llm.base import (
    CandidateClip,
    CandidateResponse,
    ContextLengthError,
    LLMProvider,
    complete_with_backoff,
    parse_candidate_ranking,
    parse_candidate_response,
)
from clipfinder.models import Clip, SignalTrack, SourceMetadata, Transcript, format_timestamp
from clipfinder.progress import AnalysisCancelled, ProgressCallback, check_cancelled, report_progress
from threading import Event

if TYPE_CHECKING:
    from clipfinder.signals.fusion import FusedSignalValue

LOGGER = logging.getLogger(__name__)


def _rank_candidates_in_batches(
    candidates: list[CandidateClip],
    top_n: int,
    min_len: int,
    max_len: int,
    provider: LLMProvider,
    visual_observations: list[object],
    context: str,
    fused_signals: list[FusedSignalValue],
    cancel_event: Event | None,
) -> list[CandidateClip]:
    """Rank smaller candidate groups after a full shortlist exceeds model context."""
    def rank_group(group: list[CandidateClip], keep_count: int) -> list[CandidateClip]:
        keep_count = min(keep_count, len(group))
        system_prompt = (
            f"Rank these candidate moments for short-form shareability and return at most {keep_count}. "
            f"Candidates must be {min_len}-{max_len} seconds. Select candidates only; do not invent or rewrite clips. "
            "Return each selected one-based candidate_index and its score from 0 to 100. "
            'Return compact JSON only: {"ranked_candidates":[{"candidate_index":1,"score":90}]}. '
            'Return {"ranked_candidates":[]} when none qualify.'
        )
        group_visuals = [
            observation.model_copy(update={
                "description": str(observation.description)[:300],
                "on_screen_text": str(observation.on_screen_text)[:120],
                "notable_action": str(observation.notable_action)[:200],
            })
            for observation in visual_observations
            if any(
                candidate.start_seconds - 15 <= float(observation.timestamp) <= candidate.end_seconds + 15
                for candidate in group
            )
        ]
        compact_group = [candidate.model_copy(update={
            "title": candidate.title[:160],
            "hook": candidate.hook[:240],
            "reason": candidate.reason[:240],
            "transcript_excerpt": "",
        }) for candidate in group]
        user_prompt = reduce_user_prompt(
            compact_group,
            keep_count,
            group_visuals,
            context[:2000],
            _candidate_signal_hints(group, fused_signals),
        )
        try:
            response = complete_with_backoff(
                provider, system_prompt, user_prompt, cancel_event=cancel_event,
            )
            ranking = parse_candidate_ranking(
                provider, response, system_prompt, len(group), cancel_event,
            )
            return [
                group[item.candidate_index - 1].model_copy(update={
                    "score": group[item.candidate_index - 1].score if item.score is None else item.score,
                })
                for item in ranking.ranked_candidates[:keep_count]
            ]
        except ContextLengthError:
            if len(group) == 1:
                minimal_prompt = reduce_user_prompt(compact_group, keep_count)
                response = complete_with_backoff(
                    provider, system_prompt, minimal_prompt, cancel_event=cancel_event,
                )
                ranking = parse_candidate_ranking(
                    provider, response, system_prompt, len(group), cancel_event,
                )
                return [
                    group[item.candidate_index - 1].model_copy(update={
                        "score": group[item.candidate_index - 1].score if item.score is None else item.score,
                    })
                    for item in ranking.ranked_candidates[:keep_count]
                ]
            midpoint = len(group) // 2
            left, right = group[:midpoint], group[midpoint:]
            left_keep = max(1, math.ceil(keep_count * len(left) / len(group)))
            right_keep = max(1, math.ceil(keep_count * len(right) / len(group)))
            ranked = rank_group(left, left_keep) + rank_group(right, right_keep)
            ranked.sort(key=lambda candidate: candidate.score, reverse=True)
            return ranked[:keep_count]

    keep_count = min(max(1, top_n), len(candidates))
    if len(candidates) == 1:
        return rank_group(candidates, keep_count)
    midpoint = len(candidates) // 2
    left, right = candidates[:midpoint], candidates[midpoint:]
    left_keep = max(1, math.ceil(keep_count * len(left) / len(candidates)))
    right_keep = max(1, math.ceil(keep_count * len(right) / len(candidates)))
    ranked = rank_group(left, left_keep) + rank_group(right, right_keep)
    ranked.sort(key=lambda candidate: candidate.score, reverse=True)
    return ranked[:keep_count]


def analyze_transcript(
    transcript: Transcript,
    metadata: SourceMetadata,
    provider: LLMProvider,
    cache_dir: Path,
    top_n: int = 10,
    min_len: int = 20,
    max_len: int = 90,
    window_seconds: int = 600,
    overlap_seconds: int = 90,
    padding: float = 0.5,
    min_padding: float = 0.0,
    length_headroom: float = 0.0,
    on_progress: ProgressCallback | None = None,
    cancel_event: Event | None = None,
    visual_analyzer: Callable[[list[CandidateClip]], list[object]] | None = None,
    visual_weight: float = 0.3,
    visual_mode: str = "candidates",
    context: str = "",
    trends_settings: dict[str, object] | None = None,
    trend_warnings: list[str] | None = None,
    context_settings: dict[str, object] | None = None,
    signal_tracks: list[SignalTrack] | None = None,
    signal_warnings: list[dict[str, str]] | None = None,
    analysis_warnings: list[dict[str, str]] | None = None,
    candidate_diagnostics: list[dict[str, object]] | None = None,
) -> list[Clip]:
    """Find, merge, rank, and snap clip moments while caching each mapped window."""
    windows = chunk_transcript(transcript, window_seconds, overlap_seconds)
    if not windows:
        return []
    cache_dir.mkdir(parents=True, exist_ok=True)
    if max_len - min_len < 15:
        warning = (
            f"Clip length range is narrow ({min_len}-{max_len}s); map-stage headroom is disabled. "
            "Widen the range to at least 15 seconds for more reliable boundary snapping."
        )
        report_progress(on_progress, "analyze", 0, warning)
        if not analysis_warnings or not any(item.get("message") == warning for item in analysis_warnings):
            LOGGER.warning("%s", warning)
        if analysis_warnings is not None and not any(
            item.get("message") == warning for item in analysis_warnings
        ):
            analysis_warnings.append({"stage": "analyze", "level": "warning", "message": warning})
        map_min_len, map_max_len = min_len, max_len
    else:
        applied_headroom = min(max(0.0, length_headroom), (max_len - min_len - 1) / 2)
        if applied_headroom == 0:
            map_min_len, map_max_len = min_len, max_len
        else:
            map_min_len = min_len + applied_headroom
            map_max_len = max_len - applied_headroom
    system_prompt = map_system_prompt(map_min_len, map_max_len)
    mapped: list[CandidateClip] = []
    visual_observations: list[object] = []
    visual_attempted = False
    raw_signal_settings = (trends_settings or {}).get("signals")
    signal_settings = raw_signal_settings if isinstance(raw_signal_settings, dict) else {}
    raw_analysis_settings = signal_settings.get("analysis")
    signal_analysis_settings = raw_analysis_settings if isinstance(raw_analysis_settings, dict) else {}
    fused_signals = []
    signal_fingerprint = None
    if signal_tracks:
        from clipfinder.signals.fusion import format_signal_hints, fuse_signal_tracks

        try:
            fused_signals = fuse_signal_tracks(
                signal_tracks, signal_analysis_settings.get("fusion_weights") or None,
            )
            signal_fingerprint = _signal_input_fingerprint(signal_tracks, signal_settings)
        except Exception as error:
            LOGGER.warning("Signal fusion unavailable; continuing with legacy analysis: %s", error)
            if signal_warnings is not None:
                signal_warnings.append({
                    "stage": "signals", "level": "warning",
                    "message": f"Signal fusion unavailable; continuing with legacy analysis: {error}",
                })
            signal_tracks = None
    if fused_signals:
        from clipfinder.signals.fusion import order_signal_windows

        try:
            original_window_count = len(windows)
            prefilter_mode = str(signal_analysis_settings.get("prefilter_mode", "reorder"))
            windows = order_signal_windows(
                windows,
                fused_signals,
                signal_tracks or [],
                prefilter_mode,
                float(signal_analysis_settings.get("prefilter_skip_fraction", 0.5)),
            )
            skipped_windows = original_window_count - len(windows)
            if prefilter_mode == "skip" and skipped_windows:
                retained_percent = round(100 * len(windows) / original_window_count)
                coverage_message = (
                    f"Prefilter skipped {skipped_windows}/{original_window_count} windows; "
                    f"retained coverage {retained_percent}% (viewer-peak windows kept)."
                )
                report_progress(on_progress, "signals", 100, coverage_message)
                if signal_warnings is not None:
                    signal_warnings.append({
                        "stage": "signals", "level": "info", "message": coverage_message,
                    })
        except AnalysisCancelled:
            raise
        except Exception as error:
            LOGGER.warning("Signal window prefilter unavailable; continuing in transcript order: %s", error)
            if signal_warnings is not None:
                signal_warnings.append({
                    "stage": "signals", "level": "warning",
                    "message": f"Signal window prefilter unavailable; continuing in transcript order: {error}",
                })
            fused_signals = []
            signal_tracks = None
            signal_fingerprint = None

    def run_visual_analysis(candidates: list[CandidateClip]) -> None:
        nonlocal visual_observations, visual_attempted
        visual_attempted = True
        report_progress(on_progress, "visual", 0, "Preparing visual analysis")
        try:
            visual_observations = visual_analyzer(candidates) if visual_analyzer is not None else []
        except AnalysisCancelled:
            raise
        except ContextLengthError as error:
            detail = context_overflow_message(error, "visual analysis", context_settings or {})
            LOGGER.warning("Visual analysis failed; continuing with transcript-only ranking: %s", detail)
            report_progress(on_progress, "visual", 100, f"Vision unavailable; transcript-only ranking: {detail}")
        except Exception as error:
            LOGGER.warning("Visual analysis failed; continuing with transcript-only ranking: %s", error)
            report_progress(
                on_progress,
                "visual",
                100,
                f"Vision unavailable; transcript-only ranking: {error}",
            )
        else:
            report_progress(on_progress, "visual", 100, f"Visual analysis has {len(visual_observations)} observations")

    if visual_analyzer is not None and visual_mode == "full":
        run_visual_analysis([])

    prompt_hints_enabled = bool(signal_analysis_settings.get("prompt_hints", True))
    for position, window in enumerate(windows, start=1):
        check_cancelled(cancel_event)
        report_progress(on_progress, "analyze", int(100 * (position - 1) / len(windows)), f"Analyzing window {position} of {len(windows)}")

        def map_window(current_window: TranscriptWindow) -> list[CandidateClip]:
            nonlocal prompt_hints_enabled
            check_cancelled(cancel_event)
            signal_hints = ""
            if fused_signals and prompt_hints_enabled:
                try:
                    signal_hints = format_signal_hints(
                        fused_signals, current_window.start, current_window.end,
                    )
                except AnalysisCancelled:
                    raise
                except Exception as error:
                    LOGGER.warning("Signal prompt hints unavailable; continuing without hints: %s", error)
                    if signal_warnings is not None:
                        signal_warnings.append({
                            "stage": "signals", "level": "warning",
                            "message": f"Signal prompt hints unavailable; continuing without hints: {error}",
                        })
                    prompt_hints_enabled = False
            user_prompt = map_user_prompt(
                current_window, map_min_len, map_max_len, visual_observations, context, signal_hints,
            )
            cache_path = _window_cache_path(
                cache_dir, current_window.index, provider, system_prompt, user_prompt,
                signal_fingerprint,
            )
            try:
                if cache_path.is_file():
                    response_text = cache_path.read_text(encoding="utf-8")
                else:
                    response_text = complete_with_backoff(
                        provider, system_prompt, user_prompt, cancel_event=cancel_event,
                    )
                    cache_path.write_text(response_text, encoding="utf-8")
                response = parse_candidate_response(
                    provider, response_text, system_prompt, cancel_event=cancel_event,
                )
                return response.clips
            except ContextLengthError as error:
                raise RuntimeError(
                    context_overflow_message(
                        error, f"transcript window {current_window.index + 1}", context_settings or {},
                    )
                ) from error
            except ValueError as error:
                cache_path.unlink(missing_ok=True)
                child_windows = _split_malformed_window(current_window)
                if child_windows:
                    message = (
                        f"Window {current_window.index + 1} returned malformed JSON; "
                        f"retrying as {len(child_windows)} smaller transcript windows"
                    )
                    LOGGER.warning("%s: %s", message, error)
                    report_progress(
                        on_progress, "analyze", int(100 * (position - 1) / len(windows)), message,
                    )
                    return [candidate for child in child_windows for candidate in map_window(child)]
                message = (
                    f"Skipped malformed response for window {current_window.index + 1} "
                    f"near {current_window.start:.1f}-{current_window.end:.1f}s after repair"
                )
                LOGGER.warning("%s: %s", message, error)
                if analysis_warnings is not None:
                    analysis_warnings.append({
                        "stage": "analyze", "level": "warning", "message": message,
                    })
                report_progress(on_progress, "analyze", int(100 * position / len(windows)), message)
                return []

        mapped.extend(map_window(window))

    check_cancelled(cancel_event)
    report_progress(on_progress, "analyze", 100, "Transcript windows analyzed")
    report_progress(on_progress, "merge", 0, "Merging overlapping candidates")
    shortlist = merge_candidates(mapped)
    report_progress(on_progress, "merge", 100, f"Merged to {len(shortlist)} candidates")
    if not shortlist and visual_analyzer is None:
        LOGGER.warning("No clip candidates were returned for any transcript window")
        report_progress(on_progress, "merge", 100, "No clip candidates were returned by the LLM")
        if analysis_warnings is not None:
            analysis_warnings.append({
                "stage": "analyze", "level": "warning",
                "message": "The LLM returned no map-stage clip candidates.",
            })
        return []
    if visual_analyzer is not None and not visual_attempted:
        run_visual_analysis(shortlist)
    trend_data = None
    if trends_settings and trends_settings.get("enabled"):
        from clipfinder.trends.runner import run_trends_stage

        trend_data = run_trends_stage(
            shortlist,
            provider,
            context,
            trends_settings,
            cache_dir,
            cache_dir.parent / "trends.json",
            cache_dir.parent.parent / "clips.db",
            on_progress,
            cancel_event,
            context_settings=context_settings,
        )
        if trend_warnings is not None:
            trend_warnings.extend(trend_data.get("warnings", []))
    if not shortlist and visual_analyzer is None:
        LOGGER.warning("No clip candidates were returned for any transcript window")
        report_progress(on_progress, "merge", 100, "No clip candidates were returned by the LLM")
        if analysis_warnings is not None:
            analysis_warnings.append({
                "stage": "analyze", "level": "warning",
                "message": "The LLM returned no map-stage clip candidates.",
            })
        return []
    check_cancelled(cancel_event)
    report_progress(on_progress, "rank", 0, "Ranking candidate clips")
    if shortlist:
        reduce_prompt = (
            f"Rank these candidate moments for short-form shareability and return at most {top_n}. "
            f"Candidates must be {min_len}-{max_len} seconds. Select candidates only; do not invent or rewrite clips. "
            "Return each selected one-based candidate_index and its score from 0 to 100. "
            'Return compact JSON only: {"ranked_candidates":[{"candidate_index":1,"score":90}]}. '
            'Return {"ranked_candidates":[]} when none qualify.'
        )
    else:
        reduce_prompt = (
            f"Identify up to {top_n} self-contained clips from the timestamped visual evidence. "
            f"Keep clips between {min_len} and {max_len} seconds. Return compact JSON only using this schema: "
            '{"clips":[{"start_seconds":number,"end_seconds":number,"score":number,"title":string,'
            '"hook":string,"reason":string,"transcript_excerpt":string}]}. '
            'Return {"clips":[]} when none qualify.'
        )
    reduce_signal_hints = ""
    if fused_signals and prompt_hints_enabled:
        try:
            reduce_signal_hints = _candidate_signal_hints(shortlist, fused_signals)
        except AnalysisCancelled:
            raise
        except Exception as error:
            LOGGER.warning("Signal ranking hints unavailable; continuing without hints: %s", error)
            if signal_warnings is not None:
                signal_warnings.append({
                    "stage": "signals", "level": "warning",
                    "message": f"Signal ranking hints unavailable; continuing without hints: {error}",
                })
    try:
        reduce_response = complete_with_backoff(
            provider, reduce_prompt, reduce_user_prompt(
                shortlist,
                top_n,
                visual_observations,
                context,
                reduce_signal_hints,
            ),
            cancel_event=cancel_event,
        )
        if shortlist:
            ranking = parse_candidate_ranking(
                provider, reduce_response, reduce_prompt, len(shortlist), cancel_event,
            )
            ranked_response = CandidateResponse(clips=[
                shortlist[item.candidate_index - 1].model_copy(update={
                    "score": shortlist[item.candidate_index - 1].score if item.score is None else item.score,
                })
                for item in ranking.ranked_candidates
            ])
        else:
            ranked_response = parse_candidate_response(
                provider, reduce_response, reduce_prompt, cancel_event=cancel_event,
            )
    except ContextLengthError as error:
        if not shortlist:
            raise RuntimeError(context_overflow_message(error, "final ranking", context_settings or {})) from error
        report_progress(on_progress, "rank", 10, "Ranking candidate groups to fit the model context")
        try:
            ranked_candidates = _rank_candidates_in_batches(
                shortlist,
                top_n,
                min_len,
                max_len,
                provider,
                visual_observations,
                context,
                fused_signals,
                cancel_event,
            )
        except ContextLengthError as batch_error:
            raise RuntimeError(
                context_overflow_message(batch_error, "final ranking", context_settings or {})
            ) from batch_error
        ranked_response = CandidateResponse(clips=ranked_candidates)
    final: list[Clip] = []
    diagnostic_by_clip: dict[int, dict[str, object]] = {}
    rejected_count = 0
    rejected_reasons: list[tuple[str, dict[str, float | str | None]]] = []
    for candidate_index, candidate in enumerate(ranked_response.clips, start=1):
        rejection: list[tuple[str, dict[str, float | str | None]]] = []
        diagnostic: list[dict[str, float | str | None]] = []
        clip = snap_candidate(
            candidate,
            transcript,
            metadata.video_id,
            metadata.duration or transcript.duration,
            min_len,
            max_len,
            padding,
            metadata.webpage_url or metadata.source_url,
            on_rejected=lambda reason, details: rejection.append((reason, details)),
            min_padding=min_padding,
            on_diagnostic=diagnostic.append,
        )
        diagnostic_record = None
        if candidate_diagnostics is not None and diagnostic:
            diagnostic_record = {
                "candidate_id": f"ranked-{candidate_index:02d}",
                "stage": "snap",
                **diagnostic[0],
            }
            candidate_diagnostics.append(diagnostic_record)
        if clip is not None:
            final_clip = _blend_visual_score(clip, visual_observations, visual_weight)
            final.append(final_clip)
            if diagnostic_record is not None:
                diagnostic_by_clip[id(final_clip)] = diagnostic_record
        else:
            rejected_count += 1
            if rejection:
                reason, details = rejection[0]
                rejected_reasons.append((reason, details))
                formatted = ", ".join(
                    f"{key}={value:.3f}s" if isinstance(value, float) else f"{key}={value}"
                    for key, value in details.items()
                )
                LOGGER.warning("Rejected candidate %d: %s; %s", candidate_index, reason, formatted)
    final, duplicate_clips = deduplicate_snapped_clips(final)
    for duplicate, retained, overlap in duplicate_clips:
        LOGGER.info(
            "Removed snapped duplicate clip %s in favor of %s (%.1f%% overlap)",
            duplicate.id, retained.id, overlap * 100,
        )
        diagnostic_record = diagnostic_by_clip.get(id(duplicate))
        if diagnostic_record is not None:
            diagnostic_record.update({
                "status": "duplicate",
                "reason": f"overlaps retained clip {retained.id} by {overlap:.1%}",
                "duplicate_of": retained.id,
                "overlap_ratio": round(overlap, 4),
            })
    if rejected_count:
        rejection_counts: dict[str, int] = {}
        for reason, details in rejected_reasons:
            if "exceeds max_len" in reason:
                label = f"too long (max {float(details.get('max_len', max_len)):g} s)"
            elif "below min_len" in reason:
                label = f"too short (min {float(details.get('min_len', min_len)):g} s)"
            else:
                label = "snapping failed"
            rejection_counts[label] = rejection_counts.get(label, 0) + 1
        summary = ", ".join(
            f"{count} {reason}" for reason, count in sorted(rejection_counts.items())
        ) or f"{rejected_count} candidate(s)"
        message = (
            f"{rejected_count} of {len(ranked_response.clips)} candidates rejected during "
            f"transcript snapping/length validation: {summary}. "
            "See rejected_candidates.json for details."
        )
        LOGGER.warning("%s", message)
        if analysis_warnings is not None:
            analysis_warnings.append({"stage": "snap", "level": "warning", "message": message})
    check_cancelled(cancel_event)
    ranked_clips = sorted(final, key=lambda clip: (-clip.score, clip.start_seconds))[:top_n]
    if trends_settings and trends_settings.get("enabled"):
        if not ranked_clips:
            report_progress(on_progress, "rank", 100, "No candidates survived validation; trend scoring skipped")
        else:
            from clipfinder.trends.scoring import apply_trend_scores

            try:
                ranked_clips = apply_trend_scores(
                    ranked_clips,
                    transcript.segments,
                    trend_data,
                    trends_settings,
                )
                report_progress(on_progress, "rank", 100, f"Selected {len(ranked_clips)} clips after trend scoring")
            except Exception as error:
                warning = f"Trend scoring failed; retaining baseline scores: {error}"
                LOGGER.warning(warning)
                if trend_warnings is not None:
                    trend_warnings.append(warning)
                ranked_clips = [clip.model_copy(update={
                    "base_score": clip.score,
                    "trend_score": None,
                    "trend_boost": None,
                    "trend_reason": None,
                    "trend_terms": [],
                }) for clip in ranked_clips]
    else:
        ranked_clips = [clip.model_copy(update={
            "base_score": clip.score,
            "trend_boost": None,
            "trend_score": None,
            "trend_reason": None,
            "trend_terms": [],
        }) for clip in ranked_clips]
    if fused_signals:
        from clipfinder.signals.fusion import apply_fused_signal_scores

        score_settings = {
            **signal_analysis_settings,
            **(trends_settings or {}),
            "min_transcript_score_for_boost": (trends_settings or {}).get(
                "min_transcript_score_for_boost", 50,
            ),
        }
        try:
            ranked_clips = apply_fused_signal_scores(
                ranked_clips,
                fused_signals,
                score_settings,
                signal_settings.get("max_total_boost"),
            )
        except Exception as error:
            LOGGER.warning("Signal scoring unavailable; retaining prior ranking: %s", error)
            if signal_warnings is not None:
                signal_warnings.append({
                    "stage": "signals", "level": "warning",
                    "message": f"Signal scoring unavailable; retaining prior ranking: {error}",
                })
    if ranked_response.clips and rejected_count == len(ranked_response.clips):
        message = f"No clips survived timestamp snapping and length validation ({rejected_count} rejected)"
        LOGGER.warning(message)
        report_progress(on_progress, "rank", 100, message)
    elif not ranked_response.clips:
        message = "The LLM returned no ranked clip candidates"
        LOGGER.warning(message)
        report_progress(on_progress, "rank", 100, message)
        if analysis_warnings is not None:
            analysis_warnings.append({"stage": "rank", "level": "warning", "message": message})
    else:
        report_progress(on_progress, "rank", 100, f"Selected {len(ranked_clips)} clips")
    return ranked_clips


def _cacheable_provider_value(provider: LLMProvider, attribute: str) -> str | int | float | bool | None:
    """Return stable, non-secret provider settings for cache invalidation."""
    value = getattr(provider, attribute, None)
    return value if isinstance(value, (str, int, float, bool)) or value is None else None


def _split_malformed_window(window: TranscriptWindow) -> list[TranscriptWindow]:
    """Split a malformed map window into smaller timestamped windows with light overlap."""
    segments = window.segments
    if len(segments) < 2:
        return []
    midpoint = len(segments) // 2
    overlap = 1 if len(segments) >= 4 else 0
    groups = (segments[:midpoint + overlap], segments[midpoint - overlap:])
    children = []
    for group in groups:
        if not group:
            continue
        text = "\n".join(
            f"[{format_timestamp(segment.start)}] {segment.text.strip()}"
            for segment in group
        )
        children.append(TranscriptWindow(
            index=window.index,
            start=group[0].start,
            end=group[-1].end,
            segments=tuple(group),
            text=text,
        ))
    return children


def _window_cache_path(
    cache_dir: Path,
    window_index: int,
    provider: LLMProvider,
    system_prompt: str,
    user_prompt: str,
    signal_fingerprint: str | None = None,
) -> Path:
    """Build a cache path tied to all inputs that affect a mapped response."""
    signature_payload = {
        "cache_version": 2,
        "provider": f"{type(provider).__module__}.{type(provider).__qualname__}",
        "model": _cacheable_provider_value(provider, "model"),
        "base_url": _cacheable_provider_value(provider, "base_url"),
        "max_tokens": _cacheable_provider_value(provider, "max_tokens"),
        "reasoning_effort": _cacheable_provider_value(provider, "reasoning_effort"),
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
    }
    if signal_fingerprint is not None:
        signature_payload["signal_fingerprint"] = signal_fingerprint
    signature = hashlib.sha256(
        json.dumps(signature_payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()[:16]
    return cache_dir / f"window-{window_index:04d}-{signature}.json"


def _signal_input_fingerprint(
    tracks: list[SignalTrack], settings: dict[str, object],
) -> str | None:
    """Hash signal data and prompt/order settings for resumable map cache entries."""
    if not tracks:
        return None
    payload = {
        "settings": settings,
        "tracks": [track.model_dump(mode="json") for track in tracks],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()


def _candidate_signal_hints(
    candidates: list[CandidateClip],
    fused: list[FusedSignalValue],
) -> str:
    """Attach the strongest nearby fused observations to shortlisted candidates."""
    from clipfinder.signals.fusion import format_signal_hints

    lines = []
    for candidate in candidates:
        hints = format_signal_hints(fused, candidate.start_seconds, candidate.end_seconds, limit=2)
        if hints:
            lines.append(f"Candidate {candidate.start_seconds:.1f}-{candidate.end_seconds:.1f}s:\n{hints}")
    return "\n".join(lines)


def _blend_visual_score(clip: Clip, observations: list[object], weight: float) -> Clip:
    """Attach observations overlapping a clip and blend their mean visual score."""
    weight = min(1.0, max(0.0, weight))
    related = [
        item for item in observations
        if clip.start_seconds <= float(item.timestamp) <= clip.end_seconds
    ]
    if not related:
        return clip
    summaries = list(dict.fromkeys(
        text for item in related
        for text in (str(item.description).strip(), str(item.notable_action).strip())
        if text
    ))
    tags = list(dict.fromkeys(
        tag for item in related
        for tag in (
            f"energy:{item.emotion_energy}",
            *( ["on-screen-text"] if item.on_screen_text else [] ),
        )
    ))
    visual_score = sum(float(item.visual_interest) for item in related) / len(related)
    blended_score = (1.0 - weight) * clip.score + weight * visual_score
    values = clip.model_dump()
    values.update(
        score=round(blended_score, 2),
        visual_summary="; ".join(summaries),
        visual_score=round(visual_score, 2),
        visual_tags=tags,
    )
    return Clip.model_validate(values)