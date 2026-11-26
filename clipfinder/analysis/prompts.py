"""Prompt templates for clip candidate generation and ranking."""

from __future__ import annotations

from clipfinder.analysis.chunking import TranscriptWindow
from clipfinder.llm.base import CandidateClip


def map_system_prompt(min_len: int, max_len: int) -> str:
    """Build a system prompt defining the target clip qualities and JSON contract."""
    return (
        "You are an expert short-form video editor. Find self-contained moments with a strong hook in the first seconds, "
        "an emotional peak, surprise, humor, controversy, or insight, and a clear payoff. Avoid mid-sentence starts/ends. "
        "Return at most 5 clips, with concise strings (title <= 12 words; hook, reason, and excerpt <= 35 words each). "
        f"Clips must be {min_len}-{max_len} seconds. Return JSON only as {{\"clips\":[{{\"start_seconds\":number,"
        "\"end_seconds\":number,\"score\":number from 0 to 100,\"title\":string,\"hook\":string,"
        "\"reason\":string,\"transcript_excerpt\":string}}]}}. Timestamps are seconds from the full source video."
    )


def map_user_prompt(
    window: TranscriptWindow,
    min_len: int,
    max_len: int,
    visual_observations: list[object] | None = None,
    context: str = "",
    signal_hints: str = "",
) -> str:
    """Build a bounded map prompt, optionally guided by timestamped visual evidence."""
    prompt = (
        f"Find up to 5 candidate clips of {min_len}-{max_len} seconds in this source-time window "
        f"({window.start:.1f}-{window.end:.1f} seconds). Return fewer if fewer qualify. "
        "Use compact JSON only; do not include analysis or markdown. Do not invent dialogue or timestamps.\n\n"
        f"Transcript:\n{window.text}"
    )
    if context.strip():
        prompt = (
            "User-provided video context (guidance, not transcript evidence):\n"
            f"{context.strip()}\n\n{prompt}"
        )
    observations = sorted(
        (
            item for item in visual_observations or []
            if window.start <= float(item.timestamp) <= window.end
        ),
        key=lambda item: float(item.timestamp),
    )
    if observations:
        if len(observations) > 40:
            indexes = [round(index * (len(observations) - 1) / 39) for index in range(40)]
            observations = [observations[index] for index in indexes]
        lines = []
        for item in observations:
            timestamp = int(float(item.timestamp))
            hours, remainder = divmod(timestamp, 3600)
            minutes, seconds = divmod(remainder, 60)
            details = [str(item.description).strip()]
            if item.emotion_energy:
                details.append(f"{item.emotion_energy} energy")
            if item.on_screen_text:
                details.append(f'on-screen text: "{str(item.on_screen_text).strip()}"')
            if item.notable_action:
                details.append(f"action: {str(item.notable_action).strip()}")
            lines.append(f"[{hours:02d}:{minutes:02d}:{seconds:02d}] " + "; ".join(details))
        prompt += (
            "\n\nVisual observations (use as evidence to locate engaging action or reactions; "
            "use the transcript for spoken hooks and payoffs, and do not invent dialogue):\n"
            + "\n".join(lines)
        )
    if signal_hints:
        prompt += (
            "\n\nSignal hints (supporting metadata only; use transcript evidence for meaning and payoff, "
            "and preserve source timestamps without adjusting boundaries):\n"
            + signal_hints
        )
    return prompt


def reduce_user_prompt(
    candidates: list[CandidateClip],
    top_n: int,
    visual_observations: list[object] | None = None,
    context: str = "",
    signal_hints: str = "",
) -> str:
    """Build the reduce prompt to select and rank the strongest candidates."""
    serialized = [
        {"candidate_index": index, **candidate.model_dump()}
        for index, candidate in enumerate(candidates, start=1)
    ]
    visual_lines = []
    for observation in visual_observations or []:
        timestamp = int(float(observation.timestamp))
        hours, remainder = divmod(timestamp, 3600)
        minutes, seconds = divmod(remainder, 60)
        note = observation.description.strip()
        if observation.emotion_energy:
            note += f", {observation.emotion_energy} energy"
        if observation.on_screen_text:
            note += f', text on screen: "{observation.on_screen_text.strip()}"'
        if observation.notable_action:
            note += f", action: {observation.notable_action.strip()}"
        visual_lines.append(f"[{hours:02d}:{minutes:02d}:{seconds:02d}] [VISUAL] {note}")
    visual_context = "\n".join(visual_lines)
    user_context = (
        "User-provided video context (guidance, not evidence; do not invent facts from it):\n"
        f"{context.strip()}\n\n"
        if context.strip() else ""
    )
    if not candidates and visual_context:
        return (
            f"Identify up to {top_n} self-contained short-form moments using only these timestamped visual observations. "
            "Use timestamps as approximate anchors and return JSON with the required clips schema. "
            "Do not claim dialogue that is not shown; transcript snapping will validate the final range.\n\n"
            f"{user_context}"
            f"Timestamped visual observations:\n{visual_context}"
        )
    return (
        f"Rank these candidate moments and return at most {top_n} candidate indexes with scores. "
        "Use each candidate_index exactly as listed. Do not return timestamps or rewrite any candidate fields. "
        'Return compact JSON only: {"ranked_candidates":[{"candidate_index":1,"score":90}]}. '
        'Return {"ranked_candidates":[]} if none qualify. Prefer distinct moments over redundant candidates.\n\n'
        f"{user_context}"
        f"Candidates:\n{serialized}"
        + (
            f"\n\nTimestamped visual observations (use only as supporting evidence):\n{visual_context}"
            if visual_context else ""
        )
        + (
            f"\n\nSignal hints (supporting metadata only; preserve all candidate timestamps):\n{signal_hints}"
            if signal_hints else ""
        )
    )