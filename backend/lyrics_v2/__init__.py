"""First-Principles Unified Lyrics Engine (lyrics_v2).

Single canonical pipeline replacing sprawling multi-path heuristic towers:
  AudioProfile -> Unified SongScript -> Universal Shift Calibration ->
  Single-Pass 20ms CTC Alignment & Dual-Track Solver ->
  Decoupled Fail-Closed Speaker Diarizer -> Hard Invariant Verifier.
"""

from .schema import (
    AlignedLine,
    AudioProfile,
    AuditReport,
    ScriptLine,
    SongScript,
    WordSpan,
)

__all__ = [
    "WordSpan",
    "ScriptLine",
    "SongScript",
    "AlignedLine",
    "AudioProfile",
    "AuditReport",
]
