"""Canonical typed intermediate representation (IR) for lyrics_v2.

Eliminates untyped dict-rebuilding metadata loss bugs (e.g., downstream rescue passes
accidentally dropping `_simul_counters`, `explicit_speaker`, or `duet_track`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class WordSpan:
    """Single aligned word/character token with 20ms-precision bounds."""
    word: str
    start: float
    end: float
    score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "word": str(self.word),
        }


@dataclass(frozen=True)
class ScriptLine:
    """Immutable canonical line from ANY lyric source (YRC / YT CC / LRC / Plain / ASR).

    Carries all structural intent (explicit speaker, simultaneous counter vocals,
    coarse scaffold hints) in typed fields that downstream timing passes CANNOT drop.
    """
    index: int
    text: str
    explicit_speaker: str = ""  # "", "male", "female", "all"
    raw_speaker_key: str = ""   # Normalized raw speaker label (e.g., "男", "陳蕾", "aladdin")
    hint_start: Optional[float] = None
    hint_end: Optional[float] = None
    hint_words: tuple[WordSpan, ...] = field(default_factory=tuple)
    counter_texts: tuple[str, ...] = field(default_factory=tuple)
    counter_speakers: tuple[str, ...] = field(default_factory=tuple)
    counter_from_timestamps: bool = False
    is_music_marked: Optional[bool] = None

    def shifted(self, delta_sec: float, audio_dur: float) -> "ScriptLine":
        """Return a new ScriptLine shifted uniformly by `delta_sec`, preserving ALL metadata."""
        if self.hint_start is None or self.hint_end is None:
            return self
        ns = max(0.0, round(self.hint_start + delta_sec, 2))
        ne = min(audio_dur, max(ns + 0.35, round(self.hint_end + delta_sec, 2)))
        sw = tuple(
            WordSpan(
                word=w.word,
                start=round(max(ns, min(ne, w.start + delta_sec)), 3),
                end=round(max(ns, min(ne, w.end + delta_sec)), 3),
                score=w.score,
            )
            for w in self.hint_words
        )
        return ScriptLine(
            index=self.index,
            text=self.text,
            explicit_speaker=self.explicit_speaker,
            raw_speaker_key=self.raw_speaker_key,
            hint_start=ns,
            hint_end=ne,
            hint_words=sw,
            counter_texts=self.counter_texts,
            counter_speakers=self.counter_speakers,
            counter_from_timestamps=self.counter_from_timestamps,
            is_music_marked=self.is_music_marked,
        )


@dataclass
class SongScript:
    """Single canonical representation of any lyric candidate before alignment."""
    source_kind: str        # "netease_yrc", "youtube_cc", "lrclib_lrc", "official_plain", "asr"
    source_label: str       # Display label ("同步歌詞", "同步字幕", "官方歌詞", "AI 辨識")
    language: str           # ISO/regional hint ("yue", "zh", "en", "ja", "ko", "")
    is_timed: bool
    lines: list[ScriptLine]
    has_duet_context: bool = False
    title_hint: str = ""
    quality_tier: str = "official"  # "official" | "draft" | "refined" | "verified"
    calibrated_shift_sec: float = 0.0
    is_live_video: bool = False

    def shifted(self, delta_sec: float, audio_dur: float) -> "SongScript":
        return SongScript(
            source_kind=self.source_kind,
            source_label=self.source_label,
            language=self.language,
            is_timed=self.is_timed,
            lines=[ln.shifted(delta_sec, audio_dur) for ln in self.lines],
            has_duet_context=self.has_duet_context,
            title_hint=self.title_hint,
            quality_tier=self.quality_tier,
            calibrated_shift_sec=round(self.calibrated_shift_sec + delta_sec, 3),
            is_live_video=self.is_live_video,
        )


@dataclass
class AlignedLine:
    """Aligned lyric line paired with its immutable source `ScriptLine` provenance."""
    script: ScriptLine
    start: float
    end: float
    text: str
    words: list[WordSpan]
    ctc_score: float = 0.0
    ctc_geom: float = 0.0
    duet_track: str = ""        # "", "lead", "counter"
    speaker: str = ""           # "", "male", "female", "all"
    allow_overlap_prev: bool = False

    def with_timing(
        self,
        start: float,
        end: float,
        words: list[WordSpan],
        ctc_score: Optional[float] = None,
        ctc_geom: Optional[float] = None,
    ) -> "AlignedLine":
        """Create updated timing copy without EVER losing `script`, `duet_track`, or `speaker`."""
        return AlignedLine(
            script=self.script,
            start=round(float(start), 2),
            end=round(max(float(start) + 0.15, float(end)), 2),
            text=self.text,
            words=list(words),
            ctc_score=self.ctc_score if ctc_score is None else float(ctc_score),
            ctc_geom=self.ctc_geom if ctc_geom is None else float(ctc_geom),
            duet_track=self.duet_track,
            speaker=self.speaker,
            allow_overlap_prev=self.allow_overlap_prev,
        )

    def to_ktv_dict(self) -> dict:
        d: dict = {
            "start": round(float(self.start), 2),
            "end": round(float(self.end), 2),
            "text": str(self.text),
            "words": [w.to_dict() for w in self.words],
        }
        if self.duet_track in ("lead", "counter"):
            d["duet_track"] = self.duet_track
        if self.speaker in ("male", "female", "all"):
            d["speaker"] = self.speaker
        return d


@dataclass
class AudioProfile:
    """Single-pass physical acoustic analysis of the separated vocal stem (16kHz mono)."""
    audio_16k: np.ndarray
    duration: float
    step_sec: float                 # Always 0.02s (20ms)
    db20: np.ndarray                # 20ms RMS dB envelope
    active_thr_db: float            # Adaptive vocal energy threshold
    active20: np.ndarray            # bool mask: vocal energy > threshold
    voicing20: np.ndarray           # float32 [0, 1]: harmonic periodicity strength
    aperiodicity20: np.ndarray      # float32 [0, 1]: YIN CMNDF minimum (solo ~0.01-0.08 vs polyphony ~0.15-0.30)
    f0_hz20: np.ndarray             # float32 Hz (0 when unvoiced)
    singing20: np.ndarray           # bool mask: sustained musical singing (excludes short spoken dialogue / applause)
    singing_islands: list[tuple[float, float]]
    first_singing_onset: float
    is_pure_instrumental: bool = False


@dataclass
class AuditReport:
    """Objective ground-truth verification metrics against `AudioProfile`."""
    line_count: int
    duet_pair_count: int
    vocal_coverage: float
    singing_coverage: float
    text_on_active_ratio: float
    median_ctc: float
    p25_ctc: float
    crushed_lines: int
    stretched_lines: int
    uncovered_singing_sec: float
    uncovered_islands: list[tuple[float, float]]
    monotonic_violations: int
    word_oob_violations: int
    markup_leaks: int
    dropped_counters: int
    quality_score: float
    passed: bool
    violations: list[str] = field(default_factory=list)
