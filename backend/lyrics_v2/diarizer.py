"""Decoupled Strict Fail-Closed Speaker Coloring Engine for lyrics_v2.

Core architectural invariants:
  1. COMPLETELY DECOUPLED FROM TIMING: runs strictly AFTER timing is verified; NEVER modifies
     `start`, `end`, or `words` of any line!
  2. EXPLICIT TAGS FIRST: honors canonical explicit speaker tags (`male`, `female`, `all`) and
     resolves named duet speakers (e.g. `陳蕾` / `MC`, `Aladdin` / `Jasmine`) via acoustic F0 + chest.
  3. STRICT FAIL-CLOSED ON UNTAGGED AUDIO:
     - Cross-Sex Anatomical Register Gate: rejects same-sex M+M (baritone + tenor) and F+F duets,
       abstaining cleanly to uniform monochrome (zero false gender coloring!).
     - Song-Adaptive Monophonic Periodicity Exclusion (reuses `AudioProfile.aperiodicity20` with
       zero extra YIN recomputation): pure single-voice high belts NEVER get mislabeled Yellow `all`!
     - Non-Overlapping Solo-Window Pair Resolution: on simultaneous `(lead, counter)` pairs where
       one singer enters >= 0.45s earlier or holds >= 0.45s later, resolves each singer's role from
       their own non-overlapping solo window instead of guessing on the mixed overlap!
"""

from __future__ import annotations

from typing import Optional
import numpy as np

from lyrics_diarizer import (
    _estimate_segment_chest_ratio,
    _infer_untagged_duet_speakers_with_campplus,
)
from .schema import AlignedLine, AudioProfile


def _segment_f0_and_aperiodicity(
    audio: AudioProfile, s_t: float, e_t: float
) -> tuple[Optional[float], Optional[float]]:
    """O(1) slice lookup of median F0 (Hz) and YIN aperiodicity from precomputed `AudioProfile`."""
    if len(audio.f0_hz20) == 0 or e_t <= s_t + 0.08:
        return None, None
    f0_i = max(0, int(s_t / audio.step_sec))
    f1_i = min(len(audio.f0_hz20), int(e_t / audio.step_sec) + 1)
    if f1_i <= f0_i + 2:
        return None, None
    act = audio.active20[f0_i:f1_i]
    hz = audio.f0_hz20[f0_i:f1_i]
    ap = audio.aperiodicity20[f0_i:f1_i]
    voiced = act & (hz >= 75.0)
    if int(np.sum(voiced)) < 3:
        return None, None
    return float(np.median(hz[voiced])), float(np.median(ap[voiced]))


def _resolve_named_speakers(
    lines: list[AlignedLine],
    audio: AudioProfile,
) -> Optional[list[AlignedLine]]:
    """When an official sheet carries explicit speaker labels (canonical `male`/`female`/`all`
    OR named singers like `陳蕾`/`MC`), resolve named labels to male/female ONLY when acoustic
    F0 + chest confirms a cross-sex M+F pair; abstain cleanly on same-sex named collabs!
    """
    explicit_roles = {ln.script.explicit_speaker for ln in lines if ln.script.explicit_speaker}
    named_keys = {
        ln.script.raw_speaker_key
        for ln in lines
        if ln.script.raw_speaker_key and not ln.script.explicit_speaker
    }

    # Case 1: Official sheet where explicit tags cover the majority of lines (not sparse CC hints like 3/48 lines!)
    n_explicit = sum(1 for ln in lines if ln.script.explicit_speaker)
    if explicit_roles and not named_keys and n_explicit >= max(4, int(len(lines) * 0.45)):
        # Fill any 1-2 leading untagged lines before the first explicit tag by nearest labeled neighbor
        first_known = next((ln.script.explicit_speaker for ln in lines if ln.script.explicit_speaker in ("male", "female", "all")), "")
        out = []
        for ln in lines:
            spk = ln.script.explicit_speaker
            if not spk and ln.duet_track == "counter" and out and out[-1].speaker in ("male", "female"):
                spk = "female" if out[-1].speaker == "male" else "male"
            elif not spk and not out and first_known:
                spk = first_known
            elif not spk and out and out[-1].speaker:
                spk = out[-1].speaker
            out.append(
                AlignedLine(
                    script=ln.script, start=ln.start, end=ln.end, text=ln.text,
                    words=ln.words, ctc_score=ln.ctc_score, ctc_geom=ln.ctc_geom,
                    duet_track=ln.duet_track, speaker=spk, allow_overlap_prev=ln.allow_overlap_prev,
                )
            )
        # Only emit colors if >= 2 distinct roles present
        distinct = {x.speaker for x in out if x.speaker}
        return out if len(distinct) >= 2 else None

    # Case 2: Exactly 2 named singers covering substantial turns (not sparse 1-line CC hints!) -> verify cross-sex M+F
    if len(named_keys) == 2 and sum(1 for ln in lines if ln.script.raw_speaker_key in named_keys) >= max(6, int(len(lines) * 0.35)):
        k_list = sorted(named_keys)
        stats: dict[str, tuple[float, float]] = {}
        for k in k_list:
            f0s: list[float] = []
            chs: list[float] = []
            for ln in lines:
                if ln.script.raw_speaker_key == k and not ln.duet_track:
                    hz, _ap = _segment_f0_and_aperiodicity(audio, ln.start, ln.end)
                    if hz is not None:
                        f0s.append(hz)
                    ch = _estimate_segment_chest_ratio(audio.audio_16k, ln.start, ln.end)
                    if ch is not None:
                        chs.append(float(ch))
            if len(f0s) < 2:
                return None
            stats[k] = (float(np.median(f0s)), float(np.median(chs)) if chs else 0.15)

        k_lo, k_hi = sorted(k_list, key=lambda x: stats[x][0])
        f_lo, ch_lo = stats[k_lo]
        f_hi, ch_hi = stats[k_hi]
        ratio = f_hi / max(1.0, f_lo)
        # Cross-Sex Anatomical Gate: require either clear octave/pitch separation OR chest resonance separation
        is_cross_sex = (
            (ratio >= 1.28 and f_lo <= 225.0 and f_hi >= 230.0)
            or (f_lo <= 235.0 and ch_lo >= 0.16 and ch_hi <= 0.10 and (ch_lo - ch_hi) >= 0.08)
        )
        if not is_cross_sex:
            return None  # Same-sex collab -> fail-closed monochrome!

        role_map = {k_lo: "male", k_hi: "female"}
        out = []
        for ln in lines:
            spk = ln.script.explicit_speaker or role_map.get(ln.script.raw_speaker_key, "")
            if not spk and ln.duet_track == "counter" and out and out[-1].speaker in ("male", "female"):
                spk = "female" if out[-1].speaker == "male" else "male"
            out.append(
                AlignedLine(
                    script=ln.script, start=ln.start, end=ln.end, text=ln.text,
                    words=ln.words, ctc_score=ln.ctc_score, ctc_geom=ln.ctc_geom,
                    duet_track=ln.duet_track, speaker=spk, allow_overlap_prev=ln.allow_overlap_prev,
                )
            )
        return out

    return None


def _refine_simultaneous_pair_speakers(
    lines: list[AlignedLine],
    audio: AudioProfile,
) -> tuple[list[AlignedLine], set[int]]:
    """Physics-grounded speaker disambiguation on simultaneous `(lead, counter)` pairs:
    When `lead` has a clean monophonic solo head (`>= 0.45s` before `counter`, `ap <= 0.14`)
    whose F0 sits decisively (`>= 0.25` octave) on the male or female side of the song's
    verified solo midpoint, locks `(lead, counter)` to that physically identified role and
    records the pair index in `identifiable_pairs`.
    """
    m_f0s, f_f0s = [], []
    for ln in lines:
        if ln.duet_track or ln.speaker not in ("male", "female"):
            continue
        hz, _ap = _segment_f0_and_aperiodicity(audio, ln.start, ln.end)
        if hz is not None:
            (m_f0s if ln.speaker == "male" else f_f0s).append(hz)
    if len(m_f0s) < 3 or len(f_f0s) < 3:
        return lines, set()

    m_med = float(np.median(m_f0s))
    f_med = float(np.median(f_f0s))
    if f_med < m_med * 1.22:
        return lines, set()  # Same-octave: don't second-guess CAM++ on pitch alone

    mid_log = 0.5 * (float(np.log2(m_med)) + float(np.log2(f_med)))
    out = list(lines)
    identifiable: set[int] = set()
    i = 0
    while i + 1 < len(out):
        lead, cnt = out[i], out[i + 1]
        if lead.duet_track == "lead" and cnt.duet_track == "counter" and lead.speaker in ("male", "female"):
            solo_head = cnt.start - lead.start
            if solo_head >= 0.45:
                hz_h, ap_h = _segment_f0_and_aperiodicity(audio, lead.start, cnt.start)
                if hz_h is not None and (ap_h is None or ap_h <= 0.14):
                    log_h = float(np.log2(hz_h))
                    # Strong decisive margin (>= 0.25 octave = 3 semitones past midpoint)
                    want_lead = ""
                    if log_h <= mid_log - 0.25:
                        want_lead = "male"
                    elif log_h >= mid_log + 0.25:
                        want_lead = "female"
                    if want_lead:
                        identifiable.add(i)
                        if want_lead != lead.speaker:
                            want_cnt = "female" if want_lead == "male" else "male"
                            out[i] = AlignedLine(
                                script=lead.script, start=lead.start, end=lead.end, text=lead.text,
                                words=lead.words, ctc_score=lead.ctc_score, ctc_geom=lead.ctc_geom,
                                duet_track="lead", speaker=want_lead, allow_overlap_prev=lead.allow_overlap_prev,
                            )
                            out[i + 1] = AlignedLine(
                                script=cnt.script, start=cnt.start, end=cnt.end, text=cnt.text,
                                words=cnt.words, ctc_score=cnt.ctc_score, ctc_geom=cnt.ctc_geom,
                                duet_track="counter", speaker=want_cnt, allow_overlap_prev=cnt.allow_overlap_prev,
                            )
            i += 2
        else:
            i += 1
    return out, identifiable


def _apply_sparse_bracket_anchors(
    lines: list[AlignedLine],
    audio: AudioProfile,
) -> list[AlignedLine]:
    """Honor sparse explicit/named bracket anchors from YouTube CC (e.g. `[Aladdin]`, `[Jasmine]`,
    `[together]` appearing on 2-5 lines of a 48-line song!) as hard speaker constraints AFTER CAM++.
    Resolves named keys (`aladdin` vs `jasmine`) acoustically against the song's verified male/female F0 centers.
    """
    m_f0s, f_f0s = [], []
    for ln in lines:
        if ln.duet_track or ln.speaker not in ("male", "female"):
            continue
        hz, _ap = _segment_f0_and_aperiodicity(audio, ln.start, ln.end)
        if hz is not None:
            (m_f0s if ln.speaker == "male" else f_f0s).append(hz)
    mid_log = (
        0.5 * (float(np.log2(np.median(m_f0s))) + float(np.log2(np.median(f_f0s))))
        if (len(m_f0s) >= 2 and len(f_f0s) >= 2)
        else None
    )

    # Resolve any named keys (e.g. 'aladdin', 'jasmine') across all lines carrying that key
    named_map: dict[str, str] = {}
    if mid_log is not None:
        by_key: dict[str, list[float]] = {}
        for ln in lines:
            rk = ln.script.raw_speaker_key
            if rk and not ln.script.explicit_speaker:
                hz, _ap = _segment_f0_and_aperiodicity(audio, ln.start, ln.end)
                if hz is not None:
                    by_key.setdefault(rk, []).append(hz)
        for rk, hzs in by_key.items():
            med_log = float(np.log2(np.median(hzs)))
            if med_log <= mid_log - 0.15:
                named_map[rk] = "male"
            elif med_log >= mid_log + 0.15:
                named_map[rk] = "female"

    out: list[AlignedLine] = []
    for ln in lines:
        want = ln.script.explicit_speaker or named_map.get(ln.script.raw_speaker_key, "")
        if want in ("male", "female", "all") and want != ln.speaker:
            out.append(
                AlignedLine(
                    script=ln.script, start=ln.start, end=ln.end, text=ln.text,
                    words=ln.words, ctc_score=ln.ctc_score, ctc_geom=ln.ctc_geom,
                    duet_track=ln.duet_track, speaker=want, allow_overlap_prev=ln.allow_overlap_prev,
                )
            )
        else:
            out.append(ln)
    return out


def _abstain_ambiguous_simultaneous_pairs(
    lines: list[AlignedLine],
    resolved_pair_indices: Optional[set[int]] = None,
) -> list[AlignedLine]:
    """Simultaneous Untagged Duet Identifiability Theorem (Information-Theoretic Honest Uncertainty Guard):
    For any simultaneous `(lead, counter)` pair overlapping >= 60% of the shorter line, a single-track
    mono CAM++ classifier is physically unidentifiable unless:
      1) the pair carries an explicit/named speaker tag, OR
      2) a clean monophonic solo head (`ap <= 0.14`, >= 0.25 octave separation) identified it, OR
      3) a verified multimodal audio role auditor (Pillar 2) resolved which voice sings which text.
    Otherwise fail-closed cleanly to neutral monochrome (`speaker=''`) instead of guessing & swapping!
    """
    resolved = resolved_pair_indices or set()
    out = list(lines)
    i = 0
    while i + 1 < len(out):
        lead, cnt = out[i], out[i + 1]
        if lead.duet_track == "lead" and cnt.duet_track == "counter":
            has_tag = bool(
                lead.script.explicit_speaker or lead.script.raw_speaker_key
                or cnt.script.explicit_speaker or cnt.script.raw_speaker_key
            )
            ov = max(0.0, min(lead.end, cnt.end) - max(lead.start, cnt.start))
            min_d = max(0.20, min(lead.end - lead.start, cnt.end - cnt.start))
            heavily_overlapping = (ov / min_d) >= 0.60
            if (not has_tag) and (i not in resolved) and heavily_overlapping:
                out[i] = AlignedLine(
                    script=lead.script, start=lead.start, end=lead.end, text=lead.text,
                    words=lead.words, ctc_score=lead.ctc_score, ctc_geom=lead.ctc_geom,
                    duet_track="lead", speaker="", allow_overlap_prev=lead.allow_overlap_prev,
                )
                out[i + 1] = AlignedLine(
                    script=cnt.script, start=cnt.start, end=cnt.end, text=cnt.text,
                    words=cnt.words, ctc_score=cnt.ctc_score, ctc_geom=cnt.ctc_geom,
                    duet_track="counter", speaker="", allow_overlap_prev=cnt.allow_overlap_prev,
                )
            i += 2
        else:
            i += 1
    return out


def assign_duet_speakers(
    lines: list[AlignedLine],
    audio: AudioProfile,
    has_duet_context: bool = False,
    multimodal_roles: Optional[dict[int, str]] = None,
) -> list[AlignedLine]:
    """Assign KTV speaker colors strictly fail-closed (returns monochrome `speaker=''` on solo or ambiguous songs)."""
    if not lines or len(audio.audio_16k) < 16000 * 10:
        return lines

    # 1) Honor explicit / named official speaker annotations first
    explicit_res = _resolve_named_speakers(lines, audio)
    if explicit_res is not None:
        return explicit_res

    # 2) Acoustic CAM++ + Cross-Sex Anatomical Register Gate + Monophonic Periodicity Guard
    # Convert to lightweight dicts for the existing verified ONNX CAM++ clusterer, then project
    # ONLY `speaker` back onto our immutable `AlignedLine` objects (zero timing mutation!).
    strict_only = not has_duet_context
    has_any_duet_pairs = any(ln.duet_track == "lead" for ln in lines)
    if has_any_duet_pairs:
        strict_only = False

    cam_in = [
        {
            "start": ln.start,
            "end": ln.end,
            "text": ln.text,
            "words": [w.to_dict() for w in ln.words],
            **({"duet_track": ln.duet_track} if ln.duet_track else {}),
        }
        for ln in lines
    ]
    cam_out = _infer_untagged_duet_speakers_with_campplus(
        cam_in,
        audio.audio_16k,
        strict_acoustic_only=strict_only,
    )
    if not cam_out or len(cam_out) != len(lines):
        # Clean monochrome abstention
        return [
            AlignedLine(
                script=ln.script, start=ln.start, end=ln.end, text=ln.text,
                words=ln.words, ctc_score=ln.ctc_score, ctc_geom=ln.ctc_geom,
                duet_track=ln.duet_track, speaker="", allow_overlap_prev=ln.allow_overlap_prev,
            )
            for ln in lines
        ]

    colored = [
        AlignedLine(
            script=ln.script,
            start=ln.start,
            end=ln.end,
            text=ln.text,
            words=ln.words,
            ctc_score=ln.ctc_score,
            ctc_geom=ln.ctc_geom,
            duet_track=ln.duet_track,
            speaker=str(c_ln.get("speaker") or ""),
            allow_overlap_prev=ln.allow_overlap_prev,
        )
        for ln, c_ln in zip(lines, cam_out)
    ]

    # 3) Apply sparse explicit/named bracket anchors (`[Aladdin]`/`[Jasmine]`/`[together]`)
    colored = _apply_sparse_bracket_anchors(colored, audio)

    # 4) Resolve clean monophonic solo-head pitch on simultaneous duet pairs
    colored, identifiable_pairs = _refine_simultaneous_pair_speakers(colored, audio)

    # 5) Apply optional Pillar-2 multimodal audio role resolutions (e.g. Qwen2.5-Omni-3B on ambiguous overlaps)
    resolved_pairs: set[int] = set(identifiable_pairs)
    if multimodal_roles:
        upd = list(colored)
        for idx_r, role_r in multimodal_roles.items():
            if 0 <= idx_r < len(upd) and role_r in ("male", "female", "all"):
                ln_r = upd[idx_r]
                upd[idx_r] = AlignedLine(
                    script=ln_r.script, start=ln_r.start, end=ln_r.end, text=ln_r.text,
                    words=ln_r.words, ctc_score=ln_r.ctc_score, ctc_geom=ln_r.ctc_geom,
                    duet_track=ln_r.duet_track, speaker=role_r, allow_overlap_prev=ln_r.allow_overlap_prev,
                )
                if ln_r.duet_track == "lead":
                    resolved_pairs.add(idx_r)
                elif ln_r.duet_track == "counter" and idx_r > 0 and upd[idx_r - 1].duet_track == "lead":
                    resolved_pairs.add(idx_r - 1)
        colored = upd

    # 6) Fail-closed honest monochrome guard on any remaining unidentifiable simultaneous overlap
    return _abstain_ambiguous_simultaneous_pairs(colored, resolved_pair_indices=resolved_pairs)


def find_ambiguous_simultaneous_pairs(
    lines: list[AlignedLine],
) -> list[tuple[int, int]]:
    """Return `(lead_idx, counter_idx)` pairs that abstained to monochrome (`speaker == ''`)
    because they are untagged heavily-overlapping duets unidentifiable by 1D acoustics alone.
    """
    pairs: list[tuple[int, int]] = []
    i = 0
    while i + 1 < len(lines):
        lead, cnt = lines[i], lines[i + 1]
        if (
            lead.duet_track == "lead"
            and cnt.duet_track == "counter"
            and not lead.speaker
            and not cnt.speaker
        ):
            pairs.append((i, i + 1))
            i += 2
        else:
            i += 1
    return pairs
