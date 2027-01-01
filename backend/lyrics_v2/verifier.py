"""Hard Invariant Output Contract & Objective Ground-Truth Auditor for lyrics_v2.

Enforces ALL structural KTV invariants in ONE deterministic pass:
  1. Strictly monotonic line & word bounds (while preserving explicit simultaneous duet pairs
     and cross-sentence early-entry overlaps!)
  2. Zero degenerate 0.00s clamped sung words & zero WORD_OOB
  3. Zero markup/credit leaks (`[Aladdin]`, `♪`, `<b>`, etc.)
  4. Zero dropped simultaneous counter vocals
  5. Objective ground-truth audit against `AudioProfile` (`vocal_coverage`, `singing_coverage`,
     `uncovered_islands`, `crushed_lines`, `median_ctc`, `quality_score`)
"""

from __future__ import annotations

import re
from typing import Optional
import numpy as np

from lyrics_text import (
    SPEAKER_PREFIX_RE,
    estimate_syllable_units,
)
from .schema import AlignedLine, AudioProfile, AuditReport, WordSpan


_LEAK_MARKUP_RE = re.compile(
    r"(?:[♪♫♬♩🎵🎶]|</?[A-Za-z][^>]*>|^\s*\[[^\]]{1,24}\]\s*)"
)


def _is_speaker_anchor(word: str) -> bool:
    wd = (word or "").strip()
    return wd.endswith((":", "：")) or bool(SPEAKER_PREFIX_RE.fullmatch(wd))


def even_word_spans(text: str, start: float, end: float, score: float = 0.0) -> list[WordSpan]:
    """Syllable-weighted proportional fallback WordSpans (zero overlap, exact [start, end])."""
    s = round(float(start), 3)
    e = round(max(s + 0.15, float(end)), 3)
    raw = (text or "").strip()
    if not raw:
        return []
    # Tokenize CJK per-char and Latin/Hangul per-word
    toks = re.findall(r"[\u4e00-\u9fff\u3040-\u30ff]|[A-Za-z0-9'\-]+|[\uac00-\ud7af]+", raw)
    if not toks:
        return [WordSpan(word=raw, start=s, end=e, score=score)]
    wts = [max(1.0, estimate_syllable_units(tk)) for tk in toks]
    tot = float(sum(wts))
    out: list[WordSpan] = []
    acc = 0.0
    for tk, wt in zip(toks, wts):
        u0 = acc / tot
        acc += wt
        u1 = acc / tot
        ws = round(s + (e - s) * u0, 3)
        we = round(s + (e - s) * u1, 3)
        out.append(WordSpan(word=tk, start=ws, end=max(ws, we), score=score))
    if out:
        out[-1] = WordSpan(word=out[-1].word, start=out[-1].start, end=e, score=score)
    return out


def _repair_line_words(line: AlignedLine) -> list[WordSpan]:
    """Clamp word timestamps strictly inside `[line.start, line.end]` and redistribute any
    degenerate `<= 0.021s` clamped sung word runs without stretching 0.02s speaker anchors.
    """
    ls, le = float(line.start), float(line.end)
    if not line.words:
        return even_word_spans(line.text, ls, le, score=line.ctc_score)

    ws = [WordSpan(w.word, float(w.start), float(w.end), float(w.score)) for w in line.words]
    n = len(ws)
    prev_e = ls
    clamped: list[list] = []
    for wi, w in enumerate(ws):
        s_i = max(prev_e, min(le, w.start))
        e_i = max(s_i, min(le, w.end))
        if wi == n - 1:
            e_i = le
        clamped.append([w.word, round(s_i, 3), round(e_i, 3), w.score])
        prev_e = e_i

    sung_cnt = max(1, sum(1 for row in clamped if not _is_speaker_anchor(row[0])))
    span = max(0.05, le - ls)
    min_w = min(0.04, span / sung_cnt)

    idx = 0
    while idx < n:
        if (not _is_speaker_anchor(clamped[idx][0])) and (clamped[idx][2] - clamped[idx][1]) <= 0.021 and min_w > 0.021:
            j = idx + 1
            while j < n and (not _is_speaker_anchor(clamped[j][0])) and (clamped[j][2] - clamped[j][1]) <= 0.021:
                j += 1
            r_s, r_e = idx, j
            while ((le if r_e == n else clamped[r_e][1]) - (ls if r_s == 0 else clamped[r_s - 1][2])) < (min_w * (r_e - r_s)) - 1e-4:
                can_l = r_s > 0 and not _is_speaker_anchor(clamped[r_s - 1][0])
                can_r = r_e < n and not _is_speaker_anchor(clamped[r_e][0])
                if not can_l and not can_r:
                    break
                ld = (clamped[r_s - 1][2] - clamped[r_s - 1][1]) if can_l else -1.0
                rd = (clamped[r_e][2] - clamped[r_e][1]) if can_r else -1.0
                if can_l and (not can_r or ld >= rd):
                    r_s -= 1
                elif can_r:
                    r_e += 1
            seg_s = ls if r_s == 0 else clamped[r_s - 1][2]
            seg_e = le if r_e == n else clamped[r_e][1]
            if seg_e > seg_s + 0.01:
                wts = [max(1.0, estimate_syllable_units(clamped[k][0])) for k in range(r_s, r_e)]
                tot = float(sum(wts))
                acc = 0.0
                for k, wt in zip(range(r_s, r_e), wts):
                    u0 = acc / tot
                    acc += wt
                    u1 = acc / tot
                    clamped[k][1] = round(seg_s + (seg_e - seg_s) * u0, 3)
                    clamped[k][2] = round(seg_s + (seg_e - seg_s) * u1, 3)
            idx = max(j, r_e)
        else:
            idx += 1

    return [WordSpan(word=r[0], start=r[1], end=r[2], score=r[3]) for r in clamped]


def enforce_monotonic_contract(
    lines: list[AlignedLine],
    audio_dur: float,
    floor_sec: float = 0.0,
) -> list[AlignedLine]:
    """Enforce global monotonic non-overlapping contract while preserving intentional
    simultaneous duet pairs (`lead` + `counter`) and explicit early-entry overlaps.
    """
    if not lines:
        return []
    floor_t = max(0.0, float(floor_sec))
    ceil_t = float(audio_dur) if audio_dur > 0 else 1e9
    out: list[AlignedLine] = []

    for i, ln in enumerate(lines):
        ls = max(floor_t, min(ceil_t, float(ln.start)))
        le = max(ls + 0.15, min(ceil_t, float(ln.end)))

        is_counter_pair = (
            bool(out)
            and ln.duet_track == "counter"
            and out[-1].duet_track == "lead"
        )
        if is_counter_pair:
            # Counter never starts before its lead partner (keeps deterministic linear scan)
            lead_s = float(out[-1].start)
            ls = max(lead_s, ls)
            le = max(ls + 0.15, min(ceil_t, le))
        elif out:
            # Effective previous end accounts for simultaneous (lead, counter) pair max end
            if len(out) >= 2 and out[-1].duet_track == "counter" and out[-2].duet_track == "lead":
                prev_end = max(float(out[-1].end), float(out[-2].end))
                prev_start = float(out[-2].start)
            else:
                prev_end = float(out[-1].end)
                prev_start = float(out[-1].start)

            if ln.allow_overlap_prev:
                # Preserve genuine cross-sentence early-entry overlap; enforce strictly monotonic start
                ls = max(prev_start + 0.05, ls)
                le = max(ls + 0.15, min(ceil_t, le))
            elif ls < prev_end:
                # Non-overlapping lines: trim tiny overlap gently without crushing either line
                mid = prev_end
                if (prev_end - ls) <= 0.35 and (out[-1].end - out[-1].start) >= 0.65:
                    mid = round(max(out[-1].start + 0.30, ls), 2)
                    if len(out) >= 2 and out[-1].duet_track == "counter" and out[-2].duet_track == "lead" and out[-2].end > mid:
                        mid = round(max(mid, out[-2].start + 0.30), 2)
                        out[-2] = out[-2].with_timing(out[-2].start, mid, _repair_line_words(out[-2].with_timing(out[-2].start, mid, out[-2].words)))
                    if out[-1].end > mid:
                        out[-1] = out[-1].with_timing(out[-1].start, mid, _repair_line_words(out[-1].with_timing(out[-1].start, mid, out[-1].words)))
                    ls = mid
                else:
                    ls = prev_end
                le = max(ls + 0.15, min(ceil_t, le))

        fixed = ln.with_timing(ls, le, ln.words)
        fixed_ws = _repair_line_words(fixed)
        out.append(fixed.with_timing(ls, le, fixed_ws))
    return out


def audit_alignment(
    lines: list[AlignedLine],
    audio: AudioProfile,
    expected_counters: int = 0,
) -> AuditReport:
    """Compute objective, ground-truth quality metrics directly against `AudioProfile`."""
    if not lines:
        return AuditReport(
            line_count=0, duet_pair_count=0, vocal_coverage=0.0, singing_coverage=0.0,
            text_on_active_ratio=0.0, median_ctc=0.0, p25_ctc=0.0, crushed_lines=0,
            stretched_lines=0, uncovered_singing_sec=float(np.sum(audio.singing20)) * audio.step_sec,
            uncovered_islands=list(audio.singing_islands), monotonic_violations=0,
            word_oob_violations=0, markup_leaks=0, dropped_counters=expected_counters,
            quality_score=0.0, passed=False, violations=["empty_lines"],
        )

    n_db = len(audio.db20)
    step = audio.step_sec
    cov_mask = np.zeros(n_db, dtype=bool)

    crushed = 0
    stretched = 0
    mono_viol = 0
    oob_viol = 0
    markup_leaks = 0
    text_active_frames = 0
    text_total_frames = 0
    ctc_scores: list[float] = []
    duet_pairs = 0

    for i, ln in enumerate(lines):
        ls, le = float(ln.start), float(ln.end)
        dur = max(0.0, le - ls)
        syl = max(1.0, estimate_syllable_units(ln.text))
        if ln.duet_track == "lead":
            duet_pairs += 1
        if dur < 0.25 or (syl >= 3.0 and (dur / syl) < 0.08):
            crushed += 1
        if dur > max(12.0, syl * 1.8 + 4.0):
            stretched += 1
        if _LEAK_MARKUP_RE.search(ln.text or ""):
            markup_leaks += 1
        if ln.ctc_score > 0.0:
            ctc_scores.append(float(ln.ctc_score))

        # Monotonic check (respecting duet pairs & allowed early-entry overlap)
        if i > 0:
            prev = lines[i - 1]
            is_pair = (ln.duet_track == "counter" and prev.duet_track == "lead")
            if is_pair:
                if ls < prev.start - 0.02:
                    mono_viol += 1
            elif ln.allow_overlap_prev:
                if ls < prev.start - 0.02:
                    mono_viol += 1
            else:
                prev_e = max(prev.end, lines[i - 2].end) if (i >= 2 and prev.duet_track == "counter" and lines[i - 2].duet_track == "lead") else prev.end
                if ls < prev_e - 0.02:
                    mono_viol += 1

        for w in ln.words:
            if w.start < ls - 0.02 or w.end > le + 0.02 or w.end < w.start - 0.01:
                oob_viol += 1

        if n_db > 0:
            f0 = max(0, int((ls - 0.40) / step))
            f1 = min(n_db, int((le + 0.40) / step) + 1)
            cov_mask[f0:f1] = True
            tf0 = max(0, int(ls / step))
            tf1 = min(n_db, int(le / step) + 1)
            if tf1 > tf0:
                text_total_frames += (tf1 - tf0)
                text_active_frames += int(np.sum(audio.active20[tf0:tf1]))

    act_tot = int(np.sum(audio.active20))
    vocal_cov = float(np.sum(audio.active20 & cov_mask)) / max(1, act_tot) if act_tot > 0 else 1.0
    sing_tot = int(np.sum(audio.singing20))
    sing_cov = float(np.sum(audio.singing20 & cov_mask)) / max(1, sing_tot) if sing_tot > 0 else 1.0
    text_on_act = float(text_active_frames) / max(1, text_total_frames)

    # Identify contiguous uncovered singing islands >= 2.5s
    uncov_mask = audio.singing20 & (~cov_mask)
    uncov_islands: list[tuple[float, float]] = []
    i_u = 0
    while i_u < n_db:
        if uncov_mask[i_u]:
            j_u = i_u + 1
            while j_u < n_db and uncov_mask[j_u]:
                j_u += 1
            if (j_u - i_u) * step >= 2.5:
                uncov_islands.append((round(i_u * step, 2), round(j_u * step, 2)))
            i_u = j_u
        else:
            i_u += 1
    uncov_sec = float(np.sum(uncov_mask)) * step

    med_ctc = float(np.median(ctc_scores)) if ctc_scores else 0.0
    p25_ctc = float(np.percentile(ctc_scores, 25)) if ctc_scores else 0.0
    actual_counters = sum(1 for ln in lines if ln.duet_track == "counter")
    dropped_cnt = max(0, expected_counters - actual_counters)

    violations: list[str] = []
    if mono_viol > 0:
        violations.append(f"monotonic={mono_viol}")
    if oob_viol > 0:
        violations.append(f"word_oob={oob_viol}")
    if markup_leaks > 0:
        violations.append(f"markup_leaks={markup_leaks}")
    if crushed > max(2, int(len(lines) * 0.08)):
        violations.append(f"crushed={crushed}")
    if sing_tot >= int(15.0 / step) and sing_cov < 0.72:
        violations.append(f"low_singing_coverage={sing_cov:.2f}")

    # Composite quality score in [0, 1] matching v1 telemetry scale
    q_score = round(
        max(0.0, min(1.0, 0.50 * min(1.0, med_ctc * 2.2) + 0.35 * sing_cov + 0.15 * text_on_act - 0.05 * crushed)),
        4,
    )
    return AuditReport(
        line_count=len(lines),
        duet_pair_count=duet_pairs,
        vocal_coverage=round(vocal_cov, 4),
        singing_coverage=round(sing_cov, 4),
        text_on_active_ratio=round(text_on_act, 4),
        median_ctc=round(med_ctc, 4),
        p25_ctc=round(p25_ctc, 4),
        crushed_lines=crushed,
        stretched_lines=stretched,
        uncovered_singing_sec=round(uncov_sec, 2),
        uncovered_islands=uncov_islands,
        monotonic_violations=mono_viol,
        word_oob_violations=oob_viol,
        markup_leaks=markup_leaks,
        dropped_counters=dropped_cnt,
        quality_score=q_score,
        passed=(len(violations) == 0),
        violations=violations,
    )
