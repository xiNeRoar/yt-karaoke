"""First-principles 1D Duet Timeline Projection, Dual-Track Counterpoint Alignment & Speaker Role Normalization.

Provides:
- 1D Timeline Projection (`_project_duet_lines_to_1d`, `_project_synced_duet_lines_to_1d`, `_attach_projected_duet_counters`)
- Dual-Track Simultaneous Counterpoint Expansion with Acoustic Bayes-Factor Gate (`_expand_and_align_duet_counterpoint`)
- Canonical HK KTV Speaker Role Normalization + Same-Octave Chest Tiebreaker + Gender-Swapped Cover Guard
"""

from __future__ import annotations

import re
from typing import Optional

import numpy as np

from lyrics_diarizer import (
    _estimate_segment_chest_ratio,
    _estimate_segment_pitch_hz,
)
from lyrics_text import (
    CREDIT_LINE_RE,
    DUET_BARE_PAREN_COUNTERPOINT_RE,
    DUET_INLINE_COUNTERPOINT_RE,
    DUET_LEAD_SPEAKER_RE,
    DUET_MIDLINE_PAREN_RE,
    DUET_PAREN_SPEAKER_LINE_RE,
    DUET_SLASH_COUNTERPOINT_RE,
    INLINE_SPEAKER_TAG_RE,
    SECTION_HEADER_RE,
    SPEAKER_PREFIX_RE,
    VERSION_TAG_RE,
    _DUET_ALL_KEYS,
    _DUET_FEMALE_KEYS,
    _DUET_MALE_KEYS,
    _even_words_for_line,
    _extract_standalone_speaker_prefix,
    _is_collab_duet_title,
    _iter_duet_spk_matches,
    _line_script_kind,
    _norm_lyrics_cmp,
    _norm_speaker_key,
    _split_long_official_line,
    _tokenize_line_for_ctc,
    estimate_syllable_units,
)

def _attach_ctc_speaker_anchors(
    text: str,
    ctc_words: list[dict],
    min_start: float = 0.0,
) -> list[dict]:
    """Re-attach skipped leading & inline speaker tags (e.g. '男：', '女：', '合：', '（男）', '（女）', 'Chorus:')
    as 0.02s visual-width anchors immediately before their following sung word so the frontend KTV
    clip-path sweep starts on the EXACT first sung character with zero 2-char lag (100% idempotent).
    """
    if not ctc_words:
        return ctc_words
    if any(
        str(w.get("word") or "").rstrip().endswith((":", "："))
        or bool(SPEAKER_PREFIX_RE.fullmatch(str(w.get("word") or "").strip()))
        for w in ctc_words
    ):
        return ctc_words
    tags: list[tuple[int, str]] = []
    for m_start, _, raw_lbl in _iter_duet_spk_matches(text or ""):
        prefix_toks = len(_tokenize_line_for_ctc((text or "")[:m_start]))
        lbl = re.sub(r"\s+", "", raw_lbl)
        if lbl:
            tags.append((prefix_toks, lbl))
    if not tags:
        return ctc_words
    out: list[dict] = []
    t_i = 0
    floor_s = max(0.0, float(min_start))
    for wi, w in enumerate(ctc_words):
        while t_i < len(tags) and tags[t_i][0] <= wi:
            prev_e = float(out[-1]["end"]) if out else floor_s
            nxt_s = float(w["start"])
            ts = max(prev_e, max(floor_s, nxt_s - 0.02))
            te = max(ts, nxt_s)
            out.append({"word": tags[t_i][1], "start": round(ts, 3), "end": round(te, 3)})
            t_i += 1
        out.append(w)
    return out


def _project_duet_lines_to_1d(official_lines: list[str]) -> tuple[list[str], dict[int, list[str]]]:
    """First-principles 1D Timeline Projection for simultaneous duets:
    Detaches explicit parenthesized duet counterpoint overlays — both inline `'Lead (Speaker2: Counter)'`
    and next-line `'(Speaker2: Counter)'` — BEFORE 1D forced alignment (Whisper / Block CTC) so doubled
    simultaneous syllables NEVER force a 1D aligner to drift +2s..+25s late or run out of audio!
    Returns `(lead_only_lines, counters_by_lead_idx)` for M4 sequential-vs-simultaneous re-expansion.
    """
    lead_lines: list[str] = []
    counters_by_idx: dict[int, list[str]] = {}
    for raw in (official_lines or []):
        s = (raw or "").strip()
        if not s:
            continue
        m_inl = DUET_INLINE_COUNTERPOINT_RE.match(s)
        if m_inl:
            l_part = m_inl.group(1).strip()
            c_part = m_inl.group(2).strip()
            if (
                estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", l_part)) >= 3.0
                and estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", c_part)) >= 2.0
            ):
                idx_l = len(lead_lines)
                lead_lines.append(l_part)
                counters_by_idx.setdefault(idx_l, []).append(c_part)
                continue
        m_par = DUET_PAREN_SPEAKER_LINE_RE.match(s)
        if m_par and lead_lines:
            c_part = m_par.group(1).strip()
            if estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", c_part)) >= 2.0:
                counters_by_idx.setdefault(len(lead_lines) - 1, []).append(c_part)
                continue
        lead_lines.append(s)
    return lead_lines, counters_by_idx


def _attach_projected_duet_counters(
    aligned_lines: list[dict],
    lead_lines: list[str],
    counters_by_idx: dict[int, list[str]],
) -> list[dict]:
    """Re-attach projected `_simul_counters` onto aligned lead lines (exact 1-to-1 index match in standard
    alignment; occurrence-rank normalized-text match in live/section-anchored alignment).
    """
    if not aligned_lines or not counters_by_idx:
        return aligned_lines
    if len(aligned_lines) == len(lead_lines):
        for idx_l, cnts in counters_by_idx.items():
            if 0 <= idx_l < len(aligned_lines):
                aligned_lines[idx_l]["_simul_counters"] = list(cnts)
        return aligned_lines

    by_key_occ: dict[tuple[str, int], list[str]] = {}
    seen_ref: dict[str, int] = {}
    for idx_l, txt_l in enumerate(lead_lines):
        nk = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", txt_l))
        if not nk:
            continue
        occ = seen_ref.get(nk, 0)
        seen_ref[nk] = occ + 1
        if idx_l in counters_by_idx:
            by_key_occ[(nk, occ)] = list(counters_by_idx[idx_l])

    seen_al: dict[str, int] = {}
    for ln in aligned_lines:
        nk = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", str(ln.get("text") or "")))
        if not nk:
            continue
        occ = seen_al.get(nk, 0)
        seen_al[nk] = occ + 1
        cnts = by_key_occ.get((nk, occ))
        if cnts:
            ln["_simul_counters"] = list(cnts)
    return aligned_lines


def _project_synced_duet_lines_to_1d(lines: list[dict]) -> list[dict]:
    """Unified 1D Timeline Projection for Tier 1 synced LRC scaffolds (parity with Stage-1 Whisper projection):
    Detaches inline `'Lead (Speaker2: Counter)'` overlays AND compressed/overlapping next-line `'(Speaker2: Counter)'`
    overlays into `_simul_counters` BEFORE Stage-2 Block CTC so Block CTC NEVER receives doubled simultaneous syllables,
    while preserving genuine sequential parenthesized echoes (normal pace & non-overlapping). Strictly idempotent.
    """
    if not lines or any("_simul_counters" in x for x in lines):
        return lines
    out: list[dict] = []
    n_l = len(lines)
    i = 0
    while i < n_l:
        cur = dict(lines[i])
        txt = (cur.get("text") or "").strip()
        m_inl = DUET_INLINE_COUNTERPOINT_RE.match(txt)
        if m_inl:
            l_part = m_inl.group(1).strip()
            c_part = m_inl.group(2).strip()
            if (
                estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", l_part)) >= 3.0
                and estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", c_part)) >= 2.0
            ):
                cur["text"] = l_part
                cur["words"] = []
                cur["_simul_counters"] = [c_part]
                out.append(cur)
                i += 1
                continue
        m_par = DUET_PAREN_SPEAKER_LINE_RE.match(txt)
        if m_par and out:
            c_part = m_par.group(1).strip()
            syl_b = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", c_part))
            if syl_b >= 2.0:
                prev = out[-1]
                prev_txt = (prev.get("text") or "").strip()
                syl_a = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", prev_txt))
                dur_a = max(0.05, float(prev["end"]) - float(prev["start"]))
                dur_b = max(0.05, float(cur["end"]) - float(cur["start"]))
                gap_ab = float(cur["start"]) - float(prev["end"])
                comb_pace = (dur_a + dur_b) / max(1.0, syl_a + syl_b)
                is_overlap_or_compressed = (
                    abs(float(cur["start"]) - float(prev["start"])) < 0.40
                    or (gap_ab < 0.65 and (comb_pace < 0.28 or min(dur_a / max(1.0, syl_a), dur_b / max(1.0, syl_b)) < 0.20))
                )
                if is_overlap_or_compressed:
                    prev.setdefault("_simul_counters", []).append(c_part)
                    if gap_ab < 0.65:
                        prev["end"] = max(float(prev["end"]), float(cur["end"]))
                    i += 1
                    continue
        out.append(cur)
        i += 1
    return out


_PAREN_GROUP_RE = re.compile(r"[\(（]([^()（）]{1,80})[\)）]")

_NON_SUNG_PAREN_RE = re.compile(
    r"^\s*(?:x\s*\d+|\d+\s*x|repeat|rep\.?|again|ad-?lib|chorus|verse|intro|outro|bridge|solo|"
    r"oh+|ah+|uh+|mm+|hm+|woo+|hey+|yo+|yeah+|ha+|la+|na+|啊+|哦+|喔+|哈+|嗯+|啦+|耶+)\s*$",
    re.IGNORECASE,
)


def _decompose_bare_paren_counterpoint(
    txt: str,
    has_duet_context: bool,
) -> Optional[tuple[str, str, Optional[int], bool, bool]]:
    """Universal Parenthetical Layer Decomposition for duet counterpoint lines:
    Handles single trailing parens ('沒靈魂 沒有心 (空心)', 'Lead (Counter)'), single mid-line parens
    ('Prefix (Counter) Suffix'), AND multi-paren interleaved call-and-response
    ('避開 (願你改) 一個 (小小意外)', '心 (話放開) 未放開 (雨驟來)') through one structural parser.
    Strictly gated to `has_duet_context` + same-script parity (rejects translations/romanization) +
    non-sung annotation filtering.
    Returns `(lead_txt, cnt_txt, first_paren_prefix_toks, is_multi_paren, is_short_bare_paren)` or None.
    """
    if not has_duet_context or not txt or not any(ch in txt for ch in "(（"):
        return None
    if CREDIT_LINE_RE.match(txt) or "http" in txt.lower():
        return None

    valid_groups: list[tuple[int, int, str]] = []
    for m in _PAREN_GROUP_RE.finditer(txt):
        inner = m.group(1).strip()
        if not inner:
            continue
        if (
            SPEAKER_PREFIX_RE.fullmatch(inner)
            or VERSION_TAG_RE.search(inner)
            or SECTION_HEADER_RE.match(inner)
            or _NON_SUNG_PAREN_RE.match(inner)
        ):
            continue
        if estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", inner)) < 2.0:
            continue
        valid_groups.append((m.start(), m.end(), inner))

    if not valid_groups:
        return None

    lead_segs: list[str] = []
    cursor = 0
    for gs, ge, _ in valid_groups:
        seg = txt[cursor:gs].strip()
        if seg:
            lead_segs.append(seg)
        cursor = ge
    tail_seg = txt[cursor:].strip()
    if tail_seg:
        lead_segs.append(tail_seg)

    if not lead_segs:
        return None

    # Join outside-paren lead pieces cleanly: preserve contiguous CJK words across a single mid-line paren
    # ('逃離 (難逃) 這事情' -> '逃離這事情'), while keeping phrase spaces across multi-paren interleaved gaps
    # ('避開 (願你改) 一個 (小小意外)' -> '避開 一個').
    if (
        len(valid_groups) == 1
        and len(lead_segs) == 2
        and re.search(r"[\u4e00-\u9fff\u3040-\u30ff]$", lead_segs[0])
        and re.search(r"^[\u4e00-\u9fff\u3040-\u30ff]", lead_segs[1])
    ):
        lead_txt = f"{lead_segs[0]}{lead_segs[1]}".strip()
    else:
        lead_txt = " ".join(lead_segs).strip()
    cnt_txt = " ".join(g[2] for g in valid_groups).strip()

    sl_a = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", lead_txt))
    sl_b = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cnt_txt))
    is_multi_paren = len(valid_groups) >= 2
    min_lead_syl = 2.0 if is_multi_paren else 3.0
    if sl_a < min_lead_syl or sl_b < 2.0:
        return None
    if _line_script_kind(lead_txt) != _line_script_kind(cnt_txt):
        return None

    # Prefix token count before the first valid paren group anchors staggered mid-line / interleaved entry
    before_first = txt[: valid_groups[0][0]].strip()
    first_prefix_toks: Optional[int] = None
    if is_multi_paren or bool(tail_seg):
        first_prefix_toks = len(_tokenize_line_for_ctc(before_first)) if before_first else 0

    is_short_bare = (not is_multi_paren) and (not bool(tail_seg)) and (sl_b < 4.0)
    return lead_txt, cnt_txt, first_prefix_toks, is_multi_paren, is_short_bare


def _expand_and_align_duet_counterpoint(
    lines: list[dict],
    audio_dur: float,
    first_onset: float,
    align_text_fn,
    title_hint: str = "",
    align_multi_fn=None,
    db20: Optional[np.ndarray] = None,
    global_thr: float = -42.0,
) -> tuple[list[dict], int]:
    """Structural Dual-Track Simultaneous Counterpoint Duet Aligner:
    Splits & independently aligns overlapping dual-singer bars onto simultaneous (lead, counter)
    line pairs that sweep concurrently across top/bottom KTV slots:
      - Pattern A (Single-line counterpoint): `Lead（Speaker2：Counter）`, `Lead / Counter` (slash),
        and duet bare-paren `Lead (Counter)`.
        Distinguishes true sequential call-and-response (silent gap >= 0.25s, normal pace, 0 crushed
        tokens -> clean non-overlapping 2-line split) from simultaneous counterpoint (independent CTC
        on Lead + tail-syllable-anchored CTC on Counter when shorter than Lead, or full-window CTC when
        comparable length).
      - Pattern B (Adjacent 2-line counterpoint): `Lead` + `（Speaker2：Counter）`, un-parenthesized
        opposite-speaker `Speaker1: Lead` + `Speaker2: Counter`, OR single-bar tail-harmony suffix echo.
        Triggered on compressed shared bar (< 0.74x song solo pace), sequential CTC token-crush, or
        low own-window phoneme likelihood -> aligns BOTH singers independently across their shared bar!
    """
    if not lines:
        return lines, 0

    tag_count = sum(1 for ln in lines if _iter_duet_spk_matches((ln.get("text") or "").strip()))
    has_duet_context = (tag_count >= 2) or _is_collab_duet_title(title_hint)
    chorus_all_keys = set(_DUET_ALL_KEYS) | {"d"}
    for ln_ck in lines:
        for _, _, lbl_ck in _iter_duet_spk_matches((ln_ck.get("text") or "").strip()):
            k_ck = _norm_speaker_key(lbl_ck)
            if k_ck and re.search(r"[+&＆/／×,、]", k_ck):
                chorus_all_keys.add(k_ck)

    # Compute per-line & local-neighborhood (±8 lines) solo syllable pace so fast-rap verses and slow-ballad
    # choruses inside the SAME song each use their own true local musical tempo (excluding duet counterpoint bars!)
    line_solo_paces: list[Optional[float]] = []
    for idx_sp, ln in enumerate(lines):
        txt = (ln.get("text") or "").strip()
        nxt_is_paren_cnt = (idx_sp + 1 < len(lines)) and bool(
            DUET_PAREN_SPEAKER_LINE_RE.match((lines[idx_sp + 1].get("text") or "").strip())
        )
        p_val: Optional[float] = None
        if (
            not nxt_is_paren_cnt
            and not DUET_INLINE_COUNTERPOINT_RE.match(txt)
            and not DUET_PAREN_SPEAKER_LINE_RE.match(txt)
            and not DUET_BARE_PAREN_COUNTERPOINT_RE.match(txt)
            and len(_iter_duet_spk_matches(txt)) < 2
            and "/" not in txt
            and "／" not in txt
        ):
            syl = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", txt))
            dur = float(ln["end"]) - float(ln["start"])
            if syl >= 4.0 and dur >= 0.5:
                p_val = dur / syl
        line_solo_paces.append(p_val)
    valid_global_paces = [p for p in line_solo_paces if p is not None]
    solo_pace = float(np.median(valid_global_paces)) if valid_global_paces else 0.38

    def _local_solo_pace(idx_c: int) -> float:
        lo_i = max(0, idx_c - 8)
        hi_i = min(len(line_solo_paces), idx_c + 10)
        loc = [line_solo_paces[k] for k in range(lo_i, hi_i) if k not in (idx_c, idx_c + 1) and line_solo_paces[k] is not None]
        if len(loc) >= 5:
            return float(np.median(loc))
        return solo_pace

    def _line_acoustic_objective(ws_list: list[dict], gmean_v: float, syl_v: float, ref_pace: float) -> float:
        """Unified physical alignment quality objective: combines phoneme log-likelihood, crushed-token penalty,
        frozen dead-gap cohesion penalty, and impossible syllable compression penalty relative to local tempo.
        """
        if not ws_list:
            return -1e6
        n_w = len(ws_list)
        cr_f = sum(1 for w in ws_list if (float(w["end"]) - float(w["start"])) <= 0.065) / max(1, n_w)
        dur_v = max(0.05, float(ws_list[-1]["end"]) - float(ws_list[0]["start"]))
        act_pace = dur_v / max(1.0, syl_v)
        max_step = max(
            (float(ws_list[m + 1]["start"]) - float(ws_list[m]["start"]) for m in range(n_w - 1)),
            default=0.0,
        )
        comp_pen = max(0.0, float(np.log((ref_pace * 0.68) / max(0.04, act_pace))))
        gap_pen = max(0.0, max_step - 0.95)
        return float(np.log(max(1e-3, gmean_v))) - 2.4 * cr_f - 0.70 * gap_pen - 1.5 * comp_pen

    final_lines: list[dict] = []
    n = len(lines)
    i = 0
    cur_speaker = ""
    duet_pairs = 0

    def _prev_max_end() -> float:
        if not final_lines:
            return max(0.0, float(first_onset))
        if (
            len(final_lines) >= 2
            and final_lines[-1].get("duet_track") == "counter"
            and final_lines[-2].get("duet_track") == "lead"
        ):
            return max(float(final_lines[-1]["end"]), float(final_lines[-2]["end"]))
        return float(final_lines[-1]["end"])

    def _sung_words_only(ws_raw: list[dict]) -> list[dict]:
        return [
            dict(w) for w in (ws_raw or [])
            if not (
                str(w.get("word") or "").rstrip().endswith((":", "："))
                or bool(SPEAKER_PREFIX_RE.fullmatch(str(w.get("word") or "").strip()))
            )
        ]

    while i < n:
        ln = dict(lines[i])
        txt = (ln.get("text") or "").strip()
        m_sp = DUET_LEAD_SPEAKER_RE.match(txt)
        if m_sp:
            cur_speaker = _norm_speaker_key(m_sp.group(1))
        prev_end = _prev_max_end()

        # Pattern A0: Re-expand 1D-projected explicit duet counterpoints (`_simul_counters`) with zero-tradeoff
        # sequential-vs-simultaneous acoustic discrimination! Because 1D Whisper & Block CTC aligned ONLY the
        # Lead timeline (zero doubled syllables!), Lead's `[la_start, la_end]` is already exact on-beat.
        proj_cnts = ln.get("_simul_counters") or []
        if proj_cnts:
            base_ws_a = _sung_words_only(ln.get("words") or [])
            nxt_b0 = float(lines[i + 1]["start"]) if i + 1 < n else audio_dur
            if not base_ws_a:
                res_a0 = align_text_fn(txt, max(prev_end, float(ln["start"]) - 0.12), min(nxt_b0, float(ln["end"]) + 0.20), nxt_b0)
                if res_a0 is not None:
                    base_ws_a = res_a0[0]
            if base_ws_a:
                wa0 = _attach_ctc_speaker_anchors(txt, base_ws_a, min_start=prev_end)
                la_s0 = round(wa0[0]["start"], 2)
                la_e0 = round(min(nxt_b0, max(la_s0 + 0.15, wa0[-1]["end"])), 2)
                n_a0 = len(base_ws_a)
                norm_la0 = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", txt))
                emitted_seq: list[dict] = []
                emitted_sim: list[dict] = []
                seq_cursor = la_e0
                for cnt_raw in proj_cnts:
                    cnt_t0 = str(cnt_raw or "").strip()
                    if not cnt_t0:
                        continue
                    syl_b0 = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cnt_t0))
                    gap_after = nxt_b0 - seq_cursor
                    from_sim_ts = bool(ln.get("_from_simul_timestamp"))
                    min_seq_gap = max(1.65, 0.22 * syl_b0) if from_sim_ts else max(1.10, 0.14 * syl_b0)
                    is_seq_gap = False
                    if gap_after >= min_seq_gap and db20 is not None and len(db20) > 0:
                        fg0 = max(0, int((seq_cursor + 0.10) / 0.02))
                        fg1 = min(len(db20), int((nxt_b0 - 0.08) / 0.02))
                        if fg1 > fg0 + 10:
                            act_gap_sec = float(np.sum(db20[fg0:fg1] > global_thr)) * 0.02
                            if act_gap_sec >= max(0.75, 0.10 * syl_b0):
                                is_seq_gap = True
                    if is_seq_gap:
                        res_sq = align_text_fn(cnt_t0, seq_cursor, nxt_b0, nxt_b0)
                        if res_sq is not None:
                            wb_sq = _attach_ctc_speaker_anchors(cnt_t0, res_sq[0], min_start=seq_cursor)
                            bs_sq = round(wb_sq[0]["start"], 2)
                            be_sq = round(min(nxt_b0, max(bs_sq + 0.15, wb_sq[-1]["end"])), 2)
                            emitted_seq.append({"start": bs_sq, "end": be_sq, "text": cnt_t0, "words": wb_sq})
                            seq_cursor = be_sq
                            continue
                    # Simultaneous counterpoint aligned directly inside Lead's verified [la_s0, la_e0] bar!
                    n_b0 = len(_tokenize_line_for_ctc(cnt_t0))
                    norm_cb0 = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", cnt_t0))
                    is_tail_e0 = len(norm_cb0) >= 4 and len(norm_la0) > len(norm_cb0) and norm_la0.endswith(norm_cb0)
                    is_exact_echo0 = from_sim_ts and bool(norm_cb0) and norm_cb0 == norm_la0
                    if is_exact_echo0:
                        # Staggered identical-lyric canon echo ('A whole new world' -> 'A whole new world')
                        bs_win = max(prev_end, la_s0 + 0.25 * max(0.4, la_e0 - la_s0))
                    elif from_sim_ts or (not is_tail_e0 and (n_b0 / max(1, n_a0)) >= 0.72):
                        bs_win = max(prev_end, la_s0 - 0.05)
                    else:
                        tail_i0 = max(0, n_a0 - n_b0)
                        bs_win = max(prev_end, float(base_ws_a[tail_i0]["start"]) - 0.15)
                        if (la_e0 + 0.15) - bs_win < 0.35:
                            bs_win = max(prev_end, la_e0 - 0.50)
                    be_win = min(nxt_b0, la_e0 + (0.30 if from_sim_ts else 0.18))
                    res_sm = align_text_fn(cnt_t0, bs_win, be_win, be_win)
                    if res_sm is not None:
                        wb_sm = _attach_ctc_speaker_anchors(cnt_t0, res_sm[0], min_start=la_s0)
                        bs_sm = round(max(la_s0, wb_sm[0]["start"]), 2)
                        be_sm = round(min(be_win, max(bs_sm + 0.15, wb_sm[-1]["end"])), 2)
                        emitted_sim.append({
                            "start": bs_sm,
                            "end": be_sm,
                            "text": cnt_t0,
                            "words": wb_sm,
                            "duet_track": "counter",
                            "_from_paren_counter": not from_sim_ts,
                        })
                    elif from_sim_ts:
                        # Zero-Dropped-Counter Invariant: when a human caption explicitly places a simultaneous
                        # counter vocal inside [la_s0, la_e0] but loud lead singing masks its phonemes from CTC,
                        # NEVER drop the singer's lyrics — fall back to clean bar-aligned proportional words!
                        bs_fb = round(max(la_s0, bs_win), 2)
                        be_fb = round(min(be_win, max(bs_fb + 0.35, la_e0)), 2)
                        wb_fb = _even_words_for_line(cnt_t0, bs_fb, be_fb)
                        emitted_sim.append({
                            "start": bs_fb,
                            "end": be_fb,
                            "text": cnt_t0,
                            "words": wb_fb,
                            "duet_track": "counter",
                            "_from_paren_counter": False,
                        })
                if emitted_sim:
                    final_lines.append({"start": la_s0, "end": la_e0, "text": txt, "words": wa0, "duet_track": "lead"})
                    final_lines.extend(emitted_sim[:1])
                    final_lines.extend(emitted_seq)
                    duet_pairs += 1
                    i += 1
                    continue
                elif emitted_seq:
                    final_lines.append({"start": la_s0, "end": la_e0, "text": txt, "words": wa0})
                    final_lines.extend(emitted_seq)
                    i += 1
                    continue

        # Pattern A: Single-line counterpoint ('Lead（Speaker2：Counter）', 'Lead / Counter', OR universal
        # parenthetical layer decomposition covering single trailing, mid-line & multi-paren interleaved duets!)
        lead_a_txt = ""
        cnt_a_txt = ""
        infer_cnt_opp = False
        mid_anchor_prefix_toks: Optional[int] = None
        is_multi_paren_a = False
        is_short_bare_paren_a = False
        loc_pace_i = _local_solo_pace(i)
        m_inl = DUET_INLINE_COUNTERPOINT_RE.match(txt)
        if m_inl:
            lead_a_txt = m_inl.group(1).strip()
            cnt_a_txt = m_inl.group(2).strip()
        else:
            m_sl = DUET_SLASH_COUNTERPOINT_RE.match(txt) if (not CREDIT_LINE_RE.match(txt) and "http" not in txt.lower()) else None
            if m_sl:
                cand_l, cand_c = m_sl.group(1).strip(), m_sl.group(2).strip()
                sl_a = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cand_l))
                sl_b = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cand_c))
                if (
                    sl_a >= 4.0
                    and sl_b >= 4.0
                    and abs(sl_a - sl_b) <= max(4.0, 0.45 * max(sl_a, sl_b))
                    and _line_script_kind(cand_l) == _line_script_kind(cand_c)
                ):
                    lead_a_txt, cnt_a_txt = cand_l, cand_c
                    infer_cnt_opp = not bool(DUET_LEAD_SPEAKER_RE.match(cnt_a_txt))
            elif has_duet_context:
                dec_p = _decompose_bare_paren_counterpoint(txt, has_duet_context=has_duet_context)
                if dec_p is not None:
                    lead_a_txt, cnt_a_txt, mid_anchor_prefix_toks, is_multi_paren_a, is_short_bare_paren_a = dec_p
                    infer_cnt_opp = not bool(DUET_LEAD_SPEAKER_RE.match(cnt_a_txt))

        # Pattern A2: Single-line un-parenthesized 2-speaker duet ('男：Lead 女：Counter', e.g. 《羅生門》)!
        # Automatically splits sequential call-and-response cleanly AND aligns overlapping counterpoint in 20ms Dual-Track!
        if not (lead_a_txt and cnt_a_txt):
            spk_ms_a = _iter_duet_spk_matches(txt)
            if len(spk_ms_a) == 2 and spk_ms_a[0][0] == 0 and spk_ms_a[1][0] > spk_ms_a[0][1]:
                before_m2 = txt[: spk_ms_a[1][0]].rstrip()
                if not before_m2.endswith(("(", "（", "[", "【")):
                    k1_a = _norm_speaker_key(spk_ms_a[0][2])
                    k2_a = _norm_speaker_key(spk_ms_a[1][2])
                    if k1_a and k2_a and k1_a != k2_a and k1_a not in chorus_all_keys and k2_a not in chorus_all_keys:
                        cand_l = txt[: spk_ms_a[1][0]].strip()
                        cand_c = txt[spk_ms_a[1][0] :].strip()
                        if cand_l and cand_c:
                            lead_a_txt, cnt_a_txt = cand_l, cand_c

        if lead_a_txt and cnt_a_txt:
            syl_a = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", lead_a_txt))
            syl_b = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cnt_a_txt))
            min_a_req = 2.0 if is_multi_paren_a else 3.0
            if syl_a >= min_a_req and syl_b >= 2.0:
                a_toks = _tokenize_line_for_ctc(lead_a_txt)
                b_toks = _tokenize_line_for_ctc(cnt_a_txt)
                base_ws = _sung_words_only(ln.get("words") or [])
                is_sequential = False
                if (
                    mid_anchor_prefix_toks is None
                    and not is_multi_paren_a
                    and not is_short_bare_paren_a
                    and len(base_ws) == len(a_toks) + len(b_toks)
                    and a_toks
                    and b_toks
                ):
                    ba = [dict(w) for w in base_ws[: len(a_toks)]]
                    bb = [dict(w) for w in base_ws[len(a_toks) :]]
                    seq_gap = float(bb[0]["start"]) - float(ba[-1]["end"])
                    seq_dur = float(bb[-1]["end"]) - float(ba[0]["start"])
                    seq_pace = seq_dur / max(1.0, syl_a + syl_b)
                    seq_crushed = sum(1 for w in base_ws if (float(w["end"]) - float(w["start"])) <= 0.065)
                    if seq_gap >= 0.25 and seq_pace >= loc_pace_i * 0.92 and seq_crushed == 0:
                        is_sequential = True
                        wa = _attach_ctc_speaker_anchors(lead_a_txt, ba, min_start=prev_end)
                        la_seq = {
                            "start": round(wa[0]["start"], 2),
                            "end": round(max(wa[0]["start"] + 0.15, wa[-1]["end"]), 2),
                            "text": lead_a_txt,
                            "words": wa,
                        }
                        wb = _attach_ctc_speaker_anchors(cnt_a_txt, bb, min_start=la_seq["end"])
                        lb_seq: dict = {
                            "start": round(wb[0]["start"], 2),
                            "end": round(max(wb[0]["start"] + 0.15, wb[-1]["end"]), 2),
                            "text": cnt_a_txt,
                            "words": wb,
                        }
                        if infer_cnt_opp:
                            lb_seq["_infer_opp_speaker"] = True
                        final_lines.append(la_seq)
                        final_lines.append(lb_seq)
                        i += 1
                        continue

                if not is_sequential:
                    nxt_b = float(lines[i + 1]["start"]) if i + 1 < n else audio_dur
                    w_s = max(prev_end, float(ln["start"]) - 0.12)
                    w_e = min(nxt_b, float(ln["end"]) + 0.20)
                    res_a = align_text_fn(lead_a_txt, w_s, w_e, nxt_b)
                    if res_a is not None:
                        la_sung = res_a[0]
                        n_a = len(la_sung)
                        n_b = len(b_toks)
                        norm_la = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", lead_a_txt))
                        norm_cb = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", cnt_a_txt))
                        is_tail_echo_a = len(norm_cb) >= 4 and len(norm_la) > len(norm_cb) and norm_la.endswith(norm_cb)
                        b_e = w_e
                        if is_multi_paren_a and n_a > 0:
                            # Interleaved multi-paren ('避開 (願你改) 一個 (小小意外)'): anchor counter entry cleanly
                            # around the first paren position while letting counter span through the full bar end!
                            anc_first = max(0, min(n_a - 1, (mid_anchor_prefix_toks or 1) - 1))
                            b_s = max(w_s, float(la_sung[anc_first]["start"]) - 0.10)
                            if b_e - b_s < 0.45:
                                b_s = max(w_s, float(la_sung[0]["start"]) - 0.05)
                        elif mid_anchor_prefix_toks is not None and n_a > 0:
                            anc_lo = max(0, min(n_a - 1, mid_anchor_prefix_toks - max(1, n_b)))
                            anc_hi = max(anc_lo, min(n_a - 1, mid_anchor_prefix_toks + max(1, n_b)))
                            b_s = max(w_s, float(la_sung[anc_lo]["start"]) - 0.15)
                            b_e = min(w_e, float(la_sung[anc_hi]["end"]) + 0.20)
                            if b_e - b_s < 0.40:
                                b_e = min(w_e, b_s + 0.60)
                        elif not is_tail_echo_a and (n_b / max(1, n_a)) >= 0.72:
                            b_s = max(w_s, float(la_sung[0]["start"]) - 0.05)
                        else:
                            tail_idx = max(0, n_a - n_b)
                            b_s = max(w_s, float(la_sung[tail_idx]["start"]) - 0.15)
                            if w_e - b_s < 0.35:
                                b_s = max(w_s, w_e - 0.50)
                        res_b = align_text_fn(cnt_a_txt, b_s, b_e, min(nxt_b, b_e))
                        if res_b is not None:
                            lb_sung = res_b[0]
                            gm_b_a = float(res_b[2]) if len(res_b) >= 3 else 0.15
                            cr_b_a = sum(1 for w in lb_sung if (float(w["end"]) - float(w["start"])) <= 0.065)
                            # Acoustic verification gate for short (2-3 syl) bare-paren & multi-paren splits:
                            # prevents non-sung lyric annotations from becoming ghost counter tracks!
                            bare_acoustic_ok = True
                            if is_short_bare_paren_a:
                                lb_span = (float(lb_sung[-1]["end"]) - float(lb_sung[0]["start"])) if lb_sung else 0.0
                                bare_acoustic_ok = (gm_b_a >= 0.020) and (cr_b_a == 0) and (lb_span >= 0.28)
                            elif is_multi_paren_a:
                                bare_acoustic_ok = (gm_b_a >= 0.012)
                            if bare_acoustic_ok:
                                wa = _attach_ctc_speaker_anchors(lead_a_txt, la_sung, min_start=prev_end)
                                la_start = round(wa[0]["start"], 2)
                                la_end = round(min(nxt_b, max(la_start + 0.15, wa[-1]["end"])), 2)
                                wb = _attach_ctc_speaker_anchors(cnt_a_txt, lb_sung, min_start=la_start)
                                lb_start = round(max(la_start, wb[0]["start"]), 2)
                                lb_end = round(min(nxt_b, max(lb_start + 0.15, wb[-1]["end"])), 2)
                                la_obj = {
                                    "start": la_start,
                                    "end": la_end,
                                    "text": lead_a_txt,
                                    "words": wa,
                                    "duet_track": "lead",
                                }
                                lb_obj: dict = {
                                    "start": lb_start,
                                    "end": lb_end,
                                    "text": cnt_a_txt,
                                    "words": wb,
                                    "duet_track": "counter",
                                    "_from_paren_counter": True,
                                }
                                if infer_cnt_opp:
                                    lb_obj["_infer_opp_speaker"] = True
                                final_lines.append(la_obj)
                                final_lines.append(lb_obj)
                                duet_pairs += 1
                                i += 1
                                continue

        # Pattern B: Adjacent 2-line counterpoint:
        #   - P1: Lead + '（Speaker2：Counter）'
        #   - P2: Un-parenthesized opposite-speaker Lead + 'Speaker2: Counter' (excluding chorus 'all'/'d' tags)
        #   - P3: Single-bar tail-harmony suffix echo (e.g. untagged Lead + 'C: 是毒藥我吞下去儘管好勝')
        if i + 1 < n and not DUET_PAREN_SPEAKER_LINE_RE.match(txt):
            nxt = lines[i + 1]
            nxt_raw = (nxt.get("text") or "").strip()
            m_p2 = DUET_PAREN_SPEAKER_LINE_RE.match(nxt_raw)
            is_paren_b = bool(m_p2)
            # NEVER consume `nxt` into un-parenthesized Pattern B if `nxt` is itself an inline Pattern-A
            # counterpoint line OR `lines[i + 2]` is an explicit parenthesized counterpoint partner for `nxt`!
            nxt_owns_paren_counter = (
                (not is_paren_b)
                and (i + 2 < n)
                and bool(DUET_PAREN_SPEAKER_LINE_RE.match((lines[i + 2].get("text") or "").strip()))
            )
            nxt_is_inline_a = (not is_paren_b) and (
                nxt_owns_paren_counter
                or bool(
                    DUET_INLINE_COUNTERPOINT_RE.match(nxt_raw)
                    or (DUET_SLASH_COUNTERPOINT_RE.match(nxt_raw) and not CREDIT_LINE_RE.match(nxt_raw))
                    or (has_duet_context and DUET_BARE_PAREN_COUNTERPOINT_RE.match(nxt_raw))
                )
            )
            cnt_txt = m_p2.group(1).strip() if m_p2 else nxt_raw
            m_csp = None if nxt_is_inline_a else DUET_LEAD_SPEAKER_RE.match(cnt_txt)
            cnt_sp = _norm_speaker_key(m_csp.group(1)) if m_csp else ""

            norm_a = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", txt))
            norm_b = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", cnt_txt))
            is_tail_echo = (
                bool(cnt_sp)
                and cnt_sp not in chorus_all_keys
                and len(norm_b) >= 5
                and len(norm_a) > len(norm_b)
                and norm_a.endswith(norm_b)
            )
            is_opp_pair = (
                bool(cnt_sp)
                and bool(cur_speaker)
                and cnt_sp != cur_speaker
                and (is_paren_b or (cur_speaker not in chorus_all_keys and cnt_sp not in chorus_all_keys))
            )

            if is_paren_b and is_opp_pair or (not is_paren_b and (is_opp_pair or (is_tail_echo and m_sp is None))):
                infer_lead_opp_of_cnt = bool(is_tail_echo and m_sp is None and cnt_sp == cur_speaker)
                syl_a = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", txt))
                syl_b = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cnt_txt))
                dur_a = max(0.05, float(ln["end"]) - float(ln["start"]))
                dur_b = max(0.05, float(nxt["end"]) - float(nxt["start"]))
                comb_dur = float(nxt["end"]) - float(ln["start"])
                gap_ab = float(nxt["start"]) - float(ln["end"])
                comb_pace = comb_dur / max(1.0, syl_a + syl_b)
                active_pace = (dur_a + dur_b) / max(1.0, syl_a + syl_b)
                ws_a_raw = _sung_words_only(ln.get("words") or [])
                ws_b_raw = _sung_words_only(nxt.get("words") or [])
                crushed_a = sum(1 for w in ws_a_raw if (float(w["end"]) - float(w["start"])) <= 0.065)
                crushed_b = sum(1 for w in ws_b_raw if (float(w["end"]) - float(w["start"])) <= 0.065)
                crushed_ab = crushed_a + crushed_b

                # Mode 2 (Displaced-Counter Domino Crush): Lead took the full shared bar while Counter (>=5 syl) was
                # crushed (<0.16s/syl & >=2 crushed tokens) onto `lines[i+2]`, visibly crushing `lines[i+2]` as well!
                nxt2_crushed = False
                if (i + 2) < n:
                    t_n2 = (lines[i + 2].get("text") or "").strip()
                    syl_n2 = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", t_n2))
                    dur_n2 = float(lines[i + 2]["end"]) - float(lines[i + 2]["start"])
                    ws_n2 = _sung_words_only(lines[i + 2].get("words") or [])
                    cr_n2 = sum(1 for w in ws_n2 if (float(w["end"]) - float(w["start"])) <= 0.065)
                    nxt2_crushed = ((dur_n2 / max(1.0, syl_n2)) < 0.20) or (cr_n2 >= 1)

                is_displaced_crush_b = (
                    not is_paren_b
                    and is_opp_pair
                    and nxt2_crushed
                    and syl_a >= 5.0
                    and syl_b >= 5.0
                    and gap_ab <= 0.65
                    and (dur_a / max(1.0, syl_a)) >= loc_pace_i * 0.70
                    and (dur_b / max(1.0, syl_b)) < min(0.16, loc_pace_i * 0.48)
                    and crushed_b >= 2
                )

                is_displaced_tail_echo = bool(
                    is_tail_echo
                    and gap_ab <= 0.65
                    and (dur_b / max(1.0, syl_b)) < min(0.18, loc_pace_i * 0.55)
                )
                is_one_side_crushed_b = bool(
                    (not is_paren_b)
                    and is_opp_pair
                    and gap_ab <= 0.65
                    and min(dur_a / max(1.0, syl_a), dur_b / max(1.0, syl_b)) < min(0.18, loc_pace_i * 0.55)
                    and max(crushed_a, crushed_b) >= 2
                )

                # Unified Local-Tempo + Acoustic Hypothesis Candidate Filter:
                # Only evaluate Simultaneous (H_sim) vs Sequential (H_seq) when local timing or token integrity
                # shows compression/crush stress (zero extra compute & zero false positives on clean sequential lines!).
                pace_thr = min(0.30, loc_pace_i * (0.72 if is_paren_b else 0.76))
                min_pair_syl = 5.0 if (is_paren_b or is_tail_echo) else 10.0
                is_compressed_b1 = (
                    (syl_a + syl_b) >= min_pair_syl
                    and (syl_b / max(1.0, syl_a)) >= 0.55
                    and gap_ab <= 0.80
                    and (
                        active_pace < pace_thr
                        or (not is_paren_b and crushed_ab >= 3 and gap_ab <= 0.65 and active_pace < loc_pace_i * 0.98)
                        or is_one_side_crushed_b
                        or (is_tail_echo and comb_dur <= syl_a * loc_pace_i * 1.40)
                        or is_displaced_tail_echo
                        or is_displaced_crush_b
                    )
                )
                if is_compressed_b1:
                    nxt_b = float(lines[i + 2]["start"]) if i + 2 < n else audio_dur
                    cap_to_lead_end = is_displaced_crush_b or is_displaced_tail_echo
                    left_lb = (
                        min(2.4, max(0.12, float(ln["start"]) - prev_end))
                        if crushed_a >= 2
                        else (0.55 if cap_to_lead_end else 0.12)
                    )
                    w_s = max(prev_end, float(ln["start"]) - left_lb)
                    # When Counter was crushed onto the following line, restrict shared bar strictly to Lead's end
                    # so the stolen audio [ln.end .. nxt.end] is freed back to the following lines!
                    w_e = (
                        min(nxt_b, float(ln["end"]) + 0.10)
                        if cap_to_lead_end
                        else min(nxt_b, float(nxt["end"]) + 0.20)
                    )
                    res_a = align_text_fn(txt, w_s, w_e, w_e if cap_to_lead_end else nxt_b)
                    if res_a is not None:
                        la_sung = res_a[0]
                        n_a = len(la_sung)
                        n_b = max(1, len(_tokenize_line_for_ctc(cnt_txt)))
                        if is_tail_echo or (n_b / max(1, n_a)) < 0.72:
                            tail_idx = max(0, n_a - n_b)
                            b_s = max(w_s, float(la_sung[tail_idx]["start"]) - 0.14)
                            if w_e - b_s < 0.35:
                                b_s = max(w_s, w_e - 0.50)
                        else:
                            b_s = max(w_s, float(la_sung[0]["start"]) - 0.05)
                        res_b = align_text_fn(cnt_txt, b_s, w_e, w_e if cap_to_lead_end else nxt_b)
                        if res_b is not None:
                            lb_sung = res_b[0]
                            new_crushed = sum(
                                1 for w in (la_sung + lb_sung) if (float(w["end"]) - float(w["start"])) <= 0.065
                            )
                            gm_a = float(res_a[2]) if len(res_a) >= 3 else 0.15
                            gm_b = float(res_b[2]) if len(res_b) >= 3 else 0.15
                            gm_ok = (gm_a >= 0.012) and (gm_b >= 0.012)
                            # True Acoustic Bayes-Factor Gate (H_sim vs H_seq) for un-parenthesized pairs:
                            # Giving CTC a 2x wider window [a0..b1] naturally raises gmean ~1.15-1.35x even on
                            # 100% sequential fast-tempo solo lines (e.g. ballad verse -> fast alternating chorus),
                            # whereas genuine simultaneous bars collapse sequential gmean by ~8x-20x!
                            unparen_bayes_ok = True
                            gm_a_seq_val = max(0.05, gm_a)
                            gm_b_seq_val = max(0.05, gm_b)
                            if (not is_paren_b) and (not is_tail_echo):
                                seq_a_s = max(prev_end, float(ln["start"]) - 0.12)
                                seq_a_e = min(float(nxt["start"]) + 0.12, float(ln["end"]) + 0.12)
                                seq_b_s = max(float(ln["end"]) - 0.12, float(nxt["start"]) - 0.12)
                                seq_b_e = min(nxt_b, float(nxt["end"]) + 0.12)
                                res_a_seq = (
                                    align_text_fn(txt, seq_a_s, seq_a_e, min(nxt_b, seq_a_e))
                                    if (seq_a_e - seq_a_s) >= 0.25
                                    else None
                                )
                                res_b_seq = (
                                    align_text_fn(cnt_txt, seq_b_s, seq_b_e, nxt_b)
                                    if (seq_b_e - seq_b_s) >= 0.25
                                    else None
                                )
                                if res_a_seq is not None and res_b_seq is not None:
                                    gm_a_seq_val = float(res_a_seq[2]) if len(res_a_seq) >= 3 else 0.15
                                    gm_b_seq_val = float(res_b_seq[2]) if len(res_b_seq) >= 3 else 0.15
                                    lr_sim_over_seq = (gm_a * gm_b) / max(1e-9, gm_a_seq_val * gm_b_seq_val)
                                    unparen_bayes_ok = (lr_sim_over_seq >= 2.2) and (new_crushed <= crushed_ab)
                            # Unified Hypothesis Quality Verification: H_sim must strictly improve acoustic integrity
                            # (fewer crushes / higher combined local-tempo objective) over H_seq!
                            sim_obj = (
                                _line_acoustic_objective(la_sung, gm_a, syl_a, loc_pace_i)
                                + _line_acoustic_objective(lb_sung, gm_b, syl_b, loc_pace_i)
                            )
                            seq_obj = (
                                _line_acoustic_objective(ws_a_raw, gm_a_seq_val, syl_a, loc_pace_i)
                                + _line_acoustic_objective(ws_b_raw, gm_b_seq_val, syl_b, loc_pace_i)
                            )
                            crush_improved = unparen_bayes_ok and (
                                (active_pace < pace_thr and (is_paren_b or sim_obj >= seq_obj - 0.25))
                                or is_tail_echo
                                or (new_crushed < crushed_ab and sim_obj >= seq_obj - 0.15)
                                or (sim_obj > seq_obj + 0.35)
                            )
                            if gm_ok and crush_improved:
                                wa = _attach_ctc_speaker_anchors(txt, la_sung, min_start=prev_end)
                                la_start = round(wa[0]["start"], 2)
                                la_end = round(min(w_e, max(la_start + 0.15, wa[-1]["end"])), 2)
                                wb = _attach_ctc_speaker_anchors(cnt_txt, lb_sung, min_start=la_start)
                                lb_start = round(max(la_start, wb[0]["start"]), 2)
                                lb_end = round(min(w_e, max(lb_start + 0.15, wb[-1]["end"])), 2)
                                la_out: dict = {
                                    "start": la_start,
                                    "end": la_end,
                                    "text": txt,
                                    "words": wa,
                                    "duet_track": "lead",
                                }
                                if infer_lead_opp_of_cnt:
                                    la_out["_infer_opp_of_next"] = True
                                lb_out_b: dict = {
                                    "start": lb_start,
                                    "end": lb_end,
                                    "text": cnt_txt,
                                    "words": wb,
                                    "duet_track": "counter",
                                    "_from_paren_counter": is_paren_b,
                                }
                                final_lines.append(la_out)
                                final_lines.append(lb_out_b)
                                if not is_paren_b and cnt_sp:
                                    cur_speaker = cnt_sp
                                duet_pairs += 1

                                # If Mode 2 freed stolen audio [max(la_end,lb_end) .. nxt.end], immediately un-crush
                                # any domino-squeezed following lines (e.g. '越迴避' + '更回味') across the freed window!
                                if is_displaced_crush_b and align_multi_fn is not None and (i + 2) < n:
                                    j_dom = i + 2
                                    while j_dom < min(n, i + 5):
                                        t_d = (lines[j_dom].get("text") or "").strip()
                                        syl_d = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", t_d))
                                        dur_d = float(lines[j_dom]["end"]) - float(lines[j_dom]["start"])
                                        ws_d = _sung_words_only(lines[j_dom].get("words") or [])
                                        cr_d = sum(1 for w in ws_d if (float(w["end"]) - float(w["start"])) <= 0.065)
                                        if (dur_d / max(1.0, syl_d)) < 0.20 or cr_d >= 1:
                                            j_dom += 1
                                        else:
                                            break
                                    if j_dom > i + 2:
                                        dom_s = max(la_end, lb_end)
                                        dom_bound = float(lines[j_dom]["start"]) if j_dom < n else audio_dur
                                        dom_e = min(dom_bound, float(lines[j_dom - 1]["end"]) + 0.12)
                                        dom_txts = [(lines[k_d].get("text") or "").strip() for k_d in range(i + 2, j_dom)]
                                        dom_res = align_multi_fn(dom_txts, dom_s, dom_e, dom_bound)
                                        if dom_res is not None and len(dom_res) == len(dom_txts):
                                            for k_off, k_d in enumerate(range(i + 2, j_dom)):
                                                lines[k_d] = {
                                                    **lines[k_d],
                                                    "start": round(float(dom_res[k_off][0]["start"]), 2),
                                                    "end": round(max(float(dom_res[k_off][0]["start"]) + 0.15, float(dom_res[k_off][-1]["end"])), 2),
                                                    "words": dom_res[k_off],
                                                }
                                i += 2
                                continue

                # Pattern B2 (Acoustic Phoneme Likelihood Ratio Test — First-Principles Recovery):
                # Catches simultaneous counterpoint lines displaced into an interlude or wordless outro hum
                # (where LRC/YRC didn't compress the bar): ONLY triggers when own-window joint phoneme
                # likelihood (`gmean`) is low (<0.055) AND overlapping `Lead` yields >=2.0x higher joint
                # phoneme likelihood (`>=0.065`) and >=1.8x arithmetic score (`>=0.085`)!
                if is_paren_b and is_opp_pair and syl_a >= 3.0 and syl_b >= 2.0 and len(ws_a_raw) >= 3:
                    nxt_b = float(lines[i + 2]["start"]) if i + 2 < n else audio_dur
                    lead_e = float(ln["end"])
                    own_s = max(lead_e, float(nxt["start"]) - 0.10)
                    own_e = min(nxt_b, float(nxt["end"]) + 0.15)
                    res_own = align_text_fn(cnt_txt, own_s, own_e, nxt_b) if (own_e - own_s) >= 0.35 else None
                    if res_own is not None and len(res_own) >= 3:
                        own_amean = float(res_own[1])
                        own_gmean = float(res_own[2])
                        if own_gmean < 0.055:
                            n_a_tok = len(ws_a_raw)
                            n_b_tok = max(1, len(_tokenize_line_for_ctc(cnt_txt)))
                            overlap_e = min(nxt_b, lead_e + 0.10)
                            min_cand_dur = max(0.50, 0.16 * n_b_tok)
                            max_k = min(n_a_tok - 2, max(2, n_a_tok - n_b_tok + 2))
                            best_cand = None
                            best_key = (-1.0, 0.0)
                            for k_tok in range(0, max_k + 1):
                                cand_s = float(ws_a_raw[k_tok]["start"])
                                if (overlap_e - cand_s) < min_cand_dur:
                                    break
                                res_c = align_text_fn(cnt_txt, cand_s, overlap_e, overlap_e)
                                if res_c is None or len(res_c) < 3:
                                    continue
                                c_ws, c_am, c_gm = res_c[0], float(res_c[1]), float(res_c[2])
                                c_max_step = max(
                                    (float(c_ws[m + 1]["start"]) - float(c_ws[m]["start"]) for m in range(len(c_ws) - 1)),
                                    default=0.0,
                                )
                                cohesion = float(np.exp(-0.8 * max(0.0, c_max_step - 0.70)))
                                key = (c_gm * cohesion, -c_max_step)
                                if key > best_key:
                                    best_key = key
                                    best_cand = (c_ws, c_am, c_gm)
                            if (
                                best_cand is not None
                                and best_cand[2] >= max(0.065, own_gmean * 2.0)
                                and best_cand[1] >= max(0.085, own_amean * 1.8)
                            ):
                                lb_sung = best_cand[0]
                                wa = _attach_ctc_speaker_anchors(txt, ws_a_raw, min_start=prev_end)
                                la_start = round(wa[0]["start"], 2)
                                la_end = round(min(nxt_b, max(la_start + 0.15, float(ln["end"]))), 2)
                                wb = _attach_ctc_speaker_anchors(cnt_txt, lb_sung, min_start=la_start)
                                lb_start = round(max(la_start, wb[0]["start"]), 2)
                                lb_end = round(min(overlap_e, max(lb_start + 0.15, wb[-1]["end"])), 2)
                                final_lines.append({
                                    "start": la_start,
                                    "end": la_end,
                                    "text": txt,
                                    "words": wa,
                                    "duet_track": "lead",
                                })
                                final_lines.append({
                                    "start": lb_start,
                                    "end": lb_end,
                                    "text": cnt_txt,
                                    "words": wb,
                                    "duet_track": "counter",
                                    "_from_paren_counter": is_paren_b,
                                })
                                if not is_paren_b and cnt_sp:
                                    cur_speaker = cnt_sp
                                duet_pairs += 1
                                i += 2
                                continue

        # Pattern B3 (Cross-Sentence Early-Entry Overlap Rescue — Running Canon / Held-Tail Entry):
        # When Singer B (`lines[i+1]`, OR the leading speaker chunk of an inline-switch line like
        # '（男）昨日 （合）如何完美...') enters early during Singer A (`lines[i]`)'s held tail, 1D monotonicity
        # squeezes Singer B into an unsingable 0.20s stub! When genuinely squeezed AND overlapping alignment
        # achieves strictly superior acoustic phoneme likelihood (Bayes Factor verified), unlock cross-sentence
        # overlap cleanly WITHOUT truncating Singer A!
        if has_duet_context and i + 1 < n and not DUET_PAREN_SPEAKER_LINE_RE.match(txt):
            nxt_ov = lines[i + 1]
            nxt_ov_txt = (nxt_ov.get("text") or "").strip()
            ws_ov_raw = _sung_words_only(nxt_ov.get("words") or [])
            spk_ms_ov = _iter_duet_spk_matches(nxt_ov_txt)
            # Support BOTH whole squeezed line AND squeezed leading chunk before an inline speaker switch
            is_inline_ov = (
                len(spk_ms_ov) >= 2
                and spk_ms_ov[0][0] == 0
                and spk_ms_ov[1][0] > spk_ms_ov[0][1]
            )
            c1_txt = nxt_ov_txt[: spk_ms_ov[1][0]].strip() if is_inline_ov else nxt_ov_txt
            c2_txt = nxt_ov_txt[spk_ms_ov[1][0] :].strip() if is_inline_ov else ""
            n_tok_c1 = len(_tokenize_line_for_ctc(c1_txt)) if is_inline_ov else len(ws_ov_raw)
            if is_inline_ov and (n_tok_c1 <= 0 or n_tok_c1 >= len(ws_ov_raw)):
                is_inline_ov = False
                c1_txt = nxt_ov_txt
                c2_txt = ""
            c1_ws = ws_ov_raw[:n_tok_c1] if is_inline_ov else ws_ov_raw
            c2_ws = ws_ov_raw[n_tok_c1:] if is_inline_ov else []

            m_ov_sp = DUET_LEAD_SPEAKER_RE.match(c1_txt)
            ov_sp = _norm_speaker_key(m_ov_sp.group(1)) if m_ov_sp else ""
            # Track the speaker AT THE TAIL of `lines[i]` (handles inline-switch lines like '（男）歲 （女）最愛什麼都會累'!)
            cur_spk_ms = _iter_duet_spk_matches(txt)
            tail_sp_cur = _norm_speaker_key(cur_spk_ms[-1][2]) if cur_spk_ms else cur_speaker
            diff_spk_ok = (not ov_sp) or (not tail_sp_cur) or (ov_sp != tail_sp_cur)
            syl_ov = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", c1_txt))
            c1_s = float(c1_ws[0]["start"]) if c1_ws else float(nxt_ov["start"])
            c1_e = float(c1_ws[-1]["end"]) if c1_ws else float(nxt_ov["end"])
            dur_ov = max(0.05, c1_e - c1_s)
            gap_ov = c1_s - float(ln["end"])
            cr_ov_raw = sum(1 for w in c1_ws if (float(w["end"]) - float(w["start"])) <= 0.065)
            is_squeezed_entry = (
                diff_spk_ok
                and syl_ov >= 2.0
                and gap_ov <= 0.22
                and (float(ln["end"]) - float(ln["start"])) >= 0.85
                and (
                    dur_ov < max(0.42, syl_ov * min(0.16, loc_pace_i * 0.50))
                    or (cr_ov_raw >= 1 and dur_ov < 0.65)
                )
            )
            if is_squeezed_entry:
                if is_inline_ov and c2_ws:
                    ov_hi = min(float(c2_ws[0]["start"]) + 0.04, float(nxt_ov["end"]))
                else:
                    nxt2_bound = float(lines[i + 2]["start"]) if (i + 2 < n) else audio_dur
                    ov_hi = min(nxt2_bound, max(float(nxt_ov["end"]) + 0.08, nxt2_bound))
                ov_lo = max(
                    float(ln["start"]) + 0.35,
                    float(ln["end"]) - min(2.40, max(0.95, syl_ov * loc_pace_i * 1.35)),
                )
                if ov_hi - ov_lo >= max(0.55, dur_ov * 1.50):
                    seq_lo = max(float(ln["end"]) - 0.04, c1_s - 0.04)
                    res_ov_seq = (
                        align_text_fn(c1_txt, seq_lo, ov_hi, ov_hi)
                        if (ov_hi - seq_lo) >= 0.18
                        else None
                    )
                    res_ov_sim = align_text_fn(c1_txt, ov_lo, ov_hi, ov_hi)
                    if res_ov_sim is not None and res_ov_sim[0]:
                        ws_sim = res_ov_sim[0]
                        gm_sim = float(res_ov_sim[2]) if len(res_ov_sim) >= 3 else 0.15
                        gm_seq = float(res_ov_seq[2]) if (res_ov_seq is not None and len(res_ov_seq) >= 3) else 0.01
                        cr_sim = sum(1 for w in ws_sim if (float(w["end"]) - float(w["start"])) <= 0.065)
                        new_s = round(max(float(ln["start"]) + 0.25, float(ws_sim[0]["start"])), 2)
                        new_e = round(min(ov_hi, max(new_s + 0.15, float(ws_sim[-1]["end"]))), 2)
                        ov_gain_ok = (
                            new_s <= float(ln["end"]) - 0.18
                            and (new_e - new_s) >= max(0.42, dur_ov * 1.55)
                            and cr_sim <= cr_ov_raw
                            and (
                                gm_sim >= max(0.025, gm_seq * 1.45)
                                or (dur_ov <= 0.28 and gm_sim >= 0.020 and cr_sim == 0)
                            )
                        )
                        if ov_gain_ok:
                            wb_ov = _attach_ctc_speaker_anchors(c1_txt, ws_sim, min_start=new_s)
                            c1_obj = {
                                "start": round(float(wb_ov[0]["start"]), 2),
                                "end": round(min(ov_hi, max(float(wb_ov[0]["start"]) + 0.15, float(wb_ov[-1]["end"]))), 2),
                                "text": c1_txt,
                                "words": wb_ov,
                                "_allow_overlap_prev": True,
                            }
                            if is_inline_ov and c2_txt and c2_ws:
                                wb_c2 = _attach_ctc_speaker_anchors(c2_txt, c2_ws, min_start=c1_obj["end"])
                                c2_obj = {
                                    "start": round(float(wb_c2[0]["start"]), 2),
                                    "end": round(max(float(wb_c2[0]["start"]) + 0.15, float(wb_c2[-1]["end"])), 2),
                                    "text": c2_txt,
                                    "words": wb_c2,
                                }
                                lines[i + 1 : i + 2] = [c1_obj, c2_obj]
                                n = len(lines)
                            else:
                                lines[i + 1] = {**nxt_ov, **c1_obj}

        # Normal solo / non-counterpoint line: attach speaker visual-width anchors cleanly!
        ws_att = _attach_ctc_speaker_anchors(txt, list(ln.get("words") or []), min_start=prev_end)
        if ws_att:
            ln["words"] = ws_att
            if not ln.get("_allow_overlap_prev"):
                ln["start"] = round(min(float(ln["start"]), float(ws_att[0]["start"])), 2)
        final_lines.append(ln)
        i += 1

    return final_lines, duet_pairs


def _normalize_duet_speakers_and_clean_text(
    lines: list[dict],
    audio_16k: Optional[np.ndarray] = None,
) -> list[dict]:
    """Authentic Hong Kong KTV (Neway / RedMR) Duet Formatter:
    1. Detects genuine speaker-tagged duets (>=2 distinct speaker keys OR >=2 explicit 男/女/合 lines;
       leaves solo songs 100% untouched!).
    2. Maps explicit labels (男/Male -> 'male', 女/Female -> 'female', 合/All/Chorus/Duet -> 'all') AND
       singer initials/names (e.g. C:/M:/D:, 克：/容：, MC：/陳蕾：) via YIN CMNDF vocal F0 separation
       (lower F0 -> 'male' Blue, higher F0 -> 'female' Pink, with zero magic frequency ceilings!).
    3. Splits mid-line speaker transitions cleanly and synchronizes overly long (>=15-char) dual-track pairs.
    4. Strips ALL speaker prefixes and outer duet parens from `text` and `words`. 100% idempotent.
    """
    if not lines:
        return lines

    # Scan all speaker tags across lines (colon '男：', bracketed canonical '（男）', AND standalone speaker headers!)
    # Song-level verified speaker key invariant: rejects one-off solo narrative colons ('他說：'/'Baby:')
    # so solo songs are NEVER turned into fake duets or stripped of sung words!
    from lyrics_text import _collect_song_speaker_keys
    verified_song_keys = _collect_song_speaker_keys(lines)
    seen_keys: list[str] = []
    explicit_role_lines = 0
    has_inferred_duet = any(ln.get("_infer_opp_speaker") or ln.get("_infer_opp_of_next") for ln in lines)
    for ln in lines:
        txt = (ln.get("text") or "").strip()
        line_has_explicit = False
        sp_standalone = _extract_standalone_speaker_prefix(txt)
        iter_lbls = [sp_standalone] if sp_standalone else [lbl for _, _, lbl in _iter_duet_spk_matches(txt)]
        for raw_lbl in iter_lbls:
            k = _norm_speaker_key(raw_lbl)
            if not k or (verified_song_keys and k not in verified_song_keys):
                continue
            if k not in seen_keys:
                seen_keys.append(k)
            if k in _DUET_MALE_KEYS or k in _DUET_FEMALE_KEYS or k in _DUET_ALL_KEYS or k in ("m", "f", "d"):
                line_has_explicit = True
        if line_has_explicit:
            explicit_role_lines += 1

    if (len(seen_keys) < 2 and explicit_role_lines < 2 and not has_inferred_duet) or (not verified_song_keys and not has_inferred_duet):
        return lines

    seen_set = set(seen_keys)
    has_mf_pair = ("m" in seen_set) and ("f" in seen_set)
    # Compound duet keys ('j+t', 'j&t', 'm+f', '男+女') are structurally 'all', AND their individual component
    # keys ('j', 't') are provably individual solo singers — NEVER misclassify 't' (Terence) as 'all'!
    compound_all_keys: set[str] = set()
    compound_solo_parts: set[str] = set()
    for k in seen_keys:
        if re.search(r"[+&＆/／×,、]", k):
            parts_k = [p.strip() for p in re.split(r"[+&＆/／×,、]+", k) if p.strip()]
            if len(parts_k) >= 2:
                compound_all_keys.add(k)
                compound_solo_parts.update(parts_k)

    # Map every speaker key -> canonical HK KTV role ('male' | 'female' | 'all')
    role_map: dict[str, str] = {}
    unknown_keys: list[str] = []
    for k in seen_keys:
        if k in compound_all_keys:
            role_map[k] = "all"
        elif k in _DUET_MALE_KEYS or (has_mf_pair and k == "m"):
            role_map[k] = "male"
        elif k in _DUET_FEMALE_KEYS or (has_mf_pair and k == "f"):
            role_map[k] = "female"
        elif (
            k in _DUET_ALL_KEYS
            or (has_mf_pair and k in ("d", "t", "a", "c"))
            or (k in ("d", "t") and len(seen_keys) == 3 and k not in compound_solo_parts and not compound_all_keys)
        ):
            role_map[k] = "all"
        else:
            unknown_keys.append(k)

    if unknown_keys:
        f0_assigned = False
        if len(unknown_keys) >= 2 and audio_16k is not None and len(audio_16k) >= 16000 * 5:
            pitches: dict[str, list[float]] = {uk: [] for uk in unknown_keys}
            chest_ratios: dict[str, list[float]] = {uk: [] for uk in unknown_keys}
            cur_u = ""
            for ln in lines:
                txt = (ln.get("text") or "").strip()
                m_u = DUET_LEAD_SPEAKER_RE.match(txt)
                if m_u:
                    ku = _norm_speaker_key(m_u.group(1))
                    if ln.get("duet_track") != "counter":
                        cur_u = ku
                else:
                    ku = cur_u
                if ku in pitches and not ln.get("duet_track"):
                    s_u, e_u = float(ln["start"]), float(ln["end"])
                    f0 = _estimate_segment_pitch_hz(audio_16k, s_u, e_u)
                    if f0 is not None:
                        pitches[ku].append(f0)
                    ch_r = _estimate_segment_chest_ratio(audio_16k, s_u, e_u)
                    if ch_r is not None:
                        chest_ratios[ku].append(ch_r)
            if len(unknown_keys) == 2:
                k0, k1 = unknown_keys[0], unknown_keys[1]
                if pitches[k0] and pitches[k1]:
                    m0, m1 = float(np.median(pitches[k0])), float(np.median(pitches[k1]))
                    lo_f, hi_f = min(m0, m1), max(m0, m1)
                    # 1) Primary: >= 2.0 semitones median register separation (2^(2/12) = 1.122)
                    if lo_f > 0 and (hi_f / lo_f) >= 1.12:
                        role_map[k0] = "male" if m0 < m1 else "female"
                        role_map[k1] = "female" if m0 < m1 else "male"
                        f0_assigned = True
                    else:
                        # 2) Same-octave tenor/alto tiebreaker: lower-register floor p25(F0) or chest-band energy (80-235 Hz)
                        p25_0 = float(np.percentile(pitches[k0], 25))
                        p25_1 = float(np.percentile(pitches[k1], 25))
                        lo_p25, hi_p25 = min(p25_0, p25_1), max(p25_0, p25_1)
                        if lo_p25 > 0 and (hi_p25 / lo_p25) >= 1.10:
                            role_map[k0] = "male" if p25_0 < p25_1 else "female"
                            role_map[k1] = "female" if p25_0 < p25_1 else "male"
                            f0_assigned = True
                        elif chest_ratios[k0] and chest_ratios[k1]:
                            c0, c1 = float(np.median(chest_ratios[k0])), float(np.median(chest_ratios[k1]))
                            if max(c0, c1) >= max(0.04, min(c0, c1) * 1.50):
                                role_map[k0] = "male" if c0 > c1 else "female"
                                role_map[k1] = "female" if c0 > c1 else "male"
                                f0_assigned = True
            else:
                # 3+ named singers (trios / ensemble tracks): classify every singer individually via acoustic F0 register!
                med_f0_by_k = {uk: float(np.median(pitches[uk])) for uk in unknown_keys if pitches[uk]}
                if len(med_f0_by_k) >= 2:
                    lo_f = min(med_f0_by_k.values())
                    hi_f = max(med_f0_by_k.values())
                    # Use natural male/female register split (~235 Hz) bounded by the observed ensemble range
                    if lo_f > 0 and (hi_f / lo_f) >= 1.15:
                        split_hz = min(255.0, max(205.0, float(np.sqrt(lo_f * hi_f))))
                        for idx_u, uk in enumerate(unknown_keys):
                            mf = med_f0_by_k.get(uk)
                            if mf is not None:
                                role_map[uk] = "male" if mf < split_hz else "female"
                            else:
                                role_map[uk] = "male" if (idx_u % 2 == 0) else "female"
                        f0_assigned = True
        if not f0_assigned:
            if len(unknown_keys) == 2 and ("m" in unknown_keys or "f" in unknown_keys):
                for uk in unknown_keys:
                    if uk == "m":
                        role_map[uk] = "male"
                    elif uk == "f":
                        role_map[uk] = "female"
                rem_role = "female" if "male" in role_map.values() else "male"
                for uk in unknown_keys:
                    if uk not in role_map:
                        role_map[uk] = rem_role
            else:
                for idx_u, uk in enumerate(unknown_keys):
                    role_map[uk] = "male" if (idx_u % 2 == 0) else "female"

    # Cross-song speaker isolation: partition lines on >=18.0s inter-song breaks; if an entire post-break
    # section (>=6 lines) has ZERO explicit speaker tags of its own, NEVER leak Song #1's last speaker color
    # across into an untagged Song #2!
    untagged_section_starts: set[int] = set()
    sec_starts = [0]
    for idx_s in range(1, len(lines)):
        prev_e_s = max(
            float(lines[idx_s - 1]["end"]),
            float(lines[idx_s - 2]["end"]) if (idx_s >= 2 and lines[idx_s - 1].get("duet_track") == "counter") else 0.0,
        )
        if (float(lines[idx_s]["start"]) - prev_e_s) >= 18.0:
            sec_starts.append(idx_s)
    sec_starts.append(len(lines))
    for si in range(1, len(sec_starts) - 1):
        s_lo, s_hi = sec_starts[si], sec_starts[si + 1]
        if (s_hi - s_lo) >= 6:
            sec_has_tag = any(
                any(_norm_speaker_key(lbl) in role_map for _, _, lbl in _iter_duet_spk_matches((lines[k].get("text") or "").strip()))
                for k in range(s_lo, s_hi)
            )
            if not sec_has_tag:
                untagged_section_starts.add(s_lo)

    out_lines: list[dict] = []
    cur_speaker = ""

    def _opp_role(r: str) -> str:
        if r == "male":
            return "female"
        if r == "female":
            return "male"
        return r

    for idx_ln, ln in enumerate(lines):
        if idx_ln in untagged_section_starts:
            cur_speaker = ""
        raw_txt = (ln.get("text") or "").strip()
        if not raw_txt:
            continue
        # Defense-in-depth: if a standalone speaker header ('男：'/'女：'/'合：'/'男'/'J+T:') ever reaches here,
        # update cur_speaker and NEVER emit it as a KTV lyric line!
        sp_standalone_ln = _extract_standalone_speaker_prefix(raw_txt)
        if sp_standalone_ln:
            k_st = _norm_speaker_key(sp_standalone_ln)
            if k_st in role_map:
                cur_speaker = role_map[k_st]
            continue
        m_pw = DUET_PAREN_SPEAKER_LINE_RE.match(raw_txt)
        txt = m_pw.group(1).strip() if m_pw else raw_txt

        matches = [
            (ms, me, lbl) for ms, me, lbl in _iter_duet_spk_matches(txt)
            if _norm_speaker_key(lbl) in role_map
        ]

        sung_ws = [
            dict(w) for w in (ln.get("words") or [])
            if not (
                str(w.get("word") or "").rstrip().endswith((":", "："))
                or bool(SPEAKER_PREFIX_RE.fullmatch(str(w.get("word") or "").strip()))
            )
        ]

        chunks: list[tuple[Optional[str], str]] = []
        if not matches:
            chunks.append((None, txt))
        else:
            lead_before = txt[: matches[0][0]].strip()
            if lead_before:
                chunks.append((None, lead_before))
            for mi, (ms, me, lbl) in enumerate(matches):
                role_m = role_map[_norm_speaker_key(lbl)]
                seg_end = matches[mi + 1][0] if (mi + 1 < len(matches)) else len(txt)
                seg_body = txt[me:seg_end].strip()
                if seg_body:
                    chunks.append((role_m, seg_body))

        if not chunks:
            continue

        if len(chunks) == 1:
            exp_role, clean_body = chunks[0]
            if exp_role:
                eff_role = exp_role
            elif ln.get("_infer_opp_of_next") and idx_ln + 1 < len(lines):
                nxt_matches = [
                    role_map[_norm_speaker_key(lbl)]
                    for _, _, lbl in _iter_duet_spk_matches((lines[idx_ln + 1].get("text") or "").strip())
                    if _norm_speaker_key(lbl) in role_map
                ]
                eff_role = _opp_role(nxt_matches[0]) if nxt_matches else cur_speaker
            elif ln.get("_infer_opp_speaker") and cur_speaker in ("male", "female"):
                eff_role = _opp_role(cur_speaker)
            else:
                eff_role = cur_speaker
            # Update cur_speaker unless this counter came from a parenthetical backing interjection ('Lead（男：空心）')
            is_paren_cnt = bool(ln.get("duet_track") == "counter" and ln.get("_from_paren_counter", True))
            if (exp_role or ln.get("_infer_opp_of_next")) and not is_paren_cnt and eff_role:
                cur_speaker = eff_role
            new_ln = {k: v for k, v in ln.items() if (not str(k).startswith("_")) or k == "_allow_overlap_prev"}
            new_ln["text"] = clean_body
            if sung_ws:
                new_ln["words"] = sung_ws
                new_ln["start"] = round(float(sung_ws[0]["start"]), 2)
                new_ln["end"] = round(max(new_ln["start"] + 0.15, float(sung_ws[-1]["end"])), 2)
            if eff_role:
                new_ln["speaker"] = eff_role
            out_lines.append(new_ln)
        else:
            tok_counts = [max(1, len(_tokenize_line_for_ctc(body))) for _, body in chunks]
            total_toks = sum(tok_counts)
            ls_all, le_all = float(ln["start"]), float(ln["end"])
            w_cursor = 0
            acc_toks = 0
            use_word_slice = (len(sung_ws) == total_toks)

            for ci, ((exp_role, clean_body), n_tk) in enumerate(zip(chunks, tok_counts)):
                eff_role = exp_role if exp_role else cur_speaker
                if exp_role and ln.get("duet_track") != "counter":
                    cur_speaker = exp_role

                if use_word_slice:
                    seg_ws = [dict(w) for w in sung_ws[w_cursor : w_cursor + n_tk]]
                    w_cursor += n_tk
                    s_c = round(float(seg_ws[0]["start"]), 2)
                    e_c = round(max(s_c + 0.15, float(seg_ws[-1]["end"])), 2)
                elif sung_ws and w_cursor < len(sung_ws):
                    take = len(sung_ws) - w_cursor if ci == len(chunks) - 1 else max(
                        1, min(len(sung_ws) - w_cursor - (len(chunks) - 1 - ci), int(round(len(sung_ws) * (n_tk / total_toks))))
                    )
                    seg_ws = [dict(w) for w in sung_ws[w_cursor : w_cursor + take]]
                    w_cursor += take
                    s_c = round(float(seg_ws[0]["start"]), 2)
                    e_c = round(max(s_c + 0.15, float(seg_ws[-1]["end"])), 2)
                else:
                    s_c = round(ls_all + (le_all - ls_all) * (acc_toks / max(1, total_toks)), 2)
                    e_c = round(max(s_c + 0.20, ls_all + (le_all - ls_all) * ((acc_toks + n_tk) / max(1, total_toks))), 2)
                    seg_ws = _even_words_for_line(clean_body, s_c, e_c)
                acc_toks += n_tk

                sub_ln: dict = {
                    "start": s_c,
                    "end": e_c,
                    "text": clean_body,
                    "words": seg_ws,
                }
                if eff_role:
                    sub_ln["speaker"] = eff_role
                out_lines.append(sub_ln)

    # Synchronized sub-phrase split for extra-long (>=15 CJK chars) simultaneous (lead, counter) pairs
    # (e.g. '你矢口否認 我都很確定 逃離這事情' + '你矢口否認 我都很確定 難逃這事情') so every row stays <=11 chars!
    synced_out: list[dict] = []
    idx_p = 0
    while idx_p < len(out_lines):
        if (
            idx_p + 1 < len(out_lines)
            and out_lines[idx_p].get("duet_track") == "lead"
            and out_lines[idx_p + 1].get("duet_track") == "counter"
        ):
            la_p, lb_p = out_lines[idx_p], out_lines[idx_p + 1]
            pa = _split_long_official_line(la_p["text"])
            pb = _split_long_official_line(lb_p["text"])
            if len(pa) >= 2 and len(pa) == len(pb):
                wsa, wsb = la_p.get("words") or [], lb_p.get("words") or []
                tka = [len(_tokenize_line_for_ctc(s)) for s in pa]
                tkb = [len(_tokenize_line_for_ctc(s)) for s in pb]
                if sum(tka) == len(wsa) and sum(tkb) == len(wsb) and all(x > 0 for x in tka + tkb):
                    ca = cb = 0
                    for sub_a, na_k, sub_b, nb_k in zip(pa, tka, pb, tkb):
                        swa = [dict(w) for w in wsa[ca : ca + na_k]]
                        swb = [dict(w) for w in wsb[cb : cb + nb_k]]
                        ca += na_k
                        cb += nb_k
                        sa_k = round(float(swa[0]["start"]), 2)
                        ea_k = round(max(sa_k + 0.15, float(swa[-1]["end"])), 2)
                        sb_k = round(max(sa_k, float(swb[0]["start"])), 2)
                        eb_k = round(max(sb_k + 0.15, float(swb[-1]["end"])), 2)
                        synced_out.append({**la_p, "start": sa_k, "end": ea_k, "text": sub_a, "words": swa})
                        synced_out.append({**lb_p, "start": sb_k, "end": eb_k, "text": sub_b, "words": swb})
                    idx_p += 2
                    continue
        synced_out.append(out_lines[idx_p])
        idx_p += 1

    # Gender-swapped live-cover acoustic guard: when explicit '男：'/'女：' tags were inherited from an original
    # studio duet but a live cover completely inverted the male & female parts (e.g. female sang original male verse
    # >= +4 semitones higher in BOTH median F0 and p25 F0), automatically swap 'male' <-> 'female'!
    if audio_16k is not None and len(audio_16k) >= 16000 * 10:
        m_f0s: list[float] = []
        f_f0s: list[float] = []
        for ln_v in synced_out:
            if ln_v.get("duet_track"):
                continue
            sp_v = ln_v.get("speaker")
            if sp_v not in ("male", "female"):
                continue
            f0_v = _estimate_segment_pitch_hz(audio_16k, float(ln_v["start"]), float(ln_v["end"]))
            if f0_v is not None:
                if sp_v == "male":
                    m_f0s.append(f0_v)
                else:
                    f_f0s.append(f0_v)
        if len(m_f0s) >= 3 and len(f_f0s) >= 3:
            m_med, f_med = float(np.median(m_f0s)), float(np.median(f_f0s))
            m_p25, f_p25 = float(np.percentile(m_f0s, 25)), float(np.percentile(f_f0s, 25))
            if f_med > 0 and f_p25 > 0 and (m_med / f_med) >= 1.25 and (m_p25 / f_p25) >= 1.20:
                for ln_v in synced_out:
                    if ln_v.get("speaker") == "male":
                        ln_v["speaker"] = "female"
                    elif ln_v.get("speaker") == "female":
                        ln_v["speaker"] = "male"

    return synced_out

