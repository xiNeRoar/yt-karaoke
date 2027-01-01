"""Unified Source Adapter for lyrics_v2.

Normalizes EVERY lyric source (NetEase YRC, YouTube Human CC, LRCLIB Synced LRC,
Official Plain Lyrics, Multi-Song Official, Shazam, Multilingual ASR) into ONE single
canonical `SongScript` with:
  - Clean KTV text & credit/markup removal
  - Unified 1D Duet Projection (inline parens, multi-paren interleaved, slash, next-line
    compressed parens, AND same-timestamp simultaneous captions -> `ScriptLine.counter_texts`)
  - Audio-first singing-island filtering of non-singing spoken intro/outro lines
  - Audio-grounded language matching (never trusts video title/metadata alone!)
"""

from __future__ import annotations

import re
from typing import Optional
import numpy as np

from lyrics_duet import _decompose_bare_paren_counterpoint
from lyrics_text import (
    CREDIT_LINE_RE,
    DUET_INLINE_COUNTERPOINT_RE,
    DUET_LEAD_SPEAKER_RE,
    DUET_PAREN_SPEAKER_LINE_RE,
    DUET_SLASH_COUNTERPOINT_RE,
    INLINE_SPEAKER_TAG_RE,
    _DUET_ALL_KEYS,
    _DUET_FEMALE_KEYS,
    _DUET_MALE_KEYS,
    _clean_inline_lyric_markup,
    _is_collab_duet_title,
    _iter_duet_spk_matches,
    _line_script_kind,
    _norm_speaker_key,
    _sanitize_subtitle_lines,
    clean_lyric_lines,
    detect_lyrics_language,
    estimate_syllable_units,
)
from .schema import AudioProfile, ScriptLine, SongScript, WordSpan


def _canonical_role_from_key(spk_key: str) -> str:
    if not spk_key:
        return ""
    if spk_key in _DUET_ALL_KEYS or spk_key == "d" or re.search(r"[+&＆/／×,、]", spk_key):
        return "all"
    if spk_key in _DUET_MALE_KEYS:
        return "male"
    if spk_key in _DUET_FEMALE_KEYS:
        return "female"
    return ""


def _extract_leading_speaker(text: str) -> tuple[str, str, str]:
    """Extract leading speaker prefix from `text`, returning `(clean_text, canonical_role, raw_key)`."""
    s = (text or "").strip()
    m = DUET_LEAD_SPEAKER_RE.match(s)
    if not m:
        return s, "", ""
    raw_key = _norm_speaker_key(m.group(1))
    role = _canonical_role_from_key(raw_key)
    stripped = s[m.end() :].strip()
    if not stripped:
        return s, "", ""
    return stripped, role, raw_key


def _project_raw_entries_to_script(
    raw_entries: list[dict],
    *,
    source_kind: str,
    source_label: str,
    language: str,
    is_timed: bool,
    title_hint: str = "",
    yt_artist: str = "",
    yt_channel: str = "",
    is_live_video: bool = False,
    quality_tier: str = "official",
) -> SongScript:
    """Single canonical projection converting raw timed/untimed lyric entries into `SongScript`.

    Handles ALL duet notation families uniformly:
      1. Pre-projected `_simul_counters` (from same-timestamp YouTube JSON3 events)
      2. Inline speaker parens: `Lead (女：Counter)`
      3. Multi-paren interleaved & bare duet parens: `避開 (願你改) 一個 (小小意外)` / `沒靈魂 沒有心 (空心)`
      4. Slash counterpoint: `Lead / Counter` (equal-script comparable length)
      5. Next-line compressed/overlapping `(Spk: Counter)` overlays
      6. Inline 2-speaker single-line `男：Lead 女：Counter`
    """
    tag_count = sum(1 for e in raw_entries if _iter_duet_spk_matches(str(e.get("text") or "")))
    has_duet_ctx = (tag_count >= 2) or _is_collab_duet_title(title_hint, yt_artist, yt_channel)

    staged: list[dict] = []
    n_raw = len(raw_entries)
    i = 0
    while i < n_raw:
        e = raw_entries[i]
        raw_t = str(e.get("text") or "").strip()
        if not raw_t:
            i += 1
            continue

        hs = float(e["start"]) if (is_timed and e.get("start") is not None) else None
        he = float(e["end"]) if (is_timed and e.get("end") is not None) else None
        h_words: list[WordSpan] = []
        if is_timed and isinstance(e.get("words"), list):
            for w in e["words"]:
                wt = str(w.get("word") or "").strip()
                if wt and w.get("start") is not None and w.get("end") is not None:
                    h_words.append(WordSpan(wt, float(w["start"]), float(w["end"]), float(w.get("score") or 0.0)))

        pre_cnts = [str(c).strip() for c in (e.get("_simul_counters") or []) if str(c).strip()]
        from_ts = bool(e.get("_from_simul_timestamp"))
        is_music = e.get("_has_music_note")
        brk_spk = str(e.get("_bracket_speaker") or "").strip()

        # 1) Pre-projected simultaneous counters (same-timestamp JSON3)
        if pre_cnts:
            staged.append({
                "text": raw_t, "hs": hs, "he": he, "hw": h_words,
                "cnts": pre_cnts, "from_ts": from_ts, "is_music": is_music, "brk_spk": brk_spk,
            })
            i += 1
            continue

        # 2) Next-line `(Speaker: Counter)` overlay:
        #    - Attach to previous lead ONLY when previous line doesn't already carry a simultaneous counter
        #      AND (untimed OR genuinely overlapping/compressed into the same bar).
        #    - Otherwise unwrap outer parens cleanly so sequential `(男：...)` lines preserve their speaker prefix!
        m_par = DUET_PAREN_SPEAKER_LINE_RE.match(raw_t)
        if m_par:
            c_part = m_par.group(1).strip()
            syl_b = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", c_part))
            if staged and syl_b >= 2.0 and not staged[-1]["cnts"]:
                prev = staged[-1]
                attach = not is_timed
                if is_timed and hs is not None and he is not None and prev["hs"] is not None and prev["he"] is not None:
                    syl_a = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", prev["text"]))
                    dur_a = max(0.05, prev["he"] - prev["hs"])
                    dur_b = max(0.05, he - hs)
                    gap_ab = hs - prev["he"]
                    comb_pace = (dur_a + dur_b) / max(1.0, syl_a + syl_b)
                    attach = (
                        abs(hs - prev["hs"]) < 0.40
                        or (gap_ab < 0.65 and (comb_pace < 0.28 or min(dur_a / max(1.0, syl_a), dur_b / max(1.0, syl_b)) < 0.20))
                    )
                if attach:
                    prev["cnts"].append(c_part)
                    if is_timed and he is not None and prev["he"] is not None:
                        prev["he"] = max(prev["he"], he)
                    i += 1
                    continue
            # Sequential parenthesized speaker line -> unwrap parens so speaker prefix parses cleanly!
            raw_t = c_part

        # 3) Inline `Lead (Speaker: Counter)`
        m_inl = DUET_INLINE_COUNTERPOINT_RE.match(raw_t)
        if m_inl:
            l_p, c_p = m_inl.group(1).strip(), m_inl.group(2).strip()
            if (
                estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", l_p)) >= 3.0
                and estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", c_p)) >= 2.0
            ):
                staged.append({
                    "text": l_p, "hs": hs, "he": he, "hw": [],
                    "cnts": [c_p], "from_ts": False, "is_music": is_music,
                })
                i += 1
                continue

        # 4) Slash `Lead / Counter` (equal-script comparable length)
        if ("/" in raw_t or "／" in raw_t) and not CREDIT_LINE_RE.match(raw_t) and "http" not in raw_t.lower():
            m_sl = DUET_SLASH_COUNTERPOINT_RE.match(raw_t)
            if m_sl:
                cl, cc = m_sl.group(1).strip(), m_sl.group(2).strip()
                sla = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cl))
                slb = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cc))
                if sla >= 4.0 and slb >= 4.0 and abs(sla - slb) <= max(4.0, 0.45 * max(sla, slb)) and _line_script_kind(cl) == _line_script_kind(cc):
                    staged.append({
                        "text": cl, "hs": hs, "he": he, "hw": [],
                        "cnts": [cc], "from_ts": False, "is_music": is_music,
                    })
                    i += 1
                    continue

        # 5) Universal bare-paren & multi-paren interleaved duet decomposition (strictly gated on has_duet_ctx)
        if has_duet_ctx and any(ch in raw_t for ch in "(（"):
            dec = _decompose_bare_paren_counterpoint(raw_t, has_duet_context=True)
            if dec is not None:
                lead_p, cnt_p, _pref, _is_multi, _is_short = dec
                staged.append({
                    "text": lead_p, "hs": hs, "he": he, "hw": [],
                    "cnts": [cnt_p], "from_ts": False, "is_music": is_music,
                })
                i += 1
                continue

        # 6) Single-line un-parenthesized 2-speaker duet (`男：Lead 女：Counter`)
        spk_ms = _iter_duet_spk_matches(raw_t)
        if len(spk_ms) == 2 and spk_ms[0][0] == 0 and spk_ms[1][0] > spk_ms[0][1]:
            before2 = raw_t[: spk_ms[1][0]].rstrip()
            if not before2.endswith(("(", "（", "[", "【")):
                k1 = _norm_speaker_key(spk_ms[0][2])
                k2 = _norm_speaker_key(spk_ms[1][2])
                if k1 and k2 and k1 != k2 and _canonical_role_from_key(k1) != "all" and _canonical_role_from_key(k2) != "all":
                    cl = raw_t[: spk_ms[1][0]].strip()
                    cc = raw_t[spk_ms[1][0] :].strip()
                    if cl and cc:
                        staged.append({
                            "text": cl, "hs": hs, "he": he, "hw": [],
                            "cnts": [cc], "from_ts": False, "is_music": is_music,
                        })
                        i += 1
                        continue

        staged.append({
            "text": raw_t, "hs": hs, "he": he, "hw": h_words,
            "cnts": [], "from_ts": False, "is_music": is_music, "brk_spk": brk_spk,
        })
        i += 1

    # Convert staged rows into immutable ScriptLines with clean speaker extraction
    script_lines: list[ScriptLine] = []
    cur_raw_spk = ""
    cur_role = ""
    for idx, row in enumerate(staged):
        clean_lead, role, raw_k = _extract_leading_speaker(row["text"])
        clean_lead = _clean_inline_lyric_markup(clean_lead, strip_unmatched=True)
        if not clean_lead:
            continue
        # Preserve structured bracket speaker tags from YouTube CC (`[Aladdin]`, `[Jasmine]`, `[together]`, etc.)
        if not raw_k and row.get("brk_spk"):
            bk_norm = _norm_speaker_key(row["brk_spk"])
            if bk_norm:
                raw_k = bk_norm
                role = _canonical_role_from_key(bk_norm)
                if not role and bk_norm in ("together", "both", "everyone", "all", "duet"):
                    role = "all"
        if raw_k:
            cur_raw_spk = raw_k
            cur_role = role
        elif tag_count >= 2:
            # Propagate explicit speaker section forward only in tagged official sheets
            role = cur_role
            raw_k = cur_raw_spk

        c_texts: list[str] = []
        c_roles: list[str] = []
        for cr in row["cnts"]:
            ct, crole, _ck = _extract_leading_speaker(cr)
            ct = _clean_inline_lyric_markup(ct, strip_unmatched=True)
            if ct:
                c_texts.append(ct)
                c_roles.append(crole)

        script_lines.append(
            ScriptLine(
                index=len(script_lines),
                text=clean_lead,
                explicit_speaker=role,
                raw_speaker_key=raw_k,
                hint_start=row["hs"],
                hint_end=row["he"],
                hint_words=tuple(row["hw"]),
                counter_texts=tuple(c_texts),
                counter_speakers=tuple(c_roles),
                counter_from_timestamps=bool(row["from_ts"]),
                is_music_marked=row["is_music"],
            )
        )

    eff_lang = language or detect_lyrics_language([ln.text for ln in script_lines])
    return SongScript(
        source_kind=source_kind,
        source_label=source_label,
        language=eff_lang,
        is_timed=is_timed,
        lines=script_lines,
        has_duet_context=has_duet_ctx,
        title_hint=title_hint,
        quality_tier=quality_tier,
        is_live_video=is_live_video,
    )


def filter_non_singing_edge_lines(script: SongScript, audio: AudioProfile) -> SongScript:
    """Audio-First Spoken-Dialogue Edge Filter (works WITHOUT `♪` symbols!).

    Drops up to 6 leading / 4 trailing timed lines that sit completely outside `audio.singing20`
    (singing overlap < 12%) AND are separated from the singing body by >= 2.2s non-singing gap
    (e.g., movie dialogue 'What? Do you trust me? Yes.' or concert MC chatter '多謝大家!').
    """
    if not script.is_timed or len(script.lines) < 6 or len(audio.singing20) == 0:
        return script

    step = audio.step_sec
    n_s = len(audio.singing20)

    def _singing_overlap(ln: ScriptLine) -> tuple[float, float]:
        if ln.hint_start is None or ln.hint_end is None:
            return 1.0, 1.0
        f0 = max(0, int(ln.hint_start / step))
        f1 = min(n_s, int(ln.hint_end / step) + 1)
        if f1 <= f0:
            return 0.0, 0.0
        return float(np.mean(audio.singing20[f0:f1])), float(np.mean(audio.active20[f0:f1]))

    lines = list(script.lines)
    # Trim leading spoken dialogue lines sitting outside sustained singing islands
    for _ in range(6):
        if len(lines) < 6:
            break
        head = lines[0]
        nxt = lines[1]
        if head.hint_start is None or head.hint_end is None or nxt.hint_start is None:
            break
        gap = nxt.hint_start - head.hint_end
        s_ov, _a_ov = _singing_overlap(head)
        if s_ov < 0.12 and (gap >= 2.2 or head.hint_end < audio.first_singing_onset - 1.0):
            lines.pop(0)
        else:
            break

    # Trim trailing spoken outro/chatter ONLY when BOTH singing & vocal energy are absent (protects soft falsetto outros!)
    for _ in range(4):
        if len(lines) < 6:
            break
        tail = lines[-1]
        prev = lines[-2]
        if tail.hint_start is None or tail.hint_end is None or prev.hint_end is None:
            break
        gap = tail.hint_start - prev.hint_end
        s_ov, a_ov = _singing_overlap(tail)
        if s_ov < 0.10 and a_ov < 0.25 and gap >= 3.0:
            lines.pop()
        else:
            break

    if len(lines) == len(script.lines):
        return script
    reindexed = [
        ScriptLine(
            index=k,
            text=ln.text,
            explicit_speaker=ln.explicit_speaker,
            raw_speaker_key=ln.raw_speaker_key,
            hint_start=ln.hint_start,
            hint_end=ln.hint_end,
            hint_words=ln.hint_words,
            counter_texts=ln.counter_texts,
            counter_speakers=ln.counter_speakers,
            counter_from_timestamps=ln.counter_from_timestamps,
            is_music_marked=ln.is_music_marked,
        )
        for k, ln in enumerate(lines)
    ]
    return SongScript(
        source_kind=script.source_kind,
        source_label=script.source_label,
        language=script.language,
        is_timed=script.is_timed,
        lines=reindexed,
        has_duet_context=script.has_duet_context,
        title_hint=script.title_hint,
        quality_tier=script.quality_tier,
        calibrated_shift_sec=script.calibrated_shift_sec,
        is_live_video=script.is_live_video,
    )


def build_script_from_timed_dicts(
    raw_lines: list[dict],
    *,
    source_kind: str,
    source_label: str,
    language: str = "",
    title_hint: str = "",
    yt_artist: str = "",
    yt_channel: str = "",
    is_live_video: bool = False,
    quality_tier: str = "official",
) -> Optional[SongScript]:
    """Sanitize and project any timed dict list (YouTube CC, NetEase YRC, LRCLIB LRC) into `SongScript`."""
    sanitized = _sanitize_subtitle_lines(raw_lines)
    if not sanitized or len(sanitized) < 4:
        return None
    script = _project_raw_entries_to_script(
        sanitized,
        source_kind=source_kind,
        source_label=source_label,
        language=language,
        is_timed=True,
        title_hint=title_hint,
        yt_artist=yt_artist,
        yt_channel=yt_channel,
        is_live_video=is_live_video,
        quality_tier=quality_tier,
    )
    return script if len(script.lines) >= 4 else None


def build_script_from_plain_lines(
    plain_lines: list[str],
    *,
    source_kind: str = "official_plain",
    source_label: str = "官方歌詞",
    language: str = "",
    title_hint: str = "",
    yt_artist: str = "",
    yt_channel: str = "",
    is_live_video: bool = False,
    quality_tier: str = "official",
) -> Optional[SongScript]:
    """Clean and project any untimed official lyric sheet into `SongScript`."""
    cleaned = clean_lyric_lines(plain_lines)
    if not cleaned or len(cleaned) < 4:
        return None
    raw_entries = [{"text": t} for t in cleaned]
    script = _project_raw_entries_to_script(
        raw_entries,
        source_kind=source_kind,
        source_label=source_label,
        language=language,
        is_timed=False,
        title_hint=title_hint,
        yt_artist=yt_artist,
        yt_channel=yt_channel,
        is_live_video=is_live_video,
        quality_tier=quality_tier,
    )
    return script if len(script.lines) >= 4 else None
