"""Single Canonical Orchestrator for lyrics_v2.

Executes ONE unified, first-principles flow for EVERY song (zero split entry fast-paths!):
  1. `build_audio_profile(vocals.mp3)` -> single-pass physical signals + singing islands
  2. Source discovery + audio-grounded language verification -> ranked `SongScript` candidates
  3. Universal Timed Shift Calibration (`calibrate_timed_script`) + Audio-First Dialogue Edge Filter
  4. Unified Single-Pass 20ms Alignment & Dual-Track Solver (`align_song_script`)
  5. Objective Ground-Truth Audit (`audit_alignment`) + Post-CTC Semantic Gate (Phrase Rescue / ASR)
  6. Decoupled Fail-Closed Speaker Coloring (`assign_duet_speakers`)
  7. Final Hard-Invariant Enforcement (`enforce_monotonic_contract`) & canonical KTV JSON output
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Callable, Optional
import numpy as np

from lyrics_text import (
    LIVE_KEYWORDS_RE,
    _is_collab_duet_title,
    detect_lyrics_language,
)
from .aligner import align_song_script
from .audio_frontend import build_audio_profile
from .diarizer import assign_duet_speakers
from .schema import AlignedLine, AudioProfile, AuditReport, SongScript
from .shift_calibrator import calibrate_timed_script
from .sources import (
    build_script_from_plain_lines,
    build_script_from_timed_dicts,
    filter_non_singing_edge_lines,
)
from .verifier import audit_alignment, enforce_monotonic_contract


_CANTONESE_TITLE_HINT_RE = re.compile(r"(?:粵語|粤语|廣東話|广东话|cantonese)", re.IGNORECASE)


def _count_duet_pairs(payload: dict) -> int:
    return sum(1 for ln in (payload.get("lines") or []) if ln.get("duet_track") == "lead")


def select_best_lyrics_candidate(
    candidates: list[tuple[dict, AuditReport]],
) -> Optional[tuple[dict, AuditReport]]:
    """Objective Audio-Grounded Pareto Judge for Deep AI Re-Align (`force_ai=True`).

    Guarantees monotonic non-regression (`Score(AI Re-Align) >= Score(Default)`):
      1. Prefers candidates with non-empty lines and zero structural contract violations
         (`monotonic_violations == 0` and `word_oob_violations == 0`).
      2. Protects verified dual-track simultaneous duet richness (e.g. YouTube CC / LRC
         counterpoint pairs) when acoustically healthy (`median_ctc >= 0.12`,
         `singing_coverage >= 0.85`, `crushed_lines <= 2`): another candidate with fewer
         duet pairs only wins if it achieves meaningfully superior acoustic alignment
         (`+0.06` quality_score AND `+0.03` median_ctc).
      3. Otherwise selects strictly higher `quality_score` (tie-breaking on
         `singing_coverage`, then `median_ctc`).
    """
    valid = [c for c in candidates if len(c[0].get("lines") or []) >= 2]
    if not valid:
        return candidates[0] if candidates else None

    clean = [c for c in valid if c[1].monotonic_violations == 0 and c[1].word_oob_violations == 0]
    pool = clean or valid

    def _is_healthy_duet(rep: AuditReport) -> bool:
        return rep.median_ctc >= 0.12 and rep.singing_coverage >= 0.85 and rep.crushed_lines <= 2

    best = pool[0]
    for cand in pool[1:]:
        b_pay, b_rep = best
        c_pay, c_rep = cand
        b_pairs = _count_duet_pairs(b_pay)
        c_pairs = _count_duet_pairs(c_pay)

        if b_pairs > c_pairs and _is_healthy_duet(b_rep):
            # Protect verified dual-track richness unless acoustic fit is decisively superior
            if (c_rep.quality_score >= b_rep.quality_score + 0.06) and (c_rep.median_ctc >= b_rep.median_ctc + 0.03):
                best = cand
        elif c_pairs > b_pairs and _is_healthy_duet(c_rep):
            # Upgrade to verified dual-track richness unless acoustic fit is decisively worse
            if not ((b_rep.quality_score >= c_rep.quality_score + 0.06) and (b_rep.median_ctc >= c_rep.median_ctc + 0.03)):
                best = cand
        else:
            b_key = (b_rep.quality_score, b_rep.singing_coverage, b_rep.median_ctc)
            c_key = (c_rep.quality_score, c_rep.singing_coverage, c_rep.median_ctc)
            if c_key > b_key:
                best = cand

    return best


def _finalize_payload(
    video_id: str,
    title: str,
    source_name: str,
    source_label: str,
    quality_tier: str,
    lines: list[AlignedLine],
    audio: AudioProfile,
    report: AuditReport,
) -> dict:
    return {
        "video_id": video_id,
        "title": title,
        "source": source_name,
        "source_label": source_label,
        "quality": quality_tier,
        "quality_score": report.quality_score,
        "ctc_median": report.median_ctc,
        "ctc_p25": report.p25_ctc,
        "vocal_coverage": report.vocal_coverage,
        "singing_coverage": report.singing_coverage,
        "engine": "v2",
        "lines": [ln.to_ktv_dict() for ln in lines],
        "created_at": time.time(),
    }


def _check_timed_script_vocal_coverage(
    script: SongScript,
    audio: AudioProfile,
    min_ratio: float = 0.55,
) -> tuple[bool, float]:
    """Verify a calibrated timed `SongScript` covers the song's active vocal mass."""
    if len(audio.active20) == 0 or int(np.sum(audio.active20)) < int(15.0 / audio.step_sec):
        return True, 1.0
    cov = np.zeros(len(audio.active20), dtype=bool)
    step = audio.step_sec
    for ln in script.lines:
        if ln.hint_start is None or ln.hint_end is None:
            continue
        i0 = max(0, int((ln.hint_start - 1.0) / step))
        i1 = min(len(cov), int((ln.hint_end + 1.0) / step) + 1)
        cov[i0:i1] = True
    ratio = float(np.sum(audio.active20 & cov)) / max(1, int(np.sum(audio.active20)))
    return (ratio >= min_ratio), ratio


def _fetch_audio_matched_youtube_cc(
    video_id: str,
    meta: dict,
    det_audio_lang: str,
    det_audio_prob: float,
    title: str,
    yt_desc: str,
) -> tuple[Optional[list[dict]], str, dict]:
    """Fetch fresh YouTube Human CC (preserving musical `♪` & simultaneous duet timestamps)
    and automatically switch to the audio-matched language track when default CC is translated!
    """
    import lyrics_worker as lw

    subs_urls: dict[str, str] = {}
    raw_urls = meta.get("subtitles_urls")
    if isinstance(raw_urls, dict):
        subs_urls = {str(k): str(v) for k, v in raw_urls.items() if k and v}

    yt_lang = str(meta.get("subtitles_lang") or "")
    yt_raw_lines: Optional[list[dict]] = None
    extra_meta: dict = {}

    # Prefer fresh JSON3 download (preserves `_has_music_note` & `_simul_counters` even when meta.json is legacy!)
    if meta.get("subtitles_url"):
        yt_raw_lines = lw._download_json3_subtitles(meta["subtitles_url"], yt_lang)
    if yt_raw_lines is None:
        subs_out: dict = {}
        yt_raw_lines, f_lang, f_title, f_dur, f_desc, f_tr, f_ar, f_ch = lw.fetch_youtube_human_subtitles(
            video_id, subs_out=subs_out
        )
        if f_lang:
            yt_lang = f_lang
        extra_meta = {
            "title": f_title, "duration": f_dur, "description": f_desc,
            "track": f_tr, "artist": f_ar, "channel": f_ch,
        }
        for lk, lfmts in (subs_out.get("subtitles") or {}).items():
            if isinstance(lk, str) and lk.lower() != "live_chat" and isinstance(lfmts, list):
                u = next((f.get("url") for f in lfmts if isinstance(f, dict) and f.get("ext") == "json3" and f.get("url")), "")
                if u:
                    subs_urls[lk] = u
    if yt_raw_lines is None and isinstance(meta.get("yt_sub_lines"), list) and len(meta["yt_sub_lines"]) >= 4:
        yt_raw_lines = meta["yt_sub_lines"]

    # Audio-grounded track switching: if default CC track doesn't match sung audio language
    # (e.g. Chinese CC on Japanese LiSA 紅蓮華), automatically switch to the matching human CC track!
    if yt_raw_lines and det_audio_lang and det_audio_prob >= 0.70:
        if not lw._sub_lang_matches_audio_lang(yt_lang, yt_raw_lines, det_audio_lang):
            switched = False
            if not subs_urls:
                live_out: dict = {}
                lw.fetch_youtube_human_subtitles(video_id, subs_out=live_out)
                for lk, lfmts in (live_out.get("subtitles") or {}).items():
                    if isinstance(lk, str) and lk.lower() != "live_chat" and isinstance(lfmts, list):
                        u = next((f.get("url") for f in lfmts if isinstance(f, dict) and f.get("ext") == "json3" and f.get("url")), "")
                        if u:
                            subs_urls[lk] = u
            if subs_urls:
                alt_key = lw._pick_youtube_subtitle_lang(
                    {k: [] for k in subs_urls}, title="", video_lang=det_audio_lang, description=""
                )
                if alt_key and alt_key != yt_lang:
                    alt_lines = lw._download_json3_subtitles(subs_urls.get(alt_key, ""), alt_key)
                    if not alt_lines:
                        ref_out: dict = {}
                        lw.fetch_youtube_human_subtitles(video_id, subs_out=ref_out)
                        for rk, rfmts in (ref_out.get("subtitles") or {}).items():
                            if isinstance(rk, str) and rk.lower() != "live_chat" and isinstance(rfmts, list):
                                ru = next((f.get("url") for f in rfmts if isinstance(f, dict) and f.get("ext") == "json3" and f.get("url")), "")
                                if ru:
                                    subs_urls[rk] = ru
                        alt_key = lw._pick_youtube_subtitle_lang(
                            {k: [] for k in subs_urls}, title="", video_lang=det_audio_lang, description=""
                        ) or alt_key
                        alt_lines = lw._download_json3_subtitles(subs_urls.get(alt_key, ""), alt_key)
                    if alt_lines and lw._sub_lang_matches_audio_lang(alt_key, alt_lines, det_audio_lang):
                        print(
                            f"[LyricsV2] Switched translated CC ({yt_lang}) -> audio-matched track ({alt_key}, audio={det_audio_lang}).",
                            file=sys.stderr, flush=True,
                        )
                        yt_raw_lines = alt_lines
                        yt_lang = alt_key
                        switched = True
            if not switched:
                print(
                    f"[LyricsV2] Rejected translated CC ({yt_lang} vs audio={det_audio_lang}, p={det_audio_prob:.2f}).",
                    file=sys.stderr, flush=True,
                )
                yt_raw_lines = None

    return yt_raw_lines, yt_lang, extra_meta


def run_v2_pipeline(
    *,
    video_id: str,
    vocals_path: Path,
    title: str = "",
    duration: float = 0.0,
    device_mode: str = "auto",
    force_ai: bool = False,
    meta_data: Optional[dict] = None,
    inst_path: Optional[Path] = None,
    custom_lyrics_text: Optional[str] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> tuple[dict, AuditReport]:
    """Execute the complete canonical `lyrics_v2` pipeline and return `(payload_dict, AuditReport)`."""
    import lyrics_worker as lw

    def _prog(pct: int, msg: str) -> None:
        if progress_cb:
            try:
                progress_cb(pct, msg)
            except Exception:
                pass

    meta = dict(meta_data or {})
    yt_track = str(meta.get("track") or "").strip()
    yt_artist = str(meta.get("artist") or "").strip()
    yt_channel = str(meta.get("channel") or "").strip()
    yt_desc = str(meta.get("description") or "")
    yt_video_lang = str(meta.get("language") or "").strip()
    eff_title = str(meta.get("title") or title or "").strip()
    eff_dur = float(meta.get("duration") or duration or 0.0)
    full_title_hint = " ".join(x for x in (eff_title, yt_artist, yt_channel) if x).strip()
    is_live = bool(LIVE_KEYWORDS_RE.search(eff_title)) or bool(LIVE_KEYWORDS_RE.search(yt_desc[:200]))

    # 1) Single-pass Audio-First Acoustic Profile
    _prog(15, "分析人聲聲學特徵...")
    wav_16k = lw._load_audio_16k_mono(str(vocals_path))
    audio = build_audio_profile(wav_16k, step_sec=0.02)
    if eff_dur <= 0.0:
        eff_dur = audio.duration

    if audio.is_pure_instrumental:
        empty_rep = audit_alignment([], audio)
        return (
            _finalize_payload(video_id, eff_title, "instrumental", "純音樂", "official", [], audio, empty_rep),
            empty_rep,
        )

    # 2) Custom user-verified override lyrics (highest priority when supplied)
    if custom_lyrics_text and custom_lyrics_text.strip():
        raw_custom = [x.strip() for x in custom_lyrics_text.splitlines() if x.strip()]
        sc_cust = build_script_from_plain_lines(
            raw_custom, source_kind="verified_override", source_label="人工校對",
            title_hint=full_title_hint, yt_artist=yt_artist, yt_channel=yt_channel,
            is_live_video=is_live, quality_tier="verified",
        )
        if sc_cust:
            al, _st = align_song_script(
                sc_cust, audio, device_mode=device_mode, vocals_path=vocals_path, inst_path=inst_path
            )
            al = assign_duet_speakers(al, audio, has_duet_context=sc_cust.has_duet_context)
            al = enforce_monotonic_contract(al, audio.duration)
            rep = audit_alignment(al, audio, expected_counters=sum(len(x.counter_texts) for x in sc_cust.lines))
            return _finalize_payload(video_id, eff_title, "verified_override_ctc", "人工校對", "verified", al, audio, rep), rep

    # 3) Detect true sung audio language ONCE (~0.15s on GPU) for universal language contract!
    det_audio_lang = ""
    det_audio_prob = 0.0
    if audio.duration >= 10.0:
        try:
            det_audio_lang, det_audio_prob = lw._detect_sung_audio_language(
                audio.audio_16k, audio.db20, audio.step_sec, audio.first_singing_onset, device_mode
            )
        except Exception:
            det_audio_lang, det_audio_prob = "", 0.0

    # 4) Gather official sources (Audio-Matched YouTube CC + Parallel Official LRCLIB/NetEase/Desc)
    _prog(25, "搜尋與驗證歌詞來源...")
    yt_raw_lines, yt_lang, extra_m = _fetch_audio_matched_youtube_cc(
        video_id, meta, det_audio_lang, det_audio_prob, eff_title, yt_desc
    )
    if not eff_title and extra_m.get("title"):
        eff_title = str(extra_m["title"])
    if not yt_desc and extra_m.get("description"):
        yt_desc = str(extra_m["description"])
    if not yt_artist and extra_m.get("artist"):
        yt_artist = str(extra_m["artist"])
    if not yt_channel and extra_m.get("channel"):
        yt_channel = str(extra_m["channel"])
    full_title_hint = " ".join(x for x in (eff_title, yt_artist, yt_channel) if x).strip()

    official_meta: dict = {}
    lrc_synced, official_plain, official_src = lw.fetch_official_lyrics(
        eff_title, eff_dur, yt_desc,
        yt_track=yt_track, yt_artist=yt_artist, yt_channel=yt_channel,
        meta_out=official_meta,
    )

    # Helper: Unified Timed-Script Path (IDENTICAL for YouTube CC & LRCLIB/NetEase LRC!)
    def _try_timed_script(cand_script: SongScript, src_out_name: str, mms_b=None) -> Optional[tuple[dict, AuditReport]]:
        sc_clean = filter_non_singing_edge_lines(cand_script, audio)
        sc_cal, cal_ok, cal_st = calibrate_timed_script(
            sc_clean, audio, device_mode=device_mode, mms_bundle=mms_b
        )
        if not cal_ok:
            print(
                f"[LyricsV2] Rejected timed scaffold {cand_script.source_kind} by unified shift/phonetic gate: {cal_st}",
                file=sys.stderr, flush=True,
            )
            return None
        sc_cal = filter_non_singing_edge_lines(sc_cal, audio)
        cov_ok, cov_r = _check_timed_script_vocal_coverage(sc_cal, audio, min_ratio=0.55)
        if not cov_ok:
            print(
                f"[LyricsV2] Rejected partial timed scaffold {cand_script.source_kind} (vocal_cov={cov_r:.2f})",
                file=sys.stderr, flush=True,
            )
            return None

        _prog(60, "20ms 精修時間軸...")
        al, _ast = align_song_script(
            sc_cal, audio, device_mode=device_mode, mms_bundle=mms_b,
            progress_cb=lambda c, t: _prog(60 + int(25 * c / max(1, t)), f"精修時間軸 ({c}/{t})..."),
        )
        if len(al) < 4:
            return None

        exp_cnt = sum(len(x.counter_texts) for x in sc_cal.lines)
        rep = audit_alignment(al, audio, expected_counters=exp_cnt)
        if rep.median_ctc < 0.055 or rep.crushed_lines > max(3, int(len(al) * 0.12)):
            print(
                f"[LyricsV2] Timed scaffold {cand_script.source_kind} failed post-align health "
                f"(med_ctc={rep.median_ctc}, crushed={rep.crushed_lines}, viol={rep.violations})",
                file=sys.stderr, flush=True,
            )
            return None

        _prog(90, "分析男女合唱聲線...")
        al = assign_duet_speakers(al, audio, has_duet_context=sc_cal.has_duet_context)
        al = enforce_monotonic_contract(al, audio.duration)
        rep = audit_alignment(al, audio, expected_counters=exp_cnt)
        return _finalize_payload(video_id, eff_title, src_out_name, sc_cal.source_label, sc_cal.quality_tier, al, audio, rep), rep

    # Pareto-Monotonic Deep AI Re-Align Arena (`force_ai=True`):
    # Instead of blindly discarding YouTube CC / LRC (which would destroy verified dual-track
    # duets like Aladdin or 羅生門!), evaluate BOTH Timed Official (`4A`/`4B`) AND Pure Acoustic
    # (`4C`, plus Stage `5` ASR/Phrase-Rescue if fit is weak) and keep the strictly best candidate!
    arena_candidates: list[tuple[dict, AuditReport]] = []

    def _finish_arena() -> tuple[dict, AuditReport]:
        winner = select_best_lyrics_candidate(arena_candidates)
        assert winner is not None
        w_pay, w_rep = winner
        print(
            f"[LyricsV2] Deep AI Re-Align Arena selected {w_pay.get('source')} "
            f"(q={w_rep.quality_score:.3f}, med_ctc={w_rep.median_ctc:.3f}, "
            f"cov={w_rep.singing_coverage:.2f}, pairs={_count_duet_pairs(w_pay)}) "
            f"from {len(arena_candidates)} candidate(s).",
            file=sys.stderr, flush=True,
        )
        return winner

    # 4A + 4B) Try Timed Official Scripts with ONE shared MMS_FA session (unloaded cleanly before Stage A!)
    if yt_raw_lines or (lrc_synced and not is_live):
        mms_timed = None
        try:
            mms_timed = lw._load_mms_fa_model(device_mode)
            if yt_raw_lines:
                yt_script = build_script_from_timed_dicts(
                    yt_raw_lines, source_kind="youtube_cc", source_label="同步字幕",
                    language=yt_lang, title_hint=full_title_hint,
                    yt_artist=yt_artist, yt_channel=yt_channel, is_live_video=is_live,
                )
                if yt_script is not None:
                    # Duet richness guard: never let untagged CC bypass explicitly speaker-tagged official duet lyrics!
                    duet_upgrade = (
                        lw._pool_duet_tag_count([x.text for x in yt_script.lines]) < 2
                        and not any(x.counter_texts for x in yt_script.lines)
                        and _is_collab_duet_title(full_title_hint, yt_artist, yt_channel)
                        and bool(official_plain)
                        and lw._has_verified_duet_tags(official_plain)
                        and lw._sources_represent_same_song([x.text for x in yt_script.lines], official_plain, min_completeness=0.75)
                    )
                    if not duet_upgrade:
                        res_yt = _try_timed_script(yt_script, "v2_youtube_cc_ctc", mms_b=mms_timed)
                        if res_yt is not None:
                            if not force_ai:
                                return res_yt
                            arena_candidates.append(res_yt)

            # Dialect/cover guard on LRCLIB LRC: if video is Cantonese cover ('粵語版') or audio is Cantonese
            # while LRC is likely a Mandarin studio sheet, verify semantically against sung audio BEFORE accepting!
            if lrc_synced and not is_live and (not arena_candidates or force_ai):
                lrc_texts = [str(x.get("text", "")) for x in lrc_synced]
                lrc_lang = detect_lyrics_language(lrc_texts)
                needs_dialect_probe = (
                    (bool(_CANTONESE_TITLE_HINT_RE.search(eff_title)) or det_audio_lang == "yue")
                    and lrc_lang in ("zh", "yue")
                )
                lrc_sem_ok = True
                if needs_dialect_probe:
                    probe_lrc = lw.fast_probe_transcribe_for_rescue(
                        audio.audio_16k, audio.first_singing_onset, device_mode,
                        title_hint=full_title_hint, db_profile=audio.db20, step_sec=audio.step_sec,
                    )
                    if probe_lrc:
                        probe_texts = [str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in probe_lrc]
                        if not lw._pools_are_same_song(lrc_texts, probe_texts):
                            lrc_sem_ok = False
                            print(
                                "[LyricsV2] Rejected mismatched-dialect LRC (e.g. Mandarin sheet on Cantonese cover).",
                                file=sys.stderr, flush=True,
                            )
                if lrc_sem_ok:
                    lrc_script = build_script_from_timed_dicts(
                        lrc_synced, source_kind="lrclib_lrc", source_label="同步歌詞",
                        language=lrc_lang, title_hint=full_title_hint,
                        yt_artist=yt_artist, yt_channel=yt_channel, is_live_video=is_live,
                    )
                    if lrc_script is not None:
                        res_lrc = _try_timed_script(lrc_script, "v2_lrc_ctc", mms_b=mms_timed)
                        if res_lrc is not None:
                            if not force_ai:
                                return res_lrc
                            arena_candidates.append(res_lrc)
        finally:
            if mms_timed is not None and mms_timed[0] is not None:
                del mms_timed
                lw._release_torch_vram()

    # 4C) Untimed Official Lyrics (Live concerts, Duets without LRC, Rejected-timing sheets, & Deep Re-Align Candidate B)
    probe_cache = None
    probe_lang_info: dict = {}
    if official_plain and len(official_plain) >= 4:
        off_lang = detect_lyrics_language(official_plain)
        # Dialect/cover guard before paying for Stage A alignment
        off_sem_ok = True
        if (bool(_CANTONESE_TITLE_HINT_RE.search(eff_title)) or det_audio_lang == "yue") and off_lang in ("zh", "yue"):
            probe_cache = lw.fast_probe_transcribe_for_rescue(
                audio.audio_16k, audio.first_singing_onset, device_mode,
                title_hint=full_title_hint, db_profile=audio.db20, step_sec=audio.step_sec,
                lang_out=probe_lang_info,
            )
            if probe_cache:
                p_txts = [str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in probe_cache]
                if not lw._pools_are_same_song(official_plain, p_txts):
                    off_sem_ok = False
                    print(
                        "[LyricsV2] Rejected mismatched-dialect plain official lyrics; routing to Phrase-Rescue / ASR.",
                        file=sys.stderr, flush=True,
                    )

        if off_sem_ok:
            plain_script = build_script_from_plain_lines(
                official_plain, source_kind="official_plain", source_label="官方歌詞",
                language=off_lang, title_hint=full_title_hint,
                yt_artist=yt_artist, yt_channel=yt_channel, is_live_video=is_live,
            )
            if plain_script is not None:
                _prog(45, "聲學對齊官方歌詞...")
                al, ast = align_song_script(
                    plain_script, audio, device_mode=device_mode,
                    vocals_path=vocals_path, inst_path=inst_path,
                    same_song_editions=official_meta.get("same_song_editions"),
                    progress_cb=lambda c, t: _prog(65 + int(20 * c / max(1, t)), f"精修時間軸 ({c}/{t})..."),
                )
                if len(al) >= 4:
                    exp_cnt = sum(len(x.counter_texts) for x in plain_script.lines)
                    rep = audit_alignment(al, audio, expected_counters=exp_cnt)
                    if rep.median_ctc >= 0.045:
                        _prog(90, "分析男女合唱聲線...")
                        al = assign_duet_speakers(al, audio, has_duet_context=plain_script.has_duet_context)
                        al = enforce_monotonic_contract(al, audio.duration)
                        rep = audit_alignment(al, audio, expected_counters=exp_cnt)
                        src_name = "v2_live_ctc" if (is_live or ast.get("used_live")) else "v2_official_ctc"
                        res_plain = (
                            _finalize_payload(video_id, eff_title, src_name, "同步歌詞", "official", al, audio, rep),
                            rep,
                        )
                        if not force_ai:
                            return res_plain
                        arena_candidates.append(res_plain)

    # If Deep AI Re-Align already has an acoustically strong candidate (e.g. Aladdin or 羅生門),
    # select the Pareto winner immediately without wasting 40s on unnecessary full-song ASR!
    if force_ai and arena_candidates:
        cur_best = select_best_lyrics_candidate(arena_candidates)
        if cur_best is not None:
            _cb_pay, cb_rep = cur_best
            if cb_rep.median_ctc >= 0.14 and cb_rep.singing_coverage >= 0.85 and cb_rep.quality_score >= 0.58:
                return _finish_arena()

    # 5) Audio-Grounded Phrase-Rescue -> Multilingual ASR Fallback (e.g. Cantonese covers like 孤勇者 粵語版!)
    _prog(50, "實聽辨識歌詞中...")
    if probe_cache is None:
        probe_cache = lw.fast_probe_transcribe_for_rescue(
            audio.audio_16k, audio.first_singing_onset, device_mode,
            title_hint=full_title_hint, db_profile=audio.db20, step_sec=audio.step_sec,
            lang_out=probe_lang_info,
        )
    rescued_pools = (
        lw.search_official_lyrics_pools_by_sung_phrases(probe_cache, artist_hint=f"{eff_title} {yt_artist}".strip())
        if (probe_cache and len(probe_cache) >= 2)
        else []
    )
    if rescued_pools:
        rescued_plain = [ln for p in rescued_pools for ln in p]
        sc_res = build_script_from_plain_lines(
            rescued_plain, source_kind="phrase_rescue", source_label="同步歌詞",
            language=detect_lyrics_language(rescued_plain), title_hint=full_title_hint,
            yt_artist=yt_artist, yt_channel=yt_channel, is_live_video=(is_live or len(rescued_pools) >= 2),
        )
        if sc_res is not None:
            al, _ast = align_song_script(
                sc_res, audio, device_mode=device_mode, vocals_path=vocals_path, inst_path=inst_path
            )
            if len(al) >= 4:
                al = assign_duet_speakers(al, audio, has_duet_context=sc_res.has_duet_context)
                al = enforce_monotonic_contract(al, audio.duration)
                rep = audit_alignment(al, audio)
                res_pr = (
                    _finalize_payload(video_id, eff_title, "v2_phrase_rescue_ctc", "同步歌詞", "official", al, audio, rep),
                    rep,
                )
                if not force_ai:
                    return res_pr
                arena_candidates.append(res_pr)
                return _finish_arena()

    fb_lines, fb_dev = lw.fallback_free_transcribe(
        vocals_path, device_mode, audio.db20, audio.step_sec, audio.first_singing_onset,
        title_hint=full_title_hint, audio_16k=audio.audio_16k,
        detected_lang=(probe_lang_info.get("lang") or det_audio_lang or ""),
        desc_hint=yt_desc, sub_lang=yt_lang, meta_lang=yt_video_lang,
    )
    # Full-song ASR Phrase-Rescue Upgrade: if full ASR reveals the exact official edition in NetEase/LRCLIB
    # (e.g. Cantonese cover '孤勇者 粵語版' whose 48s probe missed verse-1 phrases), upgrade to typo-free official lyrics!
    if fb_lines and len(fb_lines) >= 4:
        full_rescued = lw.search_official_lyrics_pools_by_sung_phrases(
            fb_lines, artist_hint=f"{eff_title} {yt_artist}".strip()
        )
        if full_rescued:
            r_plain = [ln for p in full_rescued for ln in p]
            sc_fr = build_script_from_plain_lines(
                r_plain, source_kind="phrase_rescue", source_label="同步歌詞",
                language=detect_lyrics_language(r_plain), title_hint=full_title_hint,
                yt_artist=yt_artist, yt_channel=yt_channel, is_live_video=(is_live or len(full_rescued) >= 2),
            )
            if sc_fr is not None:
                al, _ast = align_song_script(
                    sc_fr, audio, device_mode=device_mode, vocals_path=vocals_path, inst_path=inst_path
                )
                if len(al) >= 4:
                    al = assign_duet_speakers(al, audio, has_duet_context=sc_fr.has_duet_context)
                    al = enforce_monotonic_contract(al, audio.duration)
                    rep = audit_alignment(al, audio)
                    res_fr = (
                        _finalize_payload(video_id, eff_title, "v2_phrase_rescue_ctc", "同步歌詞", "official", al, audio, rep),
                        rep,
                    )
                    if not force_ai:
                        return res_fr
                    arena_candidates.append(res_fr)
                    return _finish_arena()
    if fb_lines and len(fb_lines) >= 2:
        asr_script = build_script_from_timed_dicts(
            fb_lines, source_kind="asr", source_label="AI 辨識",
            language=(probe_lang_info.get("lang") or det_audio_lang or detect_lyrics_language([str(x.get("text", "")) for x in fb_lines])),
            title_hint=full_title_hint, yt_artist=yt_artist, yt_channel=yt_channel,
            is_live_video=is_live, quality_tier="draft",
        )
        if asr_script is not None:
            al, _ast = align_song_script(asr_script, audio, device_mode=device_mode)
            al = assign_duet_speakers(al, audio, has_duet_context=asr_script.has_duet_context)
            al = enforce_monotonic_contract(al, audio.duration)
            rep = audit_alignment(al, audio)
            res_asr = (
                _finalize_payload(video_id, eff_title, f"v2_{fb_dev or 'asr'}_ctc", "AI 辨識", "draft", al, audio, rep),
                rep,
            )
            if not force_ai:
                return res_asr
            arena_candidates.append(res_asr)

    if force_ai and arena_candidates:
        return _finish_arena()

    empty_rep = audit_alignment([], audio)
    return _finalize_payload(video_id, eff_title, "empty", "無歌詞", "draft", [], audio, empty_rep), empty_rep
