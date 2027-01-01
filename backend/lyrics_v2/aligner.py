"""Unified Single-Pass 20ms CTC Aligner & Dual-Track Counterpoint Solver for lyrics_v2.

Replaces 6,000+ lines of fighting post-hoc rescue passes (`M2h/M2i/M2j/M2k/M2l/M3`)
with THREE clean, orthogonal, metadata-preserving stages sharing ONE loaded MMS_FA model:
  Stage A: Coarse Audio-Grounded Scaffold (only when `not script.is_timed`)
  Stage B: Unified 20ms Block MMS_FA Alignment + Pareto Vocal-Mass Conservation + Silent-Tail Trim
  Stage C: Dual-Track Simultaneous Counterpoint & Cross-Sentence Early-Entry Overlap Solver
"""

from __future__ import annotations

import sys
from typing import Optional
import numpy as np

from lyrics_text import (
    INLINE_SPEAKER_TAG_RE,
    _norm_lyrics_cmp,
    _tokenize_line_for_ctc,
    estimate_syllable_units,
)
from .schema import AlignedLine, AudioProfile, ScriptLine, SongScript, WordSpan
from .verifier import enforce_monotonic_contract, even_word_spans


class _MmsCtcSession:
    """Reusable single-load torchaudio MMS_FA acoustic alignment session (GPU with CPU fallback)."""

    def __init__(self, audio: AudioProfile, language: str, device_mode: str = "auto", mms_bundle=None):
        import lyrics_worker as lw
        self.audio = audio
        self.language = language
        self.is_ja = (language == "ja")
        self._owns_model = mms_bundle is None
        if mms_bundle is not None:
            self.model, self.dictionary, self.labels, self.dev = mms_bundle
        else:
            self.model, self.dictionary, self.labels, self.dev = lw._load_mms_fa_model(device_mode)
        self.valid_chars = set(self.dictionary.keys()) - {"-", "|", "*"}
        self.star_id = self.dictionary.get("*", 0)
        self._lw = lw

    def close(self) -> None:
        if self._owns_model and self.model is not None:
            del self.model
            self.model = None
            self._lw._release_torch_vram()

    def align_texts(
        self,
        texts: list[str],
        win_s: float,
        win_e: float,
        next_bound_s: Optional[float] = None,
    ) -> Optional[list[tuple[list[WordSpan], float, float]]]:
        """Run 20ms MMS_FA forced alignment on `texts` inside `[win_s, win_e]`.

        Returns a list (1-to-1 with `texts`) of `(word_spans, mean_score, geom_score)` or None on failure.
        """
        import torch
        import torchaudio.functional as F_ta

        ws_cl = max(0.0, float(win_s))
        we_cl = min(self.audio.duration, float(win_e))
        if not texts or (we_cl - ws_cl) < 0.30:
            return None
        pcm = np.ascontiguousarray(
            self.audio.audio_16k[int(ws_cl * 16000) : int(we_cl * 16000)], dtype=np.float32
        )
        if len(pcm) < 3200 or float(np.max(np.abs(pcm))) < 1e-4:
            return None

        tok_ids: list[int] = []
        # word_meta: list of (line_idx, display_word, start_tok_pos, end_tok_pos)
        word_meta: list[tuple[int, str, int, int]] = []
        for li, txt in enumerate(texts):
            pairs = self._lw._tokenize_and_romanize_line_for_ctc(
                txt or "", self.valid_chars, is_ja=self.is_ja, lang_hint=self.language
            )
            for disp, rom in pairs:
                t0 = len(tok_ids)
                ids = [self.dictionary.get(ch, self.star_id) for ch in rom if ch in self.dictionary] or [self.star_id]
                tok_ids.extend(ids)
                word_meta.append((li, disp, t0, len(tok_ids)))

        if not tok_ids:
            return None

        try:
            wf = torch.from_numpy(pcm).unsqueeze(0).to(self.dev)
            with torch.inference_mode():
                em, _ = self.model(wf)
                logp = torch.log_softmax(em, dim=-1)
            n_frames = int(logp.shape[1])
            if n_frames < len(tok_ids) + 2:
                return None
            targets = torch.tensor([tok_ids], dtype=torch.int32, device=self.dev)
            aln_path, aln_scores = F_ta.forced_align(logp, targets, blank=0)
            spans = F_ta.merge_tokens(aln_path[0].cpu(), aln_scores[0].exp().cpu())
            if len(spans) != len(tok_ids):
                return None
        except Exception:
            return None

        frame_dur = (len(pcm) / 16000.0) / float(n_frames)
        # Reconstruct per-line WordSpans with natural inter-word carry & acoustic vocal tail!
        per_line_raw: list[list[tuple[str, float, float, float]]] = [[] for _ in texts]
        for li, disp, t0, t1 in word_meta:
            w_s = ws_cl + float(spans[t0].start) * frame_dur
            w_e = ws_cl + float(spans[t1 - 1].end) * frame_dur
            w_sc = float(np.mean([float(spans[k].score) for k in range(t0, t1)]))
            per_line_raw[li].append((disp, w_s, max(w_s + 0.02, w_e), w_sc))

        # Apply natural singing tail & smooth intra-line word ends (zero gap flicker!)
        # Pitch-Register Continuity Invariant: stop extending a held tail if sustained F0 jumps
        # >= 0.65 octaves (~8 semitones) for >= 0.24s continuously (next opposite-sex singer entered!).
        db20 = self.audio.db20
        thr = self.audio.active_thr_db
        voice20 = self.audio.voicing20
        f0_20 = self.audio.f0_hz20
        n_db = len(db20)

        def _natural_tail(t_start: float, t_lim: float, word_s: float = -1.0) -> float:
            if n_db == 0 or t_lim <= t_start + 0.06:
                return t_start + 0.06
            base_log_f0: Optional[float] = None
            if word_s >= 0.0 and len(f0_20) == n_db:
                bf0 = max(0, int(word_s / 0.02))
                bf1 = min(n_db, int(max(word_s + 0.08, t_start) / 0.02) + 1)
                if bf1 > bf0:
                    vhz = f0_20[bf0:bf1]
                    vhz = vhz[vhz >= 75.0]
                    if len(vhz) >= 3:
                        base_log_f0 = float(np.median(np.log2(vhz)))
            f0 = max(0, int(t_start / 0.02))
            f1 = min(n_db, int(t_lim / 0.02))
            best_f = f0
            quiet = 0
            shift_run = 0
            for f in range(f0, f1):
                if db20[f] > thr and (len(voice20) <= f or voice20[f] >= 0.35):
                    if base_log_f0 is not None and f < len(f0_20) and f0_20[f] >= 75.0:
                        if abs(float(np.log2(f0_20[f])) - base_log_f0) >= 0.65:
                            shift_run += 1
                            if shift_run >= 12:  # >= 0.24s sustained register jump -> new singer!
                                best_f = max(f0, f - shift_run)
                                break
                            continue
                        else:
                            shift_run = 0
                    best_f = f
                    quiet = 0
                else:
                    quiet += 1
                    if quiet >= 10:  # 200ms drop ends held note
                        break
            return min(t_lim, max(t_start + 0.08, (best_f + 1) * 0.02 + 0.08))

        out_res: list[tuple[list[WordSpan], float, float]] = []
        for li, raw_ws in enumerate(per_line_raw):
            if not raw_ws:
                out_res.append(([], 0.0, 0.0))
                continue
            nxt_line_s = we_cl
            for lj in range(li + 1, len(per_line_raw)):
                if per_line_raw[lj]:
                    nxt_line_s = per_line_raw[lj][0][1]
                    break
            if li == len(per_line_raw) - 1 and next_bound_s is not None:
                nxt_line_s = min(we_cl, float(next_bound_s))

            spans_out: list[WordSpan] = []
            scores: list[float] = []
            for wi, (wd, s_w, e_w, sc_w) in enumerate(raw_ws):
                scores.append(sc_w)
                if wi + 1 < len(raw_ws):
                    nxt_ws = raw_ws[wi + 1][1]
                    # Carry smoothly across held syllables up to 0.85s gap; trim longer mid-line breaths
                    if (nxt_ws - e_w) <= 0.85:
                        eff_e = max(e_w, nxt_ws)
                    else:
                        eff_e = max(e_w, _natural_tail(e_w, min(nxt_ws - 0.06, e_w + 2.2), word_s=s_w))
                else:
                    lim_e = min(nxt_line_s - 0.04, s_w + 6.5) if nxt_line_s > s_w + 0.12 else max(e_w, nxt_line_s)
                    eff_e = max(e_w, _natural_tail(e_w, max(e_w, lim_e), word_s=s_w))
                spans_out.append(WordSpan(word=wd, start=round(s_w, 3), end=round(max(s_w + 0.02, eff_e), 3), score=round(sc_w, 4)))

            mean_sc = float(np.mean(scores)) if scores else 0.0
            geom_sc = float(np.exp(np.mean(np.log(np.maximum(1e-4, scores))))) if scores else 0.0
            out_res.append((spans_out, round(mean_sc, 4), round(geom_sc, 4)))
        return out_res


def _partition_musical_blocks(
    lines: list[ScriptLine],
    max_lines: int = 26,
    max_span_sec: float = 90.0,
    break_gap_sec: float = 3.2,
) -> list[list[int]]:
    """Partition timed ScriptLines into natural musical blocks split at instrumental breaks."""
    blocks: list[list[int]] = []
    cur: list[int] = []
    for idx, ln in enumerate(lines):
        if not cur:
            cur = [idx]
            continue
        prev = lines[cur[-1]]
        first = lines[cur[0]]
        gap = (float(ln.hint_start) - float(prev.hint_end)) if (ln.hint_start is not None and prev.hint_end is not None) else 0.0
        span = (float(ln.hint_end) - float(first.hint_start)) if (ln.hint_end is not None and first.hint_start is not None) else 0.0
        if gap >= break_gap_sec or len(cur) >= max_lines or span >= max_span_sec:
            blocks.append(cur)
            cur = [idx]
        else:
            cur.append(idx)
    if cur:
        blocks.append(cur)
    return blocks


def _trim_silent_word_tails(lines: list[AlignedLine], audio: AudioProfile) -> list[AlignedLine]:
    """Trim any stretched word (> 2.4s) whose vocal energy drops below `active_thr_db`
    continuously for >= 1.80s back to `last_active + 0.22s` (preserves real sustained belts!).
    """
    if not lines or len(audio.db20) == 0:
        return lines
    db20 = audio.db20
    thr = audio.active_thr_db
    n_db = len(db20)
    out: list[AlignedLine] = []
    for ln in lines:
        new_ws: list[WordSpan] = []
        changed = False
        for w in ln.words:
            ws_t, we_t = float(w.start), float(w.end)
            if (we_t - ws_t) > 2.40:
                f0 = max(0, int((ws_t + 0.35) / 0.02))
                f1 = min(n_db, int(we_t / 0.02))
                if f1 - f0 >= 95:
                    last_act = f0
                    quiet = 0
                    cut_f = -1
                    for f in range(f0, f1):
                        if db20[f] > thr:
                            last_act = f
                            quiet = 0
                        else:
                            quiet += 1
                            if quiet >= 90:
                                cut_f = last_act
                                break
                    if cut_f >= 0:
                        new_e = round(max(ws_t + 0.35, min(we_t, cut_f * 0.02 + 0.22)), 3)
                        if new_e < we_t - 0.50:
                            we_t = new_e
                            changed = True
            new_ws.append(WordSpan(word=w.word, start=ws_t, end=we_t, score=w.score))
        if changed and new_ws:
            out.append(ln.with_timing(ln.start, max(ln.start + 0.15, new_ws[-1].end), new_ws))
        else:
            out.append(ln)
    return out


def _conserve_vocal_mass_holes(
    lines: list[AlignedLine],
    audio: AudioProfile,
    session: _MmsCtcSession,
) -> tuple[list[AlignedLine], int]:
    """Single clean Pareto Vocal-Mass Conservation pass:
    When a >= 2.2s gap between consecutive lead lines contains sustained harmonically-voiced singing
    (act >= 75%, voiced >= 55%, >= 1.8s) AND the following 1..3 lines are compressed late relative to
    the song's median singing pace, re-aligns those lines across `[gap_start, run_end]` via
    `AlignedLine.with_timing(...)` (strictly preserving ALL `ScriptLine` metadata!).
    """
    if len(lines) < 4 or len(audio.db20) < 20:
        return lines, 0
    paces = []
    for ln in lines:
        syl = estimate_syllable_units(ln.text)
        dur = ln.end - ln.start
        if syl >= 4.0 and 0.12 <= (dur / syl) <= 1.20:
            paces.append(dur / syl)
    if len(paces) < 4:
        return lines, 0
    med_pace = float(np.median(paces))
    n_db = len(audio.db20)
    out = list(lines)
    rescued = 0

    i = 1
    while i < len(out):
        gap_s = out[i - 1].end
        gap_e = out[i].start
        gap = gap_e - gap_s
        if gap < 2.2 or gap > 14.0:
            i += 1
            continue
        f0 = max(0, int((gap_s + 0.15) / 0.02))
        f1 = min(n_db, int((gap_e - 0.15) / 0.02))
        if f1 - f0 < 90:
            i += 1
            continue
        act = audio.active20[f0:f1]
        v_mask = act & (audio.voicing20[f0:f1] >= 0.50)
        if float(np.mean(act)) < 0.75 or float(np.mean(v_mask)) < 0.55 or (float(np.sum(v_mask)) * 0.02) < 1.8:
            i += 1
            continue

        best_k = 0
        best_err = float("inf")
        for k in range(1, min(4, len(out) - i + 1)):
            if k >= 2 and (out[i + k - 1].start - out[i + k - 2].end) >= 1.5:
                break
            sub = out[i : i + k]
            tot_syl = sum(max(1.0, estimate_syllable_units(x.text)) for x in sub)
            cur_p = max(0.2, sub[-1].end - sub[0].start) / tot_syl
            new_p = max(0.2, sub[-1].end - (gap_s + 0.08)) / tot_syl
            if cur_p < 0.78 * med_pace and new_p <= 1.35 * med_pace and abs(new_p - med_pace) < abs(cur_p - med_pace):
                if abs(new_p - med_pace) < best_err:
                    best_err = abs(new_p - med_pace)
                    best_k = k

        if best_k <= 0:
            i += 1
            continue

        sub = out[i : i + best_k]
        span_s = gap_s + 0.08
        span_e = sub[-1].end
        res_multi = session.align_texts([x.text for x in sub], span_s, min(audio.duration, span_e + 0.25), span_e + 0.25)
        if res_multi and len(res_multi) == best_k and all(r[0] for r in res_multi):
            old_ctc = float(np.mean([x.ctc_score for x in sub]))
            new_ctc = float(np.mean([r[1] for r in res_multi]))
            moved_left = sub[0].start - res_multi[0][0][0].start
            if moved_left >= 1.0 and (old_ctc < 0.08 or new_ctc >= max(0.08, old_ctc * 0.78)):
                for m in range(best_k):
                    ws_m, sc_m, gm_m = res_multi[m]
                    out[i + m] = sub[m].with_timing(ws_m[0].start, ws_m[-1].end, ws_m, ctc_score=sc_m, ctc_geom=gm_m)
                rescued += best_k
                i += best_k
                continue
        i += 1
    return out, rescued


def _expand_dual_track_and_overlaps(
    lines: list[AlignedLine],
    audio: AudioProfile,
    session: _MmsCtcSession,
) -> tuple[list[AlignedLine], int]:
    """Stage C: Unified Dual-Track Counterpoint Expansion + Cross-Sentence Early-Entry Overlap Rescue.

    1. Expands every `AlignedLine` carrying `script.counter_texts` (sequential call-and-response vs
       true simultaneous `lead`/`counter` pair with Zero-Dropped-Counter Invariant!).
    2. Rescues crushed opposite-speaker cross-sentence overlaps (e.g. `男: ...` cut short by `女:`
       entering early on the next phrase) with `allow_overlap_prev=True`.
    """
    if not lines:
        return [], 0

    out: list[AlignedLine] = []
    duet_pairs = 0
    n = len(lines)
    db20 = audio.db20
    thr = audio.active_thr_db

    for i, ln in enumerate(lines):
        cnts = ln.script.counter_texts
        if not cnts:
            out.append(ln)
            continue

        nxt_s = lines[i + 1].start if (i + 1 < n) else audio.duration
        prev_e = out[-1].end if out else audio.first_singing_onset
        if len(out) >= 2 and out[-1].duet_track == "counter" and out[-2].duet_track == "lead":
            prev_e = max(out[-1].end, out[-2].end)

        la_s, la_e = ln.start, ln.end
        norm_la = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", ln.text))
        from_ts = ln.script.counter_from_timestamps
        n_a = max(1, len(ln.words))

        emitted_seq: list[AlignedLine] = []
        emitted_sim: list[AlignedLine] = []
        seq_cursor = la_e

        for ci, cnt_t in enumerate(cnts):
            cnt_spk = ln.script.counter_speakers[ci] if ci < len(ln.script.counter_speakers) else ""
            cnt_script = ScriptLine(
                index=ln.script.index, text=cnt_t, explicit_speaker=cnt_spk,
                counter_from_timestamps=from_ts,
            )
            syl_b = estimate_syllable_units(cnt_t)
            gap_after = nxt_s - seq_cursor
            min_seq_gap = max(1.65, 0.22 * syl_b) if from_ts else max(1.10, 0.14 * syl_b)
            is_seq = False
            if gap_after >= min_seq_gap and len(db20) > 0:
                fg0 = max(0, int((seq_cursor + 0.10) / 0.02))
                fg1 = min(len(db20), int((nxt_s - 0.08) / 0.02))
                if fg1 > fg0 + 10 and (float(np.sum(db20[fg0:fg1] > thr)) * 0.02) >= max(0.75, 0.10 * syl_b):
                    is_seq = True

            if is_seq:
                res_sq = session.align_texts([cnt_t], seq_cursor, nxt_s, nxt_s)
                if res_sq and res_sq[0][0]:
                    ws_sq, sc_sq, gm_sq = res_sq[0]
                    bs = round(ws_sq[0].start, 2)
                    be = round(min(nxt_s, max(bs + 0.15, ws_sq[-1].end)), 2)
                    emitted_seq.append(AlignedLine(
                        script=cnt_script, start=bs, end=be, text=cnt_t, words=ws_sq,
                        ctc_score=sc_sq, ctc_geom=gm_sq, speaker=cnt_spk,
                    ))
                    seq_cursor = be
                    continue

            # Simultaneous counterpoint inside Lead's verified bar
            n_b = max(1, len(_tokenize_line_for_ctc(cnt_t)))
            norm_cb = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", cnt_t))
            is_tail = len(norm_cb) >= 4 and len(norm_la) > len(norm_cb) and norm_la.endswith(norm_cb)
            is_canon_echo = from_ts and bool(norm_cb) and (norm_cb == norm_la)

            if is_canon_echo:
                bs_win = max(prev_e, la_s + 0.25 * max(0.4, la_e - la_s))
            elif from_ts or (not is_tail and (n_b / float(n_a)) >= 0.72):
                bs_win = max(prev_e, la_s - 0.05)
            else:
                tail_i = max(0, len(ln.words) - n_b)
                bs_win = max(prev_e, (ln.words[tail_i].start if ln.words else la_s) - 0.15)
                if (la_e + 0.15) - bs_win < 0.35:
                    bs_win = max(prev_e, la_e - 0.50)

            be_win = min(nxt_s, la_e + (0.30 if from_ts else 0.18))
            res_sm = session.align_texts([cnt_t], bs_win, be_win, be_win)
            if res_sm and res_sm[0][0]:
                ws_sm, sc_sm, gm_sm = res_sm[0]
                bs_sm = round(max(la_s, ws_sm[0].start), 2)
                be_sm = round(min(be_win, max(bs_sm + 0.15, ws_sm[-1].end)), 2)
                emitted_sim.append(AlignedLine(
                    script=cnt_script, start=bs_sm, end=be_sm, text=cnt_t, words=ws_sm,
                    ctc_score=sc_sm, ctc_geom=gm_sm, duet_track="counter", speaker=cnt_spk,
                ))
            else:
                # Zero-Dropped-Counter Invariant: NEVER lose a singer's counter lyrics when masked by lead!
                bs_fb = round(max(la_s, bs_win), 2)
                be_fb = round(min(be_win, max(bs_fb + 0.35, la_e)), 2)
                emitted_sim.append(AlignedLine(
                    script=cnt_script, start=bs_fb, end=be_fb, text=cnt_t,
                    words=even_word_spans(cnt_t, bs_fb, be_fb),
                    ctc_score=0.0, ctc_geom=0.0, duet_track="counter", speaker=cnt_spk,
                ))

        if emitted_sim:
            lead_ln = AlignedLine(
                script=ln.script, start=ln.start, end=ln.end, text=ln.text, words=ln.words,
                ctc_score=ln.ctc_score, ctc_geom=ln.ctc_geom, duet_track="lead", speaker=ln.speaker,
            )
            out.append(lead_ln)
            out.append(emitted_sim[0])
            out.extend(emitted_seq)
            duet_pairs += 1
        elif emitted_seq:
            out.append(ln)
            out.extend(emitted_seq)
        else:
            out.append(ln)

    # C3: Compressed Opposite-Speaker Adjacent Bar Overlap (e.g. `女：這空殼已經不懂再熱吻` + `男：這空殼沒有心如何熱吻`
    # compressed into a single musical bar with <0.74x local solo pace -> align BOTH tracks across the shared bar!)
    paces_c3 = [
        (x.end - x.start) / max(1.0, estimate_syllable_units(x.text))
        for x in out
        if not x.duet_track and estimate_syllable_units(x.text) >= 4.0 and (x.end - x.start) >= 0.6
    ]
    med_pace_c3 = float(np.median(paces_c3)) if paces_c3 else 0.36
    idx_c3 = 0
    while idx_c3 + 1 < len(out):
        a, b = out[idx_c3], out[idx_c3 + 1]
        if a.duet_track or b.duet_track:
            idx_c3 += 1
            continue
        ka = a.script.explicit_speaker or a.script.raw_speaker_key
        kb = b.script.explicit_speaker or b.script.raw_speaker_key
        if not ka or not kb or ka == kb or ka == "all" or kb == "all":
            idx_c3 += 1
            continue
        syl_a = max(1.0, estimate_syllable_units(a.text))
        syl_b = max(1.0, estimate_syllable_units(b.text))
        gap_ab = b.start - a.end
        bar_span = max(0.2, b.end - a.start)
        comb_pace = bar_span / max(1.0, syl_a + syl_b)
        if gap_ab <= 0.65 and syl_a >= 4.0 and syl_b >= 4.0 and comb_pace < (0.72 * med_pace_c3):
            bar_s = max(0.0, a.start - 0.08)
            bar_e = min(audio.duration, b.end + 0.15)
            ra = session.align_texts([a.text], bar_s, bar_e, bar_e)
            rb = session.align_texts([b.text], bar_s, bar_e, bar_e)
            if ra and ra[0][0] and rb and rb[0][0]:
                wa, sca, gma = ra[0]
                wb, scb, gmb = rb[0]
                # Accept simultaneous dual-track ONLY when independent bar alignment preserves non-crushed
                # durations, improves phonetic evidence, AND both lines genuinely overlap in time!
                da_n = wa[-1].end - wa[0].start
                db_n = wb[-1].end - wb[0].start
                if (
                    da_n >= max(0.30, 0.09 * syl_a)
                    and db_n >= max(0.30, 0.09 * syl_b)
                    and (sca + scb) >= (a.ctc_score + b.ctc_score) - 0.02
                    and wb[0].start < wa[-1].end - 0.25
                ):
                    la_s, la_e = round(wa[0].start, 2), round(max(wa[0].start + 0.15, wa[-1].end), 2)
                    cb_s, cb_e = round(max(la_s, wb[0].start), 2), round(max(max(la_s, wb[0].start) + 0.15, wb[-1].end), 2)
                    out[idx_c3] = AlignedLine(
                        script=a.script, start=la_s, end=la_e, text=a.text, words=wa,
                        ctc_score=sca, ctc_geom=gma, duet_track="lead", speaker=a.speaker,
                    )
                    out[idx_c3 + 1] = AlignedLine(
                        script=b.script, start=cb_s, end=cb_e, text=b.text, words=wb,
                        ctc_score=scb, ctc_geom=gmb, duet_track="counter", speaker=b.speaker,
                    )
                    duet_pairs += 1
                    idx_c3 += 2
                    continue
        idx_c3 += 1

    # C2: Cross-Sentence Early-Entry Overlap Rescue (for explicit opposite-speaker adjacent lines)
    paces = paces_c3
    med_pace = med_pace_c3
    for idx in range(len(out) - 1):
        a, b = out[idx], out[idx + 1]
        if a.duet_track or b.duet_track:
            continue
        ka = a.script.explicit_speaker or a.script.raw_speaker_key
        kb = b.script.explicit_speaker or b.script.raw_speaker_key
        if not ka or not kb or ka == kb or ka == "all" or kb == "all":
            continue
        syl_a = max(1.0, estimate_syllable_units(a.text))
        dur_a = a.end - a.start
        exp_a = max(0.55, syl_a * med_pace)
        if dur_a < min(0.55, 0.45 * exp_a) and (b.start - a.end) <= 0.15:
            win_e = min(audio.duration, b.end, a.start + max(1.2, exp_a * 1.45))
            res_ov = session.align_texts([a.text], max(0.0, a.start - 0.10), win_e, win_e)
            if res_ov and res_ov[0][0]:
                ws_o, sc_o, gm_o = res_ov[0]
                new_e = round(min(win_e, max(ws_o[0].start + 0.25, ws_o[-1].end)), 2)
                if new_e >= a.end + 0.25:
                    out[idx] = a.with_timing(ws_o[0].start, new_e, ws_o, ctc_score=sc_o, ctc_geom=gm_o)
                    out[idx + 1] = AlignedLine(
                        script=b.script, start=b.start, end=b.end, text=b.text, words=b.words,
                        ctc_score=b.ctc_score, ctc_geom=b.ctc_geom, duet_track=b.duet_track,
                        speaker=b.speaker, allow_overlap_prev=True,
                    )

    return out, duet_pairs


def align_song_script(
    script: SongScript,
    audio: AudioProfile,
    device_mode: str = "auto",
    mms_bundle=None,
    vocals_path=None,
    inst_path=None,
    same_song_editions=None,
    progress_cb=None,
) -> tuple[list[AlignedLine], dict]:
    """Unified Single-Pass Alignment Engine for ANY `SongScript` (timed or untimed)."""
    import lyrics_worker as lw
    from pathlib import Path

    work_script = script
    used_live_stage1 = False
    stage1_lang_out: dict = {}
    # Stage A: If untimed, build audio-anchored coarse scaffold while preserving ALL ScriptLine metadata!
    if not work_script.is_timed:
        if vocals_path is None:
            return [], {"reason": "no_vocals_path_for_stage1"}
        plain_texts = [ln.text for ln in work_script.lines]
        raw_scaff, _used_dev, used_live_stage1 = lw.align_official_lyrics_with_stable_ts(
            Path(vocals_path),
            audio.audio_16k,
            audio.db20,
            audio.step_sec,
            plain_texts,
            device_mode,
            audio.first_singing_onset,
            prefer_live=work_script.is_live_video,
            inst_path=Path(inst_path) if inst_path else None,
            sub_lang=work_script.language,
            lang_out=stage1_lang_out,
            title_hint=work_script.title_hint,
            same_song_editions=same_song_editions,
        )
        if not raw_scaff or len(raw_scaff) < 2:
            return [], {"reason": "stage1_failed", "official_rejected": bool(stage1_lang_out.get("official_rejected")), "lang": stage1_lang_out.get("lang", "")}
        # Re-bind coarse timestamps onto immutable ScriptLines (1-to-1 or occurrence-rank normalized match!)
        bound_lines: list[ScriptLine] = []
        if len(raw_scaff) == len(work_script.lines):
            for sl, rs in zip(work_script.lines, raw_scaff):
                bound_lines.append(ScriptLine(
                    index=sl.index, text=sl.text,
                    explicit_speaker=sl.explicit_speaker, raw_speaker_key=sl.raw_speaker_key,
                    hint_start=float(rs["start"]), hint_end=float(rs["end"]),
                    counter_texts=sl.counter_texts, counter_speakers=sl.counter_speakers,
                    counter_from_timestamps=sl.counter_from_timestamps, is_music_marked=sl.is_music_marked,
                ))
        else:
            # Live/section-anchored alignment may drop un-sung verses or repeat encores -> preserve metadata by (norm_text, occ)!
            by_key: dict[tuple[str, int], ScriptLine] = {}
            seen_s: dict[str, int] = {}
            for sl in work_script.lines:
                nk = _norm_lyrics_cmp(sl.text)
                occ = seen_s.get(nk, 0)
                seen_s[nk] = occ + 1
                by_key[(nk, occ)] = sl
            seen_r: dict[str, int] = {}
            unmatched_cnt = 0
            for k_r, rs in enumerate(raw_scaff):
                rt = str(rs.get("text") or "").strip()
                nk = _norm_lyrics_cmp(rt)
                occ = seen_r.get(nk, 0)
                seen_r[nk] = occ + 1
                orig = by_key.get((nk, occ)) or by_key.get((nk, 0))
                if orig is not None:
                    bound_lines.append(ScriptLine(
                        index=k_r, text=orig.text,
                        explicit_speaker=orig.explicit_speaker, raw_speaker_key=orig.raw_speaker_key,
                        hint_start=float(rs["start"]), hint_end=float(rs["end"]),
                        counter_texts=orig.counter_texts, counter_speakers=orig.counter_speakers,
                        counter_from_timestamps=orig.counter_from_timestamps, is_music_marked=orig.is_music_marked,
                    ))
                else:
                    unmatched_cnt += 1
                    bound_lines.append(ScriptLine(
                        index=k_r, text=rt, hint_start=float(rs["start"]), hint_end=float(rs["end"]),
                    ))
            # If Stage A rescued a completely different official edition (e.g. speaker-tagged duet version!),
            # re-run canonical `build_script_from_timed_dicts` so `(男)`/`(合)` tags & parens project cleanly!
            if unmatched_cnt >= max(3, len(raw_scaff) // 3):
                from .sources import build_script_from_timed_dicts
                rescued_sc = build_script_from_timed_dicts(
                    raw_scaff,
                    source_kind=work_script.source_kind,
                    source_label=work_script.source_label,
                    language=work_script.language,
                    title_hint=work_script.title_hint,
                    is_live_video=work_script.is_live_video,
                    quality_tier=work_script.quality_tier,
                )
                if rescued_sc is not None and len(rescued_sc.lines) >= 2:
                    bound_lines = rescued_sc.lines
                    work_script = rescued_sc
        work_script = SongScript(
            source_kind=work_script.source_kind, source_label=work_script.source_label,
            language=work_script.language, is_timed=True, lines=bound_lines,
            has_duet_context=work_script.has_duet_context, title_hint=work_script.title_hint,
            quality_tier=work_script.quality_tier, is_live_video=work_script.is_live_video,
        )

    # Stage B: Unified 20ms Block MMS_FA Alignment
    session = _MmsCtcSession(audio, work_script.language, device_mode=device_mode, mms_bundle=mms_bundle)
    try:
        blocks = _partition_musical_blocks(work_script.lines)
        aligned_by_idx: dict[int, AlignedLine] = {}
        n_blk = len(blocks)
        refined_lines = 0

        for bi, blk in enumerate(blocks):
            if progress_cb:
                try:
                    progress_cb(bi + 1, n_blk)
                except Exception:
                    pass
            first_ln = work_script.lines[blk[0]]
            last_ln = work_script.lines[blk[-1]]
            prev_e = aligned_by_idx[blocks[bi - 1][-1]].end if (bi > 0 and blocks[bi - 1][-1] in aligned_by_idx) else 0.0
            nxt_s = float(work_script.lines[blocks[bi + 1][0]].hint_start) if (bi + 1 < n_blk and work_script.lines[blocks[bi + 1][0]].hint_start is not None) else audio.duration

            b_s = max(prev_e, float(first_ln.hint_start) - 1.50)
            b_e = min(audio.duration, nxt_s, float(last_ln.hint_end) + 1.50)
            blk_texts = [work_script.lines[li].text for li in blk]
            blk_res = session.align_texts(blk_texts, b_s, b_e, next_bound_s=nxt_s)

            for pos, li in enumerate(blk):
                sl = work_script.lines[li]
                hs = float(sl.hint_start if sl.hint_start is not None else b_s)
                he = float(sl.hint_end if sl.hint_end is not None else (hs + 2.0))
                orig_dur = max(0.35, he - hs)
                n_syl = max(1.0, estimate_syllable_units(sl.text))

                ws, sc, gm = (blk_res[pos] if (blk_res and pos < len(blk_res)) else ([], 0.0, 0.0))
                use_ctc = bool(ws)
                prev_end_blk = aligned_by_idx[li - 1].end if (li - 1) in aligned_by_idx else 0.0
                nxt_hs_blk = (
                    float(work_script.lines[li + 1].hint_start)
                    if (li + 1 < len(work_script.lines) and work_script.lines[li + 1].hint_start is not None)
                    else audio.duration
                )
                if use_ctc:
                    ctc_dur = ws[-1].end - ws[0].start
                    ctc_core = ws[-1].start - ws[0].start
                    exploded = (
                        orig_dur >= 1.5
                        and (ctc_dur > max(9.5, orig_dur * 2.4) or ctc_core > max(9.0, 1.35 * n_syl + 2.5))
                    )
                    # Low-confidence or geometric-crush guard on calibrated timed scaffolds
                    # (never distorts heavy FX/vocoder or crushes a healthy >=0.45s line into <0.25s!)
                    low_conf_bad = (
                        script.is_timed
                        and orig_dur >= 0.45
                        and (
                            ctc_dur < 0.25
                            or (
                                orig_dur >= 0.80
                                and sc < 0.04
                                and (ctc_dur < orig_dur * 0.48 or ctc_dur > orig_dur * 1.55 or abs(ws[0].start - hs) > 1.10)
                            )
                        )
                    )
                    # Late-Onset Singing-Hole Guard (calibrated timed scripts):
                    # If Block CTC skipped >= 0.90s of continuous active singing at the start of this line
                    # (e.g. pulled late into an overlapping duet counter-line), re-align locally or restore `hs`!
                    late_hole = False
                    if script.is_timed and (ws[0].start - hs) >= 0.90 and len(audio.active20) > 0:
                        hole_s = max(prev_end_blk, hs)
                        if (ws[0].start - hole_s) >= 0.80:
                            hf0 = max(0, int(hole_s / 0.02))
                            hf1 = min(len(audio.active20), int(ws[0].start / 0.02))
                            if hf1 - hf0 >= 35 and float(np.mean(audio.active20[hf0:hf1])) >= 0.60:
                                late_hole = True
                    # Early-Onset First-Word Stretch Guard (calibrated timed scripts):
                    # If Block CTC latched word 0 >= 0.60s early onto the previous line's ending phoneme,
                    # leaving an anomalous >1.05s stretch before word 1 (which sits near/after `hs`), re-align!
                    early_stretch = (
                        script.is_timed
                        and len(ws) >= 2
                        and (hs - ws[0].start) >= 0.45
                        and (ws[1].start - ws[0].start) >= 1.15
                        and ws[1].start >= (hs - 0.10)
                    )
                    if exploded or low_conf_bad or late_hole or early_stretch:
                        loc_s = max(prev_end_blk, hs - (0.35 if early_stretch else 0.50))
                        loc_e = min(audio.duration, max(he + 0.55, loc_s + orig_dur + 0.50), nxt_hs_blk + 0.35)
                        loc = session.align_texts([sl.text], loc_s, loc_e, loc_e)
                        loc_ws = loc[0][0] if (loc and loc[0][0]) else []
                        loc_dur = (loc_ws[-1].end - loc_ws[0].start) if loc_ws else 0.0
                        loc_un_crushed = loc_dur >= 0.30 and (n_syl < 3.0 or (loc_dur / n_syl) >= 0.085)
                        loc_still_late = late_hole and loc_ws and ((loc_ws[0].start - hs) >= 0.90)
                        if (
                            loc_ws
                            and loc_un_crushed
                            and (not loc_still_late)
                            and (loc[0][1] >= 0.05 or not low_conf_bad)
                            and loc_dur <= max(9.5, orig_dur * 2.1)
                        ):
                            ws, sc, gm = loc[0]
                        elif script.is_timed:
                            use_ctc = False
                    # If fixing an early-stretched onset moved this line right, let an immediately preceding
                    # compressed line reclaim its natural singing span up to our corrected start!
                    if early_stretch and use_ctc and ws and (li - 1) in aligned_by_idx:
                        prev_ln = aligned_by_idx[li - 1]
                        prev_orig = max(0.35, float(prev_ln.script.hint_end or prev_ln.end) - float(prev_ln.script.hint_start or prev_ln.start))
                        if (prev_ln.end - prev_ln.start) < min(1.15, prev_orig * 0.78) and (ws[0].start - prev_ln.end) >= 0.45:
                            pr = session.align_texts([prev_ln.text], max(0.0, prev_ln.start - 0.15), ws[0].start - 0.04, ws[0].start - 0.04)
                            if pr and pr[0][0] and (pr[0][0][-1].end - pr[0][0][0].start) > (prev_ln.end - prev_ln.start) + 0.15:
                                pws, psc, pgm = pr[0]
                                aligned_by_idx[li - 1] = prev_ln.with_timing(pws[0].start, pws[-1].end, pws, ctc_score=psc, ctc_geom=pgm)

                if use_ctc and ws:
                    # Simultaneous-bar onset protection: if the NEXT line in a calibrated timed script is a
                    # simultaneous duet bar (e.g. Aladdin entering on `With new horizons` right after Jasmine's
                    # `Every turn a surprise`), prevent `li`'s tail from swallowing `li+1`'s opening!
                    ws_end = max(ws[0].start + 0.15, ws[-1].end)
                    if (
                        script.is_timed
                        and (li + 1) < len(work_script.lines)
                        and work_script.lines[li + 1].counter_texts
                        and work_script.lines[li + 1].hint_start is not None
                    ):
                        cap_t = float(work_script.lines[li + 1].hint_start) + 0.25
                        if ws_end > cap_t and cap_t >= ws[-1].start + 0.15:
                            ws[-1] = WordSpan(word=ws[-1].word, start=ws[-1].start, end=round(cap_t, 3), score=ws[-1].score)
                            ws_end = cap_t
                    aligned_by_idx[li] = AlignedLine(
                        script=sl, start=round(ws[0].start, 2), end=round(ws_end, 2),
                        text=sl.text, words=ws, ctc_score=sc, ctc_geom=gm,
                        speaker=sl.explicit_speaker,
                    )
                    refined_lines += 1
                else:
                    # Fallback to calibrated scaffold: clamp immediate predecessor's trailing tail so it NEVER
                    # steals this line's span, and preserve `orig_dur` inside available space up to next hint!
                    eff_hs = hs
                    if (li - 1) in aligned_by_idx:
                        prev_ln = aligned_by_idx[li - 1]
                        if prev_ln.end > hs - 0.04:
                            if (hs - 0.04) >= prev_ln.start + 0.30:
                                aligned_by_idx[li - 1] = prev_ln.with_timing(prev_ln.start, round(hs - 0.04, 2), prev_ln.words)
                            else:
                                eff_hs = prev_ln.end
                    nxt_hs_lim = (
                        float(work_script.lines[li + 1].hint_start) - 0.04
                        if (li + 1 < len(work_script.lines) and work_script.lines[li + 1].hint_start is not None)
                        else audio.duration
                    )
                    eff_he = min(audio.duration, max(eff_hs + 0.35, min(max(he, eff_hs + orig_dur), max(he, nxt_hs_lim))))
                    fb_ws = list(sl.hint_words) if (sl.hint_words and abs(eff_hs - hs) < 0.05) else even_word_spans(sl.text, eff_hs, eff_he)
                    aligned_by_idx[li] = AlignedLine(
                        script=sl, start=round(eff_hs, 2), end=round(max(eff_hs + 0.15, eff_he), 2),
                        text=sl.text, words=fb_ws, ctc_score=sc, ctc_geom=gm,
                        speaker=sl.explicit_speaker,
                    )

        ordered = [aligned_by_idx[li] for li in range(len(work_script.lines)) if li in aligned_by_idx]
        ordered = enforce_monotonic_contract(ordered, audio.duration, floor_sec=0.0)

        # Single clean Pareto Vocal-Mass Conservation pass (preserves all ScriptLine metadata!)
        ordered, hole_rescues = _conserve_vocal_mass_holes(ordered, audio, session)
        if hole_rescues > 0:
            ordered = enforce_monotonic_contract(ordered, audio.duration, floor_sec=0.0)

        # Stage C: Unified Dual-Track Counterpoint & Cross-Sentence Overlap Expansion
        ordered, duet_pairs = _expand_dual_track_and_overlaps(ordered, audio, session)

        # Single clean silent-tail trim & un-sung phantom edge strip (drops YouTube description promo copy
        # or non-sung outro lines that have near-zero CTC confidence AND sit on non-singing silence/gap!)
        ordered = _trim_silent_word_tails(ordered, audio)
        if not script.is_timed and len(ordered) >= 8:
            for _ in range(4):
                if len(ordered) < 6:
                    break
                tail = ordered[-1]
                prev = ordered[-2]
                f0_t = max(0, int(tail.start / 0.02))
                f1_t = min(len(audio.singing20), int(tail.end / 0.02) + 1)
                s_ov_t = float(np.mean(audio.singing20[f0_t:f1_t])) if f1_t > f0_t else 0.0
                gap_t = tail.start - prev.end
                if tail.ctc_score < 0.055 and (s_ov_t < 0.25 or gap_t >= 4.0):
                    ordered.pop()
                else:
                    break
        ordered = enforce_monotonic_contract(ordered, audio.duration, floor_sec=0.0)

        stats = {
            "blocks": n_blk,
            "refined_lines": refined_lines,
            "hole_rescues": hole_rescues,
            "duet_pairs": duet_pairs,
            "device": session.dev,
            "used_live": used_live_stage1,
            "stage1_lang": stage1_lang_out.get("lang", ""),
        }
        print(
            f"[LyricsV2] MMS_FA 20ms ({session.dev}) blocks={n_blk} refined={refined_lines}/{len(ordered)} "
            f"holes={hole_rescues} duet_pairs={duet_pairs}",
            file=sys.stderr,
            flush=True,
        )
        return ordered, stats
    finally:
        session.close()
