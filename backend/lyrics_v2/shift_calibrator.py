"""Universal Multi-Line Median Acoustic Shift & Drift Calibrator for lyrics_v2.

Runs IDENTICALLY across ALL timed lyric sources (NetEase YRC, YouTube CC, LRCLIB LRC):
  1. Multi-peak signed FFT cross-correlation between `SongScript` activity mask and `AudioProfile.active20`
  2. Always includes `0.0s` (exact zero-shift) and `first_singing_onset - first_line.hint_start`
  3. 3-slice (15%, 48%, 76%) MMS_FA phonetic verification using **Multi-Line Median Onset Offset**
     (structurally immune to single leading vowel 'A'/'I'/'O' edge-snapping!)
  4. Rejects wrong-language, parody, or tempo-drifted timed scaffolds cleanly so the pipeline
     falls through to audio-anchored untimed alignment rather than shipping drifted timing.
"""

from __future__ import annotations

from typing import Optional
import numpy as np

from .schema import AudioProfile, SongScript


def _estimate_fft_shift_candidates(
    script: SongScript,
    audio: AudioProfile,
    max_shift_sec: float = 12.0,
    max_candidates: int = 4,
) -> list[float]:
    """Multi-peak signed FFT cross-correlation over 20ms vocal activity masks."""
    timed = [ln for ln in script.lines if ln.hint_start is not None and ln.hint_end is not None]
    if len(timed) < 4 or len(audio.active20) < 100:
        return [0.0]

    step = audio.step_sec
    n_a = len(audio.active20)
    # Build binary lyric activity mask (1 on lyric spans, -0.35 on gaps to reward silence alignment!)
    l_mask = np.full(n_a, -0.35, dtype=np.float32)
    for ln in timed:
        s0 = max(0, min(n_a, int(round(float(ln.hint_start) / step))))
        e0 = max(s0 + 1, min(n_a, int(round(float(ln.hint_end) / step))))
        if s0 < n_a:
            l_mask[s0:e0] = 1.0

    a_sig = np.where(audio.active20, 1.0, -0.35).astype(np.float32)
    fft_n = 1
    while fft_n < (2 * n_a):
        fft_n <<= 1

    corr = np.fft.irfft(
        np.fft.rfft(a_sig, n=fft_n) * np.conj(np.fft.rfft(l_mask, n=fft_n)),
        n=fft_n,
    )
    max_lag = min(n_a - 1, int(round(max_shift_sec / step)))
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.int32)
    vals = np.array([float(corr[lag % fft_n]) for lag in lags], dtype=np.float32)

    # Extract top distinct peaks separated by >= 1.5s
    min_sep_frames = int(round(1.5 / step))
    order = np.argsort(vals)[::-1]
    peaks: list[float] = []
    used_lags: list[int] = []
    for idx in order:
        lag = int(lags[idx])
        if all(abs(lag - u) >= min_sep_frames for u in used_lags):
            used_lags.append(lag)
            peaks.append(round(lag * step, 2))
            if len(peaks) >= max_candidates:
                break

    # Always include exact 0.0s and singing-onset anchor if distinct
    if all(abs(p) >= 0.25 for p in peaks):
        peaks.append(0.0)
    onset_shift = round(audio.first_singing_onset - float(timed[0].hint_start), 2)
    if abs(onset_shift) <= max_shift_sec and all(abs(p - onset_shift) >= 0.40 for p in peaks):
        peaks.append(onset_shift)

    return peaks[: max(max_candidates + 1, 4)]


def calibrate_timed_script(
    script: SongScript,
    audio: AudioProfile,
    device_mode: str = "auto",
    max_shift_sec: float = 12.0,
    max_drift_sec: float = 1.60,
    min_mean_ctc: float = 0.055,
    mms_bundle=None,
) -> tuple[SongScript, bool, dict]:
    """Universally calibrate and phonetically verify ANY timed `SongScript` (YRC / YT CC / LRC).

    Returns `(calibrated_script, verified_ok, stats)`.
    If `mms_bundle` (`(model, dictionary, labels, dev)`) is provided, reuses it with 0 load overhead!
    """
    if not script.is_timed or len(script.lines) < 4 or audio.duration < 10.0:
        return script, True, {"reason": "short_or_untimed"}

    cands = _estimate_fft_shift_candidates(script, audio, max_shift_sec=max_shift_sec)
    if len(script.lines) < 10 or audio.duration < 20.0:
        return script, True, {"reason": "short_skip", "cands": cands}

    import lyrics_worker as lw
    import torch
    import torchaudio.functional as F_ta

    owns_model = mms_bundle is None
    model = None
    try:
        if mms_bundle is not None:
            model, dictionary, _labels, dev = mms_bundle
        else:
            model, dictionary, _labels, dev = lw._load_mms_fa_model(device_mode)
    except Exception:
        return script, True, {"reason": "mms_unavailable"}

    try:
        valid_chars = set(dictionary.keys()) - {"-", "|", "*"}
        star_id = dictionary.get("*", 0)
        is_ja = (script.language == "ja")
        timed_lines = [ln for ln in script.lines if ln.hint_start is not None and ln.hint_end is not None]
        n_l = len(timed_lines)
        if n_l < 8:
            return script, True, {"reason": "few_timed"}

        # 3 temporally separated slices (15%, 48%, 76%) for robust global shift & tempo-drift verification
        fracs = (0.15, 0.48, 0.76) if n_l >= 18 else (0.15, 0.62)
        prep_slices: list[tuple[float, float, list[int], list[tuple[int, float]]]] = []
        for fr in fracs:
            s_idx = max(1, min(n_l - 3, int(n_l * fr)))
            sl = timed_lines[s_idx : min(n_l, s_idx + 4)]
            if len(sl) < 2:
                continue
            tok_ids: list[int] = []
            anchors: list[tuple[int, float]] = []
            for ln in sl:
                pairs = lw._tokenize_and_romanize_line_for_ctc(
                    ln.text, valid_chars, is_ja=is_ja, lang_hint=script.language
                )
                t0 = len(tok_ids)
                for _disp, rom in pairs:
                    ids = [dictionary.get(ch, star_id) for ch in rom if ch in dictionary] or [star_id]
                    tok_ids.extend(ids)
                if len(tok_ids) > t0:
                    anchors.append((t0, float(ln.hint_start)))
            if len(tok_ids) >= 8 and len(anchors) >= 2:
                prep_slices.append((float(sl[0].hint_start), float(sl[-1].hint_end), tok_ids, anchors))

        if not prep_slices:
            return script, True, {"reason": "no_slice_eval"}

        pad_sec = 1.60
        results: list[dict] = []
        for cand_s in cands[:5]:
            sl_scores: list[float] = []
            sl_offsets: list[float] = []
            wall_hits = 0
            for sl_s, sl_e, tok_ids, anchors in prep_slices:
                w_s = max(0.0, sl_s + cand_s - pad_sec)
                w_e = min(audio.duration, sl_e + cand_s + pad_sec)
                if (w_e - w_s) < 2.0 or (w_e - w_s) > 28.0:
                    continue
                pcm = np.ascontiguousarray(audio.audio_16k[int(w_s * 16000) : int(w_e * 16000)], dtype=np.float32)
                if len(pcm) < 16000 or float(np.max(np.abs(pcm))) < 1e-4:
                    continue
                try:
                    wf = torch.from_numpy(pcm).unsqueeze(0).to(dev)
                    with torch.inference_mode():
                        em, _ = model(wf)
                        logp = torch.log_softmax(em, dim=-1)
                    if logp.shape[1] < len(tok_ids) + 4:
                        continue
                    targets = torch.tensor([tok_ids], dtype=torch.int32, device=dev)
                    aln_path, aln_scores = F_ta.forced_align(logp, targets, blank=0)
                    spans = F_ta.merge_tokens(aln_path[0].cpu(), aln_scores[0].exp().cpu())
                    if len(spans) != len(tok_ids):
                        continue
                    sc_m = float(np.mean([float(sp.score) for sp in spans]))
                    sl_scores.append(sc_m)
                    frame_dur = (len(pcm) / 16000.0) / float(logp.shape[1])
                    # Multi-line median onset offset (immune to single leading vowel snapping!)
                    line_offs = [
                        (w_s + float(spans[ti].start) * frame_dur) - (exp_s + cand_s)
                        for ti, exp_s in anchors
                    ]
                    off_med = float(np.median(line_offs))
                    sl_offsets.append(off_med)
                    if abs(off_med) >= (pad_sec - 0.12):
                        wall_hits += 1
                except Exception:
                    continue

            if not sl_scores:
                continue
            mean_sc = float(np.mean(sl_scores))
            min_sc = float(np.min(sl_scores))
            drift_delta = float(max(sl_offsets) - min(sl_offsets)) if len(sl_offsets) >= 2 else 0.0
            med_off = float(np.median(sl_offsets)) if sl_offsets else 0.0
            rank_sc = mean_sc - 0.025 * wall_hits - 0.035 * max(0.0, abs(med_off) - 0.45)
            if len(sl_offsets) >= 2 and drift_delta > max_drift_sec:
                rank_sc -= 0.055
            if abs(cand_s) <= 0.35:
                rank_sc += 0.008  # Gentle zero-shift preference on statistical ties
            results.append({
                "shift": cand_s,
                "mean_ctc": mean_sc,
                "min_ctc": min_sc,
                "drift_delta": drift_delta,
                "med_offset": med_off,
                "offsets": sl_offsets,
                "wall_hits": wall_hits,
                "n_slices": len(sl_scores),
                "rank_sc": rank_sc,
            })

        if not results:
            return script, True, {"reason": "no_eval_results"}

        results.sort(key=lambda r: r["rank_sc"], reverse=True)
        best = results[0]
        chosen = float(best["shift"])
        mean_sc = float(best["mean_ctc"])
        min_sc = float(best["min_ctc"])
        drift_delta = float(best["drift_delta"])
        stats = {
            "reason": "ok",
            "shift": chosen,
            "mean_ctc": round(mean_sc, 4),
            "min_ctc": round(min_sc, 4),
            "drift_delta": round(drift_delta, 3),
            "med_offset": round(float(best["med_offset"]), 3),
            "wall_hits": int(best["wall_hits"]),
            "tested_cands": len(results),
        }

        if mean_sc < min_mean_ctc:
            stats["reason"] = "phonetic_mismatch"
            return script, False, stats
        if best["n_slices"] >= 2 and min_sc < (min_mean_ctc * 0.50):
            stats["reason"] = "half_song_phonetic_mismatch"
            return script, False, stats
        if best["n_slices"] >= 2 and drift_delta > max_drift_sec:
            stats["reason"] = "tempo_drift"
            return script, False, stats
        if best["n_slices"] >= 2 and best["wall_hits"] >= best["n_slices"]:
            stats["reason"] = "shift_wall_clamped"
            return script, False, stats

        if best["wall_hits"] == 0 and drift_delta <= 1.20:
            fine_adj = max(-1.10, min(1.10, float(best["med_offset"])))
            if abs(fine_adj) >= 0.25:
                chosen = round(chosen + fine_adj, 3)
                stats["refined_shift"] = chosen

        if abs(chosen) > 0.30:
            return script.shifted(chosen, audio.duration), True, stats
        return script, True, stats
    finally:
        if owns_model and model is not None:
            del model
            lw._release_torch_vram()
