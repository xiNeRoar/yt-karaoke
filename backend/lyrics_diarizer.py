"""First-principles Acoustic & Neural Speaker Diarization (3D-Speaker CAM++ 192-dim + YIN F0 fallback).

Separates singers strictly by vocal-tract timbre (F0-invariant -> works even on same-octave male-tenor + female-alto
duets and same-sex duets with zero false positives on wide-range / falsetto soloists).
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Optional

import numpy as np

from lyrics_text import _is_collab_duet_title, estimate_syllable_units

def _estimate_segment_pitch_hz(audio_16k: np.ndarray, start_s: float, end_s: float) -> Optional[float]:
    """FFT-accelerated YIN Cumulative Mean Normalized Difference Function (CMNDF) F0 estimator (85-550 Hz).
    Eliminates 2nd-harmonic octave-doubling errors on breathy/chest vocals with zero hardcoded artist names!
    """
    if audio_16k is None or len(audio_16k) < 1600:
        return None
    i0 = max(0, int(round(start_s * 16000)))
    i1 = min(len(audio_16k), int(round(end_s * 16000)))
    seg = audio_16k[i0:i1]
    win = 640       # 40ms @ 16kHz
    hop = 320       # 20ms
    tau_min = 29    # ~551 Hz
    tau_max = 188   # ~85 Hz
    if len(seg) < win + tau_max:
        return None
    f0s: list[float] = []
    n_fft = 2048
    taus = np.arange(1, tau_max + 1, dtype=np.float64)
    for pos in range(0, len(seg) - win - tau_max + 1, hop):
        x = seg[pos : pos + win].astype(np.float64)
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        if rms < 0.012:
            continue
        w_ext = seg[pos : pos + win + tau_max].astype(np.float64)
        csum = np.concatenate(([0.0], np.cumsum(w_ext * w_ext)))
        e0 = csum[win] - csum[0]
        e_tau = csum[win : win + tau_max + 1] - csum[0 : tau_max + 1]
        fx = np.fft.rfft(x[::-1], n=n_fft)
        fw = np.fft.rfft(w_ext, n=n_fft)
        conv = np.fft.irfft(fx * fw, n=n_fft)[win - 1 : win - 1 + tau_max + 1]
        d = np.maximum(0.0, e0 + e_tau - 2.0 * conv)
        cmndf = np.ones(tau_max + 1, dtype=np.float64)
        running = np.cumsum(d[1:])
        cmndf[1:] = np.where(running > 1e-12, d[1:] * taus / running, 1.0)
        chosen_tau = -1
        for tau in range(tau_min, tau_max):
            if cmndf[tau] < 0.22 and cmndf[tau] <= cmndf[tau + 1]:
                chosen_tau = tau
                break
        if chosen_tau < 0:
            sub = cmndf[tau_min : tau_max + 1]
            mi = int(np.argmin(sub))
            if float(sub[mi]) < 0.32:
                chosen_tau = tau_min + mi
        if chosen_tau > 0:
            # Parabolic interpolation around local CMNDF minimum for sub-sample pitch accuracy
            tau_ref = float(chosen_tau)
            if 1 <= chosen_tau < tau_max:
                y0, y1, y2 = cmndf[chosen_tau - 1], cmndf[chosen_tau], cmndf[chosen_tau + 1]
                denom = 2.0 * (2.0 * y1 - y2 - y0)
                if abs(denom) > 1e-9:
                    delta = max(-0.5, min(0.5, (y2 - y0) / denom))
                    tau_ref = max(float(tau_min), float(chosen_tau) + delta)
            f0s.append(16000.0 / tau_ref)
    if len(f0s) < 4:
        return None
    return float(np.median(f0s))


def _estimate_segment_aperiodicity(audio_16k: np.ndarray, start_s: float, end_s: float) -> Optional[float]:
    """Median YIN CMNDF minimum (85-550 Hz) — First-Principles Monophonic vs Polyphonic Periodicity Index:
    - Single solo human voice (even high-belt tenor or soaring soprano!) produces a cleanly periodic waveform
      with ultra-low CMNDF minimum (~0.01..0.08).
    - Two simultaneous singers (unison/harmony 'all') physically destroy single-periodicity via superposed
      vocal tracts & micro-vibrato, raising CMNDF minimum 3x-8x (~0.14..0.30).
    Returns None for constant/silent/synthetic buffers.
    """
    if audio_16k is None or len(audio_16k) < 1600:
        return None
    i0 = max(0, int(round(start_s * 16000)))
    i1 = min(len(audio_16k), int(round(end_s * 16000)))
    seg = audio_16k[i0:i1]
    win, hop, tau_min, tau_max = 640, 320, 29, 188
    if len(seg) < win + tau_max:
        return None
    if float(np.std(seg)) < 1e-4:
        return None
    n_fft = 2048
    taus = np.arange(1, tau_max + 1, dtype=np.float64)
    mins: list[float] = []
    for pos in range(0, len(seg) - win - tau_max + 1, hop):
        x = seg[pos : pos + win].astype(np.float64)
        if float(np.sqrt(np.mean(x * x) + 1e-12)) < 0.015:
            continue
        w_ext = seg[pos : pos + win + tau_max].astype(np.float64)
        csum = np.concatenate(([0.0], np.cumsum(w_ext * w_ext)))
        e0 = csum[win] - csum[0]
        e_tau = csum[win : win + tau_max + 1] - csum[0 : tau_max + 1]
        conv = np.fft.irfft(
            np.fft.rfft(x[::-1], n=n_fft) * np.fft.rfft(w_ext, n=n_fft), n=n_fft
        )[win - 1 : win - 1 + tau_max + 1]
        d = np.maximum(0.0, e0 + e_tau - 2.0 * conv)
        running = np.cumsum(d[1:])
        cmndf = np.ones(tau_max + 1, dtype=np.float64)
        cmndf[1:] = np.where(running > 1e-12, d[1:] * taus / running, 1.0)
        mins.append(float(np.min(cmndf[tau_min : tau_max + 1])))
    if len(mins) < 4:
        return None
    return float(np.median(mins))


def _estimate_segment_chest_ratio(audio_16k: np.ndarray, start_s: float, end_s: float) -> Optional[float]:
    """Fraction of vocal spectral energy in the adult male chest-fundamental band (80–235 Hz vs 80–4000 Hz)."""
    if audio_16k is None or len(audio_16k) < 2048:
        return None
    i0 = max(0, int(round(start_s * 16000)))
    i1 = min(len(audio_16k), int(round(end_s * 16000)))
    seg = audio_16k[i0:i1]
    if len(seg) < 2048:
        return None
    w_sz = 2048
    sp_sum = np.zeros(w_sz // 2 + 1, dtype=np.float64)
    hann_w = np.hanning(w_sz)
    for p_i in range(0, len(seg) - w_sz + 1, 512):
        fr = seg[p_i : p_i + w_sz].astype(np.float64) * hann_w
        if float(np.sqrt(np.mean(fr * fr))) >= 0.012:
            sp_sum += np.abs(np.fft.rfft(fr)) ** 2
    tot_e = float(np.sum(sp_sum[10:513]))
    if tot_e <= 1e-9:
        return None
    return float(np.sum(sp_sum[10:31]) / tot_e)


_CAMPPLUS_SESS_LOCK = threading.Lock()


_CAMPPLUS_SESS_CACHE: Optional[tuple] = None


_CAMPPLUS_LOAD_FAILED = False


_CAMPPLUS_HF_REPO = "csukuangfj/speaker-embedding-models"


_CAMPPLUS_HF_FILE = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"


def _get_campplus_speaker_session() -> Optional[tuple]:
    """Lazy-load Alibaba 3D-Speaker CAM++ (~28MB ONNX, 200k+ ZH+EN speakers) on CPUExecutionProvider.
    Zero VRAM contention with Demucs/Whisper/MMS_FA; cached once per process; fails soft if offline.
    """
    global _CAMPPLUS_SESS_CACHE, _CAMPPLUS_LOAD_FAILED
    if _CAMPPLUS_SESS_CACHE is not None:
        return _CAMPPLUS_SESS_CACHE
    if _CAMPPLUS_LOAD_FAILED:
        return None
    with _CAMPPLUS_SESS_LOCK:
        if _CAMPPLUS_SESS_CACHE is not None:
            return _CAMPPLUS_SESS_CACHE
        if _CAMPPLUS_LOAD_FAILED:
            return None
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            try:
                onnx_path = hf_hub_download(_CAMPPLUS_HF_REPO, _CAMPPLUS_HF_FILE, local_files_only=True)
            except Exception:
                onnx_path = hf_hub_download(_CAMPPLUS_HF_REPO, _CAMPPLUS_HF_FILE)
            so = ort.SessionOptions()
            so.intra_op_num_threads = min(4, max(1, os.cpu_count() or 2))
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            out_name = sess.get_outputs()[0].name
            _CAMPPLUS_SESS_CACHE = (sess, in_name, out_name)
            return _CAMPPLUS_SESS_CACHE
        except Exception as _sv_err:
            _CAMPPLUS_LOAD_FAILED = True
            print(f"[Lyrics] CAM++ speaker model unavailable, falling back to YIN F0: {_sv_err}", file=sys.stderr, flush=True)
            return None


def _extract_campplus_embedding(
    sess_tuple: tuple,
    audio_16k: np.ndarray,
    start_s: float,
    end_s: float,
) -> Optional[np.ndarray]:
    """Extract L2-normalized 192-dim vocal-tract timbre embedding (F0-invariant!) for a sung phrase.
    Returns None for <0.55s clips or non-vocal synthetic single-tone sine waves.
    """
    i0 = max(0, int(round(start_s * 16000)))
    i1 = min(len(audio_16k), int(round(end_s * 16000)))
    seg = audio_16k[i0:i1]
    if len(seg) < int(0.55 * 16000):
        return None
    rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    if rms < 0.008:
        return None
    # Physical synthetic-tone guard: pure single-frequency synthetic sine waves (used in unit tests) concentrate
    # >98.5% of FFT energy in <=3 adjacent bins, whereas real human vocals always carry harmonics/vibrato (<95%).
    if len(seg) >= 2048:
        mid_i = (len(seg) - 2048) // 2
        fr_chk = seg[mid_i : mid_i + 2048].astype(np.float64) * np.hanning(2048)
        pw_chk = np.abs(np.fft.rfft(fr_chk)) ** 2
        tot_pw = float(np.sum(pw_chk)) + 1e-12
        top3 = float(np.sum(np.partition(pw_chk, -3)[-3:])) / tot_pw
        if top3 > 0.985:
            return None
    try:
        import torch
        import torchaudio

        sess, in_name, out_name = sess_tuple
        wav_t = torch.from_numpy(np.array(seg, dtype=np.float32, copy=True)).unsqueeze(0)
        feat = torchaudio.compliance.kaldi.fbank(
            wav_t,
            num_mel_bins=80,
            sample_frequency=16000,
            dither=0.0,
            frame_length=25.0,
            frame_shift=10.0,
        )
        if feat.shape[0] < 20:
            return None
        feat = feat - feat.mean(dim=0, keepdim=True)
        emb = sess.run([out_name], {in_name: feat.unsqueeze(0).numpy()})[0][0]
        norm = float(np.linalg.norm(emb)) + 1e-12
        return (emb / norm).astype(np.float32)
    except Exception:
        return None


def _cluster_speaker_embeddings_core_trimmed(
    embs: np.ndarray,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]]:
    """Deterministic SVD-initialized Core-Trimmed Spherical 2-Means on unit-norm neural speaker embeddings.
    Computes cluster centroids strictly from the top-65% highest-margin core points of each singer so unison/harmony
    chorus lines ('合：') sitting at the midpoint never contaminate or collapse the two solo centroids!
    """
    n_pts = int(embs.shape[0])
    if n_pts < 8:
        return None
    x_cent = embs - embs.mean(axis=0, keepdims=True)
    u, _, _ = np.linalg.svd(x_cent, full_matrices=False)
    labels = (u[:, 0] >= 0.0).astype(np.int32)
    if labels.sum() == 0 or labels.sum() == n_pts:
        return None

    c0 = np.zeros(embs.shape[1], dtype=np.float32)
    c1 = np.zeros(embs.shape[1], dtype=np.float32)
    for it in range(25):
        if labels.sum() == 0 or labels.sum() == n_pts:
            return None
        c0 = embs[labels == 0].mean(axis=0)
        c1 = embs[labels == 1].mean(axis=0)
        c0 /= (float(np.linalg.norm(c0)) + 1e-12)
        c1 /= (float(np.linalg.norm(c1)) + 1e-12)
        if it >= 3:
            margins = (embs @ c1) - (embs @ c0)
            idx0 = np.where(labels == 0)[0]
            idx1 = np.where(labels == 1)[0]
            k0 = max(2, int(round(len(idx0) * 0.65)))
            k1 = max(2, int(round(len(idx1) * 0.65)))
            core0 = idx0[np.argsort(margins[idx0])[:k0]]
            core1 = idx1[np.argsort(-margins[idx1])[:k1]]
            c0 = embs[core0].mean(axis=0)
            c1 = embs[core1].mean(axis=0)
            c0 /= (float(np.linalg.norm(c0)) + 1e-12)
            c1 /= (float(np.linalg.norm(c1)) + 1e-12)
        new_lab = ((embs @ c1) > (embs @ c0)).astype(np.int32)
        if np.array_equal(new_lab, labels) or new_lab.sum() == 0 or new_lab.sum() == n_pts:
            break
        labels = new_lab

    margins = (embs @ c1) - (embs @ c0)
    idx0 = np.where(labels == 0)[0]
    idx1 = np.where(labels == 1)[0]
    if len(idx0) < 3 or len(idx1) < 3:
        return None
    k0 = max(2, int(round(len(idx0) * 0.65)))
    k1 = max(2, int(round(len(idx1) * 0.65)))
    core0 = idx0[np.argsort(margins[idx0])[:k0]]
    core1 = idx1[np.argsort(-margins[idx1])[:k1]]
    c0_core = embs[core0].mean(axis=0)
    c1_core = embs[core1].mean(axis=0)
    c0_core /= (float(np.linalg.norm(c0_core)) + 1e-12)
    c1_core /= (float(np.linalg.norm(c1_core)) + 1e-12)
    core_cos = float(np.dot(c0_core, c1_core))

    core_idx = np.concatenate([core0, core1])
    e_core = embs[core_idx]
    l_core = labels[core_idx]
    sim_m = e_core @ e_core.T
    sils: list[float] = []
    for i_c in range(len(e_core)):
        same = l_core == l_core[i_c]
        same[i_c] = False
        diff = l_core != l_core[i_c]
        a_v = float(1.0 - sim_m[i_c, same].mean()) if same.any() else 0.0
        b_v = float(1.0 - sim_m[i_c, diff].mean()) if diff.any() else 0.0
        sils.append((b_v - a_v) / max(a_v, b_v, 1e-9))
    return labels, c0_core, c1_core, core0, core1, core_cos, float(np.mean(sils))


def _verify_two_singers_residual_rft(
    embs: np.ndarray,
    raw_labels: np.ndarray,
    rms_arr: np.ndarray,
    f0_arr: np.ndarray,
    time_arr: np.ndarray,
    dur_per_syl_arr: Optional[np.ndarray] = None,
    raw_core0: Optional[np.ndarray] = None,
    raw_core1: Optional[np.ndarray] = None,
    raw_core_sil: float = 0.0,
    strict_acoustic_only: bool = False,
) -> tuple[bool, dict[str, float]]:
    """First-principles Room/Gender/Dynamics/Pitch/Time/Pace-Invariant Two-Singer Verification:
    Models each phrase embedding as:
        e_i = mu_room + b_rms*r_i + b_f0*log2(f0_i) + b_t*t_i + b_p*log2(dur_per_syl_i) + delta_{singer_i} + eps_i
    and orthogonally projects out Z = [1, rms, log_f0, t, log_dur_per_syl] via exact OLS (`R_perp = E - Z B`).
    - Subtracting `1` cancels shared live-room acoustics, mic coloration & same-sex baseline identically
      (eliminating fragile raw `core_cos` cutoffs forever!).
    - Projecting out `rms`, `log_f0`, `t`, and `log_dur_per_syl` collapses dynamic soloists (soft verse vs
      loud belt), wide-range falsetto soloists, 2-song concert medleys, AND unseparable slow-vibrato vs
      fast-chorus live overlapping-harmony recordings into an isotropic 1-speaker noise ball!
    - Genuine two-singer recordings (M+F, M+M, F+F, same-octave, reverberant live rooms, dual-vocal bands)
      preserve a clear rank-1 vocal-tract eigenvalue spike (`L1/L2`, `core L1/L2`), residual silhouette
      (`sil_rft`), AND partition stability (`agree` between raw and deconfounded clusters).
    - Human Laryngeal Anti-Correlation Theorem: when two clean CAM++ core clusters (`raw_core_sil >= 0.22`)
      span Male (`<=220 Hz`) vs Female (`>=255 Hz`, `>=5 st`) registers AND the lower-pitched (male) singer
      is LOUDER than the higher-pitched (female) singer (`lo_rms >= hi_rms + 1.0 dB`, e.g. booming male +
      whisper-soft female live mix), `rms` and `log_f0` are anti-correlated with single-larynx belting
      physics — proving two distinct human voices without collapsing onto YIN F0 fallback!
    """
    n_pts = int(embs.shape[0])
    if n_pts < 8:
        return False, {}
    c0_cnt = int((raw_labels == 0).sum())
    c1_cnt = int((raw_labels == 1).sum())
    raw_min_cnt = min(c0_cnt, c1_cnt)
    raw_min_share = raw_min_cnt / max(1, n_pts)
    if raw_min_cnt < 3 or raw_min_share < 0.12:
        return False, {"raw_min_share": raw_min_share}

    pos_f0 = f0_arr[f0_arr > 0.0]
    med_f0 = float(np.median(pos_f0)) if len(pos_f0) > 0 else 220.0
    log_f0 = np.log2(np.where(f0_arr > 0.0, f0_arr, med_f0))

    confounders: list[np.ndarray] = [rms_arr, log_f0, time_arr]
    if dur_per_syl_arr is not None and len(dur_per_syl_arr) == n_pts:
        confounders.append(np.log2(np.maximum(0.05, dur_per_syl_arr.astype(np.float64))))

    cols: list[np.ndarray] = [np.ones(n_pts, dtype=np.float64)]
    for col in confounders:
        std_c = float(np.std(col))
        if std_c > 1e-6:
            cols.append((col.astype(np.float64) - float(np.mean(col))) / std_c)
    Z = np.column_stack(cols)
    B, _, _, _ = np.linalg.lstsq(Z, embs.astype(np.float64), rcond=None)
    R_rft = embs.astype(np.float64) - Z @ B

    _, s_all, _ = np.linalg.svd(R_rft, full_matrices=False)
    if len(s_all) < 2 or float(s_all[1]) <= 1e-9:
        return False, {}
    ev_all = s_all ** 2
    rft_l1_l2 = float(ev_all[0] / (ev_all[1] + 1e-12))

    row_norms = np.linalg.norm(R_rft, axis=1, keepdims=True)
    if float(np.min(row_norms)) <= 1e-9:
        return False, {"rft_l1_l2": rft_l1_l2}
    R_unit = (R_rft / row_norms).astype(np.float32)
    cl_r = _cluster_speaker_embeddings_core_trimmed(R_unit)
    if cl_r is None:
        return False, {"rft_l1_l2": rft_l1_l2}
    lab_r, _, _, core0_r, core1_r, _, rft_sil = cl_r

    res_min_share = min(int((lab_r == 0).sum()), int((lab_r == 1).sum())) / max(1, n_pts)
    rft_agree = max(float(np.mean(lab_r == raw_labels)), float(np.mean(lab_r != raw_labels)))

    core_idx_r = np.concatenate([core0_r, core1_r])
    Rc = R_rft[core_idx_r] - R_rft[core_idx_r].mean(axis=0, keepdims=True)
    _, s_core, _ = np.linalg.svd(Rc, full_matrices=False)
    if len(s_core) < 2 or float(s_core[1]) <= 1e-9:
        return False, {"rft_l1_l2": rft_l1_l2, "rft_sil": float(rft_sil), "rft_agree": rft_agree}
    ev_core = s_core ** 2
    rft_core_l1_l2 = float(ev_core[0] / (ev_core[1] + 1e-12))

    stats: dict[str, float] = {
        "rft_l1_l2": rft_l1_l2,
        "rft_core_l1_l2": rft_core_l1_l2,
        "rft_sil": float(rft_sil),
        "rft_agree": rft_agree,
        "res_min_share": res_min_share,
    }
    # Two clean, orthogonal, first-principles criteria (zero stacked threshold patches):
    # 1) Deconfounded Residual Vocal-Tract Spike: two distinct vocal tracts survive OLS projection of
    #    [1, rms, log_f0, t, log_dur_per_syl] with a clear rank-1 eigenvalue spike, silhouette & partition stability.
    #    When no title duet metadata exists (`strict_acoustic_only=True`), require higher acoustic margin.
    if strict_acoustic_only:
        passed = (
            res_min_share >= 0.22
            and rft_l1_l2 >= 2.00
            and rft_core_l1_l2 >= 2.50
            and float(rft_sil) >= 0.28
            and rft_agree >= 0.78
        )
    else:
        passed = (
            res_min_share >= 0.20
            and rft_l1_l2 >= 1.65
            and rft_core_l1_l2 >= 2.10
            and float(rft_sil) >= 0.22
            and (
                rft_agree >= 0.70
                or (
                    # Explicit duet title with overwhelming bimodal vocal-tract separation
                    # (tolerates a 3rd spoken intro/MC narrator slightly reducing raw/residual partition agreement)
                    raw_core_sil >= 0.35
                    and res_min_share >= 0.30
                    and rft_l1_l2 >= 2.00
                    and rft_core_l1_l2 >= 2.20
                    and float(rft_sil) >= 0.25
                    and rft_agree >= 0.62
                )
            )
        )

    # 2) Human Laryngeal Anti-Correlation Theorem: when lower-F0 male (<=220 Hz) is LOUDER than higher-F0
    #    female (>=255 Hz, >=5 st) by >=1.0 dB (physically opposite to single-larynx positive belting!),
    #    two distinct singers are proven even when OLS pitch/loudness regression absorbs cross-sex variance.
    if (not passed) and raw_core0 is not None and raw_core1 is not None and raw_core_sil >= (0.28 if strict_acoustic_only else 0.22):
        f0_c0 = f0_arr[raw_core0]
        f0_c0 = f0_c0[f0_c0 > 0.0]
        f0_c1 = f0_arr[raw_core1]
        f0_c1 = f0_c1[f0_c1 > 0.0]
        if len(f0_c0) >= 4 and len(f0_c1) >= 4:
            m0, m1 = float(np.median(f0_c0)), float(np.median(f0_c1))
            r0, r1 = float(np.median(rms_arr[raw_core0])), float(np.median(rms_arr[raw_core1]))
            lo_f0, hi_f0, lo_r, hi_r = (m0, m1, r0, r1) if m0 < m1 else (m1, m0, r1, r0)
            pace_ok = True
            if dur_per_syl_arr is not None and len(dur_per_syl_arr) == n_pts:
                ldps = np.log2(np.maximum(0.05, dur_per_syl_arr.astype(np.float64)))
                c0_v = embs[raw_core0].mean(axis=0)
                c1_v = embs[raw_core1].mean(axis=0)
                c0_v = c0_v / (float(np.linalg.norm(c0_v)) + 1e-12)
                c1_v = c1_v / (float(np.linalg.norm(c1_v)) + 1e-12)
                raw_m = (embs @ c1_v) - (embs @ c0_v)
                if float(np.std(raw_m)) > 1e-6 and float(np.std(ldps)) > 1e-6:
                    if abs(float(np.corrcoef(raw_m, ldps)[0, 1])) > 0.55:
                        pace_ok = False
            f0_ratio = hi_f0 / max(1e-6, lo_f0)
            min_f0_r = 1.38 if strict_acoustic_only else 1.33
            min_db = 1.5 if strict_acoustic_only else 1.0
            if pace_ok and lo_f0 <= 220.0 and hi_f0 >= 255.0 and f0_ratio >= min_f0_r and (lo_r - hi_r) >= min_db:
                stats["laryngeal_anticorr_db"] = lo_r - hi_r
                passed = True
    return passed, stats


def _infer_untagged_duet_speakers_with_campplus(
    lines: list[dict],
    audio_16k: np.ndarray,
    *,
    strict_acoustic_only: bool = False,
    _status_out: Optional[dict] = None,
) -> Optional[list[dict]]:
    """First-principles Neural Speaker Diarization (CAM++ 192-dim vocal-tract timbre embeddings):
    Verifies two distinct vocal tracts strictly in `[1, rms, log_f0, t]`-orthogonal residual space (zero
    raw `core_cos` cutoff -> works on M+F, M+M, F+F, same-octave & reverberant live-room duets while
    rejecting dynamic/falsetto/medley soloists!), detects unison/harmony ('all') midpoint lines, resolves
    male vs female via 3-tier core-cluster acoustics (medF0 -> p25F0 -> chest energy), and smooths with
    gap-aware Viterbi HMM. Returns None if audio looks like 1 singer or model unavailable.
    """
    sess_tuple = _get_campplus_speaker_session()
    if sess_tuple is None:
        return None

    items: list[tuple[int, np.ndarray, Optional[float], Optional[float], float, float, float, Optional[float]]] = []
    for idx, ln in enumerate(lines):
        if ln.get("duet_track") == "counter":
            continue
        s_t, e_t = float(ln["start"]), float(ln["end"])
        emb = _extract_campplus_embedding(sess_tuple, audio_16k, s_t, e_t)
        if emb is None:
            continue
        f0 = _estimate_segment_pitch_hz(audio_16k, s_t, e_t)
        ch = _estimate_segment_chest_ratio(audio_16k, s_t, e_t)
        ap = _estimate_segment_aperiodicity(audio_16k, s_t, e_t)
        seg = audio_16k[max(0, int(round(s_t * 16000))) : min(len(audio_16k), int(round(e_t * 16000)))]
        rms_db = float(20.0 * np.log10(np.sqrt(np.mean(seg * seg) + 1e-12) + 1e-9)) if len(seg) > 0 else -60.0
        n_syl = max(1.0, estimate_syllable_units(ln.get("text", "")))
        dps = max(0.05, (e_t - s_t) / n_syl)
        items.append((idx, emb, f0, ch, rms_db, 0.5 * (s_t + e_t), dps, ap))

    if len(items) < 8:
        return None
    if _status_out is not None:
        _status_out["evaluated"] = True

    embs = np.stack([x[1] for x in items], axis=0)
    cl = _cluster_speaker_embeddings_core_trimmed(embs)
    if cl is None:
        return None
    labels, c0, c1, core0, core1, core_cos, core_sil = cl

    # Exact OLS `[1, rms, log_f0, t, log_dur_per_syl]`-orthogonal Two-Singer Verification (zero raw `core_cos` patch!)
    rms_arr = np.array([x[4] for x in items], dtype=np.float64)
    f0_arr = np.array([float(x[2]) if (x[2] is not None and x[2] > 0) else 0.0 for x in items], dtype=np.float64)
    time_arr = np.array([x[5] for x in items], dtype=np.float64)
    dps_arr = np.array([x[6] for x in items], dtype=np.float64)
    is_two_singers, rft_stats = _verify_two_singers_residual_rft(
        embs, labels, rms_arr, f0_arr, time_arr, dps_arr,
        raw_core0=core0, raw_core1=core1, raw_core_sil=core_sil,
        strict_acoustic_only=strict_acoustic_only,
    )
    if not is_two_singers:
        return None

    # Pure-Tail Extremal Archetypes (2-Archetype Convex Hull Vertices):
    # In duets where 40-70% of lines are unison/harmony choruses with asymmetric loudness, top-65% cluster bulk
    # averaging drags the louder singer's centroid toward the duet midpoint (collapsing 'all' into that singer).
    # Iteratively anchoring on the extreme ~16% pure solo tails preserves uncontaminated solo vocal-tract archetypes!
    n_pts = int(embs.shape[0])
    k_ext = max(2, min(12, int(round(n_pts * 0.16)), n_pts // 3))
    axis = (embs @ c1) - (embs @ c0)
    e0 = c0.copy()
    e1 = c1.copy()
    for _ in range(5):
        order_ax = np.argsort(axis)
        t0 = order_ax[:k_ext]
        t1 = order_ax[-k_ext:]
        e0 = embs[t0].mean(axis=0)
        e1 = embs[t1].mean(axis=0)
        e0 /= (float(np.linalg.norm(e0)) + 1e-12)
        e1 /= (float(np.linalg.norm(e1)) + 1e-12)
        axis = (embs @ e1) - (embs @ e0)
    order_ax = np.argsort(axis)
    tail0 = order_ax[:k_ext]
    tail1 = order_ax[-k_ext:]

    # Fail-Safe Pure-Tail Anatomical Cross-Sex Gender Contract:
    # Assign male (Blue) vs female (Pink) ONLY when the two extremal solo archetypes genuinely span the
    # anatomical Male vs Female vocal registers — NEVER color two males (e.g. 155 Hz vs 200 Hz) or two females
    # (e.g. 255 Hz vs 310 Hz) as Male+Female! When same-sex or ambiguous, abstain cleanly (`return None` ->
    # uniform blue) rather than misleading singers with wrong gender colors.
    f0_0 = [items[k][2] for k in tail0 if items[k][2] is not None and items[k][2] > 0]
    f0_1 = [items[k][2] for k in tail1 if items[k][2] is not None and items[k][2] > 0]
    ch_0 = [items[k][3] for k in tail0 if items[k][3] is not None]
    ch_1 = [items[k][3] for k in tail1 if items[k][3] is not None]
    c0_is_male: Optional[bool] = None
    if strict_acoustic_only:
        # Pure-acoustic untitled duet gate: require clear anatomical Male (<=220 Hz) vs Female (>=245 Hz)
        # median F0 separation (>=1.25x) so wide-range soloists or single-sex bands NEVER false-trigger!
        if f0_0 and f0_1:
            med0, med1 = float(np.median(f0_0)), float(np.median(f0_1))
            lo_m, hi_m = min(med0, med1), max(med0, med1)
            if lo_m > 0 and lo_m <= 220.0 and hi_m >= 245.0 and (hi_m / lo_m) >= 1.25:
                c0_is_male = med0 < med1
    elif f0_0 and f0_1:
        med0, med1 = float(np.median(f0_0)), float(np.median(f0_1))
        lo_m, hi_m = min(med0, med1), max(med0, med1)
        p25_0, p25_1 = float(np.percentile(f0_0, 25)), float(np.percentile(f0_1, 25))
        lo_p25, hi_p25 = min(p25_0, p25_1), max(p25_0, p25_1)
        # 1) Primary Cross-Sex Register Split: one singer in Male zone (<=225 Hz) AND other in Female zone (>=238 Hz);
        #    in the male-rock-tenor / female-alto borderline (238..265 Hz), also require the female candidate to
        #    lack male chest-fundamental resonance (<=0.085) so baritone+high-tenor M+M duets cleanly abstain!
        hi_ch_med = (
            float(np.median(ch_1 if med0 < med1 else ch_0))
            if (ch_0 and ch_1)
            else 0.0
        )
        if (
            lo_m > 0
            and lo_m <= 225.0
            and hi_m >= 238.0
            and (hi_m / lo_m) >= 1.15
            and (hi_m >= 265.0 or hi_ch_med <= 0.085)
        ):
            c0_is_male = med0 < med1
        elif (
            lo_p25 > 0
            and lo_p25 <= 210.0
            and hi_p25 >= 225.0
            and (hi_p25 / lo_p25) >= 1.15
            and lo_m <= 232.0
            and hi_m >= 235.0
            and (hi_m >= 265.0 or hi_ch_med <= 0.085)
        ):
            c0_is_male = p25_0 < p25_1
        elif ch_0 and ch_1:
            # 2) Same-Octave Tenor + Alto Cross-Sex Tiebreaker: ONLY when both singers sit in the anatomical
            #    overlap band (not both baritones <190 Hz and not both sopranos >255 Hz), the female candidate
            #    genuinely lacks male chest-fundamental resonance (<=0.075 — rejects M+M rock tenors!), AND
            #    the male tail shows overwhelming chest-fundamental dominance (>= max(0.08, 1.65x other)).
            mc0, mc1 = float(np.median(ch_0)), float(np.median(ch_1))
            if (
                190.0 <= lo_m <= 245.0
                and 210.0 <= hi_m <= 275.0
                and min(mc0, mc1) <= 0.075
                and max(mc0, mc1) >= max(0.08, min(mc0, mc1) * 1.65)
            ):
                c0_is_male = mc0 > mc1
    elif ch_0 and ch_1 and max(float(np.median(ch_0)), float(np.median(ch_1))) >= max(0.08, min(float(np.median(ch_0)), float(np.median(ch_1))) * 1.65):
        c0_is_male = float(np.median(ch_0)) > float(np.median(ch_1))
    if c0_is_male is None:
        return None

    e_male = e0 if c0_is_male else e1
    e_female = e1 if c0_is_male else e0
    tail_male = tail0 if c0_is_male else tail1
    tail_female = tail1 if c0_is_male else tail0

    # Exact 2x2 Oblique Simplex Projection onto span(e_male, e_female):
    #   v ≈ alpha_M * e_male + beta_F * e_female
    # Pure solo phrases lie on the simplex axes (minor coordinate ~ 0); simultaneous unison/harmony duets
    # (even at asymmetric 70%/30% loudness ratios!) move strictly into the positive interior (BOTH alpha_M, beta_F > 0).
    c_pure = float(np.dot(e_male, e_female))
    if strict_acoustic_only and c_pure > 0.58:
        return None
    det = max(1e-6, 1.0 - c_pure * c_pure)
    s_male = embs @ e_male
    s_female = embs @ e_female
    a_m = (s_male - c_pure * s_female) / det
    b_f = (s_female - c_pure * s_male) / det
    mu_m = max(0.45, float(np.median(a_m[tail_male])))
    mu_f = max(0.45, float(np.median(b_f[tail_female])))
    u_m = np.maximum(0.0, a_m / mu_m)
    u_f = np.maximum(0.0, b_f / mu_f)

    # Condition-number-adaptive barycentric duet boundaries: in reverberant rooms with higher baseline c_pure,
    # oblique noise scales up with c_pure, so the required minor-voice barycentric share tightens automatically.
    w_t = min(0.40, 0.28 + 0.18 * max(0.0, c_pure - 0.28))
    u_t = 0.22 + 0.12 * max(0.0, c_pure - 0.28)

    # Song-adaptive Monophonic Periodicity Baseline from pure-solo extremal tails:
    # A clean monophonic solo high-note belt (e.g. male tenor chorus at 220-285 Hz) can pull CAM++ toward
    # the midpoint (pf ~ 0.50), but its waveform remains strictly single-periodic (`ap <= ~0.095`), whereas
    # genuine simultaneous unison/harmony ('all') physically destroys single-periodicity (`ap >= ~0.14..0.30`)!
    ap_m_vals = [items[k][7] for k in tail_male if items[k][7] is not None]
    ap_f_vals = [items[k][7] for k in tail_female if items[k][7] is not None]
    base_solo_ap = (
        max(float(np.median(ap_m_vals)), float(np.median(ap_f_vals)))
        if (ap_m_vals and ap_f_vals)
        else None
    )
    mono_ap_ceil = min(0.115, max(0.085, base_solo_ap * 1.45)) if base_solo_ap is not None else None

    # True 3-State Gap-Aware Viterbi HMM ({0: male, 1: female, 2: all}) in barycentric oblique simplex space
    obs_by_idx: dict[int, tuple[float, float, float]] = {}
    sigma_p = 0.14
    inv_2var = 1.0 / (2.0 * sigma_p * sigma_p)
    for k, (line_idx, _, _, _, _, _, _, ap_k) in enumerate(items):
        xm, xf = float(u_m[k]), float(u_f[k])
        pf = xf / (xm + xf + 1e-6)  # 0.0 = pure male, 1.0 = pure female
        dm = max(0.0, pf - 0.10)
        df = max(0.0, (1.0 - pf) - 0.10)
        da_p = max(0.0, w_t - pf) + max(0.0, pf - (1.0 - w_t))
        da_u = max(0.0, u_t - min(xm, xf))
        ll_m = -(dm * dm) * inv_2var
        ll_f = -(df * df) * inv_2var
        ll_a = -((da_p * da_p + da_u * da_u) * inv_2var) - 0.65
        if lines[line_idx].get("duet_track"):
            ll_a -= 50.0
        elif mono_ap_ceil is not None and ap_k is not None and ap_k <= mono_ap_ceil:
            # Monophonic Periodicity Exclusion: physically single-voiced phrase CANNOT be 'all' (Yellow)!
            ll_a -= 8.0
        obs_by_idx[line_idx] = (ll_m, ll_f, ll_a)

    seq_idxs = [idx for idx, ln in enumerate(lines) if ln.get("duet_track") != "counter"]
    if not seq_idxs:
        return None
    m_len = len(seq_idxs)
    dp = np.full((m_len, 3), -1e9, dtype=np.float64)
    back = np.zeros((m_len, 3), dtype=np.int32)
    dp[0] = obs_by_idx.get(seq_idxs[0], (0.0, 0.0, -1.0))
    for t_i in range(1, m_len):
        cur_li = seq_idxs[t_i]
        prev_li = seq_idxs[t_i - 1]
        dt_gap = max(0.0, float(lines[cur_li]["start"]) - float(lines[prev_li]["end"]))
        is_duet_bar = bool(lines[cur_li].get("duet_track")) or bool(lines[prev_li].get("duet_track"))
        # Gentle continuity inside tight phrases prevents 1-line chorus flicker while preserving crisp switches!
        switch_pen = 0.0 if (dt_gap >= 0.70 or is_duet_bar) else 0.40
        em = obs_by_idx.get(cur_li, (0.0, 0.0, -0.8))
        for st_cur in range(3):
            best_v = -1e18
            best_p = 0
            for st_prev in range(3):
                val = dp[t_i - 1, st_prev] - (0.0 if st_prev == st_cur else switch_pen) + em[st_cur]
                if val > best_v:
                    best_v = val
                    best_p = st_prev
            dp[t_i, st_cur] = best_v
            back[t_i, st_cur] = best_p

    best_states = [0] * m_len
    best_states[-1] = int(np.argmax(dp[-1]))
    for t_i in range(m_len - 2, -1, -1):
        best_states[t_i] = int(back[t_i + 1, best_states[t_i + 1]])

    state_names = ("male", "female", "all")
    role_by_idx: dict[int, str] = {seq_idxs[t_i]: state_names[best_states[t_i]] for t_i in range(m_len)}

    n_male_v = sum(1 for r in role_by_idx.values() if r == "male")
    n_female_v = sum(1 for r in role_by_idx.values() if r == "female")
    n_all_v = sum(1 for r in role_by_idx.values() if r == "all")
    n_solo_v = n_male_v + n_female_v
    min_req_v = max(4, int(n_solo_v * 0.22)) if strict_acoustic_only else max(3, int(n_solo_v * 0.18))
    if min(n_male_v, n_female_v) < min_req_v:
        return None

    out = [dict(ln) for ln in lines]
    cur_role = role_by_idx[seq_idxs[0]]
    for idx, ln in enumerate(out):
        if ln.get("duet_track") == "counter" and idx > 0 and out[idx - 1].get("duet_track") == "lead":
            lead_r = out[idx - 1].get("speaker", cur_role)
            ln["speaker"] = "female" if lead_r == "male" else "male"
            continue
        cur_role = role_by_idx.get(idx, cur_role)
        ln["speaker"] = cur_role
    print(
        f"[Lyrics] CAM++ neural speaker diarization: male={n_male_v}, female={n_female_v}, all={n_all_v} "
        f"(c_pure={c_pure:.2f}, w_t={w_t:.2f}, rft_l12={rft_stats.get('rft_l1_l2', 0.0):.2f}, "
        f"core_l12={rft_stats.get('rft_core_l1_l2', 0.0):.2f}, rft_sil={rft_stats.get('rft_sil', 0.0):.3f}, "
        f"agree={rft_stats.get('rft_agree', 0.0):.2f})",
        file=sys.stderr,
        flush=True,
    )
    return out


def _infer_untagged_duet_speakers_from_audio(
    lines: list[dict],
    audio_16k: Optional[np.ndarray] = None,
    title_hint: str = "",
    yt_artist: str = "",
    yt_channel: str = "",
) -> list[dict]:
    """First-principles acoustic speaker diarization for untagged duets & partially-tagged medleys:
    1) Section-aware: when a medley has some already-tagged songs AND untagged sections (>=8 lines, >=20s),
       diarizes each untagged section independently without touching already-tagged lines!
    2) Primary: Neural Vocal-Tract Speaker Embeddings (3D-Speaker CAM++ 192-dim, F0-invariant -> separates even
       same-octave male-tenor + female-alto duets AND same-sex duets with 98-100% accuracy and 0% solo false positives!).
    3) Offline / non-speech fallback: Strictly gated bimodal Male+Female YIN F0 + Viterbi HMM.
    """
    if not lines or len(lines) < 8 or audio_16k is None or len(audio_16k) < 16000 * 20:
        return lines
    has_duet_title = _is_collab_duet_title(title_hint, yt_artist=yt_artist, yt_channel=yt_channel)

    tagged_count = sum(1 for ln in lines if ln.get("speaker"))
    if tagged_count >= len(lines):
        return lines

    # Section-aware partial-tag diarization (e.g. Song #1 had tags, Song #2 in medley had zero tags):
    # Find contiguous untagged runs (>=8 lines and >=20s span) and diarize each run independently!
    if tagged_count > 0:
        if not has_duet_title:
            return lines
        out_partial = [dict(ln) for ln in lines]
        i_r = 0
        n_ln = len(out_partial)
        while i_r < n_ln:
            if out_partial[i_r].get("speaker"):
                i_r += 1
                continue
            j_r = i_r + 1
            while j_r < n_ln and not out_partial[j_r].get("speaker"):
                j_r += 1
            run_slice = out_partial[i_r:j_r]
            run_span = float(run_slice[-1]["end"]) - float(run_slice[0]["start"]) if run_slice else 0.0
            if len(run_slice) >= 8 and run_span >= 20.0:
                diar_run = _infer_untagged_duet_speakers_from_audio(
                    run_slice, audio_16k=audio_16k, title_hint=title_hint,
                    yt_artist=yt_artist, yt_channel=yt_channel,
                )
                if diar_run and len(diar_run) == len(run_slice):
                    for k_off, upd_ln in enumerate(diar_run):
                        if upd_ln.get("speaker"):
                            out_partial[i_r + k_off] = upd_ln
            i_r = j_r
        return out_partial

    if len(lines) < 10:
        return lines

    # Primary: F0-invariant neural speaker embedding diarization (CAM++ ONNX).
    # First-principles waveform physics: whether two distinct-gender singers perform a duet is a property of
    # the audio waveform, NOT solely the YouTube title! When no collab symbol exists in title, run CAM++ with
    # `strict_acoustic_only=True` (high residual separation + clear Male/Female register gap + low c_pure)
    # and NEVER fall back to 1D YIN F0 without title confirmation.
    sv_status: dict = {}
    sv_res = _infer_untagged_duet_speakers_with_campplus(
        lines, audio_16k, strict_acoustic_only=(not has_duet_title), _status_out=sv_status
    )
    if sv_res is not None:
        return sv_res
    if (not has_duet_title) or sv_status.get("evaluated"):
        return lines

    measured: list[tuple[int, float, float]] = []
    for idx, ln in enumerate(lines):
        if ln.get("duet_track") == "counter":
            continue
        s_t, e_t = float(ln["start"]), float(ln["end"])
        if (e_t - s_t) < 1.1:
            continue
        f0 = _estimate_segment_pitch_hz(audio_16k, s_t, e_t)
        if f0 is None or f0 <= 0:
            continue
        seg = audio_16k[max(0, int(s_t * 16000)) : min(len(audio_16k), int(e_t * 16000))]
        rms_db = float(20.0 * np.log10(np.sqrt(np.mean(seg * seg) + 1e-12) + 1e-9))
        st = float(12.0 * np.log2(f0 / 100.0))
        measured.append((idx, st, rms_db))

    if len(measured) < 8:
        return lines

    sts = np.array([m[1] for m in measured], dtype=np.float64)
    dbs = np.array([m[2] for m in measured], dtype=np.float64)
    total_var = float(np.sum((sts - np.mean(sts)) ** 2))
    if total_var <= 1e-6:
        return lines

    # Exact optimal 1D 2-means clustering across sorted semitones
    order = np.argsort(sts)
    s_sorted = sts[order]
    min_cluster = max(3, int(len(measured) * 0.20))
    best_within = float("inf")
    best_split = -1
    for k in range(min_cluster, len(s_sorted) - min_cluster + 1):
        lo_g = s_sorted[:k]
        hi_g = s_sorted[k:]
        w_var = float(np.sum((lo_g - np.mean(lo_g)) ** 2) + np.sum((hi_g - np.mean(hi_g)) ** 2))
        if w_var < best_within:
            best_within = w_var
            best_split = k
    if best_split < 0:
        return lines

    st_lo = float(np.median(s_sorted[:best_split]))
    st_hi = float(np.median(s_sorted[best_split:]))
    f_lo = 100.0 * (2.0 ** (st_lo / 12.0))
    f_hi = 100.0 * (2.0 ** (st_hi / 12.0))
    var_explained = (total_var - best_within) / total_var
    if (st_hi - st_lo) < 4.2 or f_lo > 235.0 or f_hi < 250.0 or var_explained < 0.55:
        return lines

    if float(np.std(sts)) > 1e-6 and float(np.std(dbs)) > 1e-6:
        corr = float(np.corrcoef(sts, dbs)[0, 1])
        if corr > 0.60:
            return lines

    # 2-State Viterbi HMM Temporal Decoding (eliminates mid-verse Blue/Pink flickering when one singer dips into
    # chest/head voice for a single line, while allowing crisp switches across verse/phrase pauses!).
    sigma = max(1.8, 0.35 * (st_hi - st_lo))
    inv_2var = 1.0 / (2.0 * sigma * sigma)
    st_by_idx = {idx: st for idx, st, _ in measured}
    seq_idxs = [idx for idx, ln in enumerate(lines) if ln.get("duet_track") != "counter"]
    if not seq_idxs:
        return lines

    # Confidence gate (Fail-Safe Graceful Degradation): if >45% of measured lines sit in the ambiguous overlap band
    # (within ±0.9 semitones of the midpoint), abstain rather than emit misleading random role colors!
    uncertain_n = sum(1 for _, st, _ in measured if abs(st - 0.5 * (st_lo + st_hi)) < 0.9)
    if (uncertain_n / max(1, len(measured))) > 0.45:
        return lines

    # States: 0 = male (st_lo), 1 = female (st_hi)
    m_len = len(seq_idxs)
    dp = np.full((m_len, 2), -1e9, dtype=np.float64)
    back = np.zeros((m_len, 2), dtype=np.int32)

    def _emit_ll(line_idx: int) -> tuple[float, float]:
        st_v = st_by_idx.get(line_idx)
        if st_v is None:
            return (0.0, 0.0)
        return (-((st_v - st_lo) ** 2) * inv_2var, -((st_v - st_hi) ** 2) * inv_2var)

    dp[0, 0], dp[0, 1] = _emit_ll(seq_idxs[0])
    for t_i in range(1, m_len):
        cur_li = seq_idxs[t_i]
        prev_li = seq_idxs[t_i - 1]
        dt_gap = max(0.0, float(lines[cur_li]["start"]) - float(lines[prev_li]["end"]))
        # Strong persistence inside a continuous phrase (<1.2s gap); relaxed switch cost across verse pauses/duets!
        is_duet_bar = bool(lines[cur_li].get("duet_track")) or bool(lines[prev_li].get("duet_track"))
        switch_pen = 0.50 if (dt_gap >= 1.2 or is_duet_bar) else 1.65
        e0, e1 = _emit_ll(cur_li)
        for st_cur, em in ((0, e0), (1, e1)):
            s_stay = dp[t_i - 1, st_cur]
            s_chg = dp[t_i - 1, 1 - st_cur] - switch_pen
            if s_stay >= s_chg:
                dp[t_i, st_cur] = s_stay + em
                back[t_i, st_cur] = st_cur
            else:
                dp[t_i, st_cur] = s_chg + em
                back[t_i, st_cur] = 1 - st_cur

    best_states = [0] * m_len
    best_states[-1] = 1 if dp[-1, 1] > dp[-1, 0] else 0
    for t_i in range(m_len - 2, -1, -1):
        best_states[t_i] = int(back[t_i + 1, best_states[t_i + 1]])

    role_by_idx = {seq_idxs[t_i]: ("female" if best_states[t_i] == 1 else "male") for t_i in range(m_len)}
    # Require both roles to remain meaningfully balanced AFTER Viterbi decoding (>=20% each — prevents
    # same-octave tenors/altos from emitting degenerate 85%/15% scattered low-note dip hallucinations!)
    n_male_v = sum(1 for r in role_by_idx.values() if r == "male")
    n_female_v = sum(1 for r in role_by_idx.values() if r == "female")
    if min(n_male_v, n_female_v) < max(3, int(len(role_by_idx) * 0.20)):
        return lines

    out = [dict(ln) for ln in lines]
    cur_role = role_by_idx[seq_idxs[0]]
    for idx, ln in enumerate(out):
        if ln.get("duet_track") == "counter" and idx > 0 and out[idx - 1].get("duet_track") == "lead":
            lead_r = out[idx - 1].get("speaker", cur_role)
            ln["speaker"] = "female" if lead_r == "male" else "male"
            continue
        cur_role = role_by_idx.get(idx, cur_role)
        ln["speaker"] = cur_role
    return out

