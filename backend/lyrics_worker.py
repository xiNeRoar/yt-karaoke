"""Isolated 3-layer hybrid KTV lyrics engine with Forced Alignment (0% typos on Live/Covers!).

Priority:
1. YouTube human-authored subtitles (yue-HK / zh-HK / zh-TW / en / ja / ko) — instant (~1s),
   unless --force-ai 1 is passed.
2. Multi-source Official Lyrics lookup (LRCLIB + NetEase Cloud Music with CJK title extraction
   so live covers always find the original song's 100% real lyrics!).
   - If studio track (not live/cover) and LRCLIB duration matches within +/-2s: instant LRC (~0.5s).
3. Forced Alignment via stable-ts (reusing faster-whisper large-v3-turbo on BS-RoFormer vocals.mp3):
   - Aligns the 100% REAL official lyric characters directly to the singer's voice in THIS video!
   - Clamps start times using real RMS vocal onset detection so lyrics NEVER pop up during 0:00 silence!
   - If no official lyrics exist anywhere online: free-transcribes with strict RMS silence gate +
     anti-hallucination filter + OpenCC s2hk HK Traditional Chinese.
"""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
import gc
import html
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Optional

import httpx
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "whisper"
TEMP_DIR = BASE_DIR / "tmp"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def ensure_ffmpeg_in_path() -> None:
    """Ensure winget/local ffmpeg is on PATH for stable-ts / librosa audio loading."""
    if shutil.which("ffmpeg"):
        return
    for root in (
        Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages",
        Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links",
        Path("C:/ffmpeg/bin"),
    ):
        if not root.exists():
            continue
        for match in root.rglob("ffmpeg.exe"):
            d = str(match.parent)
            if d not in os.environ.get("PATH", ""):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            return


def add_nvidia_dll_dirs() -> None:
    """Expose PyTorch's bundled CUDA/cuBLAS/cuDNN DLLs so CTranslate2 (faster-whisper) uses RTX GPU on Windows."""
    venv_site = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages"
    dll_dirs = []
    torch_lib = venv_site / "torch" / "lib"
    if torch_lib.is_dir():
        dll_dirs.append(torch_lib)
    nvidia_root = venv_site / "nvidia"
    if nvidia_root.exists():
        for bin_dir in nvidia_root.glob("*/bin"):
            if bin_dir.is_dir():
                dll_dirs.append(bin_dir)
    for d in dll_dirs:
        s = str(d)
        if s not in os.environ.get("PATH", ""):
            os.environ["PATH"] = s + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(s)
            except Exception:
                pass


def query_free_vram_mb() -> float:
    # Structural invariant: respect CUDA_VISIBLE_DEVICES=-1 / CPU-forced subprocesses (nvidia-smi ignores it!)
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip().lower()
    if cvd in ("-1", "none", "null"):
        return 0.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
            creationflags=CREATE_NO_WINDOW,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return 0.0


def _is_cuda_runtime_error(exc: Exception) -> bool:
    msg = str(exc or "").lower()
    return any(k in msg for k in ("out of memory", "cuda", "cublas", "cudnn", "device-side assert"))


def _whisper_align_lang(lang: str) -> str:
    """Normalize Cantonese 'yue' -> 'zh' for Whisper/stable-ts so split_words_by_space stays False."""
    return "zh" if lang == "yue" else lang


def _release_torch_vram() -> None:
    """Reclaim Python + PyTorch CUDA VRAM cleanly between Stage 1 (Whisper) and Stage 2 (Qwen3)."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _unload_whisper_model(model_obj) -> None:
    """Explicitly unload CTranslate2 Whisper weights before releasing Python/PyTorch VRAM."""
    if model_obj is None:
        return
    try:
        inner = getattr(model_obj, "model", model_obj)
        if hasattr(inner, "unload_model"):
            inner.unload_model()
    except Exception:
        pass
    del model_obj
    _release_torch_vram()


_IN_QWEN3_SUBPROC = False
_QWEN3_ISOLATE_TLS = threading.local()


def _should_isolate_qwen3() -> bool:
    """Isolate PyTorch/Transformers Qwen3 stages in a clean child process whenever CTranslate2
    (which force-loads duplicate libiomp5md.dll/cudnn64_9.dll & its own CUDA pool) is loaded in-process,
    or when optional Post-CTC arbitration enforces crash-containment (`_QWEN3_ISOLATE_TLS.force`).
    """
    if _IN_QWEN3_SUBPROC:
        return False
    return bool(
        getattr(_QWEN3_ISOLATE_TLS, "force", False)
        or ("ctranslate2" in sys.modules)
        or os.environ.get("KARAOKE_QWEN3_SUBPROC") == "1"
    )


def _resolve_hf_model_source(repo_id: str) -> tuple[str, bool]:
    """Resolve a HuggingFace repo to its local snapshot directory if cached (0 network roundtrips),
    falling back to `(repo_id, False)` only when not yet downloaded.
    """
    try:
        from huggingface_hub import snapshot_download
        local_dir = snapshot_download(repo_id, local_files_only=True)
        if local_dir and Path(local_dir).is_dir():
            return str(local_dir), True
    except Exception:
        pass
    return repo_id, False


def _load_hf_cuda_model_and_processor(repo_id: str, dtype):
    """Load HF AutoModel + AutoProcessor offline-first cleanly onto cuda:0.

    Avoids `device_map='cuda:0'` (`caching_allocator_warmup` + `safetensors` direct-to-CUDA mmap) and avoids
    `AutoProcessor.from_pretrained` querying huggingface.co on cached snapshots — preventing Windows
    `0xC0000005` access violations and redundant network latency.
    """
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "8")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "25")
    from transformers import AutoModel, AutoProcessor

    def _from_src(src_path: str, local_only: bool):
        m = AutoModel.from_pretrained(
            src_path,
            dtype=dtype,
            low_cpu_mem_usage=True,
            local_files_only=local_only,
        )
        try:
            m = m.to("cuda:0")
        except Exception:
            del m
            _release_torch_vram()
            raise
        proc = AutoProcessor.from_pretrained(
            src_path,
            fix_mistral_regex=True,
            local_files_only=local_only,
        )
        return m, proc

    src_path, is_local = _resolve_hf_model_source(repo_id)
    try:
        return _from_src(src_path, is_local)
    except Exception as exc:
        if _is_cuda_runtime_error(exc) or not is_local:
            raise
        return _from_src(repo_id, False)


def _load_qwen3_asr_model(repo_id: str, dtype, batch_size: int, max_new_tokens: int):
    """Load Qwen3ASRModel safely onto cuda:0 via `_load_hf_cuda_model_and_processor`."""
    from qwen_asr import Qwen3ASRModel

    m, proc = _load_hf_cuda_model_and_processor(repo_id, dtype)
    return Qwen3ASRModel(
        backend="transformers",
        model=m,
        processor=proc,
        max_inference_batch_size=batch_size,
        max_new_tokens=max_new_tokens,
    )


def _load_qwen3_forced_aligner_model(dtype, repo_id: str = "Qwen/Qwen3-ForcedAligner-0.6B"):
    """Load Qwen3ForcedAligner safely onto cuda:0 via `_load_hf_cuda_model_and_processor`."""
    from qwen_asr import Qwen3ForcedAligner
    from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForceAlignProcessor

    m, proc = _load_hf_cuda_model_and_processor(repo_id, dtype)
    return Qwen3ForcedAligner(
        model=m,
        processor=proc,
        aligner_processor=Qwen3ForceAlignProcessor(),
    )


def _run_qwen3_isolated_job(
    op: str,
    payload: dict,
    arrays: dict[str, np.ndarray],
    timeout_sec: float = 240.0,
) -> Optional[dict]:
    """Run a PyTorch/Qwen3 GPU operation inside a clean child process free of CTranslate2 DLL/CUDA state."""
    job_dir = TEMP_DIR / f"qwen3_{op}_{os.getpid()}_{time.monotonic_ns()}"
    proc = None
    try:
        job_dir.mkdir(parents=True, exist_ok=True)
        npz_path = job_dir / "inputs.npz"
        req_path = job_dir / "request.json"
        out_path = job_dir / "response.json"
        np.savez(npz_path, **arrays)
        write_json_atomic(
            req_path,
            {"op": op, "payload": payload, "npz": str(npz_path), "out": str(out_path)},
            stamp_updated_at=False,
        )
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            f"--qwen3-job={req_path}",
        ]
        iso_env = os.environ.copy()
        iso_env.pop("KARAOKE_QWEN3_SUBPROC", None)
        proc = subprocess.Popen(
            cmd,
            cwd=str(BASE_DIR),
            env=iso_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
        )
        out_txt, _ = proc.communicate(timeout=timeout_sec)
        for line in (out_txt or "").splitlines():
            s = line.strip()
            if s.startswith("[Lyrics"):
                print(s, file=sys.stderr, flush=True)
        if proc.returncode == 0 and out_path.exists():
            return json.loads(out_path.read_text(encoding="utf-8"))
        print(
            f"[Lyrics] Isolated Qwen3-{op} subprocess failed (rc={proc.returncode}); degrading safely.",
            file=sys.stderr,
            flush=True,
        )
        return None
    except subprocess.TimeoutExpired:
        if proc is not None:
            try:
                proc.kill()
                proc.communicate()
            except Exception:
                pass
        print(
            f"[Lyrics] Isolated Qwen3-{op} subprocess timed out after {timeout_sec:.0f}s; degrading safely.",
            file=sys.stderr,
            flush=True,
        )
        return None
    except Exception as exc:
        print(
            f"[Lyrics] Isolated Qwen3-{op} subprocess skipped ({exc}); degrading safely.",
            file=sys.stderr,
            flush=True,
        )
        return None
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.communicate()
            except Exception:
                pass
        shutil.rmtree(job_dir, ignore_errors=True)


def _handle_qwen3_isolated_job(req_path: Path) -> int:
    """Entrypoint for `--qwen3-job`: runs inside a clean PyTorch-only child process."""
    global _IN_QWEN3_SUBPROC
    _IN_QWEN3_SUBPROC = True
    add_nvidia_dll_dirs()
    req = json.loads(req_path.read_text(encoding="utf-8"))
    op = str(req.get("op") or "")
    payload = req.get("payload") or {}
    out_path = Path(req["out"])
    arr_map: dict[str, np.ndarray] = {}
    with np.load(req["npz"], allow_pickle=False) as npz:
        for k in npz.files:
            arr_map[k] = np.array(npz[k])

    result: dict = {}
    if op == "probe":
        clips = [arr_map[f"clip_{i}"] for i in range(int(payload.get("n_clips", 0)))]
        lang_out: dict = {}
        out = _qwen3_probe_windows(
            clips,
            str(payload.get("device_mode") or "auto"),
            title_hint=str(payload.get("title_hint") or ""),
            lang_out=lang_out if payload.get("want_lang_out") else None,
        )
        result = {"ok": out is not None, "out": out, "lang_out": lang_out}
    elif op == "transcribe":
        aud = arr_map.get("audio_16k")
        dbp = arr_map.get("db_profile", np.array([], dtype=np.float32))
        pre_chunks = None
        if payload.get("has_pre_chunks"):
            pre_chunks = [
                (float(s), float(e), arr_map[f"chunk_{i}"])
                for i, (s, e) in enumerate(payload.get("chunk_times") or [])
            ]
        lines, eng = _transcribe_with_qwen3_asr(
            aud,
            str(payload.get("device_mode") or "auto"),
            dbp,
            float(payload.get("step_sec", 0.1)),
            float(payload.get("first_onset", 0.0)),
            title_hint=str(payload.get("title_hint") or ""),
            pre_chunks=pre_chunks,
            desc_hint=str(payload.get("desc_hint") or ""),
            sub_lang=str(payload.get("sub_lang") or ""),
            meta_lang=str(payload.get("meta_lang") or ""),
            acoustic_lang_lock=str(payload.get("acoustic_lang_lock") or ""),
        )
        result = {"lines": lines, "eng": eng}
    elif op == "firered2":
        aud = arr_map["audio_16k"]
        dbp = arr_map.get("db_profile", np.array([], dtype=np.float32))
        lines, eng = _transcribe_with_fireredasr2_aed(
            aud,
            str(payload.get("device_mode") or "auto"),
            dbp,
            float(payload.get("step_sec", 0.1)),
            float(payload.get("first_onset", 0.0)),
            detected_lang=str(payload.get("detected_lang") or "yue"),
            title_hint=str(payload.get("title_hint") or ""),
            desc_hint=str(payload.get("desc_hint") or ""),
            sub_lang=str(payload.get("sub_lang") or ""),
            meta_lang=str(payload.get("meta_lang") or ""),
        )
        result = {"lines": lines, "eng": eng}
    elif op == "stage2_align":
        aud = arr_map["audio_16k"]
        dbp = arr_map.get("db_profile", np.array([], dtype=np.float32))
        out_lines, ok = refine_lines_with_qwen3(
            list(payload.get("lines") or []),
            aud,
            dbp,
            float(payload.get("step_sec", 0.1)),
            str(payload.get("device_mode") or "auto"),
            float(payload.get("first_onset", 0.0)),
            max_pad_sec=float(payload.get("max_pad_sec", 1.5)),
            require_all_windows=bool(payload.get("require_all_windows", False)),
            sub_lang=str(payload.get("sub_lang") or ""),
            meta_lang=str(payload.get("meta_lang") or ""),
            detected_lang=str(payload.get("detected_lang") or ""),
            max_total_sec=payload.get("max_total_sec"),
        )
        result = {"lines": out_lines, "ok": bool(ok)}
    elif op == "ensemble":
        aud = arr_map["audio_16k"]
        dbp = arr_map.get("db_profile", np.array([], dtype=np.float32))
        lines, src = _run_dual_local_ensemble_refinement(
            aud,
            str(payload.get("device_mode") or "auto"),
            dbp,
            float(payload.get("step_sec", 0.1)),
            float(payload.get("first_onset", 0.0)),
            detected_lang=str(payload.get("detected_lang") or ""),
            title_hint=str(payload.get("title_hint") or ""),
            sub_lang=str(payload.get("sub_lang") or ""),
            meta_lang=str(payload.get("meta_lang") or ""),
            desc_hint=str(payload.get("desc_hint") or ""),
        )
        result = {"lines": lines, "src": src}
    else:
        raise ValueError(f"Unknown isolated qwen3 op: {op}")

    write_json_atomic(out_path, result, stamp_updated_at=False)
    return 0


WHISPER_MIN_VRAM_MB = 4200  # large-v3-turbo float16 weights + CUDA/cuDNN context (~3.37 GB) + KV cache & >=700 MB WDDM headroom


def compute_cpu_thread_cap() -> int:
    """Cap CPU threads to ~25% of logical cores (max 6) so CPU fallback never starves desktop UI."""
    env_override = os.environ.get("KARAOKE_CPU_THREADS", "").strip()
    if env_override.isdigit() and int(env_override) >= 1:
        return min(16, int(env_override))
    cores = os.cpu_count() or 4
    if cores >= 16:
        return min(6, max(4, cores // 4))
    if cores >= 8:
        return 4
    return max(2, cores // 2)


def _apply_cpu_thread_limits() -> int:
    """Apply bounded CPU thread limits to OpenMP/BLAS env vars and PyTorch (if imported)."""
    cap = compute_cpu_thread_cap()
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_k] = str(cap)
    try:
        import torch
        torch.set_num_threads(cap)
        try:
            torch.set_num_interop_threads(min(2, cap))
        except RuntimeError:
            pass
    except Exception:
        pass
    return cap


def _whisper_load_kwargs(dev: str, local_files_only: bool = False) -> dict:
    """Shared faster-whisper/stable-ts model kwargs with bounded CPU thread scaling."""
    ctype = "float16" if dev == "cuda" else "int8"
    kw: dict = {
        "device": dev,
        "compute_type": ctype,
        "download_root": str(MODEL_DIR),
        "local_files_only": local_files_only,
    }
    if dev == "cpu":
        kw["cpu_threads"] = _apply_cpu_thread_limits()
    return kw


_PREWARMED_WHISPER_ROOTS: set[str] = set()


def _prewarm_whisper_model_dir(repo_dir_prefix: str = "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo") -> None:
    """Warm cached Whisper weights into OS page cache before CTranslate2 mmap/load under disk contention."""
    key = f"{MODEL_DIR}:{repo_dir_prefix}"
    if key in _PREWARMED_WHISPER_ROOTS:
        return
    _PREWARMED_WHISPER_ROOTS.add(key)
    repo_dir = MODEL_DIR / repo_dir_prefix
    if not repo_dir.is_dir():
        return
    try:
        from atomic_io import prewarm_file_page_cache
        for wf in sorted(repo_dir.rglob("*.bin")):
            prewarm_file_page_cache(wf)
    except Exception:
        pass


def _load_faster_whisper_model(dev: str):
    """Try instant offline cache load first (0 HuggingFace HTTP round-trips), falling back to download."""
    from faster_whisper import WhisperModel
    _prewarm_whisper_model_dir()
    try:
        return WhisperModel("large-v3-turbo", **_whisper_load_kwargs(dev, local_files_only=True))
    except Exception as exc:
        if _is_cuda_runtime_error(exc):
            raise
        return WhisperModel("large-v3-turbo", **_whisper_load_kwargs(dev, local_files_only=False))


def _load_stable_whisper_model(dev: str):
    """Try instant offline cache load first for stable-ts faster-whisper, falling back to download."""
    import stable_whisper
    _prewarm_whisper_model_dir()
    try:
        return stable_whisper.load_faster_whisper("large-v3-turbo", **_whisper_load_kwargs(dev, local_files_only=True))
    except Exception as exc:
        if _is_cuda_runtime_error(exc):
            raise
        return stable_whisper.load_faster_whisper("large-v3-turbo", **_whisper_load_kwargs(dev, local_files_only=False))


class _AlignStallError(RuntimeError):
    """Raised when stable-ts Aligner enters a degenerate micro-advance loop or exceeds its wall-clock budget."""


def _safe_stable_align(
    model,
    audio,
    text: str,
    *,
    language: str,
    original_split: bool = True,
    fast_mode: bool = False,
    progress_callback=None,
    max_wall_sec: Optional[float] = None,
    min_step_sec: float = 0.5,
    max_stagnant_iters: int = 4,
):
    """Run stable-ts `model.align()` with per-iteration micro-advance & wall-clock stall guards."""
    if max_wall_sec is None and isinstance(audio, np.ndarray) and len(audio) > 0:
        dur_est = len(audio) / 16000.0
        max_wall_sec = max(120.0, dur_est * 1.25)

    start_t = time.monotonic()
    anchor_seek: Optional[float] = None
    stagnant_iters = 0

    def _guarded_cb(seek: float, total: float) -> None:
        nonlocal anchor_seek, stagnant_iters
        if progress_callback is not None:
            try:
                progress_callback(float(seek), float(total))
            except Exception:
                pass
        if total and total > 0 and float(seek) < float(total) - 1.0:
            if max_wall_sec is not None and (time.monotonic() - start_t) > max_wall_sec:
                raise _AlignStallError(
                    f"stable-ts align exceeded {max_wall_sec:.0f}s budget at {float(seek):.1f}/{float(total):.1f}s"
                )
            if anchor_seek is None or (float(seek) - anchor_seek) >= min_step_sec:
                anchor_seek = float(seek)
                stagnant_iters = 0
            else:
                stagnant_iters += 1
                if stagnant_iters >= max_stagnant_iters:
                    raise _AlignStallError(
                        f"stable-ts align micro-advance stall at {float(seek):.2f}/{float(total):.2f}s "
                        f"({stagnant_iters} passes < {min_step_sec:.2f}s)"
                    )

    return model.align(
        audio,
        text,
        language=language,
        original_split=original_split,
        fast_mode=fast_mode,
        progress_callback=_guarded_cb,
        verbose=False,
    )


def clean_search_title(title: str) -> str:
    """Normalize noise tokens while PRESERVING bracketed song titles (e.g. 【晴天】, [十年], 抽)
    and numeric/year song titles (e.g. 1874, 505, 2002, 1989)!
    """
    # Strip explicit MV/audio/quality tags inside brackets (including full-width Japanese ［...］),
    # while keeping actual song titles inside 【...】/[...]!
    t = re.sub(
        r"[\[\(【（［]\s*(?:official\s*(?:music\s*video|lyric\s*video|video|m/v|mv|pv|audio|visualizer|live\s*clip|stage\s*clip|performance(?:\s*ver\.?)?)|"
        r"music\s*video|lyric\s*video|lyrics?\s*(?:mv|video)|m/v|mv|pv|visualizer|hd|4k|hq|audio|live(?:\s*clip)?|"
        r"performance\s*ver\.?|special\s*clip|stage\s*clip|color\s*coded|han\s*/?\s*rom\s*/?\s*eng|full\s*ver\.?)\s*[\]\)】）］]",
        " ",
        title,
        flags=re.IGNORECASE,
    )
    # Strip standalone K-Pop / J-Pop video tags BEFORE replacing '/' so "M/V" never turns into "M V"!
    t = re.sub(
        r"(?:(?<=\s)|^)(?:official\s*(?:music\s*video|lyric\s*video|m/v|mv|pv|video|audio|visualizer)|"
        r"music\s*video|lyric\s*video|m/v|pv|performance\s*ver\.?|special\s*clip|live\s*clip|stage\s*clip|"
        r"color\s*coded|han\s*/?\s*rom\s*/?\s*eng|visualizer)(?:(?=\s)|$)",
        " ",
        t,
        flags=re.IGNORECASE,
    )
    # Strip broadcast dates/concert years ONLY when in explicit date/bracket/year-suffix context — NEVER strip song titles like 2002 / 1989 / 1979!
    t = re.sub(r"\b(?:19[5-9]\d|20[0-3]\d)[./-]\d{1,2}(?:[./-]\d{1,2})?\b", " ", t)
    t = re.sub(r"[\[\(【（［]\s*(?:19[5-9]\d|20[0-3]\d)\s*[\]\)】）］]", " ", t)
    t = re.sub(r"(?<!\d)(?:19[5-9]\d|20[0-3]\d)\s*年", " ", t)
    t = re.sub(r"[\[\(【（［\]\)】）］_|\-/]+", " ", t)
    t = re.sub(r"\b(official|mv|music video|lyrics|lyric video|hd|4k|hq|audio)\b", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+", " ", t).strip()
    return t or title


def _sanitize_lyric_lines_output(
    lines: list[dict],
    audio_16k: Optional[np.ndarray] = None,
    title_hint: str = "",
    yt_artist: str = "",
    yt_channel: str = "",
) -> list[dict]:
    """Enforce clean KTV display text on every emitted line & word across all exit paths
    (zero HTML tags, zero CC stage cues, zero unmatched brackets, zero leaked credit lines,
    zero literary KTV clutter like ':'/'：'/'「」'/'『』'/'《》'/'?'/'！'/'，'/'。',
    and authentic HK KTV speaker color-coding without raw '男：'/'女：' prefixes).
    """
    pre_cleaned: list[dict] = []
    filter_credits = len(lines or []) >= 4
    for ln in (lines or []):
        raw_t = _clean_inline_lyric_markup(str(ln.get("text") or ""), strip_unmatched=True)
        if not raw_t:
            continue
        if filter_credits and (
            CREDIT_LINE_RE.match(raw_t)
            or LEGAL_BOILERPLATE_RE.search(raw_t)
            or SECTION_HEADER_RE.match(raw_t)
            or _is_instrumental_placeholder(raw_t)
        ):
            continue
        pre_cleaned.append({**ln, "text": raw_t})

    cleaned = _normalize_duet_speakers_and_clean_text(pre_cleaned, audio_16k=audio_16k)
    cleaned = _infer_untagged_duet_speakers_from_audio(
        cleaned, audio_16k=audio_16k, title_hint=title_hint, yt_artist=yt_artist, yt_channel=yt_channel
    )
    out: list[dict] = []
    for ln in cleaned:
        clean_t = _clean_inline_lyric_markup(str(ln.get("text") or ""), strip_unmatched=True)
        if not clean_t:
            continue
        if filter_credits and (
            CREDIT_LINE_RE.match(clean_t)
            or LEGAL_BOILERPLATE_RE.search(clean_t)
            or SECTION_HEADER_RE.match(clean_t)
            or _is_instrumental_placeholder(clean_t)
        ):
            continue
        if clean_t:
            if _extract_standalone_speaker_prefix(clean_t):
                continue
        clean_t = _normalize_ktv_display_punctuation(clean_t)
        if not clean_t or _extract_standalone_speaker_prefix(clean_t):
            continue
        has_parens = any(ch in clean_t for ch in "()（）")
        has_sq = any(ch in clean_t for ch in "[]【】")
        ws_in = ln.get("words") or []
        ws_out = []
        for w in ws_in:
            wt = _clean_inline_lyric_markup(str(w.get("word") or ""), strip_unmatched=False)
            wt = _normalize_ktv_display_punctuation(wt)
            if not has_parens:
                wt = re.sub(r"[()（）]+", "", wt).strip()
            if not has_sq:
                wt = re.sub(r"[\[\]【】]+", "", wt).strip()
            if not wt:
                continue
            ws_out.append({"start": w["start"], "end": w["end"], "word": wt})
        clean_ln = {k: v for k, v in ln.items() if not str(k).startswith("_")}
        # Output Contract Invariant: clamp every word strictly inside [start, end] & enforce non-decreasing word order
        ln_s = round(float(clean_ln.get("start", 0.0)), 2)
        ln_e = round(max(ln_s + 0.15, float(clean_ln.get("end", ln_s + 0.15))), 2)
        if ws_out:
            fixed_ws: list[dict] = []
            prev_w_s = ln_s
            for w in ws_out:
                ws_i = round(max(prev_w_s, min(ln_e, float(w["start"]))), 3)
                we_i = round(max(ws_i, min(ln_e, float(w["end"]))), 3)
                fixed_ws.append({"start": ws_i, "end": we_i, "word": w["word"]})
                prev_w_s = ws_i
            ws_out = fixed_ws
        out.append({**clean_ln, "start": ln_s, "end": ln_e, "text": clean_t, "words": ws_out})

    # Output Contract Invariant: duet_track 'lead' and 'counter' MUST strictly occur in adjacent (lead, counter) pairs;
    # strip any orphan tag so frontend 1-to-1 duet slot parity can NEVER break on edge-filtered lines!
    n_out = len(out)
    for k_o in range(n_out):
        dt = out[k_o].get("duet_track")
        if dt == "lead":
            if not (k_o + 1 < n_out and out[k_o + 1].get("duet_track") == "counter"):
                out[k_o].pop("duet_track", None)
        elif dt == "counter":
            if not (k_o > 0 and out[k_o - 1].get("duet_track") == "lead"):
                out[k_o].pop("duet_track", None)

    # First-Principles Acoustic Silent-Edge Ghost Guard:
    # Eliminates ANY unsung head/tail watermark/dedication/credit line sitting on non-vocal instrumental/silence
    # (>=3.5s from real singing, active_frac < 0.10 & either 90th-percentile energy < thr - 1.5dB or harmonic
    # voicing < 0.08 — immune to single-frame 20ms Demucs drum-bleed transients!).
    if audio_16k is not None and len(audio_16k) >= 16000 * 20 and len(out) >= 8:
        db20_g = _compute_db_profile_20ms(audio_16k, 0.02)
        v20_g = _compute_voicing_profile_20ms(audio_16k, 0.02)
        n_fg = min(len(db20_g), len(v20_g))
        if n_fg >= 100:
            db20_g = db20_g[:n_fg]
            v20_g = v20_g[:n_fg]
            thr_g = _adaptive_vocal_threshold_db(db20_g)

            def _is_silent_ghost(ln_g: dict) -> bool:
                f0 = max(0, int(float(ln_g["start"]) / 0.02))
                f1 = min(n_fg, int(float(ln_g["end"]) / 0.02) + 1)
                if f1 <= f0 + 5:
                    return False
                seg_db = db20_g[f0:f1]
                seg_v = v20_g[f0:f1]
                act_frac = float(np.mean(seg_db > thr_g))
                p90_db = float(np.percentile(seg_db, 90))
                voiced_frac = float(np.mean((seg_db > (thr_g - 3.0)) & (seg_v >= 0.50)))
                return act_frac < 0.10 and (p90_db < (thr_g - 1.5) or voiced_frac < 0.08)

            while len(out) >= 8 and not out[0].get("duet_track"):
                if (float(out[1]["start"]) - float(out[0]["end"])) >= 3.5 and _is_silent_ghost(out[0]):
                    out.pop(0)
                else:
                    break
            while len(out) >= 8 and not out[-1].get("duet_track"):
                if (float(out[-1]["start"]) - float(out[-2]["end"])) >= 3.5 and _is_silent_ghost(out[-1]):
                    out.pop()
                else:
                    break

    # Generic Opening Artist/Title Card Strip (e.g. '彭羚 >', '陳奕迅 -' at L0 matching title/artist metadata):
    if len(out) >= 6 and (title_hint or yt_artist) and not out[0].get("duet_track"):
        raw_l0 = str(out[0].get("text") or "").strip()
        dur_l0 = float(out[0]["end"]) - float(out[0]["start"])
        has_cue = bool(re.search(r"[>》>：:\-—–]\s*$", raw_l0))
        norm_l0 = re.sub(r"[\s>》<《:：\-—–\[\]()（）【】.。!！]+", "", raw_l0).lower()
        if norm_l0 and 2 <= len(norm_l0) <= 20 and (dur_l0 <= 1.5 or has_cue):
            cand_tokens: set[str] = set()
            for meta_s in (yt_artist, title_hint):
                if not meta_s:
                    continue
                for seg in re.split(r"[\-—–|｜/／《》【】\[\]()（）,，、&＆\s]+", str(meta_s)):
                    ns = re.sub(r"[\s>》<《:：\-—–.。!！]+", "", seg).lower()
                    if 2 <= len(ns) <= 20:
                        cand_tokens.add(ns)
            if norm_l0 in cand_tokens:
                out.pop(0)
    return out


def _has_verified_duet_tags(lines: list[str], min_tagged_lines: int = 4) -> bool:
    """True when a lyric pool has >= min_tagged_lines explicit speaker tags across >= 2 distinct speaker keys."""
    if _pool_duet_tag_count(lines) < min_tagged_lines:
        return False
    keys = {
        _norm_speaker_key(lbl)
        for ln_d in (lines or [])
        for _, _, lbl in _iter_duet_spk_matches(ln_d)
        if _norm_speaker_key(lbl)
    }
    return len(keys) >= 2


def _sources_represent_same_song(
    base_lines: list[str],
    cand_lines: list[str],
    min_completeness: float = 0.80,
) -> bool:
    """Verify two lyric text pools represent the same full song (prevents short teasers or wrong tracks upgrading!)."""
    if not base_lines or not cand_lines:
        return False
    cjk_base = sum(len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) for x in base_lines)
    cjk_cand = sum(len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) for x in cand_lines)
    if cjk_cand < max(24, int(cjk_base * min_completeness)):
        return False
    if _pools_are_same_song(base_lines, cand_lines):
        return True
    sim = _lyric_similarity(
        " ".join(INLINE_SPEAKER_TAG_RE.sub("", x) for x in base_lines[:16]),
        " ".join(INLINE_SPEAKER_TAG_RE.sub("", x) for x in cand_lines[:16]),
    )
    return sim >= 0.55


def _pool_duet_tag_count(lines: list[str]) -> int:
    """Count lines carrying explicit speaker tags (colon or bracketed canonical role tags)."""
    return sum(1 for ln in (lines or []) if _iter_duet_spk_matches(ln))


def _pools_are_same_song(pool_a: list[str], pool_b: list[str]) -> bool:
    """Return True if two lyric pools represent the same song (>=50% normalized line overlap, ignoring speaker tags)."""
    a_set = {
        _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))
        for x in (pool_a or [])
        if len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) >= 4
    }
    b_set = {
        _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))
        for x in (pool_b or [])
        if len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) >= 4
    }
    if len(a_set) < 3 or not b_set:
        return False
    return (len(a_set & b_set) / max(1, min(len(a_set), len(b_set)))) >= 0.50


def _cand_truncates_same_song(full_lines: list[str], short_lines: list[str]) -> bool:
    """First-principles Same-Song Completeness Monotonicity check:
    Returns True iff `short_lines` is an abridged / truncated edition of `full_lines` (e.g. a DB sheet omitting
    repeated second/final choruses):
      1) They represent the same song (`_pools_are_same_song` or opening-verse similarity >= 0.50),
      2) >=75% of `short_lines`'s character 3-grams appear in `full_lines` (blocks cross-language Cantonese vs Mandarin siblings!),
      3) `full_lines` carries >=18% AND >=24 more normalized sung characters,
      4) Upgrading to `full_lines` does not strip verified duet speaker tags.
    """
    if not full_lines or not short_lines:
        return False
    if _pool_duet_tag_count(short_lines) >= 2 and _pool_duet_tag_count(full_lines) < 2:
        return False
    f_norms = [_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x)) for x in full_lines]
    s_norms = [_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x)) for x in short_lines]
    f_blob = "".join(f_norms)
    s_blob = "".join(s_norms)
    if len(s_blob) < 24 or len(f_blob) < max(len(s_blob) + 24, int(len(s_blob) * 1.18)):
        return False
    same = _pools_are_same_song(short_lines, full_lines) or (
        _lyric_similarity(" ".join(short_lines[:12]), " ".join(full_lines[:12])) >= 0.50
    )
    if not same:
        return False
    s_3g = {s_blob[k : k + 3] for k in range(len(s_blob) - 2)}
    f_3g = {f_blob[k : k + 3] for k in range(len(f_blob) - 2)}
    if not s_3g or (len(s_3g & f_3g) / len(s_3g)) < 0.75:
        return False
    return True


def _is_corroborated_completeness_upgrade(
    full_lines: list[str],
    short_lines: list[str],
    sibling_sheets: Optional[list[list[str]]] = None,
) -> bool:
    """First-principles Cross-Candidate Corroborated Completeness gate:
    Returns True iff `full_lines` is a genuinely more complete sheet of the same song as `short_lines`
    AND its extra lines are NOT single-source uncorroborated bloat (e.g. a foreign concert's MC banter!).
    An extra line in `full_lines` is corroborated when EITHER:
      (a) it repeats an existing verse/chorus line already present in `short_lines` (`sim >= 0.72`, e.g.
          repeated final choruses omitted by an abridged DB sheet), OR
      (b) it appears (`sim >= 0.75`) in >=1 other independent candidate sheet in `sibling_sheets`.
    """
    if not _cand_truncates_same_song(full_lines, short_lines):
        return False
    short_norms = [
        _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))
        for x in short_lines
        if len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) >= 3
    ]
    short_set = set(short_norms)
    extra_lines: list[str] = []
    for ln in full_lines:
        nf = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", ln))
        if len(nf) < 4:
            continue
        if nf in short_set:
            continue
        extra_lines.append(nf)
    if not extra_lines:
        return True
    # Deduplicate extra lines to avoid counting 10 copies of the same line unequally
    uniq_extra = list(dict.fromkeys(extra_lines))
    sib_norms_list: list[list[str]] = []
    for sh in (sibling_sheets or []):
        if sh is full_lines or sh is short_lines:
            continue
        sn = [
            _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))
            for x in sh
            if len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) >= 4
        ]
        if len(sn) >= 6:
            sib_norms_list.append(sn)

    corroborated = 0
    for ex in uniq_extra:
        # (a) Repeats a line already inside the song (e.g. repeated chorus/refrain variant)
        if any(_lyric_similarity(ex, sn) >= 0.72 for sn in short_norms):
            corroborated += 1
            continue
        # (b) Confirmed by >=1 independent sibling candidate sheet
        if any(any(_lyric_similarity(ex, sl) >= 0.75 for sl in sib_n) for sib_n in sib_norms_list):
            corroborated += 1
            continue
    return (corroborated / max(1, len(uniq_extra))) >= 0.45


def _select_best_edition_by_asr_f1(
    editions: list[dict],
    asr_segs: list[dict],
) -> tuple[int, float]:
    """Audio-Grounded Edition Selector (<5ms CPU, zero extra model loads):
    Scores candidate editions of the SAME song (e.g. Studio canon vs Live edition vs YT Description)
    against actual sung `asr_segs` via Acoustic F1:
      - `recall`: fraction of sung ASR segments explained by the edition (`sim >= 0.35`).
      - `precision`: fraction of unique edition lines actually sung in the audio (`sim >= 0.35`),
        naturally penalizing foreign-concert MC banter / pasted junk that was never sung!
    Returns `(winning_index, winning_f1)`. Keeps primary index 0 unless a challenger beats it by >= +0.04 F1
    without dropping verified duet speaker tags.
    """
    if not editions or len(editions) < 2 or not asr_segs:
        return 0, 0.0
    sung_asr = [
        _norm_lyrics_cmp(str(s.get("text") or ""))
        for s in asr_segs
        if len(_norm_lyrics_cmp(str(s.get("text") or ""))) >= 3
    ]
    if len(sung_asr) < 4:
        return 0, 0.0

    primary_has_duet = _pool_duet_tag_count(editions[0].get("lines") or []) >= 2
    scores: list[float] = []
    for ed in editions:
        raw_ls = ed.get("lines") or []
        sung_ls = [
            _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))
            for x in raw_ls
            if len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) >= 3
        ]
        uniq_ls = list(dict.fromkeys(sung_ls))
        if len(uniq_ls) < 4:
            scores.append(0.0)
            continue
        asr_hits = sum(
            1 for a in sung_asr
            if any(_lyric_similarity(a, ln) >= 0.35 for ln in uniq_ls)
        )
        recall = asr_hits / float(len(sung_asr))
        line_hits = sum(
            1 for ln in uniq_ls
            if any(_lyric_similarity(a, ln) >= 0.35 for a in sung_asr)
        )
        precision = line_hits / float(len(uniq_ls))
        f1 = (2.0 * recall * precision) / max(1e-6, recall + precision)
        scores.append(f1)

    best_i = 0
    best_f1 = scores[0]
    for idx in range(1, len(editions)):
        if primary_has_duet and _pool_duet_tag_count(editions[idx].get("lines") or []) < 2:
            continue
        if scores[idx] >= best_f1 + 0.04:
            best_i = idx
            best_f1 = scores[idx]
    return best_i, round(best_f1, 4)


def _preserve_duet_tags_against_duplicates(
    candidate_pools: list[list[str]],
    existing_pools: list[list[str]],
) -> list[list[str]]:
    """Never allow an untagged duplicate pool (e.g. from Shazam fallback) to downgrade an existing
    duet-tagged lyric pool of the exact same song.
    """
    out: list[list[str]] = []
    for cp in candidate_pools:
        if _pool_duet_tag_count(cp) < 2:
            better_ep = next(
                (ep for ep in existing_pools if _pool_duet_tag_count(ep) >= 2 and _pools_are_same_song(cp, ep)),
                None,
            )
            if better_ep is not None:
                out.append(list(better_ep))
                continue
        out.append(cp)
    return out


def _compute_db_profile_20ms(audio_16k: np.ndarray, step_sec: float = 0.02) -> np.ndarray:
    """Compute high-resolution 20ms RMS dB envelope (40ms window, 20ms hop) for vocal-tail tracking & YRC verification."""
    if len(audio_16k) == 0:
        return np.array([], dtype=np.float32)
    hop = max(1, int(round(16000 * step_sec)))
    win = hop * 2
    y = np.ascontiguousarray(audio_16k, dtype=np.float32)
    if len(y) < win:
        rms = float(np.sqrt(np.mean(y * y) + 1e-12))
        return np.array([20.0 * np.log10(rms + 1e-9)], dtype=np.float32)
    n_frames = 1 + (len(y) - win) // hop
    frames = np.lib.stride_tricks.as_strided(
        y,
        shape=(n_frames, win),
        strides=(y.strides[0] * hop, y.strides[0]),
    )
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    return (20.0 * np.log10(rms + 1e-9)).astype(np.float32)


def _yrc_passes_word_quality_gate(
    yrc_lines: list[dict],
    shift_sec: float,
    db20: np.ndarray,
    thr20: float,
) -> tuple[bool, dict]:
    """Gate 5 (YRC Internal Word-Timing Integrity Gate):
    Rejects fan-tapped / auto-split / late-drifted / compressed-duet NetEase YRCs that pass global
    span checks but contain broken syllable timing, routing them cleanly to 20ms Dual-Track CTC instead:
      1. Inline or adjacent compressed opposite-speaker duet lines (>=3): single-track YRC
         cannot sweep overlapping singers simultaneously.
      2. Fake uniform auto-split lines (>=3 lines of >=5 sung words with duration std < 8ms).
      3. Crushed word-burst corruption (>=15 sung words <=65ms AND >=6.5% of total sung words).
      4. Active-singing internal dead-freeze gaps (>=3 lines with >=1.2s internal gap during active
         vocals OR >=2.2s gap touching a <=80ms crushed word).
      5. Silent-head premature starts (>=2 lines starting in >=1.0s pure silence, or >=1 combined
         with any word-timing defect).
      6. Late-head missed vocal onsets (symmetric to silent-head: >=3 lines starting >=0.40s late
         past >=0.32s of isolated post-silence active singing, OR >=2 severe >=0.85s late heads,
         OR >=1 severe + >=2 total — catches speaker-tag duration theft & sloppy manual tapping!).
    """
    crushed = 0
    total_w = 0
    unif_lines = 0
    active_dead_gaps = 0
    silent_heads = 0
    late_heads = 0
    severe_late_heads = 0
    inline_duets = 0
    adjacent_duets = 0

    n_lines = len(yrc_lines)
    n_db20 = len(db20)
    soft_thr20 = thr20 + 1.0
    cur_spk = ""

    for idx, ln in enumerate(yrc_lines):
        txt = (ln.get("text") or "").strip()
        m_sp = DUET_LEAD_SPEAKER_RE.match(txt)
        if m_sp:
            cur_spk = _norm_speaker_key(m_sp.group(1))

        m_inl = DUET_INLINE_COUNTERPOINT_RE.match(txt)
        if m_inl:
            lead_syl = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", m_inl.group(1).strip()))
            cnt_syl = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", m_inl.group(2).strip()))
            if lead_syl >= 3.0 and cnt_syl >= 2.0:
                inline_duets += 1
        else:
            spk_ms_y = _iter_duet_spk_matches(txt)
            if len(spk_ms_y) == 2 and spk_ms_y[0][0] == 0 and spk_ms_y[1][0] > spk_ms_y[0][1]:
                k1_y = _norm_speaker_key(spk_ms_y[0][2])
                k2_y = _norm_speaker_key(spk_ms_y[1][2])
                if k1_y != k2_y and k1_y not in (_DUET_ALL_KEYS | {"d"}) and k2_y not in (_DUET_ALL_KEYS | {"d"}):
                    lead_syl = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", txt[: spk_ms_y[1][0]]))
                    cnt_syl = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", txt[spk_ms_y[1][0] :]))
                    dur_y = float(ln["end"]) - float(ln["start"])
                    if lead_syl >= 3.0 and cnt_syl >= 3.0 and (dur_y / max(1.0, lead_syl + cnt_syl)) < 0.28:
                        inline_duets += 1

        if idx + 1 < n_lines:
            nxt = yrc_lines[idx + 1]
            m_p2 = DUET_PAREN_SPEAKER_LINE_RE.match((nxt.get("text") or "").strip())
            if m_p2 and not DUET_PAREN_SPEAKER_LINE_RE.match(txt):
                cnt_txt = m_p2.group(1).strip()
                m_csp = DUET_LEAD_SPEAKER_RE.match(cnt_txt)
                cnt_sp = _norm_speaker_key(m_csp.group(1)) if m_csp else ""
                syl_a = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", txt))
                syl_b = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cnt_txt))
                comb_dur = float(nxt["end"]) - float(ln["start"])
                gap_ab = float(nxt["start"]) - float(ln["end"])
                if (
                    cnt_sp
                    and cnt_sp != cur_spk
                    and (syl_b / max(1.0, syl_a)) >= 0.65
                    and gap_ab <= 0.8
                    and (comb_dur / max(1.0, syl_a + syl_b)) < 0.28
                ):
                    adjacent_duets += 1

        ws = [
            w for w in (ln.get("words") or [])
            if not str(w.get("word") or "").rstrip().endswith((":", "："))
        ]
        total_w += len(ws)
        if len(ws) >= 4:
            ds = [max(0.0, float(w["end"]) - float(w["start"])) for w in ws]
            crushed += sum(1 for x in ds if x <= 0.065)
            if len(ds) >= 5 and float(np.std(ds)) < 0.008:
                unif_lines += 1

            has_dead_gap = False
            for k in range(len(ws) - 1):
                g_s = float(ws[k]["end"]) + shift_sec
                g_e = float(ws[k + 1]["start"]) + shift_sec
                g_dur = g_e - g_s
                if g_dur >= 1.2:
                    touching_crush = (ds[k] <= 0.08) or (ds[k + 1] <= 0.08)
                    if g_dur >= 2.2 and touching_crush:
                        has_dead_gap = True
                        break
                    if n_db20 > 0:
                        f0 = max(0, int(g_s / 0.02))
                        f1 = min(n_db20, int(g_e / 0.02))
                        if f1 - f0 >= 20 and float(np.mean(db20[f0:f1] > thr20)) >= 0.45:
                            has_dead_gap = True
                            break
            if has_dead_gap:
                active_dead_gaps += 1

        if ws and n_db20 > 0:
            ws0_s = float(ws[0]["start"]) + shift_sec
            s0 = max(0, int(ws0_s / 0.02))
            s1 = min(n_db20, s0 + 50)  # First 1.0s of shifted line
            if s1 - s0 >= 25 and float(np.max(db20[s0:s1])) < thr20:
                silent_heads += 1

            # Late-head onset check: detect uncovered sustained active vocals immediately preceding ws[0].start
            # after a clean silent separation from the previous line's end (never blames prev line's held tail!).
            prev_e = (float(yrc_lines[idx - 1]["end"]) + shift_sec) if idx > 0 else 0.0
            if (ws0_s - prev_e) >= 0.35:
                f_ls = min(n_db20 - 1, s0)
                f_prev = max(0, int(prev_e / 0.02))
                if f_ls > f_prev + 10:
                    seg_pre = db20[f_prev:f_ls]
                    if idx == 0:
                        after_sil = 0
                    else:
                        after_sil = -1
                        sil_run = 0
                        for k_f in range(len(seg_pre)):
                            if seg_pre[k_f] <= thr20:
                                sil_run += 1
                                if sil_run >= 4:
                                    after_sil = k_f + 1
                                    break
                            else:
                                sil_run = 0
                    if after_sil >= 0:
                        sub_pre = seg_pre[after_sil:]
                        if int(np.sum(sub_pre > soft_thr20)) >= 12:
                            first_act = -1
                            for k_f in range(max(0, len(sub_pre) - 4)):
                                if sub_pre[k_f] > soft_thr20 and int(np.sum(sub_pre[k_f : k_f + 5] > soft_thr20)) >= 4:
                                    first_act = k_f
                                    break
                            if first_act >= 0:
                                t_real = (f_prev + after_sil + first_act) * 0.02
                                late_s = ws0_s - t_real
                                act_s = float(np.sum(sub_pre[first_act:] > thr20)) * 0.02
                                if late_s >= 0.40 and act_s >= 0.32:
                                    late_heads += 1
                                    if late_s >= 0.85 and act_s >= 0.60:
                                        severe_late_heads += 1

    duet_cnt = inline_duets + adjacent_duets
    crushed_ratio = crushed / max(1, total_w)
    bad = (
        duet_cnt >= 3
        or unif_lines >= 3
        or (crushed >= 15 and crushed_ratio >= 0.065)
        or active_dead_gaps >= 3
        or silent_heads >= 2
        or (silent_heads >= 1 and (unif_lines >= 1 or active_dead_gaps >= 1 or crushed >= 10))
        or late_heads >= 3
        or severe_late_heads >= 2
        or (severe_late_heads >= 1 and late_heads >= 2)
    )
    stats = {
        "crushed": crushed,
        "total_w": total_w,
        "crushed_pct": round(100.0 * crushed_ratio, 1),
        "unif": unif_lines,
        "dead_gaps": active_dead_gaps,
        "silent_heads": silent_heads,
        "late_heads": late_heads,
        "severe_late_heads": severe_late_heads,
        "duets": duet_cnt,
    }
    return (not bad), stats


def _trim_and_split_interlude_spanning_lines(
    lines: list[dict],
    db20: np.ndarray,
    global_thr: float,
) -> list[dict]:
    """First-principles acoustic post-alignment pass for both YRC & Stage-2 CTC:
    1. Trims any stretched word (>2.4s) whose vocal energy stays continuously below `global_thr`
       for >=1.80s (90 x 20ms frames) back to `last_active_t + 0.22s` (preserves genuine sustained
       screams/ritardandos where vocal energy stays active!).
    2. Splits non-duet lines across >=4.5s internal silent instrumental breaks (>=75% silent frames)
       into two clean KTV lines so the overlay hides during the solo and re-enters cleanly!
    """
    if not lines or len(db20) == 0:
        return lines
    n_db = len(db20)
    out: list[dict] = []
    for ln in lines:
        ws_orig = [dict(w) for w in (ln.get("words") or [])]
        if not ws_orig:
            out.append(dict(ln))
            continue
        trimmed_any = False
        for w in ws_orig:
            w_s = float(w["start"])
            w_e = float(w["end"])
            if (w_e - w_s) > 2.40:
                f0 = max(0, int((w_s + 0.35) / 0.02))
                f1 = min(n_db, int(w_e / 0.02))
                if f1 - f0 >= 95:
                    last_act_f = f0
                    quiet_run = 0
                    cut_f = -1
                    for f in range(f0, f1):
                        if db20[f] > global_thr:
                            last_act_f = f
                            quiet_run = 0
                        else:
                            quiet_run += 1
                            if quiet_run >= 90:  # >= 1.80s continuous vocal silence
                                cut_f = last_act_f
                                break
                    if cut_f >= 0:
                        new_we = round(max(w_s + 0.35, min(w_e, cut_f * 0.02 + 0.22)), 3)
                        if new_we < w_e - 0.50:
                            w["end"] = new_we
                            trimmed_any = True

        ln_copy = dict(ln)
        ln_copy["words"] = ws_orig
        if trimmed_any:
            ln_copy["end"] = round(max(float(ln_copy["start"]) + 0.15, float(ws_orig[-1]["end"])), 2)

        # Check for >= 4.5s silent instrumental break inside a non-duet line
        if not ln_copy.get("duet_track") and len(ws_orig) >= 4:
            split_k = -1
            best_gap = 0.0
            for k in range(len(ws_orig) - 1):
                g_s = float(ws_orig[k]["end"])
                g_e = float(ws_orig[k + 1]["start"])
                g_dur = g_e - g_s
                if g_dur >= 4.5 and g_dur > best_gap:
                    f_gs = max(0, int((g_s + 0.20) / 0.02))
                    f_ge = min(n_db, int((g_e - 0.20) / 0.02))
                    if f_ge > f_gs + 50 and float(np.mean(db20[f_gs:f_ge] <= global_thr)) >= 0.75:
                        best_gap = g_dur
                        split_k = k
            if split_k >= 0:
                ws_a = ws_orig[: split_k + 1]
                ws_b = ws_orig[split_k + 1 :]
                raw_txt = str(ln_copy.get("text") or "")
                # Locate exact split offset in `raw_txt` after matching `ws_a` characters
                pos = 0
                for wa in ws_a:
                    for ch_w in str(wa.get("word") or ""):
                        if ch_w.isspace():
                            continue
                        idx_f = raw_txt.find(ch_w, pos)
                        if idx_f >= 0:
                            pos = idx_f + 1
                while pos < len(raw_txt) and raw_txt[pos] in " ,，、；;":
                    pos += 1
                txt_a = raw_txt[:pos].strip()
                txt_b = raw_txt[pos:].strip()
                if txt_a and txt_b:
                    sa = round(float(ws_a[0]["start"]), 2)
                    ea = round(max(sa + 0.15, float(ws_a[-1]["end"])), 2)
                    sb = round(float(ws_b[0]["start"]), 2)
                    eb = round(max(sb + 0.15, float(ws_b[-1]["end"])), 2)
                    out.append({**ln_copy, "start": sa, "end": ea, "text": txt_a, "words": ws_a})
                    out.append({**ln_copy, "start": sb, "end": eb, "text": txt_b, "words": ws_b})
                    continue
        out.append(ln_copy)
    return out


def _is_pure_instrumental_audio(
    db_profile: np.ndarray,
    step_sec: float,
) -> tuple[bool, dict]:
    """Acoustic pure-instrumental / no-singing-vocal detector (eliminates 90-line 0.15s forced-alignment
    collapse on guitar-backing / karaoke / off-vocal tracks like TSoyXHCvoVU!).
    """
    if db_profile is None or len(db_profile) < int(15.0 / max(0.01, step_sec)):
        return False, {"reason": "short_audio"}
    p90 = float(np.percentile(db_profile, 90))
    p95 = float(np.percentile(db_profile, 95))
    p99 = float(np.percentile(db_profile, 99))
    thr = max(_adaptive_vocal_threshold_db(db_profile, margin_db=1.0), -46.0)
    active_sec = float(np.sum(db_profile > thr)) * step_sec
    dur_sec = len(db_profile) * step_sec
    is_inst = (p95 < -46.0) or (active_sec < 6.0 and p99 < -38.0)
    return is_inst, {
        "dur": round(dur_sec, 1),
        "p90": round(p90, 1),
        "p95": round(p95, 1),
        "p99": round(p99, 1),
        "active_sec": round(active_sec, 2),
    }


def _estimate_fft_vocal_shift_candidates(
    synced_lines: list[dict],
    audio_dur: float,
    db20: np.ndarray,
    active20: np.ndarray,
    max_shift_sec: float = 25.0,
    use_words: bool = True,
    first_onset: Optional[float] = None,
    max_candidates: int = 4,
) -> list[float]:
    """Vectorized 20ms FFT vocal-mask cross-correlation multi-peak shift candidate generator.
    Uses signed inside-span correlation (+1 active / -0.5 silence) so pauses align with instrumental breaks
    and lyrics are penalized when placed over silence, while pre-song spoken intros outside [first_s, last_e]
    have zero weight instead of pulling dense wall-to-wall vocals (e.g. rap / live hype) off by -8..-10s.
    Always returns up to `max_candidates` distinct shift hypotheses (including 0.0 when in-bounds) for
    phonetic verification by `_select_and_verify_scaffold_shift`.
    """
    n_db20 = len(db20)
    if not synced_lines or n_db20 < 250 or int(np.sum(active20)) < int(8.0 / 0.02):
        return []
    first_s = float(synced_lines[0]["start"])
    last_e = max(float(ln["end"]) for ln in synced_lines)
    n_mask = max(1, int(np.ceil(last_e / 0.02)) + 2)
    lyr_mask = np.zeros(n_mask, dtype=np.float32)
    for ln in synced_lines:
        ws = (ln.get("words") or []) if use_words else []
        if ws:
            for w in ws:
                f0 = max(0, int(float(w["start"]) / 0.02))
                f1 = min(n_mask, max(f0 + 1, int(np.ceil(float(w["end"]) / 0.02))))
                lyr_mask[f0:f1] = 1.0
        else:
            f0 = max(0, int(float(ln["start"]) / 0.02))
            f1 = min(n_mask, max(f0 + 1, int(np.ceil(float(ln["end"]) / 0.02))))
            lyr_mask[f0:f1] = 1.0
    if float(np.sum(lyr_mask)) < int(6.0 / 0.02):
        return []

    first_f = max(0, min(n_mask - 1, int(first_s / 0.02)))
    last_f = max(first_f + 1, min(n_mask, int(np.ceil(last_e / 0.02))))
    lyr_signed = np.zeros(n_mask, dtype=np.float32)
    lyr_signed[first_f:last_f] = np.where(lyr_mask[first_f:last_f] > 0.5, 1.0, -0.5)
    act_signed = np.where(active20, 1.0, -0.5).astype(np.float32)

    max_shift_frames = int(round(max_shift_sec / 0.02))
    n_fft = 1 << int(np.ceil(np.log2(n_db20 + n_mask + 1)))
    fa = np.fft.rfft(act_signed, n=n_fft)
    fy = np.fft.rfft(lyr_signed, n=n_fft)
    corr = np.fft.irfft(fa * np.conj(fy), n=n_fft)

    k_lo = max(-max_shift_frames, int(np.floor((-first_s - 0.5) / 0.02)))
    k_hi = min(max_shift_frames, int(np.ceil((audio_dur - last_e + 1.5) / 0.02)))
    if k_lo > k_hi:
        return []

    ks = np.arange(k_lo, k_hi + 1, dtype=np.int64)
    hits = corr[ks % n_fft]
    best_idx = int(np.argmax(hits))
    best_k = int(ks[best_idx])
    best_hit = float(hits[best_idx])
    if k_lo <= 0 <= k_hi and abs(best_k) <= 3:
        hit_zero = float(corr[0])
        if hit_zero >= best_hit * 0.985:
            best_k = 0

    candidates: list[float] = [round(best_k * 0.02, 3)]
    min_sep_sec = 2.0

    # Extract additional distinct local maxima (handles multi-modal / flat-plateau dense vocals!)
    order = np.argsort(hits)[::-1]
    for idx_o in order:
        if len(candidates) >= max(1, max_candidates - 1):
            break
        s_val = round(int(ks[int(idx_o)]) * 0.02, 3)
        if all(abs(s_val - c) >= min_sep_sec for c in candidates):
            candidates.append(s_val)

    # Always include unshifted 0.0s when in-bounds so dense tracks with spoken intros can prove 0.0s phonetically
    if k_lo <= 0 <= k_hi and all(abs(0.0 - c) >= 0.45 for c in candidates):
        candidates.append(0.0)

    # Optional onset-based hypothesis if distinct and within bounds
    if first_onset is not None:
        onset_s = round(float(first_onset) - first_s, 3)
        if (k_lo * 0.02) <= onset_s <= (k_hi * 0.02) and all(abs(onset_s - c) >= min_sep_sec for c in candidates):
            candidates.append(onset_s)

    return candidates[: max(max_candidates, 2)]


def _estimate_fft_vocal_shift(
    synced_lines: list[dict],
    audio_dur: float,
    db20: np.ndarray,
    active20: np.ndarray,
    max_shift_sec: float = 25.0,
    use_words: bool = True,
) -> Optional[float]:
    """Return top-1 FFT vocal-mask shift candidate (backward-compatible wrapper around multi-peak generator)."""
    cands = _estimate_fft_vocal_shift_candidates(
        synced_lines, audio_dur, db20, active20, max_shift_sec=max_shift_sec, use_words=use_words
    )
    return cands[0] if cands else None


def _load_mms_fa_model(device_mode: str = "auto"):
    """Load torchaudio MMS_FA acoustic model safely (GPU with CPU fallback). Caller MUST delete model & call _release_torch_vram()."""
    _apply_cpu_thread_limits()
    import torch
    import torchaudio

    bundle = torchaudio.pipelines.MMS_FA
    dictionary = bundle.get_dict()
    labels = bundle.get_labels()
    free_mb = query_free_vram_mb()
    use_cuda = (device_mode != "cpu") and torch.cuda.is_available() and (device_mode == "gpu" or free_mb >= 1200)
    dev = "cuda" if use_cuda else "cpu"
    try:
        model = bundle.get_model(with_star=True).to(dev).eval()
    except Exception:
        if dev == "cuda":
            dev = "cpu"
            _release_torch_vram()
            model = bundle.get_model(with_star=True).to("cpu").eval()
        else:
            raise
    return model, dictionary, labels, dev


def _score_text_with_mms_ctc(
    audio_16k: np.ndarray,
    spans_spec: list[tuple[float, float, str]],
    device_mode: str = "auto",
    lang_hint: str = "",
) -> Optional[float]:
    """Fast (~0.15-0.30s) MMS_FA phonetic mean score over 1..3 audio slices for symmetric Arbiter & YRC verification."""
    if audio_16k is None or len(audio_16k) < 16000 or not spans_spec:
        return None
    model = None
    try:
        import torch
        import torchaudio.functional as F_ta
        model, dictionary, _labels, dev = _load_mms_fa_model(device_mode)
        valid_chars = set(dictionary.keys()) - {"-", "|", "*"}
        star_id = dictionary.get("*", 0)
        audio_dur = len(audio_16k) / 16000.0
        scores_out: list[float] = []
        for s_t, e_t, text_s in spans_spec:
            s_c = max(0.0, float(s_t))
            e_c = min(audio_dur, float(e_t))
            if e_c - s_c < 1.2 or e_c - s_c > 32.0 or not (text_s or "").strip():
                continue
            pcm = np.ascontiguousarray(audio_16k[int(s_c * 16000) : int(e_c * 16000)], dtype=np.float32)
            if len(pcm) < 16000 or float(np.max(np.abs(pcm))) < 1e-4:
                continue
            is_ja_s = (lang_hint == "ja") or bool(re.search(r"[\u3040-\u30ff]", text_s))
            pairs = _tokenize_and_romanize_line_for_ctc(text_s, valid_chars, is_ja=is_ja_s, lang_hint=lang_hint)
            tok_ids: list[int] = []
            for _d, rom in pairs:
                ids = [dictionary.get(ch, star_id) for ch in rom if ch in dictionary] or [star_id]
                tok_ids.extend(ids)
            if len(tok_ids) < 6:
                continue
            wf = torch.from_numpy(pcm).unsqueeze(0).to(dev)
            with torch.inference_mode():
                em, _ = model(wf)
                logp = torch.log_softmax(em, dim=-1)
            if logp.shape[1] <= len(tok_ids) + 4:
                continue
            targets = torch.tensor([tok_ids], dtype=torch.int32, device=dev)
            aln_path, aln_scores = F_ta.forced_align(logp, targets, blank=0)
            spans = F_ta.merge_tokens(aln_path[0].cpu(), aln_scores[0].exp().cpu())
            if len(spans) == len(tok_ids):
                scores_out.append(float(np.mean([float(sp.score) for sp in spans])))
        return float(np.mean(scores_out)) if scores_out else None
    except Exception:
        return None
    finally:
        if model is not None:
            del model
        _release_torch_vram()


def _select_and_verify_scaffold_shift(
    synced_lines: list[dict],
    candidate_shifts: list[float],
    audio_16k: np.ndarray,
    device_mode: str = "auto",
    max_drift_sec: float = 1.35,
    min_mean_ctc: float = 0.06,
    allow_fine_refine: bool = False,
) -> tuple[Optional[float], bool, dict]:
    """Unified Multi-Candidate Phonetic & Tempo-Drift Scaffold Contract shared by Tier-0 YRC and Layer-2 LRC.
    Loads MMS_FA ONCE (~0.25-0.40s), evaluates up to 4 candidate shifts on 2 temporally separated slices (~15% & ~62%),
    and selects the phonetically verified shift while rejecting wrong-language siblings, parodies, 2-3% sped-up uploads,
    and dense-vocal spoken-intro mis-shifts (e.g. rap hype intros that fool pure energy-envelope FFT correlation!).
    """
    dedup_cands: list[float] = []
    for c_s in (candidate_shifts or []):
        if all(abs(float(c_s) - x) >= 0.20 for x in dedup_cands):
            dedup_cands.append(round(float(c_s), 3))
    if not dedup_cands:
        return None, False, {"reason": "no_candidates"}
    if len(synced_lines) < 10 or len(audio_16k) < 16000 * 20:
        return dedup_cands[0], True, {"reason": "short_skip"}

    model = None
    try:
        import torch
        import torchaudio.functional as F_ta
        model, dictionary, _labels, dev = _load_mms_fa_model(device_mode)
    except Exception:
        return dedup_cands[0], True, {"reason": "mms_unavailable"}

    try:
        audio_dur = len(audio_16k) / 16000.0
        valid_chars = set(dictionary.keys()) - {"-", "|", "*"}
        star_id = dictionary.get("*", 0)
        lang_h_y = detect_lyrics_language([ln.get("text", "") for ln in synced_lines])
        is_ja_y = (lang_h_y == "ja")
        song_spk_keys = _collect_song_speaker_keys(synced_lines)

        n_y = len(synced_lines)
        raw_slices = [
            synced_lines[max(1, int(n_y * 0.15)) : min(n_y, max(4, int(n_y * 0.15) + 4))],
            synced_lines[max(1, int(n_y * 0.62)) : min(n_y, max(4, int(n_y * 0.62) + 4))],
        ]
        # Pre-tokenize slices once so evaluating 2-4 shift candidates is nearly free.
        # Track EVERY line's `(first_tok_idx, expected_start)` inside each slice so onset offset is the robust
        # MEDIAN across all lines in the slice — immune to a single leading vowel ('A'/'I'/'O') snapping to `s_t`!
        prep_slices: list[tuple[float, float, list[int], list[tuple[int, float]]]] = []
        for sl_lns in raw_slices:
            if len(sl_lns) < 2:
                continue
            tok_ids: list[int] = []
            line_anchors: list[tuple[int, float]] = []
            for ln in sl_lns:
                pairs = _tokenize_and_romanize_line_for_ctc(
                    ln.get("text", ""), valid_chars, is_ja=is_ja_y, lang_hint=lang_h_y, valid_speaker_keys=song_spk_keys
                )
                l_start_tok = len(tok_ids)
                for _disp, rom in pairs:
                    ids = [dictionary.get(ch, star_id) for ch in rom if ch in dictionary] or [star_id]
                    tok_ids.extend(ids)
                if len(tok_ids) > l_start_tok:
                    line_anchors.append((l_start_tok, float(ln["start"])))
            if len(tok_ids) >= 8 and line_anchors:
                prep_slices.append((float(sl_lns[0]["start"]), float(sl_lns[-1]["end"]), tok_ids, line_anchors))
        if not prep_slices:
            return dedup_cands[0], True, {"reason": "no_slice_eval"}

        pad_sec = 1.6
        eval_results: list[dict] = []
        for cand_s in dedup_cands[:4]:
            slice_scores: list[float] = []
            slice_offsets: list[float] = []
            wall_hits = 0
            for sl_start, sl_end, tok_ids, line_anchors in prep_slices:
                s_t = max(0.0, sl_start + cand_s - pad_sec)
                e_t = min(audio_dur, sl_end + cand_s + pad_sec)
                if e_t - s_t < 2.0 or e_t - s_t > 28.0:
                    continue
                pcm = np.ascontiguousarray(audio_16k[int(s_t * 16000) : int(e_t * 16000)], dtype=np.float32)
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
                    slice_scores.append(sc_m)
                    frame_dur = (len(pcm) / 16000.0) / float(logp.shape[1])
                    line_offs = [
                        (s_t + float(spans[ti].start) * frame_dur) - (exp_s + cand_s)
                        for ti, exp_s in line_anchors
                    ]
                    off_i = float(np.median(line_offs))
                    slice_offsets.append(off_i)
                    if abs(off_i) >= (pad_sec - 0.12):
                        wall_hits += 1
                except Exception:
                    continue

            if not slice_scores:
                continue
            mean_sc = float(np.mean(slice_scores))
            min_sc = float(np.min(slice_scores))
            drift_delta = abs(slice_offsets[1] - slice_offsets[0]) if len(slice_offsets) >= 2 else 0.0
            med_off = float(np.median(slice_offsets)) if slice_offsets else 0.0
            # Composite rank: phonetic match dominates; penalize tempo drift, boundary clamping, and large
            # residual line-median offset (prevents a +-2s wrong candidate from stealing adjacent phrases!)
            rank_sc = mean_sc
            if len(slice_offsets) >= 2 and drift_delta > max_drift_sec:
                rank_sc -= 0.05
            rank_sc -= 0.025 * wall_hits
            rank_sc -= 0.035 * max(0.0, abs(med_off) - 0.45)
            if abs(cand_s) <= 0.40:
                rank_sc += 0.008  # Gentle zero-shift tie-breaker when candidates are statistically indistinguishable
            eval_results.append({
                "shift": cand_s,
                "mean_ctc": mean_sc,
                "min_ctc": min_sc,
                "drift_delta": drift_delta,
                "med_offset": med_off,
                "offsets": slice_offsets,
                "wall_hits": wall_hits,
                "n_slices": len(slice_scores),
                "rank_sc": rank_sc,
            })

        if not eval_results:
            return dedup_cands[0], True, {"reason": "no_slice_eval"}

        eval_results.sort(key=lambda r: r["rank_sc"], reverse=True)
        best = eval_results[0]
        chosen_shift = float(best["shift"])
        mean_sc = float(best["mean_ctc"])
        min_sc = float(best["min_ctc"])
        drift_delta = float(best["drift_delta"])
        stats = {
            "reason": "ok",
            "shift": chosen_shift,
            "mean_ctc": round(mean_sc, 4),
            "min_ctc": round(min_sc, 4),
            "drift_delta": round(drift_delta, 3),
            "med_offset": round(float(best["med_offset"]), 3),
            "wall_hits": int(best["wall_hits"]),
            "tested_cands": len(eval_results),
        }

        if mean_sc < min_mean_ctc:
            stats["reason"] = "phonetic_mismatch"
            return chosen_shift, False, stats
        if best["n_slices"] >= 2 and min_sc < (min_mean_ctc * 0.55):
            stats["reason"] = "half_song_phonetic_mismatch"
            return chosen_shift, False, stats
        if best["n_slices"] >= 2 and drift_delta > max_drift_sec:
            stats["reason"] = "tempo_drift"
            return chosen_shift, False, stats
        if (
            best["n_slices"] >= 2
            and best["wall_hits"] >= 2
            and (best["offsets"][0] * best["offsets"][1] > 0.0)
        ):
            stats["reason"] = "shift_wall_clamped"
            return chosen_shift, False, stats

        if allow_fine_refine and best["wall_hits"] == 0 and drift_delta <= 1.20:
            fine_adj = max(-1.25, min(1.25, float(best["med_offset"])))
            if abs(fine_adj) >= 0.25:
                chosen_shift = round(chosen_shift + fine_adj, 3)
                stats["refined_shift"] = chosen_shift
        return chosen_shift, True, stats
    finally:
        if model is not None:
            del model
        _release_torch_vram()


def _verify_yrc_phonetic_and_drift(
    yrc_lines: list[dict],
    best_shift: float,
    audio_16k: np.ndarray,
    device_mode: str = "auto",
) -> tuple[bool, dict]:
    """Single-candidate compatibility wrapper around unified `_select_and_verify_scaffold_shift`."""
    _s, ok, st = _select_and_verify_scaffold_shift(
        yrc_lines,
        [best_shift],
        audio_16k,
        device_mode=device_mode,
        max_drift_sec=1.35,
        min_mean_ctc=0.06,
        allow_fine_refine=False,
    )
    return ok, st


def _check_post_ctc_fast_path_health(
    aligned_lines: list[dict],
    scaffold_lines: list[dict],
    min_median_ctc: float = 0.06,
) -> tuple[bool, dict]:
    """Unified Post-CTC Fast-Path Health Gate shared by Layer-1 YouTube CC and Layer-2 LRC fast-paths.
    Blocks both phonetic collapse (low median CTC) AND severe forced-alignment geometric distortion
    (lines crushed to <0.25s, stretched >2.5x into empty/wrong windows, or ripped >3.2s off scaffold).
    """
    if not aligned_lines:
        return False, {"reason": "empty"}
    ctc_vals = [float(ln.get("_ctc_conf") or 0.0) for ln in aligned_lines if ln.get("_ctc_conf") is not None]
    med_ctc = float(np.median(ctc_vals)) if ctc_vals else 1.0
    p25_ctc = float(np.percentile(ctc_vals, 25)) if ctc_vals else 1.0
    if ctc_vals and med_ctc < min_median_ctc:
        return False, {"reason": "low_median_ctc", "median_ctc": round(med_ctc, 4), "p25_ctc": round(p25_ctc, 4)}

    same_len = (len(aligned_lines) == len(scaffold_lines))
    crushed = 0
    stretched = 0
    ripped = 0
    for idx_a, ln in enumerate(aligned_lines):
        dur = max(0.0, float(ln["end"]) - float(ln["start"]))
        syl = max(1.0, estimate_syllable_units(ln.get("text", "")))
        if syl >= 4.0 and dur < 0.25:
            crushed += 1
        scaf_dur = (
            max(0.25, float(scaffold_lines[idx_a]["end"]) - float(scaffold_lines[idx_a]["start"]))
            if same_len
            else None
        )
        if scaf_dur is not None:
            if dur >= max(4.5, scaf_dur * 2.8) and (dur / syl) >= 0.75:
                stretched += 1
        elif dur > max(6.5, syl * 1.15 + 1.8):
            stretched += 1
        if same_len and abs(float(ln["start"]) - float(scaffold_lines[idx_a]["start"])) > 3.2:
            ripped += 1

    distorted = crushed + stretched + ripped
    n_aln = len(aligned_lines)
    stats = {
        "reason": "ok",
        "median_ctc": round(med_ctc, 4),
        "p25_ctc": round(p25_ctc, 4),
        "crushed": crushed,
        "stretched": stretched,
        "ripped": ripped,
        "n_lines": n_aln,
    }
    if n_aln >= 8 and distorted >= max(3, int(n_aln * 0.16)):
        stats["reason"] = "geometric_collapse"
        return False, stats
    if ctc_vals and p25_ctc < 0.035 and distorted >= 2:
        stats["reason"] = "p25_ctc_and_distortion"
        return False, stats
    return True, stats


def _check_synced_scaffold_vocal_coverage(
    synced_lines: list[dict],
    shift: float,
    audio_dur: float,
    db_profile: np.ndarray,
    step_sec: float,
    min_active_sec: float = 15.0,
) -> tuple[bool, float]:
    """Symmetric acoustic coverage verifier shared by Tier-0 YRC and Layer-2 LRC fast-paths:
    1) Uncovered active singing tail after scaffold end < 10.0s (blocks missing final chorus / encore).
    2) Pre-song uncovered active head < 18.0s (allows 5-15s spoken MV intros / live hype count-ins while
       blocking scaffolds that skip Verse 1; phoneme+drift gate independently proves the start point!).
    3) Sustained-vocal tail symmetry (>=4/6 active-frame head & tail filter) matches scaffold span within [-6.0s, +6.0s].
    4) Active vocal hit ratio inside [scaffold_start, track_end] >= 0.85 (blocks mid-song cuts / skipped verses).
    Returns `(passed, active_vocal_hit_ratio)`.
    """
    if not synced_lines or len(db_profile) == 0 or step_sec <= 0.0:
        return True, 1.0
    cov_thr = _adaptive_vocal_threshold_db(db_profile, margin_db=2.0)
    active_mask = db_profile > cov_thr
    active_idxs = np.where(active_mask)[0]
    if len(active_idxs) < int(10.0 / step_sec):
        return False, 0.0

    scaf_first_s = float(synced_lines[0]["start"])
    scaf_last_e = float(synced_lines[-1]["end"])
    head_start = scaf_first_s + shift
    tail_end = scaf_last_e + shift

    # Gate A: Tail uncovered active singing < 10.0s
    t_idx = int((tail_end + 4.0) / step_sec)
    if t_idx < len(db_profile):
        uncov_tail = float(np.sum(active_mask[t_idx:])) * step_sec
        if uncov_tail >= 10.0:
            return False, 0.0

    # Gate B: Pre-song uncovered active head < 18.0s (tolerates spoken hype/MV intros, rejects missing Verse 1)
    h_idx = max(0, min(len(db_profile), int((head_start - 2.0) / step_sec)))
    if h_idx > 0:
        uncov_head = float(np.sum(active_mask[:h_idx])) * step_sec
        if uncov_head >= 18.0:
            return False, 0.0

    first_active_idx = int(active_idxs[0])
    for cand_i in range(int(active_idxs[0]), len(active_mask)):
        w1 = min(len(active_mask), cand_i + 6)
        if active_mask[cand_i] and int(np.sum(active_mask[cand_i:w1])) >= 4:
            first_active_idx = cand_i
            break
    last_active_idx = int(active_idxs[-1])
    for cand_i in range(int(active_idxs[-1]), -1, -1):
        w0 = max(0, cand_i - 5)
        if active_mask[cand_i] and int(np.sum(active_mask[w0 : cand_i + 1])) >= 4:
            last_active_idx = cand_i
            break
    first_active_t = float(first_active_idx) * step_sec
    last_active_t = float(last_active_idx) * step_sec
    audio_vocal_span = max(0.0, last_active_t - first_active_t)
    scaf_span = max(0.0, scaf_last_e - scaf_first_s)
    # Reject scaffolds longer than the whole audio vocal span (wrong-song longer sheet)
    if scaf_span - audio_vocal_span > 6.0:
        return False, 0.0
    # Measure active singing span FROM scaffold start through track end (immune to pre-song spoken hype!)
    eff_start_t = max(first_active_t, head_start - 1.5)
    audio_span_from_scaf = max(0.0, last_active_t - eff_start_t)
    if audio_span_from_scaf - scaf_span > 6.0:
        return False, 0.0

    # Gate C: Active vocal coverage inside [head_start - 1.2s, track_end] >= 0.85
    in_win_start_idx = max(0, min(len(db_profile), int((head_start - 1.2) / step_sec)))
    in_win_active = active_mask.copy()
    if in_win_start_idx > 0:
        in_win_active[:in_win_start_idx] = False
    tot_in_win = int(np.sum(in_win_active))
    if tot_in_win >= int(min_active_sec / step_sec):
        covered_mask = np.zeros(len(db_profile), dtype=bool)
        for ln in synced_lines:
            ns_m = max(0.0, float(ln["start"]) + shift - 1.2)
            ne_m = min(audio_dur, float(ln["end"]) + shift + 1.2)
            covered_mask[int(ns_m / step_sec) : int(ne_m / step_sec) + 1] = True
        hit_ratio = float(np.sum(in_win_active & covered_mask)) / max(1, tot_in_win)
        if hit_ratio < 0.85:
            return False, hit_ratio
        return True, hit_ratio
    return True, 1.0


def _verify_and_shift_yrc_against_vocals(
    yrc_lines: list[dict],
    audio_16k: np.ndarray,
    db_profile: np.ndarray,
    step_sec: float,
    first_onset: float,
    device_mode: str = "auto",
) -> Optional[list[dict]]:
    """Tier 0 Acoustic Gate for Commercial Word-Level NetEase YRC:
    1. Generates multi-peak 20ms FFT shift candidates across [-25s, +25s] (plus 0.0s & onset hypothesis).
    2. Runs Unified Phonetic & Tempo-Drift Contract (`_select_and_verify_scaffold_shift`) to pick the
       phonetically verified shift and reject wrong-language/parody/sped-up uploads.
    3. Enforces symmetric vocal-coverage, half-song word-hit, and Gate-5 internal word-timing quality!
    Returns shifted word-timed lines ONLY if all gates pass; otherwise returns None to fall back cleanly to CTC.
    """
    if not yrc_lines or len(yrc_lines) < 6 or len(audio_16k) < 16000 * 5:
        return None
    if sum(1 for ln in yrc_lines if ln.get("words")) < max(6, int(0.85 * len(yrc_lines))):
        return None

    audio_dur = len(audio_16k) / 16000.0
    db20 = _compute_db_profile_20ms(audio_16k, 0.02)
    n_db20 = len(db20)
    if n_db20 < 250:
        return None

    # Build 20ms active-vocal mask & generate multi-peak FFT shift candidates
    thr20 = _adaptive_vocal_threshold_db(db20, margin_db=0.0)
    active20 = db20 > thr20
    cand_shifts = _estimate_fft_vocal_shift_candidates(
        yrc_lines, audio_dur, db20, active20, max_shift_sec=25.0, use_words=True, first_onset=first_onset
    )
    if not cand_shifts:
        return None

    # Unified Phonetic & Tempo-Drift Shift Selector (replaces blind top-1 FFT shift!)
    best_shift, ph_ok, ph_st = _select_and_verify_scaffold_shift(
        yrc_lines, cand_shifts, audio_16k, device_mode=device_mode,
        max_drift_sec=1.35, min_mean_ctc=0.06, allow_fine_refine=False,
    )
    if best_shift is None or not ph_ok:
        print(
            f"[Lyrics] NetEase YRC rejected by unified phonetic/tempo gate (cands={cand_shifts}, stats={ph_st})",
            file=sys.stderr,
            flush=True,
        )
        return None

    # Gate 1: Shift bound
    if abs(best_shift) > 25.0:
        return None

    # Gate 2, Gate 3 & Gate 4A: Unified symmetric vocal-coverage check (tail < 10s, head < 18s, span <= 6s, hit >= 0.85)
    if len(db_profile) == 0 or step_sec <= 0:
        return None
    cov_ok_yrc, active_vocal_hit_ratio = _check_synced_scaffold_vocal_coverage(
        yrc_lines, best_shift, audio_dur, db_profile, step_sec, min_active_sec=10.0
    )
    if not cov_ok_yrc:
        return None

    # Gate 4B: YRC word-in-vocal ratio >= 0.85 overall AND >= 0.78 in BOTH first & second halves!
    # Dilate active20 by +/-0.16s (8 frames) at margin_db=-1.0 to tolerate soft breathy consonants while
    # strictly rejecting mid-song Story MV dialogue cuts, tempo differences, or live/alt edits!
    soft_act20 = db20 > _adaptive_vocal_threshold_db(db20, margin_db=-1.0)
    pad_f = 8
    kernel = np.ones(2 * pad_f + 1, dtype=np.int32)
    dilated_act20 = np.convolve(soft_act20.astype(np.int32), kernel, mode="same") > 0

    def _word_hit_ratio(sub_lines: list[dict]) -> float:
        tot_f = 0
        hit_f = 0
        for ln in sub_lines:
            for w in (ln.get("words") or []):
                f0 = int(round((float(w["start"]) + best_shift) / 0.02))
                f1 = max(f0 + 1, int(round((float(w["end"]) + best_shift) / 0.02)))
                c0 = max(0, f0)
                c1 = min(n_db20, f1)
                tot_f += (f1 - f0)
                if c1 > c0:
                    hit_f += int(np.sum(dilated_act20[c0:c1]))
        return (hit_f / tot_f) if tot_f > 0 else 0.0

    overall_word_hit = _word_hit_ratio(yrc_lines)
    mid_i = len(yrc_lines) // 2
    first_half_hit = _word_hit_ratio(yrc_lines[:mid_i])
    second_half_hit = _word_hit_ratio(yrc_lines[mid_i:])
    if overall_word_hit < 0.85 or first_half_hit < 0.78 or second_half_hit < 0.78:
        print(
            f"[Lyrics] NetEase YRC rejected by acoustic gate (shift={best_shift:+.2f}s, "
            f"word_hit={overall_word_hit:.2f}, h1={first_half_hit:.2f}, h2={second_half_hit:.2f})",
            file=sys.stderr,
            flush=True,
        )
        return None

    # Gate 5: Internal word-timing integrity & simultaneous duet check (blocks fan-tapped / fake-uniform /
    # dead-freeze / silent-head / compressed-duet YRCs so they route cleanly to 20ms Dual-Track CTC!)
    g5_ok, g5_stats = _yrc_passes_word_quality_gate(yrc_lines, best_shift, db20, thr20)
    if not g5_ok:
        print(
            f"[Lyrics] NetEase YRC rejected by Gate 5 word-quality check (shift={best_shift:+.2f}s, "
            f"crushed={g5_stats['crushed']}/{g5_stats['total_w']} [{g5_stats['crushed_pct']}%], "
            f"unif={g5_stats['unif']}, dead_gaps={g5_stats['dead_gaps']}, "
            f"silent_heads={g5_stats['silent_heads']}, late_heads={g5_stats['late_heads']}[sev={g5_stats['severe_late_heads']}], "
            f"duets={g5_stats['duets']})",
            file=sys.stderr,
            flush=True,
        )
        return None

    # All 6 strict gates PASSED -> emit shifted studio word-level YRC (clean HK KTV speaker roles)!
    out_lines: list[dict] = []
    for ln in yrc_lines:
        ns = round(max(0.0, float(ln["start"]) + best_shift), 2)
        ne = round(min(audio_dur, max(ns + 0.25, float(ln["end"]) + best_shift)), 2)
        ws_out = []
        for w in (ln.get("words") or []):
            ws_t = round(max(ns, min(ne, float(w["start"]) + best_shift)), 3)
            we_t = round(max(ws_t, min(ne, float(w["end"]) + best_shift)), 3)
            ws_out.append({"start": ws_t, "end": we_t, "word": w["word"]})
        if ws_out:
            out_lines.append({"start": ns, "end": ne, "text": ln["text"], "words": ws_out})

    if len(out_lines) < 6:
        return None
    out_lines = _trim_and_split_interlude_spanning_lines(out_lines, db20, thr20)
    out_lines = _normalize_duet_speakers_and_clean_text(out_lines, audio_16k=audio_16k)
    out_lines = _enforce_strict_monotonic_bounds(out_lines, first_onset, audio_dur)
    print(
        f"[Lyrics] Tier 0 NetEase YRC VERIFIED (shift={best_shift:+.2f}s, "
        f"word_hit={overall_word_hit:.2f}, vocal_hit={active_vocal_hit_ratio:.2f}, {len(out_lines)} lines)",
        file=sys.stderr,
        flush=True,
    )
    return out_lines


def _adaptive_vocal_threshold_db(db_profile: np.ndarray, margin_db: float = 0.0) -> float:
    """Compute a mathematically bounded, scale-invariant vocal activity threshold strictly inside (p15, p90).
    Floors digital silence (-120 dB) to -75 dB so studio digital-zero intros never drag threshold down to -60 dB,
    and applies a -52 dB absolute floor so pure-instrumental hiss is never mistaken for human singing!
    """
    if len(db_profile) < 10:
        return -40.0 + margin_db
    clipped = np.maximum(db_profile, -75.0)
    p15 = float(np.percentile(clipped, 15))
    p90 = float(np.percentile(clipped, 90))
    dr = max(0.0, p90 - p15)
    base = max(p15 + 0.30 * dr, p90 - 30.0)
    base = min(base, p15 + 0.55 * dr)
    base = max(base, -52.0)
    return base + margin_db


def _load_audio_16k_mono(audio_path: Path) -> np.ndarray:
    """Ultra-fast 16kHz mono float32 decoder via ffmpeg pipe (~0.15s for 4-min MP3 vs ~2s librosa),
    with automatic librosa fallback if ffmpeg is unavailable.
    """
    ensure_ffmpeg_in_path()
    try:
        res = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-i", str(audio_path),
                "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", "16000", "pipe:1",
            ],
            capture_output=True,
            timeout=30,
            creationflags=CREATE_NO_WINDOW,
        )
        if res.returncode == 0 and len(res.stdout) >= 4:
            n_bytes = (len(res.stdout) // 4) * 4
            return np.frombuffer(res.stdout[:n_bytes], dtype=np.float32).copy()
    except Exception:
        pass
    import librosa
    y, _ = librosa.load(str(audio_path), sr=16000, mono=True)
    return y.astype(np.float32)


def detect_vocal_energy_profile(vocals_path: Path) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Load 16kHz mono vocals + vectorized per-100ms RMS dBFS profile so we know exact silent vs singing regions."""
    try:
        y = _load_audio_16k_mono(vocals_path)
        if len(y) == 0:
            return np.array([], dtype=np.float32), np.array([]), 0.1, 0.0
        hop = 1600  # 0.1s per frame
        n_frames = max(1, len(y) // hop)
        if len(y) >= hop:
            frames = y[: n_frames * hop].reshape(n_frames, hop)
            rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        else:
            rms = np.array([float(np.sqrt(np.mean(y * y) + 1e-12))], dtype=np.float32)
        db = 20.0 * np.log10(rms + 1e-12)
        thr = _adaptive_vocal_threshold_db(db)
        # Find first sustained vocal onset (>= 0.4s active within a 0.6s window so 0.2s cough/click blips never trigger)
        first_onset = 0.0
        for i in range(max(0, len(db) - 6)):
            if db[i] > thr and int(np.sum(db[i : i + 6] > thr)) >= 4:
                first_onset = max(0.0, i * 0.1 - 0.15)
                break
        return y.astype(np.float32), db, 0.1, first_onset
    except Exception:
        return np.array([], dtype=np.float32), np.array([]), 0.1, 0.0


def segment_has_vocal_energy(db_profile: np.ndarray, step_sec: float, start_s: float, end_s: float) -> bool:
    if len(db_profile) == 0:
        return True
    i0 = max(0, int(start_s / step_sec))
    i1 = min(len(db_profile), max(i0 + 1, int(end_s / step_sec) + 1))
    seg_db = db_profile[i0:i1]
    if len(seg_db) == 0:
        return False
    # 85th-percentile energy in segment must exceed song-adaptive vocal threshold
    return float(np.percentile(seg_db, 85)) > _adaptive_vocal_threshold_db(db_profile)


def _split_artist_tokens(artist_name: str) -> list[str]:
    """Split multi-artist & bilingual artist credits (e.g. 'MC 张天赋', 'Eason Chan / 陈奕迅', 'IU (아이유)')
    WITHOUT splitting same-script multi-word names like 'Jay Chou' or 'Taylor Swift'!
    """
    if not artist_name:
        return []
    raw = to_simplified(artist_name)
    # 1) Split on explicit multi-artist delimiters & parenthetical aliases
    parts = re.split(r"[/&,、;·×]|(?:\s+(?:feat\.?|ft\.?|and|with|x)\s+)|[\(\)（）\[\]【】]", raw, flags=re.IGNORECASE)
    tokens: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # 2) Split ONLY across script boundaries (Latin/digits vs CJK/Kana vs Hangul)
        sub_scripts = re.findall(r"[A-Za-z0-9][A-Za-z0-9\s.'-]*[A-Za-z0-9]|[A-Za-z0-9]|[\u4e00-\u9fff\u3040-\u30ff]+|[\uac00-\ud7af]+", p)
        if not sub_scripts:
            sub_scripts = [p]
        for sub in sub_scripts:
            norm = re.sub(r"[\s\W_]+", "", sub).lower()
            if len(norm) >= 2 and norm not in tokens:
                tokens.append(norm)
    return tokens


def _artist_match_level(artist_name: str, yt_title_clean: str) -> float:
    """Return 1.0 for full artist match, 0.55 for partial bilingual/duet token match, 0.0 for no match.
    Pure-Latin tokens <= 4 chars require word boundaries so 'iu' never matches 'stadium' and 'ai' never matches 'official'!
    """
    toks = _split_artist_tokens(artist_name)
    if not toks:
        return 0.0
    y_simp = to_simplified(yt_title_clean or "")
    y_norm = re.sub(r"[\s\W_]+", "", y_simp).lower()
    y_words = re.sub(r"[^\w\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", " ", y_simp).lower()
    if not y_norm:
        return 0.0

    # Check whole artist string first (e.g. "jaychou" in "jaychou..."), but never bypass word-boundary guard for <=4-char Latin names
    a_full = re.sub(r"[\s\W_]+", "", to_simplified(artist_name)).lower()
    is_short_latin_full = bool(re.fullmatch(r"[a-z0-9]+", a_full)) and len(a_full) <= 4
    if len(a_full) >= 4 and not is_short_latin_full and a_full in y_norm:
        return 1.0

    hits = 0
    for tk in toks:
        is_latin_short = bool(re.fullmatch(r"[a-z0-9]+", tk)) and len(tk) <= 4
        if is_latin_short:
            if re.search(rf"(?<![a-z0-9]){re.escape(tk)}(?![a-z0-9])", y_words):
                hits += 1
        elif tk in y_norm:
            hits += 1
    if hits == 0:
        return 0.0
    if hits >= len(toks):
        return 1.0
    return 0.55


_GENERIC_LABEL_CHANNEL_RE = re.compile(
    r"(?:\b(?:warner|universal|sony|emi|avex|jyp|smtown|hybe|yg|cube|starship|1thek|stone\s*music|genie\s*music|"
    r"vevo|records?|entertainment|labels?|tvb|viutv|kkbox|joox|spotify|youtube|first\s*take|tiny\s*desk|chill\s*club|"
    r"music\s*bank|mnet|kbs|mbc|sbs|nhk|bbc|npr)\b|"
    r"華納|华纳|環球|环球|索尼|英皇|滾石|滚石|相信音樂|相信音乐|杰威爾|杰威尔|愛貝克思|爱贝克思|亞神|亚神|海蝶|豐華|丰华|"
    r"唱片|娛樂|娱乐|電視|电视|電台|电台|綜藝|综艺|音樂節目|音乐节目|官方頻道|官方频道|歌詞|歌词)",
    re.IGNORECASE,
)


def _clean_channel_artist_candidates(channel: str) -> list[str]:
    """Extract clean artist-name candidates from a YouTube channel/uploader name (zero hardcoded artist lists).
    Strips universal platform channel suffixes (' - Topic', 'VEVO', 'Official', 'Music', 'Channel', '官方頻道'),
    rejects generic record-label / TV-network / distributor channels so they NEVER falsely satisfy artist_matched,
    and splits bilingual channel names (e.g. 'Yatfung 林一峰' -> ['Yatfung 林一峰', '林一峰', 'Yatfung']).
    """
    raw = (channel or "").strip()
    if not raw:
        return []
    is_topic = bool(re.search(r"\s*-\s*Topic\s*$", raw, flags=re.IGNORECASE))
    if not is_topic and _GENERIC_LABEL_CHANNEL_RE.search(raw):
        return []
    ch = re.sub(r"\s*-\s*Topic\s*$", "", raw, flags=re.IGNORECASE).strip()
    ch = re.sub(
        r"(?:\s*(?:official\s*(?:music\s*)?(?:channel|youtube)?|music\s*channel|vevo|官方頻道|官方音樂頻道|音樂頻道))\s*$",
        "",
        ch,
        flags=re.IGNORECASE,
    ).strip()
    ch = re.sub(r"VEVO$", "", ch, flags=re.IGNORECASE).strip()
    if not ch or len(ch) < 2:
        return []
    out: list[str] = [ch]
    for bp in _split_bilingual_phrase(ch):
        bp_s = bp.strip()
        if len(bp_s) >= 2 and bp_s not in out:
            out.append(bp_s)
    return out


def _track_matches_title(
    track_name: str,
    artist_name: str,
    yt_title_clean: str,
    cand_dur: float = 0.0,
    yt_dur: float = 0.0,
    artist_context: str = "",
) -> float:
    """Score how well a lyrics DB candidate (track_name, artist_name) matches the YouTube video title.
    Preserves 1-char CJK titles (e.g. MC 張天賦 - 抽, 張國榮 - 紅), numeric/year titles (1874/505/2002),
    word-boundary Latin titles (prevents 'el' matching 'adelehello'), bilingual parenthetical aliases,
    version-mismatch penalties, and optional duration proximity!
    """
    raw_track = track_name or ""
    t_base = re.sub(r"[\(\[（【［].*?[\)\]）】］]", "", raw_track).strip() or raw_track
    # Strip embedded "Artist - Song" prefix when a DB entry pasted the full YouTube title into trackName
    if artist_name and " - " in t_base:
        _left, _right = t_base.split(" - ", 1)
        if _right.strip() and _artist_match_level(artist_name, _left) >= 0.99:
            t_base = _right.strip()
    # Also extract non-version, non-media-tag parenthetical alias (e.g. "抽 (Inhale)" -> "Inhale", "밤편지 (Through the Night)")
    # Strictly exclude "(Official Music Video)", "(Official Audio)", "(Lyric Video)", etc. so boilerplate MV tags NEVER match as a song title!
    paren_aliases: list[str] = []
    for pm in re.findall(r"[\(\[（【［]([^()\[\]（）【】［］]{1,48})[\)\]）】］]", raw_track):
        ps = pm.strip()
        if (
            ps
            and not (artist_name and _artist_match_level(artist_name, ps) >= 0.50)
            and not VERSION_TAG_RE.search(ps)
            and not re.search(
                r"\b(?:feat\.?|ft\.?|ver\.?|version|edit|ost|mv|pv|m/v|official|music\s*video|lyric\s*video|lyrics?|video|audio|visualizer|hd|4k|hq|full|clip|stage|performance)\b",
                ps,
                re.IGNORECASE,
            )
        ):
            paren_aliases.append(ps)

    y_simp = to_simplified(yt_title_clean or "")
    y_norm = re.sub(r"[\s\W_]+", "", y_simp).lower()
    if not y_norm:
        return 0.0

    artist_lvl = _artist_match_level(artist_name, yt_title_clean)
    if artist_lvl <= 0.0 and artist_context:
        # Strictly artist-only fallback against cleaned YouTube channel/uploader (NEVER pollutes title matching!)
        artist_lvl = _artist_match_level(artist_name, artist_context)
    artist_matched = artist_lvl > 0.0
    y_words_lower = re.sub(r"[^\w\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", " ", y_simp).lower()

    y_seg_norms = [
        re.sub(r"[^\w\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", " ", to_simplified(sg)).lower().strip()
        for sg in re.split(r"[｜|—–/《》「」『』【】\[\]()（）［］]+|\s+-\s+", yt_title_clean or "")
        if sg and sg.strip()
    ]

    def _score_one_variant(variant: str) -> float:
        v_norm = re.sub(r"[\s\W_]+", "", to_simplified(variant)).lower()
        if not v_norm:
            return 0.0
        is_pure_latin_num = bool(re.fullmatch(r"[a-z0-9]+", v_norm))
        v_words = re.sub(r"[^\w\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", " ", to_simplified(variant)).lower().strip()
        has_cjk_v = bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", v_norm))

        if v_norm == y_norm:
            return 2.0
        if len(v_norm) == 1:
            # Allow famous 1-char CJK song titles (e.g. MC 張天賦-抽, 張國榮-紅, 追, 默, 恋) ONLY when artist matches AND token is isolated!
            # Strictly score BELOW 2-char+ CJK matches (1.18 < 1.42) so a 1-char concert-tour word (e.g. '【念 演唱會】... - 凡星')
            # NEVER hijacks an actual 2-char song title by the same artist!
            if artist_matched and has_cjk_v:
                if re.search(
                    rf"(?:^|[\s《》「」『』【】\[\]()（）［］\-—–/|｜'\"‘’]){re.escape(v_norm)}(?:$|[\s《》「」『』【】\[\]()（）［］\-—–/|｜'\"‘’])",
                    y_simp,
                ):
                    return 1.18
            return 0.0
        def _only_inside_tour_paren(word_pat: str) -> bool:
            no_tour_paren = re.sub(
                r"[\(\[（【][^()\[\]（）【】]*(?:tour|concert|live|album|edition|ost|ver\.?|version|演唱會|巡迴|巡回|專輯|专辑)[^()\[\]（）【】]*[\)\]）】]",
                " ",
                yt_title_clean or "",
                flags=re.IGNORECASE,
            ).lower()
            return not bool(re.search(rf"(?<![a-z0-9]){re.escape(word_pat)}(?![a-z0-9])", no_tour_paren))

        if is_pure_latin_num and len(v_norm) <= 6:
            # Short Latin/numeric titles (505, 1874, 2002, Hello, One, Bad) MUST match on word boundaries;
            # when artist does NOT match, a single English word MUST match a complete title segment;
            # even when artist matches, NEVER match a single word buried ONLY inside a tour/concert parenthetical!
            if v_words and re.search(rf"(?<![a-z0-9]){re.escape(v_words)}(?![a-z0-9])", y_words_lower):
                word_cnt = len(v_words.split())
                if word_cnt == 1 and v_words not in y_seg_norms:
                    if not artist_matched or _only_inside_tour_paren(v_words):
                        return 0.0
                return 1.15 + min(0.35, (word_cnt - 1) * 0.15 + (0.12 if len(v_norm) >= 4 else 0.0))
            return 0.0
        if len(v_norm) >= 2 and v_norm in y_norm:
            if has_cjk_v:
                cjk_len = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", v_norm))
                # Universal 2-char CJK boundary guard (applied EVEN when artist_matched=True so a same-artist song
                # like '晴天' inside '周杰倫 - 雨夜晴天' or '聖所' inside '林俊傑《新歌》聖所世界巡迴演唱會' NEVER hijacks!)
                if cjk_len == 2 and len(v_norm) == 2:
                    is_delimited_2cjk = bool(
                        re.search(
                            rf"(?:^|[\s《》「」『』【】\[\]()（）［］\-—–/|｜'\"‘’・:：,，、]){re.escape(v_norm)}(?:$|[\s《》「」『』【】\[\]()（）［］\-—–/|｜'\"‘’・:：,，、])",
                            y_simp,
                        )
                    )
                    if not is_delimited_2cjk:
                        for cjk_run in re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", y_simp):
                            if v_norm in cjk_run and len(cjk_run) >= (4 if artist_matched else 5):
                                return 0.0
                return 1.20 + min(0.55, cjk_len * 0.11)
            word_cnt = max(1, len(v_words.split()))
            # Word-boundary & complete-segment guard for single English words (also blocks tour-parenthetical hijack!)
            if word_cnt == 1 and v_words:
                if not re.search(rf"(?<![a-z0-9]){re.escape(v_words)}(?![a-z0-9])", y_words_lower):
                    return 0.0
                if v_words not in y_seg_norms and (not artist_matched or _only_inside_tour_paren(v_words)):
                    return 0.0
            return 1.15 + min(0.55, word_cnt * 0.14)

        # Script-aware fuzzy overlap (Hanzi + Kana + Hangul) or per-segment Latin similarity
        cjk_t = set(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", v_norm))
        cjk_y = set(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", y_norm))
        if len(cjk_t) >= 2:
            overlap = len(cjk_t & cjk_y) / len(cjk_t)
            if overlap >= 0.75:
                return overlap
        elif len(v_norm) >= 3:
            segs = [
                re.sub(r"[\s\W_]+", "", s).lower()
                for s in re.split(r"[｜|—–/《》「」『』【】\[\]()（）［］]+|\s+-\s+", yt_title_clean or "")
                if s.strip()
            ]
            best_sim = max((SequenceMatcher(None, v_norm, sg).ratio() for sg in (segs + [y_norm]) if sg), default=0.0)
            if best_sim >= 0.72:
                return best_sim
        return 0.0

    score = _score_one_variant(t_base)
    for alias in paren_aliases:
        al_sc = _score_one_variant(alias)
        if al_sc > score:
            score = al_sc
    if score <= 0.0:
        return 0.0

    # Tiered artist match bonus (full artist match strictly outranks partial token match & unmatched artists!)
    if artist_lvl >= 0.99:
        score += 0.55
    elif artist_lvl > 0.0:
        score += 0.30

    # Orthogonal version scoring:
    # 1) Non-live version variants (Remix/DJ/Cover/Instrumental/Acoustic) ALWAYS incur -0.35 unless the YouTube
    #    title itself explicitly asks for a non-live version (so 'DJ Remix' / '伴奏' NEVER gets a free pass on Live videos!).
    # 2) Live-recording DB entries incur -0.22 so canonical Studio lyrics outrank arbitrary foreign-concert '(Live)'
    #    tracks (whose extra lines are another concert's MC banter), while audio-grounded F1 can still select an exact-match
    #    Live edition when its extra lines ARE sung!
    # 3) Disable duration penalties on live YouTube videos where intro MC talk & encores naturally lengthen the video.
    cand_has_non_live_ver = bool(NON_LIVE_VERSION_TAG_RE.search(raw_track))
    yt_has_non_live_ver = bool(NON_LIVE_VERSION_TAG_RE.search(yt_title_clean or ""))
    cand_is_live = bool(LIVE_RECORDING_TAG_RE.search(raw_track))
    yt_is_live = bool(LIVE_RECORDING_TAG_RE.search(yt_title_clean or ""))
    if cand_has_non_live_ver and not yt_has_non_live_ver:
        score -= 0.35
    elif cand_is_live:
        score -= 0.22
    elif (
        not cand_has_non_live_ver
        and not cand_is_live
        and re.sub(r"[\s\W_]+", "", to_simplified(raw_track)).lower() == re.sub(r"[\s\W_]+", "", to_simplified(t_base)).lower()
    ):
        score += 0.05

    # Duration proximity bonus/penalty when single-song studio YouTube duration is known
    if cand_dur > 0.0 and yt_dur > 0.0 and not yt_is_live:
        diff = abs(cand_dur - yt_dur)
        if diff <= 5.0:
            score += 0.15
        elif diff <= 25.0:
            score += 0.08
        elif diff > 60.0:
            score -= 0.25

    return max(0.0, score)


def _split_bilingual_phrase(seg: str) -> list[str]:
    """Split bilingual title segments like '抽 Inhale', '記憶棉 Pillow Talk', '밤편지 Through the Night'
    into separate script-pure parts (preserving 1-char CJK song titles!).
    """
    if not seg:
        return []
    cjk_parts = re.findall(r"[\u4e00-\u9fff\u3040-\u30ff]+", seg)
    ko_parts = re.findall(r"[\uac00-\ud7af]+(?:\s+[\uac00-\ud7af]+)*", seg)
    lat_parts = re.findall(r"[A-Za-z0-9][A-Za-z0-9\s'&.-]*[A-Za-z0-9]|[A-Za-z0-9]{2,}", seg)
    out: list[str] = []
    # Only emit split parts if segment genuinely mixes >= 2 script groups
    present = int(bool(cjk_parts)) + int(bool(ko_parts)) + int(bool(lat_parts))
    if present < 2:
        return []
    if cjk_parts:
        out.append(" ".join(p.strip() for p in cjk_parts if p.strip()).strip())
    if ko_parts:
        out.append(" ".join(p.strip() for p in ko_parts if p.strip()).strip())
    if lat_parts:
        lat_j = " ".join(p.strip() for p in lat_parts if p.strip()).strip()
        if len(lat_j) >= 2:
            out.append(lat_j)
    return [x for x in out if x]


def _extract_query_candidates(
    title: str,
    track: str = "",
    artist: str = "",
    channel: str = "",
) -> list[str]:
    """Language-agnostic structural title decomposition (zero hardcoded word blacklists).

    1) Structured YouTube Content-ID metadata (`artist + track`, `track`) if present.
    2) Quoted title tokens inside universal quotation brackets (`《》`, `「」`, `『』`, `〈〉`, `［］`, `"..."`, `'...'`).
    3) Bilingual script-boundary splits paired with artist (e.g. 'MC 張天賦 - 抽 Inhale' -> 'MC 張天賦 抽' + 'MC 張天賦 Inhale').
    4) Atomic delimiter-split segments (`｜`, `|`, `—`, `–`, ` - `, `/`, `【】`) + cleaned full title.
    """
    out: list[str] = []

    def _add(s: str, allow_single_cjk: bool = False) -> None:
        val = re.sub(r"\s+", " ", (s or "")).strip()
        if not val:
            return
        if len(val) < 2:
            if not (allow_single_cjk and re.fullmatch(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", val)):
                return
        if val not in out:
            out.append(val)

    # 1) Structured metadata from YouTube (highest signal when populated!)
    if track:
        if artist:
            _add(f"{artist} {track}")
        _add(track, allow_single_cjk=True)

    # 2) Explicitly quoted song titles (including 1-char CJK like 《抽》 and K-Pop single quotes 'Hype Boy')
    quote_pat = (
        r'《([^》]{1,48})》|「([^」]{1,48})」|『([^』]{1,48})』|〈([^〉]{1,48})〉|'
        r'"([^"]{1,48})"|(?<![A-Za-z])\'([^\']{2,48})\'(?![A-Za-z])|‘([^’]{1,48})’'
    )
    quoted_items: list[str] = []
    for m in re.finditer(quote_pat, title or ""):
        inner = next((g for g in m.groups() if g), "")
        if inner:
            ci = clean_search_title(inner)
            if ci:
                quoted_items.append(ci)
                _add(ci, allow_single_cjk=bool(artist))

    # 3) Full cleaned title (keeps artist + song together for standard "Artist - Song" MVs)
    cleaned = clean_search_title(title)
    _add(cleaned)

    # 4) Structural delimiter split (works for ANY concert/TV/cover/multi-language title!)
    # Split on pipes, dashes, slashes, and bracket boundaries — detect artist prefix + bilingual song parts!
    raw_segs = re.split(r"[｜|—–/]+|\s+-\s+|[《》「」『』【】\[\]()（）［］]", title or "")
    seg_cands: list[str] = []
    for seg in raw_segs:
        cs = clean_search_title(seg)
        if not cs or re.fullmatch(r"[\d\s.,:-]+", cs):
            # Keep standalone 3-4 digit numeric song titles like 505 / 1874 / 2002!
            if re.fullmatch(r"\d{2,4}", cs or ""):
                seg_cands.append(cs)
            continue
        if len(cs) >= 2 or re.fullmatch(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", cs):
            seg_cands.append(cs)

    # Pair leading artist segment with bilingual-split parts of the song segment (e.g. "MC 張天賦" + "抽" from "抽 Inhale")
    artist_prefix = artist or (seg_cands[0] if len(seg_cands) >= 2 and len(seg_cands[0]) >= 2 else "")
    if artist_prefix:
        for qi in quoted_items:
            if qi != artist_prefix:
                _add(f"{artist_prefix} {qi}")
        for seg in seg_cands[1:] if not artist else seg_cands:
            if seg == artist_prefix:
                continue
            _add(f"{artist_prefix} {seg}")
            for bp in _split_bilingual_phrase(seg):
                _add(f"{artist_prefix} {bp}")
                if len(bp) >= 2:
                    _add(bp)
        # Also pair cross-script artist sub-tokens (e.g. "MC 張天賦" -> "張天賦 抽") for NetEase precision
        for bp_a in _split_bilingual_phrase(artist_prefix):
            if len(bp_a) >= 2:
                for seg in seg_cands[1:3]:
                    for bp_s in (_split_bilingual_phrase(seg) or [seg]):
                        _add(f"{bp_a} {bp_s}")
    elif channel:
        # Official artist channel upload whose title has ONLY the song name (e.g. title='The Best is Yet to Come',
        # channel='Yatfung 林一峰'): pair cleaned channel artist tokens with the song title for LRCLIB/NetEase precision!
        ch_artists = _clean_channel_artist_candidates(channel)
        base_song = quoted_items[0] if quoted_items else (seg_cands[0] if seg_cands else cleaned)
        if base_song and ch_artists:
            # Prefer CJK artist sub-token first when present (highest NetEase/LRCLIB hit rate for HK/TW/JP/KR artists!)
            ch_ordered = sorted(
                ch_artists,
                key=lambda x: (0 if re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", x) and len(x) <= 8 else 1, len(x)),
            )
            for ch_a in ch_ordered[:3]:
                if ch_a.lower() != base_song.lower():
                    _add(f"{ch_a} {base_song}")

    for cs in reversed(seg_cands):
        _add(cs)
    for cs in seg_cands:
        _add(cs)

    # 5) Script spans fallback (Hanzi, Japanese Kana+Kanji, Korean Hangul)
    for p in sorted(
        set(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]{2,}|[\uac00-\ud7af]{2,}", cleaned)),
        key=len,
        reverse=True,
    ):
        _add(p)

    return out[:12]


def fetch_official_lyrics(
    title: str,
    duration: float,
    yt_desc: str = "",
    yt_track: str = "",
    yt_artist: str = "",
    yt_channel: str = "",
    meta_out: Optional[dict] = None,
) -> tuple[Optional[list[dict]], list[str], str]:
    """Search LRCLIB + NetEase Cloud Music in PARALLEL across all structural title segments.

    Zero hardcoded noise blacklists and zero sequential timeout stalls: LRCLIB & NetEase queries run
    concurrently over a shared HTTP connection pool (~0.8-1.5s total) and strictly score candidates
    against title + track + artist metadata (excluding noisy uploader channel names).
    """
    cleaned = clean_search_title(title)
    # Include RAW title + structured track/artist joined with ' | ' so complete-segment checks preserve boundaries
    # (NEVER dump noisy yt_channel names into title matching — pass channel strictly as artist-only context!)
    match_context = " | ".join(x for x in (title, cleaned, yt_track, yt_artist) if x).strip()
    channel_artist_context = " | ".join(_clean_channel_artist_candidates(yt_channel))
    queries = _extract_query_candidates(title, track=yt_track, artist=yt_artist, channel=yt_channel)

    is_live_or_alt = bool(LIVE_KEYWORDS_RE.search(title)) or bool(LIVE_KEYWORDS_RE.search(yt_desc[:200]))
    is_topic_release = bool(
        (yt_channel or "").strip().endswith(" - Topic")
        or ("Auto-generated by YouTube" in (yt_desc or ""))
    )

    def _cand_artist_level(cand_artist: str) -> float:
        lvl = _artist_match_level(cand_artist or "", match_context)
        if lvl <= 0.0 and channel_artist_context:
            lvl = _artist_match_level(cand_artist or "", channel_artist_context)
        return lvl

    def _is_homonym_artist_mismatch(cand_artist: str, cand_dur: float) -> bool:
        """Authoritative studio release identity guard: prevents indie/unlisted studio songs with common titles
        (e.g. 'LUV TOWN - Merry Go Round', 107s) from being hijacked by a completely different artist's song
        ('MAN WITH A MISSION - Merry-Go-Round', 238s) while preserving translated CJK Topic names (e.g. 'Guo Ding' <-> '郭頂', 0s diff)!
        Also guards non-Topic studio videos with empty yt_artist when cand_artist is completely unmatched and duration differs >30s!
        """
        if is_live_or_alt:
            return False
        if _cand_artist_level(cand_artist) > 0.0:
            return False
        if not (yt_artist or "").strip():
            # Non-Topic single-song studio upload with empty yt_artist: block wildly different-duration homonyms (>30s)
            if duration > 0.0 and cand_dur > 0.0 and abs(cand_dur - duration) > 30.0:
                return True
            return False
        if duration > 0.0 and cand_dur > 0.0 and abs(cand_dur - duration) > 25.0:
            return True
        if is_topic_release and (cand_artist or "").strip():
            yt_has_non_lat = bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", yt_artist))
            ca_has_non_lat = bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", cand_artist))
            if (not yt_has_non_lat) and (not ca_has_non_lat):
                return True
        return False
    best_synced = None
    best_synced_score = 0.0
    best_lines: list[str] = []
    best_source = ""
    best_score = 0.0
    best_artist_matched = False
    best_artist_lvl = 0.0
    best_raw_corrupt_cnt = 0
    # Preserve high-scoring divergent sibling lyric pools (e.g. Cantonese vs Mandarin same-artist/same-title releases
    # like '陳奕迅 - K歌之王') so main() can disambiguate them against actual sung audio instead of guessing!
    candidate_pools: list[dict] = []

    def _source_is_live_recording(src_name: str) -> bool:
        return bool(LIVE_RECORDING_TAG_RE.search(src_name or ""))

    def _record_candidate_pool(
        sc_p: float,
        lines_p: list[str],
        synced_p: Optional[list[dict]],
        src_p: str,
        ar_lvl_p: float,
    ) -> None:
        if sc_p <= 0.0 or len(lines_p) < 6:
            return
        candidate_pools.append({
            "score": float(sc_p),
            "lines": list(lines_p),
            "synced": synced_p,
            "source": src_p,
            "artist_lvl": float(ar_lvl_p),
        })

    ne_headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://music.163.com/"}
    ne_queries: list[str] = []
    for q in queries[:8]:
        qs = to_simplified(q)
        if qs and qs not in ne_queries:
            ne_queries.append(qs)
        if q not in ne_queries:
            ne_queries.append(q)

    lrc_pool: list[dict] = []
    ne_raw_songs: list[dict] = []

    if queries:
        with httpx.Client(timeout=5.0, follow_redirects=True) as client:
            def _query_lrclib(q: str) -> list[dict]:
                try:
                    r = client.get("https://lrclib.net/api/search", params={"q": q})
                    if r.status_code == 200:
                        items = r.json()
                        return items[:10] if isinstance(items, list) else []
                except Exception:
                    pass
                return []

            def _query_netease(q: str) -> list[dict]:
                try:
                    # Use POST /api/cloudsearch/pc (legacy GET /api/search/get silently returns random hot songs under concurrent bursts!)
                    r = client.post(
                        "https://music.163.com/api/cloudsearch/pc",
                        data={"s": q, "type": 1, "limit": 6},
                        headers=ne_headers,
                    )
                    return ((r.json().get("result") or {}).get("songs") or [])[:6]
                except Exception:
                    return []

            # Run LRCLIB + NetEase searches concurrently in one shared pool, collecting in deterministic
            # query order (eliminates network-timing race conditions on tied candidates!).
            with ThreadPoolExecutor(max_workers=8) as ex:
                lrc_futs = [ex.submit(_query_lrclib, q) for q in queries[:8]]
                ne_futs = [ex.submit(_query_netease, q) for q in ne_queries[:8]]
                for f in lrc_futs:
                    lrc_pool.extend(f.result())
                for f in ne_futs:
                    ne_raw_songs.extend(f.result())

            def _unbalanced_paren_count(ls_chk: list[str]) -> int:
                return sum(
                    1 for x in (ls_chk or [])
                    if (x.count("(") + x.count("（")) != (x.count(")") + x.count("）"))
                )

            # 1) Score LRCLIB candidates deterministically (speaker-tagged & clean-paren entries win ties!)
            seen_lrc_ids: set = set()
            lrc_scored: list[tuple[tuple, float, list[str], dict]] = []
            for it in lrc_pool:
                lid = it.get("id")
                if lid is not None:
                    if lid in seen_lrc_ids:
                        continue
                    seen_lrc_ids.add(lid)
                tr_name = it.get("trackName") or ""
                ar_name = it.get("artistName") or ""
                it_dur = float(it.get("duration") or 0.0)
                if _is_homonym_artist_mismatch(ar_name, it_dur):
                    continue
                match_sc = _track_matches_title(
                    tr_name, ar_name, match_context,
                    cand_dur=it_dur, yt_dur=duration,
                    artist_context=channel_artist_context,
                )
                if match_sc > 0.0:
                    pl = (it.get("plainLyrics") or "").strip()
                    sl = (it.get("syncedLyrics") or "").strip()
                    cand_lines = clean_lyric_lines(pl.splitlines()) if pl else clean_lyric_lines([x["text"] for x in parse_lrc(sl)])
                    if len(cand_lines) < 6:
                        continue
                    has_duet = 1 if _pool_duet_tag_count(cand_lines) >= 2 else 0
                    has_sync = 1 if sl else 0
                    unbal_pen = -min(4, _unbalanced_paren_count(cand_lines))
                    corrupt_pen = -1 if ("\ufffc" in pl or "\ufffd" in pl or "\ufffc" in sl or "\ufffd" in sl) else 0
                    sort_key = (round(match_sc, 4), has_duet, corrupt_pen, has_sync, unbal_pen, -int(lid or 0))
                    lrc_scored.append((sort_key, match_sc, cand_lines, it))

            lrc_scored.sort(key=lambda x: x[0], reverse=True)
            for _, match_sc, cand_lines, it in lrc_scored:
                tr_name = it.get("trackName") or ""
                sl = (it.get("syncedLyrics") or "").strip()
                ar_lvl_lrc = _cand_artist_level(it.get("artistName") or "")
                parsed_for_alt = None
                if not is_live_or_alt and sl and duration > 0:
                    _it_d = float(it.get("duration") or 0.0)
                    if _it_d > 0.0 and abs(_it_d - duration) <= 25.0:
                        _p_alt = parse_lrc(sl)
                        if len(_p_alt) >= 6:
                            parsed_for_alt = _p_alt
                if match_sc >= max(1.0, best_score - 0.15):
                    _record_candidate_pool(match_sc, cand_lines, parsed_for_alt, f"LRCLIB ({tr_name})", ar_lvl_lrc)
                cand_has_duet = _pool_duet_tag_count(cand_lines) >= 2
                best_has_duet = _pool_duet_tag_count(best_lines) >= 2
                lrc_duet_upgrade = (
                    cand_has_duet
                    and bool(best_lines)
                    and not best_has_duet
                    and match_sc >= best_score - 0.15
                    and (
                        _pools_are_same_song(best_lines, cand_lines)
                        or _lyric_similarity(" ".join(best_lines[:14]), " ".join(cand_lines[:14])) >= 0.45
                    )
                )
                lrc_would_lose_duet = (not cand_has_duet) and best_has_duet
                if not lrc_would_lose_duet and (match_sc > best_score or lrc_duet_upgrade):
                    best_score = max(best_score, match_sc)
                    best_lines = cand_lines
                    best_source = f"LRCLIB ({tr_name})"
                    best_artist_lvl = ar_lvl_lrc
                    best_artist_matched = (ar_lvl_lrc >= 0.99)
                    _raw_pl_sl = (it.get("plainLyrics") or "") + (it.get("syncedLyrics") or "")
                    best_raw_corrupt_cnt = _raw_pl_sl.count("\ufffc") + _raw_pl_sl.count("\ufffd")
                    if best_synced_score < best_score - 0.05 or (
                        lrc_duet_upgrade
                        and best_synced is not None
                        and _pool_duet_tag_count([x.get("text", "") for x in best_synced]) < 2
                    ):
                        best_synced = None
                        best_synced_score = 0.0

                if not is_live_or_alt and sl and duration > 0 and match_sc >= best_score - 0.05:
                    it_dur = float(it.get("duration") or 0.0)
                    # Allow up to +/-25s for Official MVs with intro/outro logos; main() enforces strict 3-layer acoustic span checks!
                    if it_dur > 0.0 and abs(it_dur - duration) <= 25.0:
                        parsed = parsed_for_alt if parsed_for_alt is not None else parse_lrc(sl)
                        if len(parsed) >= 6:
                            sync_has_duet = _pool_duet_tag_count([x.get("text", "") for x in parsed]) >= 2
                            cur_sync_has_duet = (
                                best_synced is not None
                                and _pool_duet_tag_count([x.get("text", "") for x in best_synced]) >= 2
                            )
                            sync_would_lose_duet = (not sync_has_duet) and (cur_sync_has_duet or _pool_duet_tag_count(best_lines) >= 2)
                            if not sync_would_lose_duet and (
                                best_synced is None
                                or match_sc > best_synced_score
                                or (sync_has_duet and not cur_sync_has_duet)
                            ):
                                best_synced = parsed
                                best_synced_score = match_sc
                                if match_sc >= best_score:
                                    best_source = "LRCLIB"
                                    best_score = match_sc
                                    if not best_lines:
                                        best_lines = clean_lyric_lines([x["text"] for x in parsed])

            # 2) Score NetEase candidates and fetch top lyrics (also allows upgrading synced LRC on equal score!)
            ne_candidates: list[tuple[float, dict]] = []
            seen_ne_ids: set = set()
            for s in ne_raw_songs:
                sid = s.get("id")
                if not sid or sid in seen_ne_ids:
                    continue
                seen_ne_ids.add(sid)
                tr_name = s.get("name") or ""
                ar_list = s.get("ar") or s.get("artists") or []
                ar_name = " / ".join((a.get("name") or "") for a in ar_list if a.get("name"))
                ne_dur = float(s.get("dt") or s.get("duration") or 0.0) / 1000.0
                if _is_homonym_artist_mismatch(ar_name, ne_dur):
                    continue
                sc = _track_matches_title(
                    tr_name, ar_name, match_context,
                    cand_dur=ne_dur, yt_dur=duration,
                    artist_context=channel_artist_context,
                )
                if sc > 0.0:
                    ne_candidates.append((sc, s))

            ne_candidates.sort(key=lambda x: (round(x[0], 4), -int(x[1].get("id") or 0)), reverse=True)
            best_synced_is_yrc = False

            top_ne_cands = ne_candidates[:6]
            for ne_idx, (sc, s) in enumerate(top_ne_cands):
                # Unified Collect Phase: NEVER break early while high-scoring candidates remain in top_ne_cands
                # so Cross-Candidate Consensus & Audio-Grounded Edition Selection see the full candidate pool!
                can_upgrade_lrc = (not is_live_or_alt) and (best_synced is None) and (sc >= best_score - 0.05)
                can_upgrade_yrc = (not is_live_or_alt) and (not best_synced_is_yrc) and (sc >= max(1.0, best_score * 0.65))
                can_upgrade_duet = (sc >= best_score - 0.15) and bool(best_lines) and (_pool_duet_tag_count(best_lines) < 2)
                can_check_sibling = (sc >= max(1.0, best_score - 0.30))
                if sc <= best_score and not can_upgrade_lrc and not can_upgrade_yrc and not can_upgrade_duet and not can_check_sibling:
                    break
                try:
                    lr = client.get(
                        "https://music.163.com/api/song/lyric",
                        params={"id": s["id"], "lv": -1, "yv": -1, "tv": -1},
                        headers=ne_headers,
                    )
                    lr_json = lr.json()
                    yrc_raw = (lr_json.get("yrc") or {}).get("lyric", "")
                    lrc = (lr_json.get("lrc") or {}).get("lyric", "")
                    ne_dur = float(s.get("dt") or s.get("duration") or 0.0) / 1000.0
                    dur_ok = (duration > 0.0 and ne_dur > 0.0 and abs(ne_dur - duration) <= 25.0)
                    ne_ar_str = " / ".join((a.get("name") or "") for a in (s.get("ar") or s.get("artists") or []) if a.get("name"))
                    ne_ar_lvl = _cand_artist_level(ne_ar_str)

                    # Parse LRC upfront (also support un-timestamped plain NetEase lyrics when lrc has no [mm:ss]!)
                    parsed_lrc = parse_lrc(lrc) if lrc else []
                    ne_plain_lines: list[str] = []
                    if len(parsed_lrc) >= 6:
                        ne_clean_lines = clean_lyric_lines([x["text"] for x in parsed_lrc])
                    elif lrc and not re.search(r"\[\d+:\d+", lrc):
                        cand_plain = clean_lyric_lines(lrc.splitlines())
                        if len(cand_plain) >= 6 and not any("暂无歌词" in ln or "暫無歌詞" in ln for ln in cand_plain[:3]):
                            ne_plain_lines = cand_plain
                            ne_clean_lines = cand_plain
                        else:
                            ne_clean_lines = []
                    else:
                        ne_clean_lines = []
                    lrc_has_duet_tags = _pool_duet_tag_count(ne_clean_lines) >= 2
                    lrc_censor_cnt = censor_mask_score(ne_clean_lines)
                    best_censor_cnt = censor_mask_score(best_lines)

                    # Tier 0: Prefer NetEase commercial word-level YRC when studio track duration matches,
                    # UNLESS YRC is censored ('***') while an uncensored source exists, OR YRC loses duet tags!
                    parsed_yrc = parse_yrc(yrc_raw) if (yrc_raw and not is_live_or_alt) else []
                    if len(parsed_yrc) >= 6 and dur_ok:
                        yrc_clean = clean_lyric_lines([x["text"] for x in parsed_yrc])
                        yrc_censor_cnt = censor_mask_score(yrc_clean)
                        yrc_eff_sc = sc - (0.35 if yrc_censor_cnt >= 2 else 0.0)
                        if sc >= max(1.0, best_score - 0.30):
                            _record_candidate_pool(yrc_eff_sc, yrc_clean, parsed_yrc, f"NetEase YRC ({s.get('name') or ''})", ne_ar_lvl)
                        yrc_has_duet_tags = _pool_duet_tag_count(yrc_clean) >= 2
                        existing_has_duet_tags = _pool_duet_tag_count(best_lines) >= 2
                        yrc_would_lose_duet_tags = (not yrc_has_duet_tags) and (lrc_has_duet_tags or existing_has_duet_tags)
                        yrc_would_censor = (yrc_censor_cnt >= 2) and bool(best_lines) and (best_censor_cnt == 0)
                        yrc_would_truncate = (
                            (bool(best_lines) and _cand_truncates_same_song(best_lines, yrc_clean))
                            or (bool(ne_clean_lines) and _cand_truncates_same_song(ne_clean_lines, yrc_clean))
                        )
                        if not yrc_would_lose_duet_tags and not yrc_would_truncate and not yrc_would_censor:
                            if yrc_eff_sc > best_score:
                                best_score = yrc_eff_sc
                                best_lines = yrc_clean
                                best_source = f"NetEase YRC ({s.get('name') or ''})"
                                best_artist_lvl = ne_ar_lvl
                                best_artist_matched = (ne_ar_lvl >= 0.99)
                                best_synced = parsed_yrc
                                best_synced_score = yrc_eff_sc
                                best_synced_is_yrc = True
                            elif can_upgrade_yrc and yrc_censor_cnt == 0:
                                # Content guard when NetEase title scored below LRCLIB (prevents wrong-song YRC hijack!)
                                content_ok = (
                                    (sc >= best_score - 0.05)
                                    or (not best_lines)
                                    or (_lyric_similarity(" ".join(best_lines[:14]), " ".join(yrc_clean[:14])) >= 0.45)
                                )
                                if content_ok:
                                    best_synced = parsed_yrc
                                    best_synced_score = sc
                                    best_synced_is_yrc = True
                                    if (not best_lines) or (_unbalanced_paren_count(best_lines) > _unbalanced_paren_count(yrc_clean)):
                                        best_lines = yrc_clean

                    if len(parsed_lrc) < 6 and len(ne_plain_lines) < 6:
                        continue
                    parsed = parsed_lrc if len(parsed_lrc) >= 6 else None
                    lrc_eff_sc = sc - (0.35 if lrc_censor_cnt >= 2 else 0.0)
                    if sc >= max(1.0, best_score - 0.30):
                        _record_candidate_pool(
                            lrc_eff_sc, ne_clean_lines,
                            (parsed if (parsed is not None and not is_live_or_alt and dur_ok) else None),
                            f"NetEase ({s.get('name') or ''})",
                            ne_ar_lvl,
                        )
                    # Re-evaluate duet upgrade right here in case YRC above populated untagged best_lines!
                    ne_src_name = f"NetEase ({s.get('name') or ''})"
                    ne_is_live_src = _source_is_live_recording(ne_src_name)
                    best_is_live_src = _source_is_live_recording(best_source)
                    ne_raw_corrupt_cnt = (lrc or "").count("\ufffc") + (lrc or "").count("\ufffd")
                    can_upgrade_duet_now = (sc >= best_score - 0.15) and bool(best_lines) and (_pool_duet_tag_count(best_lines) < 2)
                    prefer_cleaner_tie = (
                        (lrc_eff_sc >= best_score - 0.02)
                        and bool(best_lines)
                        and (not (ne_is_live_src and not best_is_live_src))
                        and (
                            _unbalanced_paren_count(best_lines) > _unbalanced_paren_count(ne_clean_lines)
                            or (best_censor_cnt >= 2 and lrc_censor_cnt == 0)
                            or (best_raw_corrupt_cnt > 0 and ne_raw_corrupt_cnt == 0)
                        )
                    )
                    prefer_duet_upgrade = (
                        can_upgrade_duet_now
                        and lrc_has_duet_tags
                        and (
                            _pools_are_same_song(best_lines, ne_clean_lines)
                            or _lyric_similarity(" ".join(best_lines[:14]), " ".join(ne_clean_lines[:14])) >= 0.45
                        )
                    )
                    lrc_would_lose_duet_tags = (not lrc_has_duet_tags) and (_pool_duet_tag_count(best_lines) >= 2)
                    lrc_would_censor = (lrc_censor_cnt >= 2) and bool(best_lines) and (best_censor_cnt == 0)
                    lrc_would_truncate = bool(best_lines) and _cand_truncates_same_song(best_lines, ne_clean_lines)
                    # Studio-Canon + Corroborated Completeness Invariant: NEVER "upgrade" clean studio lyrics into
                    # a foreign-concert '(Live)' DB track or uncorroborated single-source banter bloat!
                    prefer_complete_upgrade = (
                        (sc >= best_score - 0.15)
                        and bool(best_lines)
                        and (not (ne_is_live_src and not best_is_live_src))
                        and _is_corroborated_completeness_upgrade(
                            ne_clean_lines, best_lines, [p["lines"] for p in candidate_pools]
                        )
                    )
                    if not lrc_would_lose_duet_tags and not lrc_would_truncate and not lrc_would_censor and (
                        lrc_eff_sc > best_score or prefer_cleaner_tie or prefer_duet_upgrade or prefer_complete_upgrade
                    ):
                        best_score = max(best_score, lrc_eff_sc)
                        best_lines = ne_clean_lines
                        best_source = ne_src_name
                        best_artist_lvl = ne_ar_lvl
                        best_artist_matched = (ne_ar_lvl >= 0.99)
                        best_raw_corrupt_cnt = ne_raw_corrupt_cnt
                        if parsed is not None and not is_live_or_alt and dur_ok and (
                            not best_synced_is_yrc or prefer_duet_upgrade or (best_censor_cnt >= 2 and lrc_censor_cnt == 0)
                        ):
                            best_synced = parsed
                            best_synced_score = lrc_eff_sc
                            best_synced_is_yrc = False
                        elif best_synced_score < best_score - 0.05 or (
                            prefer_duet_upgrade
                            and best_synced is not None
                            and _pool_duet_tag_count([x.get("text", "") for x in best_synced]) < 2
                        ):
                            best_synced = None
                            best_synced_score = 0.0
                            best_synced_is_yrc = False
                    elif parsed is not None and not lrc_would_lose_duet_tags and not lrc_would_censor and can_upgrade_lrc and dur_ok:
                        best_synced = parsed
                        best_synced_score = lrc_eff_sc
                        if not best_lines:
                            best_lines = ne_clean_lines
                except Exception:
                    continue

            # 2B) Targeted Duet-Tag Upgrade Pass (first-principles fix for duet songs & live covers where the
            #     most popular LRCLIB/NetEase release is untagged while a speaker-tagged duet LRC sits at rank 6..18
            #     or under '<track> 合唱' / '<track> duet'!):
            if (
                best_lines
                and _pool_duet_tag_count(best_lines) < 2
                and _is_collab_duet_title(match_context, yt_artist, yt_channel)
            ):
                m_bt = re.search(r"\(([^()]{1,60})\)\s*$", best_source or "")
                base_tr = (m_bt.group(1).strip() if m_bt else (queries[0] if queries else "")).strip()
                base_tr_s = to_simplified(base_tr)
                duet_qs: list[str] = []
                if base_tr_s:
                    has_cjk_tr = bool(re.search(r"[\u4e00-\u9fff]", base_tr_s))
                    duet_qs.append(f"{base_tr_s} 合唱" if has_cjk_tr else f"{base_tr_s} duet")
                    duet_qs.append(base_tr_s)
                if duet_qs:
                    extra_songs: list[dict] = []
                    for dq in duet_qs:
                        try:
                            r_dq = client.post(
                                "https://music.163.com/api/cloudsearch/pc",
                                data={"s": dq, "type": 1, "limit": 15},
                                headers=ne_headers,
                            )
                            extra_songs.extend(((r_dq.json().get("result") or {}).get("songs") or [])[:15])
                        except Exception:
                            pass
                    checked_ids = {s.get("id") for _, s in ne_candidates[:6] if s.get("id")}
                    seen_extra: set = set()
                    duet_cands: list[tuple[int, float, dict]] = []
                    for es in extra_songs:
                        esid = es.get("id")
                        if not esid or esid in checked_ids or esid in seen_extra:
                            continue
                        seen_extra.add(esid)
                        etr = es.get("name") or ""
                        ear_list = es.get("ar") or es.get("artists") or []
                        ear = " / ".join((a.get("name") or "") for a in ear_list if a.get("name"))
                        edur = float(es.get("dt") or es.get("duration") or 0.0) / 1000.0
                        if _is_homonym_artist_mismatch(ear, edur):
                            continue
                        esc = _track_matches_title(
                            etr, ear, match_context, cand_dur=edur, yt_dur=duration,
                            artist_context=channel_artist_context,
                        )
                        if esc >= max(0.8, best_score - 0.35):
                            is_multi_ar = 1 if len(ear_list) >= 2 else 0
                            duet_cands.append((is_multi_ar, round(esc, 4), es))
                    duet_cands.sort(key=lambda x: (x[0], x[1], -int(x[2].get("id") or 0)), reverse=True)
                    best_duet_pick = None
                    best_duet_rank = (-1, -1, -1.0)
                    for _, esc, es in duet_cands[:10]:
                        try:
                            lr_d = client.get(
                                "https://music.163.com/api/song/lyric",
                                params={"id": es["id"], "lv": -1, "yv": -1, "tv": -1},
                                headers=ne_headers,
                            ).json()
                            lrc_d = (lr_d.get("lrc") or {}).get("lyric", "")
                            parsed_d = parse_lrc(lrc_d) if lrc_d else []
                            if len(parsed_d) < 6:
                                continue
                            clean_d = clean_lyric_lines([x["text"] for x in parsed_d])
                            tag_cnt_d = _pool_duet_tag_count(clean_d)
                            if tag_cnt_d < 2:
                                continue
                            if not (
                                _pools_are_same_song(best_lines, clean_d)
                                or _lyric_similarity(" ".join(best_lines[:14]), " ".join(clean_d[:14])) >= 0.45
                            ):
                                continue
                            # Rank by structural duet richness: explicit counterpoints + speaker tags + line completeness
                            cp_cnt_d = sum(
                                1 for x in clean_d
                                if DUET_INLINE_COUNTERPOINT_RE.match(x) or DUET_PAREN_SPEAKER_LINE_RE.match(x)
                            )
                            rank_d = (tag_cnt_d + 4 * cp_cnt_d, len(clean_d), round(esc, 4))
                            if rank_d > best_duet_rank:
                                best_duet_rank = rank_d
                                best_duet_pick = (es, esc, parsed_d, clean_d)
                        except Exception:
                            continue
                    if best_duet_pick is not None:
                        es, esc, parsed_d, clean_d = best_duet_pick
                        edur = float(es.get("dt") or es.get("duration") or 0.0) / 1000.0
                        dur_ok_d = (duration > 0.0 and edur > 0.0 and abs(edur - duration) <= 25.0)
                        best_lines = clean_d
                        best_source = f"NetEase Duet ({es.get('name') or ''})"
                        if not is_live_or_alt and dur_ok_d:
                            best_synced = parsed_d
                            best_synced_score = max(best_synced_score, esc)
                            best_synced_is_yrc = False
                        elif best_synced is not None and _pool_duet_tag_count([x.get("text", "") for x in best_synced]) < 2:
                            best_synced = None
                            best_synced_score = 0.0
                            best_synced_is_yrc = False

    # 3) Unified YouTube Description fusion (applies symmetrically across BOTH NetEase and LRCLIB!):
    #    Catches 改詞版 / parodies / brand-new tracks, official duet MVs with artist-published speaker labels,
    #    AND uncensored/typo-free official label descriptions when ANY DB source censored or altered lyrics
    #    (strictly preserving verified Tier-0 NetEase YRC and duet speaker tags!).
    if yt_desc and (
        not best_lines
        or _pool_duet_tag_count(best_lines) < 2
        or not best_artist_matched
        or best_synced is None
        or (not best_synced_is_yrc)
        or (censor_mask_score(best_lines) >= 2)
    ):
        desc_lines = extract_lyrics_from_description(yt_desc)
        if desc_lines:
            _record_candidate_pool(max(1.0, best_score), desc_lines, None, "YouTube Description", best_artist_lvl)
            def _cjk_line_frac(ls_p: list[str]) -> float:
                if not ls_p:
                    return 0.0
                return sum(1 for x in ls_p if re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", x)) / len(ls_p)

            desc_cjk = _cjk_line_frac(desc_lines) >= 0.45
            best_cjk = _cjk_line_frac(best_lines) >= 0.45 if best_lines else desc_cjk
            ctx_has_cjk = bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", match_context))
            cross_script_hijack = (
                bool(best_lines)
                and (not best_artist_matched)
                and len(desc_lines) >= 10
                and (desc_cjk != best_cjk)
                and (desc_cjk == ctx_has_cjk)
            )
            desc_same_song = bool(best_lines) and _sources_represent_same_song(best_lines, desc_lines, min_completeness=0.90)
            desc_richer_duet = (
                _has_verified_duet_tags(desc_lines)
                and _sources_represent_same_song(best_lines, desc_lines)
                and (
                    _pool_duet_tag_count(best_lines) < 2
                    or (best_synced is None and _pool_duet_tag_count(desc_lines) > _pool_duet_tag_count(best_lines) + 2)
                )
            )
            desc_chars = sum(len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) for x in desc_lines)
            best_chars = sum(len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) for x in best_lines) if best_lines else 0
            best_is_censored = censor_mask_score(best_lines) >= 2 and censor_mask_score(desc_lines) == 0
            desc_uncensored_upgrade = (
                desc_same_song
                and len(desc_lines) >= 12
                and (not best_synced_is_yrc or best_is_censored)
                and not _cand_truncates_same_song(best_lines, desc_lines)
                and ((_pool_duet_tag_count(best_lines) < 2) or (_pool_duet_tag_count(desc_lines) >= 2))
                and desc_chars >= int(best_chars * 0.94)
                and (
                    best_is_censored
                    or _cand_truncates_same_song(desc_lines, best_lines)
                    or (best_source.startswith("NetEase") and _lyric_similarity(" ".join(best_lines), " ".join(desc_lines)) < 0.96)
                )
            )
            if not best_lines or cross_script_hijack:
                best_lines = desc_lines
                best_source = "YouTube Description"
                if cross_script_hijack:
                    best_synced = None
                    best_synced_score = 0.0
                    best_synced_is_yrc = False
            elif desc_richer_duet:
                best_lines = desc_lines
                best_source = "YouTube Description (Official Duet)"
                if best_synced is not None and _pool_duet_tag_count([x.get("text", "") for x in best_synced]) < 2:
                    best_synced = None
                    best_synced_score = 0.0
                    best_synced_is_yrc = False
            elif desc_uncensored_upgrade:
                best_lines = desc_lines
                best_source = "YouTube Description (Official)"
                best_synced = None
                best_synced_score = 0.0
                best_synced_is_yrc = False

    # 4) Same-Song Corroborated Completeness Monotonicity Invariant:
    #    Upgrades an abridged lyric sheet (e.g. missing repeated final choruses due to band-alias score gap)
    #    to a complete same-song sheet in `candidate_pools` ONLY when extra lines are corroborated (either
    #    repeated within the song or confirmed by >=2 independent sources — NEVER single-source banter bloat!).
    if best_lines and candidate_pools:
        best_is_live_s4 = _source_is_live_recording(best_source)
        all_pool_sheets = [p["lines"] for p in candidate_pools]
        for cp in sorted(candidate_pools, key=lambda x: x["score"], reverse=True):
            if cp["score"] < 0.90:
                continue
            if _source_is_live_recording(cp.get("source", "")) and not best_is_live_s4:
                continue
            c_lns = cp["lines"]
            if _is_corroborated_completeness_upgrade(c_lns, best_lines, all_pool_sheets):
                print(
                    f"[Lyrics] Corroborated completeness upgrade: abridged ({best_source}, {len(best_lines)}L) -> complete ({cp['source']}, {len(c_lns)}L).",
                    file=sys.stderr,
                    flush=True,
                )
                best_lines = c_lns
                best_source = cp["source"]
                best_synced = cp.get("synced")
                best_synced_score = cp["score"] if best_synced else 0.0
                break

    if isinstance(meta_out, dict):
        # Only bypass Semantic Identity Gate for YouTube Description when it was ALREADY corroborated by a DB match
        # ('YouTube Description (Official...)') — raw solo-fallback YouTube Descriptions still run Semantic Identity check
        # so non-lyric tracklists / bios / show descriptions can NEVER masquerade as lyrics!
        meta_out["artist_matched"] = bool(
            best_artist_matched or best_source.startswith("YouTube Description (Official")
        )
        meta_out["artist_lvl"] = float(best_artist_lvl)
        meta_out["source"] = best_source
        # Collect up to 3 divergent sibling pools (e.g. Cantonese vs Mandarin) AND up to 3 meaningfully distinct
        # same-song editions (e.g. Studio vs Live album vs YT Description) for audio-grounded Acoustic F1 selection!
        alt_pools: list[dict] = []
        same_song_editions: list[dict] = []
        if best_lines and candidate_pools:
            seen_pools: list[list[str]] = [best_lines]
            seen_editions: list[list[str]] = [best_lines]
            best_blob_ed = " ".join(best_lines)
            for cp in sorted(candidate_pools, key=lambda x: x["score"], reverse=True):
                if cp["score"] < max(1.0, best_score - 0.30):
                    continue
                c_lns = cp["lines"]
                is_same_song_as_best = (
                    _pools_are_same_song(best_lines, c_lns)
                    or _lyric_similarity(" ".join(best_lines[:12]), " ".join(c_lns[:12])) >= 0.45
                )
                if is_same_song_as_best:
                    if len(same_song_editions) < 3:
                        # Record only meaningfully distinct same-song editions (different wording or >=12% length diff)
                        c_blob_ed = " ".join(c_lns)
                        len_diff_r = abs(len(c_lns) - len(best_lines)) / float(max(1, len(best_lines)))
                        if (
                            (_lyric_similarity(best_blob_ed, c_blob_ed) < 0.90 or len_diff_r >= 0.12)
                            and all(_lyric_similarity(" ".join(se), c_blob_ed) < 0.94 for se in seen_editions)
                        ):
                            seen_editions.append(c_lns)
                            same_song_editions.append({
                                "lines": c_lns,
                                "source": cp.get("source", ""),
                                "is_live_src": _source_is_live_recording(cp.get("source", "")),
                            })
                    continue
                if any(
                    _pools_are_same_song(sp, c_lns)
                    or _lyric_similarity(" ".join(sp[:12]), " ".join(c_lns[:12])) >= 0.45
                    for sp in seen_pools
                ):
                    continue
                seen_pools.append(c_lns)
                alt_pools.append(cp)
                if len(alt_pools) >= 3:
                    break
        meta_out["alt_pools"] = alt_pools
        meta_out["same_song_editions"] = same_song_editions
    return best_synced, best_lines, best_source


def _extract_bracketed_titles(title: str) -> list[str]:
    """Extract quoted/bracketed segments using paired delimiters so nested quotes
    (e.g. 《唯獨不可敗給名為「我」的你》《戀愛腦之死》) and 1-char CJK titles (《抽》) are never truncated!
    """
    if not title:
        return []
    found: list[str] = []
    # Prefer outer book-title brackets 《...》 first; fall back to 「」/『』/""/'' if fewer than 2 《》 exist
    outer_books = [m.strip() for m in re.findall(r"《([^《》]{1,48})》", title) if m.strip()]
    if len(outer_books) >= 2:
        found.extend(outer_books)
    else:
        for pat in (
            r"《([^《》]{1,48})》",
            r"「([^「」]{1,48})」",
            r"『([^『』]{1,48})』",
            r"\"([^\"]{2,48})\"",
            r"(?<![A-Za-z])'([^']{2,48})'(?![A-Za-z])",
            r"‘([^’]{1,48})’",
        ):
            for m in re.findall(pat, title):
                s = m.strip()
                if s:
                    found.append(s)
    return list(dict.fromkeys(found))


def _extract_artist_hint_outside_brackets(title: str) -> str:
    """Extract non-bracketed artist context from multi-song titles like '《CHILL CLUB》 晚安莉莉《Song A》《Song B》'."""
    stripped = re.sub(r"《[^《》]*》|「[^「」]*」|『[^『』]*』|\"[^\"]*\"|'[^']*'|‘[^’]*’|[\[\(【（［][^\]\)】）］]*[\]\)】）］]", " ", title or "")
    stripped = re.sub(r"[^\w\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\s.'-]+", " ", stripped)
    stripped = clean_search_title(stripped)
    return stripped if 2 <= len(stripped) <= 32 else ""


def fetch_multi_song_lyrics_from_title(title: str, duration: float, yt_artist: str = "") -> list[list[str]]:
    """Generic multi-song lookup for long videos containing >=2 songs in the title —
    works for BOTH bracketed titles ('《Song A》《Song B》', '「A」「B」') AND unbracketed multi-song titles
    (e.g. '陳奕迅 今日 黑擇明', 'Adele - Hello / Someone Like You').
    Zero hardcoded blacklists: preserves artist hint, queries each piece in parallel, and deduplicates by lyric content.
    """
    if not title:
        return []
    pieces = _extract_bracketed_titles(title)
    artist_hint = (yt_artist or "").strip() or _extract_artist_hint_outside_brackets(title)
    if len(pieces) >= 2:
        if duration > 0.0 and duration < 240.0 and not MASHUP_KEYWORDS_RE.search(title):
            return []
        query_pieces = pieces[:6]
    else:
        # Unbracketed multi-song video (e.g. 8-min 2-song mashup/medley)
        if duration < 320.0 and not MASHUP_KEYWORDS_RE.search(title):
            return []
        cleaned = clean_search_title(title)
        has_cjk_only = bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff]", cleaned)) and not bool(re.search(r"[A-Za-z]{3,}", cleaned))
        # Only split on spaces for CJK-only titles (e.g. '陳奕迅 今日 黑擇明'); English/Korean split ONLY on explicit separators!
        sep_pat = r"[\s/|｜+＋、,&]+|\s*[-—–]\s*" if has_cjk_only else r"[/|｜+＋、,&]+|\s+[-—–x×]\s+"
        raw_toks = [
            t.strip()
            for t in re.split(sep_pat, cleaned)
            if len(t.strip()) >= 2 and not re.fullmatch(r"[\d.:-]+", t.strip())
        ]
        if len(raw_toks) < 2:
            return []
        query_pieces = []
        prefix_artist = raw_toks[0] if len(raw_toks) >= 3 else ""
        if prefix_artist and not artist_hint:
            artist_hint = prefix_artist
        for tok in raw_toks[1:] if prefix_artist else raw_toks:
            if tok not in query_pieces:
                query_pieces.append(tok)
        query_pieces = query_pieces[:6]

    def _lookup_one(piece: str) -> list[str]:
        try:
            _, lines, _ = fetch_official_lyrics(piece, 0.0, "", yt_artist=artist_hint)
            return lines if len(lines) >= 8 else []
        except Exception:
            return []

    pools: list[list[str]] = []
    seen_fps: set[str] = set()
    with ThreadPoolExecutor(max_workers=min(4, len(query_pieces))) as ex:
        results = list(ex.map(_lookup_one, query_pieces))
    for lines in results:
        if not lines:
            continue
        fp = "".join(_norm_lyrics_cmp(x) for x in lines[:4])[:40]
        if fp and fp not in seen_fps:
            seen_fps.add(fp)
            pools.append(lines)
    return pools if len(pools) >= 2 else []


def _pcm16_wav_bytes(y: np.ndarray, sr: int = 16000) -> bytes:
    y16 = np.clip(y * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(y16.tobytes())
    return buf.getvalue()


def shazam_scan_and_fetch_lyrics(
    audio_16k: np.ndarray,
    db_profile: np.ndarray,
    step_sec: float,
    inst_path: Optional[Path] = None,
    scan_mashup: bool = False,
) -> tuple[list[str], list[dict]]:
    """Use free shazamio acoustic fingerprinting to identify song(s) even when YouTube title has NO song name
    or when the video is a multi-song Mashup / Medley (up to 15 min)!
    Returns (combined_official_lines, identified_tracks_list).
    """
    if len(audio_16k) < 16000 * 8:
        return [], []
    try:
        from shazamio import Shazam
    except Exception:
        return [], []

    # Mix instrumental + vocals if inst_path is available locally (10x faster & more accurate Shazam lock!)
    probe_audio = audio_16k
    if inst_path and inst_path.exists():
        try:
            yi = _load_audio_16k_mono(inst_path)
            n = min(len(audio_16k), len(yi))
            if n > 16000 * 8:
                probe_audio = np.clip(audio_16k[:n] + yi[:n], -1.0, 1.0).astype(np.float32)
        except Exception:
            pass

    total_sec = len(probe_audio) / 16000.0
    clip_sec = 10.0

    # Pick smart active probe timestamps
    if scan_mashup:
        step_probe = 25.0 if total_sec <= 360 else max(35.0, total_sec / 16.0)
        offsets = []
        t_cur = 10.0
        while t_cur + clip_sec < total_sec and len(offsets) < 16:
            if segment_has_vocal_energy(db_profile, step_sec, t_cur, t_cur + clip_sec):
                offsets.append(t_cur)
            t_cur += step_probe
        if not offsets:
            offsets = [min(total_sec * 0.25, max(0.0, total_sec - clip_sec))]
    else:
        # Single song: probe 2 active singing windows (fast ~0.5-1.5s!)
        cands = [total_sec * 0.25, total_sec * 0.55, total_sec * 0.12]
        offsets = []
        for t_c in cands:
            if t_c + clip_sec < total_sec and segment_has_vocal_energy(db_profile, step_sec, t_c, t_c + clip_sec):
                offsets.append(t_c)
            if len(offsets) >= 2:
                break
        if not offsets:
            offsets = [max(0.0, min(total_sec * 0.3, total_sec - clip_sec))]

    async def _run_probes() -> list[dict]:
        sem = asyncio.Semaphore(3)

        async with Shazam() as shazam:
            async def _probe_one(off_sec: float) -> Optional[dict]:
                s0 = int(off_sec * 16000)
                s1 = min(len(probe_audio), int((off_sec + clip_sec) * 16000))
                wav_b = _pcm16_wav_bytes(probe_audio[s0:s1], 16000)
                async with sem:
                    try:
                        res = await asyncio.wait_for(shazam.recognize(wav_b), timeout=14.0)
                    except Exception:
                        return None
                tr = (res or {}).get("track") or {}
                tr_title = (tr.get("title") or "").strip()
                tr_artist = (tr.get("subtitle") or "").strip()
                if not tr_title:
                    return None
                # Also grab embedded official lyrics directly from Shazam response if present!
                shz_lyrics: list[str] = []
                for sec in (tr.get("sections") or []):
                    if sec.get("type") == "LYRICS" and isinstance(sec.get("text"), list):
                        shz_lyrics = clean_lyric_lines(sec["text"])
                        break
                return {"offset": round(off_sec, 1), "title": tr_title, "artist": tr_artist, "shz_lyrics": shz_lyrics}

            results = await asyncio.gather(*[_probe_one(o) for o in offsets])
            return [r for r in results if r]

    try:
        hits = asyncio.run(_run_probes())
    except Exception as exc:
        print(f"[Lyrics] Shazam scan error: {exc}", flush=True)
        return [], []

    # Deduplicate unique tracks chronologically
    seen_keys: set[str] = set()
    unique_tracks: list[dict] = []
    for h in sorted(hits, key=lambda x: x["offset"]):
        key = _norm_lyrics_cmp(re.sub(r"[\(\[（【].*?[\)\]）】]", "", h["title"]))
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        unique_tracks.append(h)

    if not unique_tracks:
        return [], []

    print(
        "[Lyrics] Shazam identified %d track(s): %s"
        % (len(unique_tracks), ", ".join(f"{t['artist']} - {t['title']} @{t['offset']}s" for t in unique_tracks)),
        flush=True,
    )

    # Fetch 100% official lyrics for every identified song and preserve per-track pools (zero split-brain)!
    combined_lines: list[str] = []
    for tr in unique_tracks:
        query_title = f"{tr['artist']} {tr['title']}".strip()
        _, lines, _ = fetch_official_lyrics(query_title, 0.0)
        if not lines:
            _, lines, _ = fetch_official_lyrics(tr["title"], 0.0)
        if not lines and tr.get("shz_lyrics"):
            lines = tr["shz_lyrics"]
        if lines:
            tr["official_lines"] = list(lines)
            combined_lines.extend(lines)

    return combined_lines, unique_tracks


def _is_lexically_informative_phrase(norm_s: str, min_alpha: int = 4, min_unique: int = 3) -> bool:
    """Information-theoretic lexical-entropy filter for database lyric identification:
    Pure digit counts ('12345678', '2345678') and 1-2 character repetitive vocables ('啦啦啦啦啦', 'lalalala', 'ooooooh')
    carry near-zero song-identifying entropy and match thousands of unrelated songs; require >=min_alpha non-digit
    characters AND >=min_unique distinct lexical characters.
    """
    alpha = re.sub(r"[0-9]+", "", norm_s or "")
    return len(alpha) >= min_alpha and len(set(alpha)) >= min_unique


def search_official_lyrics_pools_by_sung_phrases(asr_segs: list[dict], artist_hint: str = "") -> list[list[str]]:
    """Identify unknown song(s) inside a Mashup / Live Cover / Acoustic Medley directly from sung lyric phrases!
    Parallelized across probes using shared httpx.Client; handles CJK, Japanese, Korean, and English safely,
    prefers artist-matched & duet-speaker-tagged originals over untagged solo covers, and returns distinct
    per-song pools (`list[list[str]]`) so multi-song discoveries never smash together!
    """
    cands = []
    for s in asr_segs:
        txt = (s.get("text") or "").strip()
        n_txt = _norm_lyrics_cmp(txt)
        is_cjk_seg = bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff]", txt))
        max_len = 22 if is_cjk_seg else 48
        if 5 <= len(n_txt) <= max_len and _is_lexically_informative_phrase(n_txt, min_alpha=5, min_unique=4):
            cands.append(txt)
    if not cands:
        return []

    n_probes = min(6, len(cands))
    if len(cands) <= n_probes:
        probes = cands
    else:
        idxs = sorted({int(round(i * (len(cands) - 1) / (n_probes - 1))) for i in range(n_probes)})
        probes = [cands[i] for i in idxs]

    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://music.163.com/"}
    asr_blob = "".join(_norm_lyrics_cmp(s["text"]) for s in asr_segs)

    def _probe_search(client: httpx.Client, q: str) -> list[dict]:
        qs = to_simplified(q) if not _is_non_chinese_cjk(q) else q
        try:
            r = client.post(
                "https://music.163.com/api/cloudsearch/pc",
                data={"s": qs, "type": 1006, "limit": 4},
                headers=headers,
            )
            return ((r.json().get("result") or {}).get("songs") or [])[:4]
        except Exception:
            return []

    seen_song_ids: set[int] = set()
    best_by_title: dict[str, tuple[float, int, str, str, list[str]]] = {}
    title_order: list[str] = []

    with httpx.Client(timeout=7.0, follow_redirects=True) as client:
        with ThreadPoolExecutor(max_workers=min(6, len(probes))) as ex:
            probe_results = list(ex.map(lambda q: _probe_search(client, q), probes))

        for songs in probe_results:
            for s in songs:
                sid = s.get("id")
                tr_name = s.get("name") or ""
                base_t_raw = re.sub(r"[\(\[（【［].*?[\)\]）】］]", "", tr_name)
                base_t = _norm_lyrics_cmp(to_simplified(base_t_raw)) or str(sid)
                if not sid or sid in seen_song_ids:
                    continue
                seen_song_ids.add(sid)
                try:
                    lr = client.get(
                        "https://music.163.com/api/song/lyric",
                        params={"id": sid, "lv": 1, "tv": -1},
                        headers=headers,
                    )
                    lrc = (lr.json().get("lrc") or {}).get("lyric", "")
                    if not lrc:
                        continue
                    parsed = parse_lrc(lrc)
                    lines = clean_lyric_lines([x["text"] for x in parsed])
                    if len(lines) < 6:
                        continue
                    # Bidirectional Script & Coverage Verification:
                    # Measure BOTH pool precision (pool lines matched by ASR) AND audio/ASR recall
                    # (DISTINCT informative ASR segments matched by pool!) so a 1-phrase collision like
                    # counting '一二三四五六七八' matching 22 repetitive calisthenics lines can NEVER hijack a song!
                    hit_lines = 0
                    sim_mass = 0.0
                    cjk_pool_lines = 0
                    cjk_hit_lines = 0
                    valid_pool_lines = 0
                    spk_tagged_cnt = 0
                    valid_asr_idxs = [
                        ai for ai, seg in enumerate(asr_segs)
                        if len(_norm_lyrics_cmp(seg.get("text", ""))) >= 4
                        and _is_lexically_informative_phrase(_norm_lyrics_cmp(seg.get("text", "")), min_alpha=4, min_unique=3)
                    ]
                    matched_asr_idxs: set[int] = set()
                    for ln in set(lines):
                        if _iter_duet_spk_matches(ln):
                            spk_tagged_cnt += 1
                        sung_ln = INLINE_SPEAKER_TAG_RE.sub("", ln).strip()
                        nln = _norm_lyrics_cmp(sung_ln)
                        if len(nln) < 4 or not _is_lexically_informative_phrase(nln, min_alpha=4, min_unique=3):
                            continue
                        valid_pool_lines += 1
                        is_cjk_ln = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff]", sung_ln)) >= 4
                        if is_cjk_ln:
                            cjk_pool_lines += 1
                        best_seg_sim = 0.0
                        sim_thr_ln = 0.45 if is_cjk_ln else 0.52
                        for ai, seg in enumerate(asr_segs):
                            stxt = seg.get("text", "")
                            s_val = _lyric_similarity(stxt, sung_ln)
                            if s_val > best_seg_sim:
                                best_seg_sim = s_val
                            if s_val >= sim_thr_ln or (is_cjk_ln and nln[:4] in _norm_lyrics_cmp(stxt)):
                                matched_asr_idxs.add(ai)
                        prefix_hit = bool(is_cjk_ln and nln[:4] in asr_blob)
                        if prefix_hit or best_seg_sim >= sim_thr_ln:
                            hit_lines += 1
                            # Continuous similarity mass distinguishes exact originals ('付出的機智'=1.0)
                            # from partial/typo covers ('全為你付出的心意'=0.5) even when both pass prefix_hit!
                            sim_mass += max(best_seg_sim, 0.40 if (prefix_hit and nln in asr_blob) else 0.20)
                            if is_cjk_ln:
                                cjk_hit_lines += 1
                    artists = "/".join((a.get("name") or "") for a in (s.get("ar") or s.get("artists") or []))
                    ar_bonus = (3.5 * _artist_match_level(artists, artist_hint)) if artist_hint else 0.0
                    # Bidirectional script & coverage consistency:
                    # 1) A predominantly CJK song MUST match >=3 CJK lines (never rescue CJK song from EN banter).
                    # 2) Conversely, predominantly CJK audio MUST NOT be hijacked by a non-CJK/English song!
                    asr_cjk_chars = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff]", asr_blob))
                    asr_cjk_ratio = float(asr_cjk_chars) / max(1.0, float(len(asr_blob)))
                    cjk_script_ok = (cjk_pool_lines < max(4, int(0.40 * max(1, valid_pool_lines)))) or (cjk_hit_lines >= 3)
                    if asr_cjk_chars >= 20 and asr_cjk_ratio >= 0.50:
                        if cjk_pool_lines < max(3, int(0.35 * max(1, valid_pool_lines))) or cjk_hit_lines < 3:
                            cjk_script_ok = False
                    precision = float(hit_lines) / max(1.0, float(valid_pool_lines))
                    valid_asr_cnt = max(1, len(valid_asr_idxs))
                    asr_cov = float(len(matched_asr_idxs)) / float(valid_asr_cnt)
                    # Reverse-direction ASR recall gate: require matching DISTINCT sung segments, not 1 phrase
                    # colliding with 20 repetitive lines of an unrelated chant/exercise track!
                    min_asr_hits = 2 if valid_asr_cnt <= 5 else (3 if valid_asr_cnt <= 14 else max(4, int(0.12 * valid_asr_cnt)))
                    if len(matched_asr_idxs) < min_asr_hits:
                        continue
                    # Reject bloated mega-medley tracks (>=90 unique lines with <14% precision, e.g. 14-song compilations)
                    # so foreign songs from a mega-medley can NEVER pollute a single song!
                    if valid_pool_lines >= 90 and precision < 0.14:
                        continue
                    # Parody / alternate-language cover guard: require high BIDIRECTIONAL coverage
                    # (both pool precision >= 35% AND sung audio coverage >= 22%) so an unrelated song
                    # or original-language lyrics can NEVER hijack a parody / translyric cover!
                    is_parody_hint = bool(artist_hint and PARODY_OR_ALT_LANG_RE.search(artist_hint))
                    if is_parody_hint and (precision < 0.35 or asr_cov < 0.22):
                        continue
                    min_req_hits = 3 if (ar_bonus > 0.0 and not is_parody_hint) else max(4, int(0.18 * max(1, valid_pool_lines)))
                    if cjk_script_ok and hit_lines >= min_req_hits:
                        duet_bonus = 2.0 if spk_tagged_cnt >= 2 else 0.0
                        cover_pen = -0.35 if re.search(r"(翻唱|cover|dj版|remix|伴奏|原唱)", tr_name, re.IGNORECASE) else 0.0
                        # Precision & similarity-mass weighted score: prefers exact complete originals over covers/medleys
                        rank_sc = (0.65 * float(hit_lines) + 0.35 * sim_mass) * (0.55 + 0.45 * precision) + ar_bonus + duet_bonus + cover_pen
                        prev_best = best_by_title.get(base_t)
                        if prev_best is None:
                            title_order.append(base_t)
                            best_by_title[base_t] = (rank_sc, hit_lines, artists, tr_name, lines)
                        elif rank_sc > prev_best[0]:
                            best_by_title[base_t] = (rank_sc, hit_lines, artists, tr_name, lines)
                except Exception:
                    continue

    # Emit rescued pools strictly sorted by quality (rank_sc descending) AND deduplicated by lyric content
    # so a lower-scoring broken user cover (e.g. Trad/Simp variant) can NEVER beat or block the complete original!
    ranked_entries = sorted(best_by_title.values(), key=lambda x: (-x[0], -x[1]))
    rescued_pools: list[list[str]] = []
    rescued_sets: list[set[str]] = []
    for _, hit_lines, artists, tr_name, lines in ranked_entries:
        c_set = {
            _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))
            for x in lines
            if len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) >= 4
        }
        if c_set and any(
            (len(c_set & es) / max(1, min(len(c_set), len(es)))) >= 0.45 for es in rescued_sets
        ):
            continue
        print(
            f"[Lyrics] Phrase-search rescued song: {artists} - {tr_name} (matched {hit_lines} lines)",
            flush=True,
        )
        rescued_pools.append(lines)
        if c_set:
            rescued_sets.append(c_set)
    return rescued_pools


def search_official_lyrics_by_sung_phrases(asr_segs: list[dict], artist_hint: str = "") -> list[str]:
    pools = search_official_lyrics_pools_by_sung_phrases(asr_segs, artist_hint=artist_hint)
    return [ln for p in pools for ln in p]


def _get_yt_js_runtimes() -> dict:
    runtimes: dict = {}
    for name, fallbacks in (
        ("deno", [Path.home() / ".deno" / "bin" / "deno.exe"]),
        ("node", [Path("C:/Program Files/nodejs/node.exe"), Path("C:/Program Files (x86)/nodejs/node.exe")]),
        ("bun", [Path.home() / ".bun" / "bin" / "bun.exe"]),
    ):
        found = shutil.which(name)
        if not found:
            for fb in fallbacks:
                if fb.exists():
                    found = str(fb)
                    break
        if found:
            runtimes[name] = {"path": found}
    return {"js_runtimes": runtimes} if runtimes else {}


def _get_yt_cookie_opts() -> dict:
    cookies_file = BASE_DIR / "cookies.txt"
    if cookies_file.exists() and cookies_file.stat().st_size > 0:
        return {"cookiefile": str(cookies_file)}
    ff_prof = BASE_DIR / ".yt_firefox_profile"
    if (ff_prof / "cookies.sqlite").exists():
        return {"cookiesfrombrowser": ("firefox", str(ff_prof), None, None)}
    return {}


def _pick_youtube_subtitle_lang(subs: dict, title: str = "", video_lang: str = "", description: str = "") -> Optional[str]:
    """Select the YouTube human subtitle track that actually matches the SONG'S language (exact or BCP-47 prefix).
    Never forces Chinese fan translations onto English/Japanese/Korean MVs and never falls back to arbitrary languages!
    """
    if not isinstance(subs, dict) or not subs:
        return None
    keys = list(subs.keys())

    def _find_prefix(prefixes: list[str]) -> Optional[str]:
        for pref in prefixes:
            pl = pref.lower()
            for k in keys:
                if k.lower() == pl:
                    return k
            for k in keys:
                kl = k.lower()
                if kl.startswith(pl + "-") or kl.startswith(pl + "_"):
                    return k
        return None

    v_low = (video_lang or "").strip().lower()
    t = title or ""
    has_kana = bool(re.search(r"[\u3040-\u30ff]", t))
    has_hangul = bool(re.search(r"[\uac00-\ud7af]", t))
    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", t))

    # When video_lang is missing, check opening description (first 300 non-space chars) for Japanese Kana / Korean Hangul
    # EVEN when title contains Kanji (e.g. 'LiSA - 紅蓮華 / THE FIRST TAKE', '炎', '怪物' — Kanji has zero Kana in title
    # but Japanese descriptions have abundant Kana, preventing Chinese translation CC from hijacking Japanese songs!).
    desc_lang_hint = ""
    if not v_low and not (has_kana or has_hangul) and description:
        d_head = re.sub(r"https?://\S+", "", description[:450])
        d_clean = re.sub(r"[\s\W_]+", "", d_head)[:300]
        if len(d_clean) >= 20:
            d_total = len(d_clean)
            if len(re.findall(r"[\u3040-\u30ff]", d_clean)) / d_total >= 0.12:
                desc_lang_hint = "ja"
            elif len(re.findall(r"[\uac00-\ud7af]", d_clean)) / d_total >= 0.12:
                desc_lang_hint = "ko"
            elif (not has_cjk) and len(re.findall(r"[\u4e00-\u9fff]", d_clean)) / d_total >= 0.25:
                desc_lang_hint = "zh"

    if v_low.startswith("yue") or (v_low.startswith("zh") and ("hk" in v_low)):
        prefs = ["yue-HK", "yue", "zh-HK", "zh-Hant", "zh-TW", "zh"]
    elif v_low.startswith("zh"):
        prefs = ["zh-Hant", "zh-TW", "zh-HK", "zh-Hans", "zh-CN", "zh", "yue"]
    elif v_low.startswith("ja") or has_kana or desc_lang_hint == "ja":
        prefs = ["ja", "ja-JP"]
    elif v_low.startswith("ko") or has_hangul or desc_lang_hint == "ko":
        prefs = ["ko", "ko-KR"]
    elif desc_lang_hint == "zh":
        prefs = ["yue-HK", "yue", "zh-HK", "zh-Hant", "zh-TW", "zh"]
    elif v_low and len(v_low) >= 2 and not v_low.startswith("en"):
        # Explicit non-English video_lang (e.g. 'es', 'fr', 'de', 'vi', 'id', 'pt', 'it', 'th', 'ru') MUST take
        # precedence over Latin title heuristics so Spanish/French/Vietnamese MVs are NEVER hijacked by 'en' CC!
        v_base = v_low.split("-")[0].split("_")[0]
        prefs = [v_low, v_base]
    elif v_low.startswith("en") or (not has_cjk and re.search(r"[A-Za-z]{3,}", t)):
        prefs = ["en", "en-US", "en-GB"]
    elif has_cjk:
        prefs = ["yue-HK", "yue", "zh-HK", "zh-Hant", "zh-TW", "zh"]
    else:
        prefs = ["en", "yue-HK", "zh-HK", "zh-Hant", "zh-TW", "zh", "ja", "ko"]

    return _find_prefix(prefs)


def _download_json3_subtitles(json3_url: str, chosen_lang: str) -> Optional[list[dict]]:
    if not json3_url:
        return None
    try:
        from urllib.parse import urlparse
        u = urlparse(json3_url)
        host = (u.hostname or "").lower()
        if u.scheme != "https" or not (
            host == "youtube.com"
            or host.endswith(".youtube.com")
            or host.endswith(".googlevideo.com")
        ):
            return None
        r = httpx.get(json3_url, timeout=10, follow_redirects=False)
        if r.status_code != 200:
            return None
        data = r.json()
        cl = (chosen_lang or "").lower()
        is_zh = cl.startswith(("zh", "yue"))
        is_ja = cl.startswith("ja")
        is_ko = cl.startswith("ko")
        pref_script = "ja" if is_ja else ("ko" if is_ko else ("zh" if is_zh else "en"))
        non_lyric_cue_re = re.compile(r"^[\[\(（【][^\]\)）】]{1,32}[\]\)）】]$")

        # Stage 1: Merge JSON3 rolling `aAppend: 1` events into their active `wWinId` utterance so rolling captions
        # never explode into hundreds of 1-word lines!
        merged_events: list[dict] = []
        last_by_win: dict[int, dict] = {}
        for ev in data.get("events") or []:
            segs = ev.get("segs")
            if not segs:
                continue
            raw_piece = "".join(s.get("utf8", "") for s in segs)
            if not raw_piece or not raw_piece.strip():
                continue
            wid = int(ev.get("wWinId") or 0)
            t_ms = int(ev.get("tStartMs") or 0)
            d_ms = int(ev.get("dDurationMs") or 4000)
            if ev.get("aAppend") and wid in last_by_win and (t_ms - last_by_win[wid]["tStartMs"]) <= 6000:
                prev_ev = last_by_win[wid]
                prev_ev["raw_text"] += raw_piece
                prev_ev["endMs"] = max(prev_ev["endMs"], t_ms + max(500, d_ms))
            else:
                rec = {
                    "wWinId": wid,
                    "tStartMs": t_ms,
                    "endMs": t_ms + max(500, d_ms),
                    "raw_text": raw_piece,
                }
                merged_events.append(rec)
                last_by_win[wid] = rec

        # Stage 2: Detect song-wide stacked bilingual tracks (>=30% multi-line cross-script cues) vs monolingual
        # tracks with occasional code-switched lines (e.g. "我的世代叫做千禧年\nFresh white tee" — keep BOTH lines!).
        n_nonempty = 0
        n_cross_stacked = 0
        for ev in merged_events:
            sub_ls = [ln.strip() for ln in ev["raw_text"].strip().splitlines() if ln.strip()]
            if not sub_ls:
                continue
            n_nonempty += 1
            if len(sub_ls) >= 2 and len({_line_script_kind(sl) for sl in sub_ls}) >= 2:
                n_cross_stacked += 1
        is_bilingual_stacked_track = (n_nonempty >= 6) and (n_cross_stacked >= max(4, int(n_nonempty * 0.30)))

        # Also detect multi-window (`wWinId`) dual-script translation tracks (e.g. wWinId=1 original + wWinId=2 translation
        # staggered by >=150ms!) and keep ONLY the single window matching `pref_script`.
        win_scripts: dict[int, list[str]] = {}
        for ev in merged_events:
            sk = _line_script_kind(ev["raw_text"])
            if sk != "other":
                win_scripts.setdefault(ev["wWinId"], []).append(sk)
        drop_wins: set[int] = set()
        if len(win_scripts) >= 2:
            dom_by_win: dict[int, str] = {}
            for wid, sks in win_scripts.items():
                if len(sks) >= 4:
                    top_s = max(set(sks), key=sks.count)
                    if sks.count(top_s) / len(sks) >= 0.70:
                        dom_by_win[wid] = top_s
            if len(set(dom_by_win.values())) >= 2:
                keep_wids = [wid for wid, ds in dom_by_win.items() if ds == pref_script]
                if keep_wids:
                    drop_wins = {wid for wid in dom_by_win if wid not in keep_wids}

        lines: list[dict] = []
        for ev in merged_events:
            if ev["wWinId"] in drop_wins:
                continue
            raw_joined = ev["raw_text"].strip()
            if not raw_joined:
                continue
            sub_lines = [ln.strip() for ln in raw_joined.splitlines() if ln.strip()]
            start_s = round(ev["tStartMs"] / 1000.0, 2)
            end_s = round(max(start_s + 0.5, ev["endMs"] / 1000.0), 2)
            if len(sub_lines) >= 2:
                sub_kinds = [_line_script_kind(sl) for sl in sub_lines]
                if len(set(sub_kinds)) >= 2:
                    if is_bilingual_stacked_track:
                        pick_i = _select_primary_bilingual_idx(
                            sub_lines,
                            preferred_script=pref_script,
                            is_ja=is_ja,
                            is_ko=is_ko,
                            is_zh=is_zh,
                        )
                        sub_lines = [sub_lines[pick_i]]
                    else:
                        # Code-switched monolingual track (e.g. CJK + EN hook in one cue): preserve BOTH lines cleanly!
                        n_sp = len(sub_lines)
                        span_s = max(0.5, end_s - start_s)
                        for si, sl_part in enumerate(sub_lines):
                            t_p = _clean_inline_lyric_markup(re.sub(r"\s+", " ", sl_part).strip(), strip_unmatched=True)
                            if (
                                not t_p
                                or non_lyric_cue_re.match(t_p)
                                or LEGAL_BOILERPLATE_RE.search(t_p)
                                or HALLUCINATION_RE.search(t_p)
                                or SECTION_HEADER_RE.match(t_p)
                                or _is_instrumental_placeholder(t_p)
                            ):
                                continue
                            ps = round(start_s + span_s * (si / n_sp), 2)
                            pe = round(max(ps + 0.35, start_s + span_s * ((si + 1) / n_sp)), 2)
                            lines.append({
                                "start": ps,
                                "end": pe,
                                "text": to_hk_traditional(t_p) if is_zh else t_p,
                                "words": [],
                            })
                        continue
            raw_joined = " ".join(sub_lines)
            has_music_note = bool(re.search(r"[♪♫♬♩🎵🎶]", raw_joined))
            bracket_spk = ""
            m_brk_spk = re.match(r"^\s*\[([^\[\]]{1,24})\]\s*(?=[♪♫♬♩🎵🎶])", raw_joined)
            if m_brk_spk:
                cand_spk = m_brk_spk.group(1).strip()
                if cand_spk and not re.fullmatch(
                    r"(?:music|instrumental|singing|applause|cheering|laughter|groans?|groaning|sighs?|chattering|crowd|intro|outro|chorus|verse|bridge|solo|sfx|sound|noise|audio)",
                    cand_spk,
                    re.IGNORECASE,
                ):
                    bracket_spk = cand_spk
            text = re.sub(r"\s+", " ", raw_joined.replace("\n", " ")).strip()
            text = _clean_inline_lyric_markup(text, strip_unmatched=True)
            if (
                not text
                or non_lyric_cue_re.match(text)
                or LEGAL_BOILERPLATE_RE.search(text)
                or HALLUCINATION_RE.search(text)
                or SECTION_HEADER_RE.match(text)
                or _is_instrumental_placeholder(text)
            ):
                continue
            entry_j3: dict = {
                "start": start_s,
                "end": end_s,
                "text": to_hk_traditional(text) if is_zh else text,
                "words": [],
                "_has_music_note": has_music_note,
            }
            if bracket_spk:
                entry_j3["_bracket_speaker"] = bracket_spk
            lines.append(entry_j3)
        lines.sort(key=lambda x: x["start"])
        # Musical-Caption Track Contract: when YouTube CC systematically marks sung lyrics with ♪/♫
        # (>=8 lines and >=55% of cues carry music notes), strip non-♪ spoken movie dialogue / skits
        # (e.g. Disney/MV dialogue 'Do you trust me?' / 'Yes.' before the song starts!).
        n_music_marked = sum(1 for ln in lines if ln.get("_has_music_note"))
        if n_music_marked >= 8 and (n_music_marked / max(1, len(lines))) >= 0.55:
            lines = [ln for ln in lines if ln.get("_has_music_note")]
        for ln in lines:
            ln.pop("_has_music_note", None)
        # Edge credit-block closure BEFORE per-line CREDIT_LINE_RE filtering (catches unseen edge roles!)
        lines = _drop_edge_credit_blocks(lines, lambda x: x["text"])
        lines = [ln for ln in lines if not CREDIT_LINE_RE.match(ln["text"])]
        # Group same-timestamp JSON3 events (<0.25s apart):
        # - Different scripts -> deduplicate bilingual translation track (keep preferred script)
        # - Same script -> genuine simultaneous duet counterpoint! Project into 1D Lead + `_simul_counters`
        #   with FULL shared duration instead of truncating Lead to 0.35s and doubling CTC syllables!
        deduped: list[dict] = []
        i_ev = 0
        while i_ev < len(lines):
            j_ev = i_ev + 1
            while j_ev < len(lines) and abs(lines[j_ev]["start"] - lines[i_ev]["start"]) < 0.25:
                j_ev += 1
            grp = lines[i_ev:j_ev]
            if len(grp) >= 2 and len({_line_script_kind(g["text"]) for g in grp}) >= 2:
                pick_i = _select_primary_bilingual_idx(
                    [g["text"] for g in grp],
                    preferred_script=pref_script,
                    is_ja=is_ja,
                    is_ko=is_ko,
                    is_zh=is_zh,
                )
                deduped.append(grp[pick_i])
            elif len(grp) >= 2:
                lead_g = dict(grp[0])
                lead_g["end"] = round(max(float(g["end"]) for g in grp), 2)
                lead_g["_simul_counters"] = [str(g["text"]).strip() for g in grp[1:] if str(g["text"]).strip()]
                lead_g["_from_simul_timestamp"] = True
                deduped.append(lead_g)
            else:
                deduped.extend(grp)
            i_ev = j_ev
        lines = deduped
        # Clamp overlapping dDurationMs spans cleanly (safe now that simultaneous same-timestamp pairs are projected!)
        for i in range(len(lines) - 1):
            if lines[i]["end"] > lines[i + 1]["start"]:
                lines[i]["end"] = round(max(lines[i]["start"] + 0.35, lines[i + 1]["start"]), 2)
        if len(lines) >= 4:
            return lines
    except Exception:
        pass
    return None


def fetch_youtube_human_subtitles(
    video_id: str,
    subs_out: Optional[dict] = None,
) -> tuple[Optional[list[dict]], str, str, float, str, str, str, str]:
    import yt_dlp

    url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, **_get_yt_cookie_opts(), **_get_yt_js_runtimes()}) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        print(f"[Lyrics] YouTube subtitle probe skipped ({video_id}): {str(exc)[:140]}", flush=True)
        return None, "", video_id, 0.0, "", "", "", ""
    if not isinstance(info, dict):
        return None, "", video_id, 0.0, "", "", "", ""

    title = info.get("title") or video_id
    duration = float(info.get("duration") or 0.0)
    desc = info.get("description") or ""
    yt_track = (info.get("track") or "").strip()
    yt_artist = (info.get("artist") or info.get("creator") or "").strip()
    yt_channel = (info.get("channel") or info.get("uploader") or "").strip()
    video_lang = (info.get("language") or "").strip()
    subs = info.get("subtitles") or {}
    if isinstance(subs_out, dict):
        subs_out["subtitles"] = subs
        subs_out["video_lang"] = video_lang
    if not subs:
        return None, "", title, duration, desc, yt_track, yt_artist, yt_channel

    chosen_lang = _pick_youtube_subtitle_lang(subs, title=title, video_lang=video_lang, description=desc)
    if not chosen_lang:
        return None, "", title, duration, desc, yt_track, yt_artist, yt_channel

    formats = subs.get(chosen_lang) or []
    json3_url = next((f["url"] for f in formats if f.get("ext") == "json3" and f.get("url")), None)
    if not json3_url:
        return None, "", title, duration, desc, yt_track, yt_artist, yt_channel

    lines = _download_json3_subtitles(json3_url, chosen_lang)
    return lines, chosen_lang, title, duration, desc, yt_track, yt_artist, yt_channel


def build_silence_collapsed_audio(
    y: np.ndarray,
    db_prof: np.ndarray,
    step_s: float,
    sr: int = 16000,
    min_silence_sec: float = 1.6,
    keep_pad_sec: float = 0.35,
    gap_sec: float = 0.35,
    thr_db: Optional[float] = None,
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """Collapse long silent instrumental interludes down to `gap_sec` so Whisper/ForcedAligner
    never stretches or hallucinates lyrics across instrumental solos, while preserving an exact
    piecewise map (comp_start, comp_end, real_start, real_end).
    """
    n_total = len(y)
    if n_total == 0 or len(db_prof) == 0 or step_s <= 0:
        dur = n_total / sr
        return y, [(0.0, dur, 0.0, dur)]

    if thr_db is not None:
        eff_thr_db = thr_db
    else:
        # Dynamic-range-aware silence floor: protects whisper-soft verses (-42 dBFS) on high-dynamic-range
        # ballads (p90 = -8 dBFS) from being deleted into comp_audio while keeping pure-silence floor at -54 dB!
        base_thr = _adaptive_vocal_threshold_db(db_prof, margin_db=-1.0)
        p90_c = float(np.percentile(np.maximum(db_prof, -75.0), 90))
        eff_thr_db = max(-54.0, min(base_thr, p90_c - 34.0))
    active = db_prof > eff_thr_db
    pad_frames = max(1, int(round(keep_pad_sec / step_s)))
    padded = np.zeros_like(active, dtype=bool)
    for i, a in enumerate(active):
        if a:
            padded[max(0, i - pad_frames) : min(len(active), i + pad_frames + 1)] = True

    islands: list[tuple[float, float]] = []
    in_isl = False
    s_idx = 0
    for i, a in enumerate(padded):
        if a and not in_isl:
            s_idx = i
            in_isl = True
        elif not a and in_isl:
            if islands and (s_idx * step_s - islands[-1][1]) < min_silence_sec:
                islands[-1] = (islands[-1][0], i * step_s)
            else:
                islands.append((s_idx * step_s, i * step_s))
            in_isl = False
    if in_isl:
        if islands and (s_idx * step_s - islands[-1][1]) < min_silence_sec:
            islands[-1] = (islands[-1][0], len(padded) * step_s)
        else:
            islands.append((s_idx * step_s, len(padded) * step_s))

    if not islands:
        dur = n_total / sr
        return y, [(0.0, dur, 0.0, dur)]

    gap_sil = np.zeros(max(0, int(gap_sec * sr)), dtype=np.float32)
    chunks: list[np.ndarray] = []
    mapping: list[tuple[float, float, float, float]] = []
    comp_cursor = 0.0
    for idx, (rs, re_) in enumerate(islands):
        i0 = max(0, int(rs * sr))
        i1 = min(n_total, int(re_ * sr))
        if i1 <= i0:
            continue
        if chunks and len(gap_sil) > 0:
            chunks.append(gap_sil)
            comp_cursor += len(gap_sil) / sr
        seg = y[i0:i1]
        dur = len(seg) / sr
        chunks.append(seg)
        mapping.append((comp_cursor, comp_cursor + dur, i0 / sr, i1 / sr))
        comp_cursor += dur

    if not chunks:
        dur = n_total / sr
        return y, [(0.0, dur, 0.0, dur)]
    return np.concatenate(chunks), mapping


def _map_comp_to_real(
    t_comp: float,
    mapping: list[tuple[float, float, float, float]],
    is_end: bool = False,
) -> float:
    """Map compressed timestamp back to real audio time WITHOUT teleporting line ends across collapsed solos!
    When t_comp lands inside the 0.35s synthetic gap between island k and island k+1, snap `is_end=True`
    backward to island k's real end (`re_k`) and `is_end=False` forward to island k+1's real start (`rs_{k+1}`).
    """
    if not mapping:
        return t_comp
    for idx, (cs, ce, rs, re_) in enumerate(mapping):
        if t_comp < cs - 1e-4:
            # t_comp sits in the synthetic silence gap between mapping[idx-1] and mapping[idx]
            if idx > 0 and is_end:
                return mapping[idx - 1][3]
            return rs
        if t_comp <= ce + 1e-4:
            frac = max(0.0, min(1.0, (t_comp - cs) / max(1e-6, ce - cs)))
            return rs + frac * (re_ - rs)
    return mapping[-1][3]


def _unbury_and_rescue_collapsed_asr_gaps(
    raw_segments: list,
    comp_audio: np.ndarray,
    transcribe_fn,
    max_rescues: int = 4,
) -> list:
    """First-principles Conservation of Silence-Collapsed Active Vocals for Whisper ASR:
    In silence-collapsed vocal audio (`comp_audio`, where all silences >=1.6s are already stripped),
    when an intro count-in / spoken cue triggers early `<|endoftext|>` mid-window, `faster-whisper` DTW
    stretches the final word token across the entire remaining 10-18s of the 30s window (`seg.end = window_end`),
    causing both `BatchedInferencePipeline` and `WhisperModel.transcribe`'s seek pointer to skip the buried verse!
    1. Clamps any tail-hogged final word (`dur >= max(3.5s, 2.2 * syl)` in active collapsed vocals) to its
       pace-consistent acoustic duration (`SimpleNamespace`-wrapped so immutable/property segments never fail).
    2. Re-decodes any resulting un-decoded active-vocal hole `>= 2.5s` inside `comp_audio` via seek-enabled Whisper.
    """
    from types import SimpleNamespace

    if not isinstance(comp_audio, np.ndarray) or len(comp_audio) < 16000 * 6:
        return raw_segments
    total_comp_sec = len(comp_audio) / 16000.0
    norm_segs: list = []
    for s in (raw_segments or []):
        ws_raw = list(getattr(s, "words", None) or [])
        ws_ns = [
            SimpleNamespace(
                word=getattr(w, "word", "") or "",
                start=float(getattr(w, "start", 0.0)),
                end=float(getattr(w, "end", 0.0)),
            )
            for w in ws_raw
        ]
        s_start = float(getattr(s, "start", 0.0))
        s_end = float(getattr(s, "end", s_start))
        s_txt = getattr(s, "text", "") or ""
        if ws_ns:
            last_w = ws_ns[-1]
            last_syl = max(1.0, estimate_syllable_units(last_w.word))
            last_dur = last_w.end - last_w.start
            if last_dur >= max(3.5, 2.2 * last_syl):
                if len(ws_ns) >= 2:
                    prev_syls = sum(max(1.0, estimate_syllable_units(w.word)) for w in ws_ns[:-1])
                    pace = max(0.25, min(0.80, (last_w.start - ws_ns[0].start) / max(1.0, prev_syls)))
                else:
                    pace = 0.45
                clamped_e = last_w.start + min(1.5, max(0.50, pace * last_syl * 1.6))
                if s_end - clamped_e >= 2.2:
                    last_w.end = clamped_e
                    s_end = clamped_e
        else:
            seg_syl = max(1.0, estimate_syllable_units(s_txt))
            if (s_end - s_start) >= max(6.5, 2.5 * seg_syl):
                clamped_e = s_start + max(1.5, 0.55 * seg_syl)
                if s_end - clamped_e >= 2.2:
                    s_end = clamped_e
        norm_segs.append(SimpleNamespace(start=s_start, end=s_end, text=s_txt, words=ws_ns))

    norm_segs.sort(key=lambda x: x.start)
    gaps: list[tuple[float, float]] = []
    if not norm_segs:
        if total_comp_sec >= 3.0:
            gaps.append((0.0, total_comp_sec))
    else:
        if norm_segs[0].start >= 2.8:
            gaps.append((0.0, norm_segs[0].start))
        max_e = norm_segs[0].end
        for k in range(1, len(norm_segs)):
            if norm_segs[k].start - max_e >= 2.5:
                gaps.append((max_e, norm_segs[k].start))
            if norm_segs[k].end > max_e:
                max_e = norm_segs[k].end
        if total_comp_sec - max_e >= 2.5:
            gaps.append((max_e, total_comp_sec))

    if not gaps or transcribe_fn is None:
        return norm_segs

    # Prioritize longest un-decoded active-vocal gaps first, bounded to max_rescues
    gaps_sorted = sorted(gaps, key=lambda g: g[1] - g[0], reverse=True)[:max_rescues]
    rescued = list(norm_segs)
    for gs, ge in gaps_sorted:
        i0 = max(0, int(gs * 16000))
        i1 = min(len(comp_audio), int(ge * 16000))
        if i1 - i0 < 16000 * 2:
            continue
        try:
            sub_segs = transcribe_fn(comp_audio[i0:i1])
            for ss in (sub_segs or []):
                ss_ws = [
                    SimpleNamespace(
                        word=getattr(w, "word", "") or "",
                        start=float(getattr(w, "start", 0.0)) + gs,
                        end=float(getattr(w, "end", 0.0)) + gs,
                    )
                    for w in (getattr(ss, "words", None) or [])
                ]
                rescued.append(
                    SimpleNamespace(
                        start=float(getattr(ss, "start", 0.0)) + gs,
                        end=float(getattr(ss, "end", 0.0)) + gs,
                        text=getattr(ss, "text", "") or "",
                        words=ss_ws,
                    )
                )
        except Exception:
            pass
    rescued.sort(key=lambda x: x.start)
    return rescued


def build_batched_clip_timestamps(
    comp_time_map: list[tuple[float, float, float, float]],
    db_prof: np.ndarray,
    step_s: float,
    total_comp_sec: float,
    max_clip_sec: float = 28.0,
) -> list[dict[str, float]]:
    """Partition silence-collapsed audio into <=max_clip_sec chunks for BatchedInferencePipeline.

    Splits long continuous vocal islands at local RMS energy troughs (mapped back to real time via
    comp_time_map) so every chunk fits safely inside Whisper's 30s window without VAD dropping falsetto.
    """
    clips: list[dict[str, float]] = []
    if not comp_time_map:
        cur = 0.0
        while cur + 0.20 < total_comp_sec:
            nxt = min(total_comp_sec, cur + max_clip_sec)
            if total_comp_sec - nxt < 0.50 and (nxt - cur) > 1.0:
                nxt = total_comp_sec
            clips.append({"start": round(cur, 3), "end": round(nxt, 3)})
            cur = nxt
        return clips

    for cs, ce, rs, _ in comp_time_map:
        if ce - cs < 0.20:
            continue
        if ce - cs <= max_clip_sec:
            clips.append({"start": round(cs, 3), "end": round(ce, 3)})
            continue

        cur_cs = cs
        while ce - cur_cs > max_clip_sec:
            lo_t = cur_cs + max(0.50, 0.45 * max_clip_sec)
            hi_t = min(cur_cs + max_clip_sec, ce - 0.50)
            if hi_t <= lo_t:
                cut_cs = min(cur_cs + max_clip_sec, max(cur_cs + 0.50, ce - 0.50))
            elif len(db_prof) > 0 and step_s > 0:
                real_lo = rs + (lo_t - cs)
                real_hi = rs + (hi_t - cs)
                i0 = max(0, int(real_lo / step_s))
                i1 = min(len(db_prof), int(real_hi / step_s) + 1)
                if i1 > i0:
                    best_i = i0 + int(np.argmin(db_prof[i0:i1]))
                    cut_cs = max(lo_t, min(hi_t, cs + ((best_i + 0.5) * step_s - rs)))
                else:
                    cut_cs = hi_t
            else:
                cut_cs = hi_t
            clips.append({"start": round(cur_cs, 3), "end": round(cut_cs, 3)})
            cur_cs = cut_cs
        if ce - cur_cs >= 0.20:
            clips.append({"start": round(cur_cs, 3), "end": round(ce, 3)})
    return clips


def _distribute_by_vocal_energy_cdf(
    ws_slice: list[dict],
    span_s: float,
    span_e: float,
    db_profile: np.ndarray,
    step_sec: float,
) -> None:
    """Distribute collapsed zero-duration words across [span_s, span_e] using the cumulative vocal energy CDF.
    Where the singer is silent inside the span, energy ~ 0 so the CDF stays flat (natural pause);
    where the singer is vocalizing, the CDF rises smoothly so characters track real singing energy.
    """
    if not ws_slice or span_e <= span_s:
        return

    weights = [max(1.0, estimate_syllable_units(str(w.get("word") or ""))) for w in ws_slice]
    total_w = float(sum(weights))

    # Build piecewise-linear time(u) inverse CDF for u in [0, 1]
    use_cdf = False
    if len(db_profile) >= 10 and step_sec > 0:
        thr_db = _adaptive_vocal_threshold_db(db_profile)
        f0 = max(0, int(span_s / step_sec))
        f1 = min(len(db_profile), max(f0 + 1, int(np.ceil(span_e / step_sec))))
        seg_db = db_profile[f0:f1]
        if len(seg_db) >= 2:
            # Linear excess vocal energy above adaptive floor (0 in silence, >0 when singing)
            energy = np.maximum(0.0, 10.0 ** ((seg_db - thr_db) / 20.0) - 1.0)
            if float(np.sum(energy)) > 1e-4:
                # Tiny baseline epsilon prevents division issues while keeping silent gaps nearly flat
                energy = energy + 1e-3 * float(np.mean(energy))
                cdf = np.concatenate(([0.0], np.cumsum(energy)))
                cdf = cdf / float(cdf[-1])
                times = np.linspace(span_s, span_e, len(cdf))
                use_cdf = True

    def _u_to_time(u: float) -> float:
        u = max(0.0, min(1.0, u))
        if use_cdf:
            return float(np.interp(u, cdf, times))
        return span_s + (span_e - span_s) * u

    acc = 0.0
    for w, wt in zip(ws_slice, weights):
        u0 = acc / total_w
        acc += wt
        u1 = acc / total_w
        w["start"] = round(_u_to_time(u0), 2)
        w["end"] = round(_u_to_time(u1), 2)


def _smooth_bunched_words(
    ws: list[dict],
    line_start: float,
    line_end: float,
    db_profile: np.ndarray,
    step_sec: float,
) -> list[dict]:
    """Generic, first-principles recovery for degenerate zero-duration aligner collapses (`raw_start == raw_end`).

    Unlike hardcoded speaking-rate heuristics (which can distort fast rap), this triggers ONLY on tokens
    where the aligner mathematically failed to assign a distinct frame span (raw_dur <= 0.02s before clamping),
    and redistributes the collapsed run across its bounded acoustic span via vocal-energy CDF integration.
    """
    if not ws:
        return ws

    n = len(ws)
    # Record exact pre-clamp raw durations BEFORE normalizing so real fast speech (e.g. 0.07s rap) is never confused
    # with aligner degeneracy (0.00s - 0.02s collapsed tokens).
    raw_collapsed = [
        (float(w.get("end", 0.0)) - float(w.get("start", 0.0))) <= 0.021
        for w in ws
    ]

    # Pass 1: Normalize bounds monotonically without inflating collapsed tokens yet
    ws[0]["start"] = round(max(line_start, min(float(ws[0]["start"]), line_end - 0.15)), 2)
    ws[-1]["end"] = round(line_end, 2)
    prev_e = line_start
    for idx, w in enumerate(ws):
        s_i = max(prev_e, min(line_end, float(w["start"])))
        e_i = max(s_i, min(line_end, float(w["end"])))
        if idx == n - 1:
            e_i = line_end
        w["start"] = round(s_i, 2)
        w["end"] = round(e_i, 2)
        prev_e = e_i

    # Also detect post-clamp zero-duration tokens (e.g. when onset/tail snap squeezed boundary tokens to 0.00s)
    is_collapsed = [
        raw_collapsed[idx] or ((float(ws[idx]["end"]) - float(ws[idx]["start"])) <= 0.021)
        for idx in range(n)
    ]

    # Pass 2: Redistribute contiguous collapsed runs across their true bounded acoustic span via Energy CDF
    # Also rescue classic [hog, 0s, 0s, 0s] / [0s, 0s, 0s, hog] Whisper collapse where an adjacent token swallowed the span!
    i = 0
    while i < n:
        if is_collapsed[i]:
            j = i + 1
            while j < n and is_collapsed[j]:
                j += 1
            run_s, run_e = i, j
            span_s = ws[run_s - 1]["end"] if run_s > 0 else line_start
            span_e = ws[run_e]["start"] if run_e < n else line_end
            if span_e <= span_s + 0.05:
                # Expand to include adjacent duration-hogging token so Energy CDF redistributes the full acoustic span
                left_dur = (ws[run_s - 1]["end"] - ws[run_s - 1]["start"]) if run_s > 0 else 0.0
                right_dur = (ws[run_e]["end"] - ws[run_e]["start"]) if run_e < n else 0.0
                if left_dur >= right_dur and left_dur > 0.35 and run_s > 0:
                    run_s -= 1
                    span_s = ws[run_s - 1]["end"] if run_s > 0 else line_start
                elif right_dur > 0.35 and run_e < n:
                    run_e += 1
                    span_e = ws[run_e]["start"] if run_e < n else line_end
            if span_e > span_s + 0.05:
                _distribute_by_vocal_energy_cdf(ws[run_s:run_e], span_s, span_e, db_profile, step_sec)
            i = max(j, run_e)
        else:
            i += 1

    # Pass 2B: Acoustic-verified Freeze-Then-Burst rescue (catches Qwen3 80ms frame bursts & active-singing dead gaps
    # where lyrics sit frozen while singing continues and then suddenly shoot across half a line!).
    # Strictly preserves real silent breath pauses (requires active vocal energy in db_profile!) and fast rap!
    line_dur = max(0.0, line_end - line_start)
    if n >= 3 and line_dur >= 0.8:
        syls = [max(1.0, estimate_syllable_units(str(w.get("word") or ""))) for w in ws]
        total_syl = sum(syls)
        line_pace = line_dur / max(1.0, total_syl)
        has_db = len(db_profile) >= 10 and step_sec > 0
        gap_thr_db = _adaptive_vocal_threshold_db(db_profile, margin_db=-1.0) if has_db else 0.0

        def _gap_has_active_singing(t0: float, t1: float) -> bool:
            if not has_db or (t1 - t0) < 0.35:
                return False
            f0 = max(0, int(t0 / step_sec))
            f1 = min(len(db_profile), int(np.ceil(t1 / step_sec)))
            if f1 <= f0 + 2:
                return False
            return float(np.mean(db_profile[f0:f1] > gap_thr_db)) >= 0.65

        if line_pace >= 0.16:
            # Find runs of >=2 frame-quantized burst tokens (<=0.095s/syl, e.g. Qwen3 80ms frames)
            is_burst = [((ws[k]["end"] - ws[k]["start"]) / syls[k]) <= 0.095 for k in range(n)]
            i = 0
            while i < n:
                if is_burst[i]:
                    j = i + 1
                    while j < n and is_burst[j]:
                        j += 1
                    if (j - i) >= 2:
                        run_s, run_e = i, j
                        prev_end = ws[run_s - 1]["end"] if run_s > 0 else line_start
                        next_start = ws[run_e]["start"] if run_e < n else line_end
                        left_gap = ws[run_s]["start"] - prev_end
                        right_gap = next_start - ws[run_e - 1]["end"]
                        changed = False

                        # Signature 1: Active-singing dead gap right before or after a quantized burst run
                        if left_gap >= 0.40 and _gap_has_active_singing(prev_end, ws[run_s]["start"]):
                            span_s = prev_end
                            span_e = next_start if (right_gap >= 0.40 and _gap_has_active_singing(ws[run_e - 1]["end"], next_start)) else ws[run_e - 1]["end"]
                            if span_e > span_s + 0.10:
                                _distribute_by_vocal_energy_cdf(ws[run_s:run_e], span_s, span_e, db_profile, step_sec)
                                changed = True
                        elif right_gap >= 0.40 and _gap_has_active_singing(ws[run_e - 1]["end"], next_start):
                            span_s = ws[run_s]["start"]
                            span_e = next_start
                            if span_e > span_s + 0.10:
                                _distribute_by_vocal_energy_cdf(ws[run_s:run_e], span_s, span_e, db_profile, step_sec)
                                changed = True

                        # Signature 2: Single touching hog token (>=0.75s & >=2.8x line pace) glued to a >=2-token burst
                        if not changed:
                            left_dur = (ws[run_s - 1]["end"] - ws[run_s - 1]["start"]) if run_s > 0 else 0.0
                            right_dur = (ws[run_e]["end"] - ws[run_e]["start"]) if run_e < n else 0.0
                            left_rate = (left_dur / syls[run_s - 1]) if run_s > 0 else 0.0
                            right_rate = (right_dur / syls[run_e]) if run_e < n else 0.0
                            left_hog = (
                                run_s > 0
                                and left_gap <= 0.15
                                and (left_rate >= max(0.75, 2.8 * line_pace) or (left_dur >= 0.42 * line_dur and left_rate >= 0.55))
                            )
                            right_hog = (
                                run_e < n
                                and right_gap <= 0.15
                                and (right_rate >= max(0.75, 2.8 * line_pace) or (right_dur >= 0.42 * line_dur and right_rate >= 0.55))
                            )
                            if left_hog or right_hog:
                                if left_hog and (not right_hog or left_dur >= right_dur):
                                    run_s -= 1
                                else:
                                    run_e += 1
                                span_s = ws[run_s]["start"]
                                span_e = ws[run_e - 1]["end"]
                                if span_e > span_s + 0.10:
                                    _distribute_by_vocal_energy_cdf(ws[run_s:run_e], span_s, span_e, db_profile, step_sec)
                    i = j
                else:
                    i += 1

    # Pass 3: Enforce strict monotonic continuity strictly INSIDE [line_start, line_end] (never overflow on fast rap!)
    min_step = min(0.04, max(0.01, (line_end - line_start) / max(1, n)))
    prev_e = line_start
    for idx, w in enumerate(ws):
        remaining_min = min_step * (n - 1 - idx)
        w_s = max(prev_e, min(line_end - remaining_min, float(w["start"])))
        w_e = max(w_s + min_step, min(line_end - remaining_min, float(w["end"])))
        if idx == n - 1:
            w_e = max(w_s, line_end)
        w["start"] = round(w_s, 2)
        w["end"] = round(min(line_end, w_e), 2)
        prev_e = w["end"]
    return ws


def _redistribute_line_cluster_with_cdf(
    cluster: list[dict],
    span_s: float,
    span_e: float,
    db_profile: np.ndarray,
    step_sec: float,
) -> None:
    """Redistribute a cluster of overlapping or hog-burst-crushed lines across [span_s, span_e]
    proportional to syllable weights via cumulative vocal energy CDF, rebuilding monotonic words.
    """
    if not cluster or span_e <= span_s + 0.05:
        return
    syls = [max(1.0, estimate_syllable_units(ln.get("text", ""))) for ln in cluster]
    total_syl = float(sum(syls))

    use_cdf = False
    if len(db_profile) >= 10 and step_sec > 0:
        thr_db = _adaptive_vocal_threshold_db(db_profile)
        f0 = max(0, int(span_s / step_sec))
        f1 = min(len(db_profile), max(f0 + 1, int(np.ceil(span_e / step_sec))))
        seg_db = db_profile[f0:f1]
        if len(seg_db) >= 2:
            energy = np.maximum(0.0, 10.0 ** ((seg_db - thr_db) / 20.0) - 1.0)
            if float(np.sum(energy)) > 1e-4:
                energy = energy + 1e-3 * float(np.mean(energy))
                cdf = np.concatenate(([0.0], np.cumsum(energy)))
                cdf = cdf / float(cdf[-1])
                times = np.linspace(span_s, span_e, len(cdf))
                use_cdf = True

    def _u_to_time(u: float) -> float:
        u = max(0.0, min(1.0, u))
        if use_cdf:
            return float(np.interp(u, cdf, times))
        return span_s + (span_e - span_s) * u

    acc = 0.0
    prev_end = span_s
    for idx, (ln, wt) in enumerate(zip(cluster, syls)):
        u0 = acc / total_syl
        acc += wt
        u1 = acc / total_syl
        ns = round(max(prev_end, _u_to_time(u0)), 2)
        ne = round(span_e if idx == len(cluster) - 1 else _u_to_time(u1), 2)
        if ne <= ns + 0.05:
            ne = round(min(span_e, ns + max(0.05, (span_e - span_s) * (wt / total_syl))), 2)
        if ne <= ns:
            ne = round(ns + 0.05, 2)
        ln["start"] = ns
        ln["end"] = ne
        prev_end = ne
        ws = ln.get("words") or _even_words_for_line(ln.get("text", ""), ns, ne)
        if ws:
            _distribute_by_vocal_energy_cdf(ws, ns, ne, db_profile, step_sec)
            ln["words"] = ws


def _resolve_line_overlaps_and_crushes(
    lines: list[dict],
    db_profile: np.ndarray,
    step_sec: float,
    first_onset: float,
) -> list[dict]:
    """Structural, first-principles line-boundary conflict & line-level hog-then-burst resolver:

    1. Pass A (Non-Destructive Overlap Resolution):
       - Mild touching boundaries split cleanly at midpoint when both lines stay physically singable.
       - Deep/inverted overlaps (e.g. mixed Stage-1 + Qwen3 window edges) expand to the contiguous
         colliding cluster and redistribute via syllable-weighted vocal-energy CDF (eliminating 0.25s domino crushes!).
    2. Pass B (Acoustic-Verified Line-Level Hog-Then-Burst & Active-Gap Rescue):
       - Rescues multi-syllable lines crushed below physical singing limits (<=0.082s/syl) when either
         an immediately adjacent active-singing dead gap exists OR a touching neighbor line hogged
         >=1.85x the combined cluster syllable pace (strictly preserving fast rap, 1-2 syl exclamations, & held notes!).
    """
    n = len(lines)
    if n < 2:
        return lines

    def _clamp_words(ln: dict) -> None:
        ws = ln.get("words") or []
        if not ws:
            return
        ls, le = float(ln["start"]), float(ln["end"])
        prev_we = ls
        for wi, w in enumerate(ws):
            ws_i = max(prev_we, min(le, float(w.get("start", ls))))
            we_i = max(ws_i, min(le, float(w.get("end", ws_i))))
            if wi == len(ws) - 1:
                we_i = le
            w["start"] = round(ws_i, 2)
            w["end"] = round(we_i, 2)
            prev_we = we_i

    # Pass A: Non-destructive overlap resolution (zero 0.25s/0.30s domino crushing!)
    i = 0
    while i < n - 1:
        s0, e0 = float(lines[i]["start"]), float(lines[i]["end"])
        s1, e1 = float(lines[i + 1]["start"]), float(lines[i + 1]["end"])
        if e0 > s1:
            syl0 = estimate_syllable_units(lines[i].get("text", ""))
            syl1 = estimate_syllable_units(lines[i + 1].get("text", ""))
            min0 = min(0.45, max(0.28, 0.08 * syl0))
            min1 = min(0.45, max(0.28, 0.08 * syl1))
            mid = round((e0 + s1) / 2.0, 2)
            if s1 >= s0 and (mid - s0) >= min0 and (e1 - mid) >= min1:
                lines[i]["end"] = mid
                lines[i + 1]["start"] = mid
                _clamp_words(lines[i])
                _clamp_words(lines[i + 1])
                i += 1
            else:
                a = i
                b = i + 1
                max_e = max(e0, e1)
                while b + 1 < n:
                    ns = float(lines[b + 1]["start"])
                    ne = float(lines[b + 1]["end"])
                    nsyl = estimate_syllable_units(lines[b + 1].get("text", ""))
                    is_touch_crushed = (ns <= max_e + 0.15) and nsyl >= 3.0 and ((ne - ns) / nsyl) <= 0.085
                    if ns < max_e or is_touch_crushed:
                        b += 1
                        max_e = max(max_e, ne)
                    else:
                        break
                cluster_s = max(first_onset, min(float(x["start"]) for x in lines[a : b + 1]))
                cluster_e = max(float(x["end"]) for x in lines[a : b + 1])
                if cluster_e > cluster_s + 0.05:
                    _redistribute_line_cluster_with_cdf(lines[a : b + 1], cluster_s, cluster_e, db_profile, step_sec)
                i = b + 1
        else:
            i += 1

    # Pass B: Acoustic-verified Line-Level Hog-Then-Burst & Active-Singing Gap Rescue
    has_db = len(db_profile) >= 10 and step_sec > 0
    gap_thr_db = _adaptive_vocal_threshold_db(db_profile, margin_db=-1.0) if has_db else 0.0

    syls_all = [max(1.0, estimate_syllable_units(ln.get("text", ""))) for ln in lines]

    def _is_crushed_line(idx: int) -> bool:
        dur = float(lines[idx]["end"]) - float(lines[idx]["start"])
        sy = syls_all[idx]
        return (sy >= 3.0 and (dur / sy) <= 0.082) or (sy >= 4.0 and dur <= 0.36)

    i = 0
    while i < n:
        if _is_crushed_line(i):
            j = i + 1
            while j < n and _is_crushed_line(j) and (float(lines[j]["start"]) - float(lines[j - 1]["end"])) <= 0.35:
                j += 1
            run_s, run_e = i, j
            prev_end = float(lines[run_s - 1]["end"]) if run_s > 0 else first_onset
            next_start = float(lines[run_e]["start"]) if run_e < n else float(lines[run_e - 1]["end"])
            left_gap = float(lines[run_s]["start"]) - prev_end
            right_gap = next_start - float(lines[run_e - 1]["end"])
            rescued = False

            # Signature 1: Contiguous active singing directly connected to crushed run across a dead gap
            # (walks backward/forward via _contiguous_vocal_span so breath pauses before/after are preserved!)
            span_s = float(lines[run_s]["start"])
            span_e = float(lines[run_e - 1]["end"])
            expanded_gap = False
            if has_db and left_gap >= 0.45:
                l_act, l_first, _ = _contiguous_vocal_span(
                    db_profile, step_sec, gap_thr_db, prev_end, span_s, direction="backward", max_silent_gap=0.40
                )
                if l_act >= 0.40 and l_first < span_s - 0.35:
                    span_s = max(prev_end, l_first)
                    expanded_gap = True
            if has_db and run_e < n and right_gap >= 0.45:
                r_act, _, r_last = _contiguous_vocal_span(
                    db_profile, step_sec, gap_thr_db, span_e, next_start, direction="forward", max_silent_gap=0.40
                )
                if r_act >= 0.40 and r_last > span_e + 0.35:
                    span_e = min(next_start, r_last)
                    expanded_gap = True
            if expanded_gap and span_e > span_s + 0.25:
                _redistribute_line_cluster_with_cdf(lines[run_s:run_e], span_s, span_e, db_profile, step_sec)
                rescued = True

            # Signature 2: Touching hogging neighbor line (e.g. L112=4.9s glued to L113-L114=0.25s each!)
            if not rescued:
                run_syl = sum(syls_all[run_s:run_e])
                left_ok = False
                right_ok = False
                left_pace = 0.0
                right_pace = 0.0
                if run_s > 0 and left_gap <= 0.35:
                    ldur = float(lines[run_s - 1]["end"]) - float(lines[run_s - 1]["start"])
                    left_pace = ldur / syls_all[run_s - 1]
                    comb_span_l = float(lines[run_e - 1]["end"]) - float(lines[run_s - 1]["start"])
                    comb_pace_l = comb_span_l / (syls_all[run_s - 1] + run_syl)
                    if comb_pace_l >= 0.13 and left_pace >= max(0.32, 1.85 * comb_pace_l):
                        left_ok = True
                if run_e < n and right_gap <= 0.35:
                    rdur = float(lines[run_e]["end"]) - float(lines[run_e]["start"])
                    right_pace = rdur / syls_all[run_e]
                    comb_span_r = float(lines[run_e]["end"]) - float(lines[run_s]["start"])
                    comb_pace_r = comb_span_r / (syls_all[run_e] + run_syl)
                    if comb_pace_r >= 0.13 and right_pace >= max(0.32, 1.85 * comb_pace_r):
                        right_ok = True
                if left_ok or right_ok:
                    if left_ok and (not right_ok or left_pace >= right_pace):
                        run_s -= 1
                    else:
                        run_e += 1
                    span_s = float(lines[run_s]["start"])
                    span_e = float(lines[run_e - 1]["end"])
                    if span_e > span_s + 0.25:
                        _redistribute_line_cluster_with_cdf(lines[run_s:run_e], span_s, span_e, db_profile, step_sec)
            i = max(j, run_e)
        else:
            i += 1

    return lines


def refine_alignment_with_acoustics(
    lines: list[dict],
    db_profile: np.ndarray,
    step_sec: float,
    audio_dur: float,
    first_onset: float,
    conservative: bool = False,
) -> list[dict]:
    """Fundamental acoustic refinement for singing voices:
    1. Onset Snap: if line.start sits in silence before singing begins, snap forward to real vocal onset.
    2. Tail Extension: extend line.end through held final singing vowels until actual vocal offset.
    3. Word Smoothing: eliminate 0.00s collapsed BPE word glitches so 60fps KTV sweep never jerks.
    When `conservative=True` (after Qwen3-ForcedAligner word-level refinement), preserve Qwen3's ~30ms
    precision on soft breathy verses and live crowd reverb instead of aggressively snapping ±2.5s!
    """
    if not lines or len(db_profile) == 0:
        return lines

    n_db = len(db_profile)
    thr_db = _adaptive_vocal_threshold_db(db_profile, margin_db=(-3.0 if conservative else -1.0))
    for i, ln in enumerate(lines):
        s = max(first_onset, float(ln["start"]))
        e = max(s + 0.35, float(ln["end"]))
        nxt_s = float(lines[i + 1]["start"]) if (i + 1 < len(lines)) else (audio_dur or e + 2.5)

        # 1) Acoustic Onset Snap + Full Dead-Space Trim:
        # Never let a line sit lit across >1.5s of pure silence/solo before or after the actual vocal burst!
        # Filter isolated 1-frame (0.1s) cymbal/breath blips so a stray click never holds a 20s silent span open.
        i0_ln = max(0, int(s / step_sec))
        i1_ln = min(n_db, int(e / step_sec))
        if (e - s) > (5.0 if conservative else 3.5) and i1_ln > i0_ln:
            seg_slice = db_profile[i0_ln:i1_ln]
            # For anomalously stretched lines (> 8.0s), use a local dynamic floor (max of global thr and line_p90 - 16 dB)
            # so faint reverb / crowd cheer / backing bleed during an interlude can NEVER hold a line open for 15-36s!
            eff_ln_thr = thr_db
            if (e - s) > 8.0 and len(seg_slice) >= 20:
                eff_ln_thr = max(thr_db, float(np.percentile(seg_slice, 90)) - 16.0)
            raw_act = seg_slice > eff_ln_thr
            # Keep only frames with at least one active neighbor (eliminates 100ms stray blips)
            if len(raw_act) >= 3:
                sustained = raw_act.copy()
                sustained[0] = raw_act[0] and raw_act[1]
                sustained[-1] = raw_act[-1] and raw_act[-2]
                sustained[1:-1] = raw_act[1:-1] & (raw_act[:-2] | raw_act[2:])
                act_frames = np.flatnonzero(sustained)
                if len(act_frames) == 0:
                    act_frames = np.flatnonzero(raw_act)
            else:
                act_frames = np.flatnonzero(raw_act)
            if len(act_frames) > 0:
                # If line still spans >8s with a >=2.5s internal dead gap, snap to the dominant active vocal island!
                if (e - s) > 8.0 and len(act_frames) >= 2:
                    islands = []
                    st_f = int(act_frames[0])
                    pv_f = st_f
                    for af in act_frames[1:]:
                        af_i = int(af)
                        if (af_i - pv_f) * step_sec >= 2.5:
                            islands.append((st_f, pv_f))
                            st_f = af_i
                        pv_f = af_i
                    islands.append((st_f, pv_f))
                    if len(islands) >= 2:
                        # Pick island with the most active vocal frames
                        best_isl = max(islands, key=lambda pair: int(np.sum(raw_act[pair[0] : pair[1] + 1])))
                        v_first = (i0_ln + best_isl[0]) * step_sec
                        v_last = (i0_ln + best_isl[1] + 1) * step_sec
                    else:
                        v_first = (i0_ln + int(act_frames[0])) * step_sec
                        v_last = (i0_ln + int(act_frames[-1]) + 1) * step_sec
                else:
                    v_first = (i0_ln + int(act_frames[0])) * step_sec
                    v_last = (i0_ln + int(act_frames[-1]) + 1) * step_sec
                dead_margin = 2.0 if conservative else 1.5
                if (v_first - s) > dead_margin and (e - v_first) >= 0.45:
                    s = round(max(first_onset, v_first - 0.15), 2)
                if (e - v_last) > dead_margin and (v_last - s) >= 0.45:
                    e = round(max(s + 0.5, min(e, v_last + 0.30)), 2)

        if not conservative:
            max_snap = min(e - 0.5, s + 2.5)
            t_cur = s
            while t_cur < max_snap:
                idx = int(t_cur / step_sec)
                if idx < n_db and db_profile[idx] > thr_db:
                    break
                t_cur += step_sec
            if t_cur > s + 0.12 and t_cur < max_snap:
                s = round(max(first_onset, t_cur - 0.08), 2)

        # 2) Acoustic Vocal-Tail Extension: follow held final vowel until 0.2s genuine silence
        # In conservative mode (post-Qwen3), cap extension to <=0.35s so live crowd/reverb bleed never drags final words!
        tail_thr_db = _adaptive_vocal_threshold_db(db_profile, margin_db=(2.5 if conservative else 1.0))
        limit_e = min(nxt_s - 0.12, e + (0.35 if conservative else 2.2))
        if limit_e > e:
            t_e = e
            quiet_run = 0
            best_e = e
            while t_e < limit_e:
                idx = int(t_e / step_sec)
                if idx >= n_db:
                    break
                if db_profile[idx] > tail_thr_db:
                    quiet_run = 0
                    best_e = t_e + step_sec
                else:
                    quiet_run += 1
                    if quiet_run >= 2:
                        break
                t_e += step_sec
            e = round(min(limit_e, best_e), 2)

        ln["start"] = round(s, 2)
        ln["end"] = round(max(s + 0.35, e), 2)

        # 3) Word-level smoothing: eliminate bunched/collapsed word glitches so 60fps KTV sweep never shoots ahead
        ws = ln.get("words") or []
        if ws:
            ln["words"] = _smooth_bunched_words(ws, ln["start"], ln["end"], db_profile, step_sec)

    # 3B) Structural line-boundary conflict & line-level hog-then-burst resolver (zero 0.25s domino crushes!)
    lines = _resolve_line_overlaps_and_crushes(lines, db_profile, step_sec, first_onset)

    # 4) Global structural post-invariants: ZERO line overlaps and ZERO out-of-bounds word timestamps!
    for i in range(len(lines)):
        if i + 1 < len(lines) and lines[i]["end"] > lines[i + 1]["start"]:
            if lines[i + 1]["start"] >= lines[i]["start"] + 0.20:
                lines[i]["end"] = round(lines[i + 1]["start"], 2)
            else:
                lines[i + 1]["start"] = round(lines[i]["end"], 2)
                if lines[i + 1]["end"] < lines[i + 1]["start"] + 0.25:
                    lines[i + 1]["end"] = round(lines[i + 1]["start"] + 0.25, 2)
        ls, le = float(lines[i]["start"]), float(lines[i]["end"])
        ws = lines[i].get("words") or []
        if ws:
            prev_we = ls
            for wi, w in enumerate(ws):
                ws_i = max(prev_we, min(le, float(w.get("start", ls))))
                we_i = max(ws_i, min(le, float(w.get("end", ws_i))))
                if wi == len(ws) - 1:
                    we_i = le
                w["start"] = round(ws_i, 2)
                w["end"] = round(we_i, 2)
                prev_we = we_i

    return lines


def _contiguous_vocal_span(
    db_profile: np.ndarray,
    step_sec: float,
    gap_thr: float,
    t_start: float,
    t_end: float,
    direction: str = "backward",
    max_silent_gap: float = 8.0,
) -> tuple[float, float, float]:
    """Return (active_vocal_seconds, first_active_t, last_active_t) inside [t_start, t_end]
    restricted to vocal activity connected to the anchor edge without crossing a dead-silent gap > max_silent_gap.
    Prevents TV host intros/applause or post-song MC banter from pulling song lines across long silences.
    """
    if len(db_profile) == 0 or t_end <= t_start or step_sec <= 0:
        return (0.0, t_start, t_end)
    i0 = max(0, int(t_start / step_sec))
    i1 = min(len(db_profile), int(t_end / step_sec))
    if i1 <= i0:
        return (0.0, t_start, t_end)

    raw_act = db_profile[i0:i1] > gap_thr
    n = len(raw_act)
    # Require >= 2 active frames in a 3-frame window (0.3s) to filter isolated 1-frame cymbal/breath clicks
    sustained = np.zeros(n, dtype=bool)
    for k in range(n):
        if raw_act[k]:
            lo = max(0, k - 1)
            hi = min(n, k + 2)
            if int(np.sum(raw_act[lo:hi])) >= 2:
                sustained[k] = True

    max_gap_frames = max(1, int(round(max_silent_gap / step_sec)))
    kept_indices: list[int] = []
    if direction == "backward":
        silent_run = 0
        for k in range(n - 1, -1, -1):
            if sustained[k]:
                kept_indices.append(k)
                silent_run = 0
            else:
                silent_run += 1
                if silent_run > max_gap_frames:
                    break
        kept_indices.reverse()
    elif direction == "forward":
        silent_run = 0
        for k in range(n):
            if sustained[k]:
                kept_indices.append(k)
                silent_run = 0
            else:
                silent_run += 1
                if silent_run > max_gap_frames:
                    break
    else:
        kept_indices = [int(k) for k in np.flatnonzero(sustained)]

    if not kept_indices:
        return (0.0, t_start, t_end)
    return (
        float(len(kept_indices)) * step_sec,
        (i0 + kept_indices[0]) * step_sec,
        (i0 + kept_indices[-1] + 1) * step_sec,
    )


def _select_monotonic_run_anchors(run_items: list[dict], pool_lines: list[str]) -> list[list[dict]]:
    """Assign optimal strictly-monotonic official-lyrics indices within a single song run via Weighted DP.

    Eliminates isolated out-of-order ASR false positives (e.g. matching Verse 1 English rap to an Outro line,
    which would otherwise poison Leading Recovery and drop the opening verse), while preserving genuine
    repeated live encore blocks (>= 3 consecutive monotonically-progressing anchors).
    """
    if not run_items or not pool_lines:
        return [run_items] if run_items else []

    # Speaker-tag-invariant + near-identical refrain position map:
    # 1) Lines differing only by a speaker prefix (e.g. '勉強得168.5' vs 'MC： 勉強得168.5') are identical.
    # 2) Refrain/Pre-Chorus 2 variants differing only by a tiny vocal ornament (e.g. 'Woo 放任無奈 淹沒塵埃' vs
    #    '放任無奈 淹沒塵埃', '所有一切你需要的愛' vs '所有一切你要的愛', sim >= 0.82) MUST ALSO expose each other's
    #    pool positions to Viterbi DP so Pre-Chorus 2 advances monotonically instead of falsely restarting at Verse 1!
    pool_norms: list[str] = []
    norm_pos: dict[str, list[int]] = {}
    for idx, txt in enumerate(pool_lines):
        nk = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", txt))
        pool_norms.append(nk)
        if nk:
            norm_pos.setdefault(nk, []).append(idx)

    fuzzy_pos_cache: dict[str, list[int]] = {}
    cands_per_item: list[list[int]] = []
    for item in run_items:
        nk = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", item["text"]))
        if not nk:
            cands_per_item.append([])
            continue
        if nk not in fuzzy_pos_cache:
            pos_list = list(norm_pos.get(nk, []))
            if len(nk) >= 5:
                pos_set = set(pos_list)
                for idx_p, p_nk in enumerate(pool_norms):
                    if idx_p in pos_set or not p_nk or len(p_nk) < 5:
                        continue
                    if min(len(nk), len(p_nk)) / max(len(nk), len(p_nk)) < 0.72:
                        continue
                    if _lyric_similarity(nk, p_nk) >= 0.82:
                        pos_list.append(idx_p)
                        pos_set.add(idx_p)
                pos_list.sort()
            fuzzy_pos_cache[nk] = pos_list
        cands_per_item.append(fuzzy_pos_cache[nk])

    # Empirical song singing pace (sec/syllable) + O(1) prefix-sum syllable table for tempo-grounded encore splitting
    pace_samples: list[float] = []
    for it_p in run_items:
        dur_p = float(it_p.get("end", 0.0)) - float(it_p.get("start", 0.0))
        syl_p = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", it_p.get("text", "")))
        if syl_p >= 4.0 and 0.08 <= (dur_p / syl_p) <= 1.20:
            pace_samples.append(dur_p / syl_p)
    song_sec_per_syl = float(np.median(pace_samples)) if len(pace_samples) >= 4 else 0.25

    pool_syl_prefix: list[float] = [0.0]
    for pl_ln in pool_lines:
        pool_syl_prefix.append(pool_syl_prefix[-1] + max(1.0, estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", pl_ln))))

    def _is_tempo_inconsistent_repeat_transition(ii: int, pi: int, ij: int, pj: int) -> bool:
        """Two-sided temporal consistency for transitions targeting a recurring chorus/hook line
        (`len(cands_per_item[ij]) >= 2`):
        1. Impossibly fast: jumping >=4 skipped lines (>=20 syl) in far less time than this song's tempo
           proves a repeated chorus/encore restarted rather than skipping an unsung verse/pre-chorus.
        2. Impossibly slow: jumping >45s (and >2.5x expected skipped-line duration + 25s) to a recurring line
           proves a later encore started rather than continuing the same chorus across a 2-minute gap!
        """
        if len(cands_per_item[ij]) < 2:
            return False
        diff_s = pj - pi
        skipped_syl = pool_syl_prefix[pj] - pool_syl_prefix[pi + 1]
        dt_s = max(0.0, float(run_items[ij]["start"]) - float(run_items[ii]["end"]))
        if diff_s >= 4 and skipped_syl >= 20.0 and dt_s < max(3.0, 0.60 * skipped_syl * song_sec_per_syl):
            return True
        if (ij - ii) >= 2 and dt_s > max(45.0, 2.5 * skipped_syl * song_sec_per_syl + 25.0):
            return True
        return False

    all_idxs = [i for i in range(len(run_items)) if cands_per_item[i]]
    if not all_idxs:
        return []

    # Globally-optimal Viterbi Multi-Run DP:
    # Simultaneously aligns the main song AND every genuine live encore / mid-song repeated chorus in O(M^2):
    # - Forward transition (pi < pj, tempo-consistent): stays in the same monotonic run with smoothness reward.
    # - Restart transition (pi >= pj, or tempo-impossible chorus jump): starts a new run at fixed cost RESTART_COST=3.0.
    # Because every single-line outlier has max reward 2.0 < 3.0, isolated out-of-order ASR blips (e.g. spoken MC
    # intro mentioning the song title, or Verse-1 mismatch to Outro) can NEVER pay for a restart and are pruned
    # automatically, while every genuine >=2-anchor encore/reprise (>=3.6 reward) is globally preserved WITHOUT
    # sacrificing earlier sections (like Final Bridge/Outro) to greedily chase a later encore!
    RESTART_COST = 3.0
    nodes: list[tuple[int, int, float]] = []
    for ii in all_idxs:
        sim_w = 1.0 + max(0.0, float(run_items[ii].get("sim") or 0.0))
        for pos in cands_per_item[ii]:
            nodes.append((ii, pos, sim_w))
    if not nodes:
        return []

    m = len(nodes)
    dp = [nd[2] for nd in nodes]
    parent = [-1] * m
    is_restart_edge = [False] * m

    for j in range(m):
        ij, pj, wj = nodes[j]
        best_val = wj
        best_p = -1
        best_rst = False
        for i in range(j):
            ii, pi, _ = nodes[i]
            if ii >= ij:
                continue
            if pi < pj and not _is_tempo_inconsistent_repeat_transition(ii, pi, ij, pj):
                diff = pj - pi
                trans = 0.30 if diff == 1 else (0.18 if diff <= 3 else (0.08 if diff <= 6 else 0.0))
                cand_v = dp[i] + wj + trans
                cand_rst = False
            else:
                cand_v = dp[i] + wj - RESTART_COST
                cand_rst = True
            if cand_v > best_val + 1e-9:
                best_val = cand_v
                best_p = i
                best_rst = cand_rst
        dp[j] = best_val
        parent[j] = best_p
        is_restart_edge[j] = best_rst

    best_end = max(range(m), key=lambda k: dp[k])
    rev_path: list[tuple[int, int, bool]] = []
    cur = best_end
    while cur != -1:
        rev_path.append((nodes[cur][0], nodes[cur][1], is_restart_edge[cur]))
        cur = parent[cur]
    rev_path.reverse()

    raw_runs: list[list[dict]] = []
    for ii, pos, rst in rev_path:
        entry = {**run_items[ii], "_idx": pos}
        if not raw_runs or rst:
            raw_runs.append([entry])
        else:
            raw_runs[-1].append(entry)

    # Filter tiny non-primary restart fragments (1-anchor blips or <3.0s 2-anchor blips) while always keeping the primary run
    if len(raw_runs) >= 2:
        primary_i = max(range(len(raw_runs)), key=lambda k: len(raw_runs[k]))
        kept_runs: list[list[dict]] = []
        for ri, sr in enumerate(raw_runs):
            if ri != primary_i:
                if len(sr) < 2:
                    continue
                if len(sr) == 2 and (float(sr[-1]["end"]) - float(sr[0]["start"])) < 3.0:
                    continue
            kept_runs.append(sr)
        if kept_runs:
            raw_runs = kept_runs

    return raw_runs


def _prune_superseded_song_pools(
    song_pools: list[list[str]],
    matched: list[dict],
) -> list[list[str]]:
    """First-principles Structural Pool Pruning for multi-song live sets, medleys & mashups:
    1. Noise-pool filter: drops bogus title-bracket collisions with <3 distinct high-confidence matches
       (sim >= 0.35) or <8% hit share when active pools have >=8 hits.
    2. Version-collision dominance filter (e.g. Studio Original vs Remix sharing the same chorus):
       when Pool J explains strictly more of the performance (`hits_J >= hits_I + 3`), contributes >=3
       unique matched lines absent from Pool I, and Pool I contributes <=2 matched lines whose character
       3-grams are not already contained in Pool J's text, Pool I is strictly superseded and pruned!
    """
    if len(song_pools) < 2 or not matched:
        return song_pools

    def _norm_sung(t: str) -> str:
        return _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", t or ""))

    pool_line_sets: list[set[str]] = [set(pl) for pl in song_pools]
    pool_norm_sets: list[set[str]] = [{_norm_sung(ln) for ln in pl if _norm_sung(ln)} for pl in song_pools]
    pool_blobs: list[str] = ["".join(_norm_sung(ln) for ln in pl) for pl in song_pools]
    pool_3gs: list[set[str]] = [
        {b[k : k + 3] for k in range(max(0, len(b) - 2))} if len(b) >= 3 else set()
        for b in pool_blobs
    ]

    def _line_covered_by_pool(norm_t: str, pi: int) -> bool:
        if not norm_t:
            return True
        if len(norm_t) < 4:
            return norm_t in pool_blobs[pi]
        l3 = {norm_t[k : k + 3] for k in range(len(norm_t) - 2)}
        if not l3:
            return norm_t in pool_blobs[pi]
        return (len(l3 & pool_3gs[pi]) / len(l3)) >= 0.60

    pool_distinct_hi: list[set[str]] = [set() for _ in song_pools]
    pool_hits_norms: list[list[str]] = [[] for _ in song_pools]
    for cur_m in matched:
        m_txt = cur_m["text"]
        m_norm = _norm_sung(m_txt)
        m_sim = float(cur_m.get("sim") or 0.0)
        for pi in range(len(song_pools)):
            if m_txt in pool_line_sets[pi] or (m_norm and m_norm in pool_norm_sets[pi]):
                pool_hits_norms[pi].append(m_norm)
                if m_sim >= 0.35 and m_norm:
                    pool_distinct_hi[pi].add(m_norm)

    pool_total_hits = [len(h) for h in pool_hits_norms]
    max_pool_hits = max(pool_total_hits) if pool_total_hits else 0
    total_pool_hits = max(1, sum(pool_total_hits))

    alive = [
        pi for pi in range(len(song_pools))
        if len(pool_distinct_hi[pi]) >= 3
        and not (max_pool_hits >= 8 and (pool_total_hits[pi] / total_pool_hits) < 0.08)
    ]
    if not alive:
        return song_pools

    # Drop any pool strictly superseded by another surviving version of the same song
    superseded: set[int] = set()
    for pi in alive:
        if pi in superseded:
            continue
        for pj in alive:
            if pj == pi or pj in superseded:
                continue
            if pool_total_hits[pj] < pool_total_hits[pi] + 3:
                continue
            uncov_i = sum(1 for nt in set(pool_hits_norms[pi]) if not _line_covered_by_pool(nt, pj))
            if uncov_i > 2:
                continue
            uncov_j = sum(1 for nt in set(pool_hits_norms[pj]) if not _line_covered_by_pool(nt, pi))
            if uncov_j >= 3:
                superseded.add(pi)
                break

    kept = [song_pools[pi] for pi in alive if pi not in superseded]
    return kept if kept else song_pools


def _alignment_needs_live_rematch(
    aligned,
    audio_dur: float,
    db_profile: np.ndarray,
    step_sec: float,
    time_map: Optional[list[tuple[float, float, float, float]]] = None,
    lang: str = "",
) -> tuple[bool, str]:
    """Detect skipped verses, mid-song starts, swapped sections, crushed lines, OR uncovered singing
    (e.g. Song #2 / encore in a multi-song video) in monotonic single-song alignment.
    """
    segs = [s for s in (aligned.segments or []) if (s.text or "").strip()]
    if not segs:
        return True, "empty"

    # Mandarin/Cantonese Whisper produces naturally lower token probabilities on singing (and on embedded English rap/choruses
    # inside CJK songs!) — score prob strictly on native-script lines & exclude simultaneous parenthetical backing vocals!
    prob_floor = 0.18 if lang == "yue" else 0.28
    low_ratio_limit = 0.42 if lang == "yue" else 0.26
    is_cjk_main = lang in ("zh", "yue", "ja", "ko")
    backing_paren_re = BACKING_PAREN_LINE_RE

    # Pre-identify simultaneous opposite-speaker / echo duet pairs in segs so 1D Pass-1 compression on shared
    # 2-singer bars NEVER falsely triggers live ASR rematch (which would drop one of the overlapping singers!)
    seg_real_spans: list[tuple[float, float, str, float]] = []
    seg_spk_eff: list[str] = []
    cur_seg_spk = ""
    for seg in segs:
        t_s = (seg.text or "").strip()
        m_l = DUET_LEAD_SPEAKER_RE.match(t_s)
        if m_l:
            cur_seg_spk = _norm_speaker_key(m_l.group(1))
        seg_spk_eff.append(cur_seg_spk)
        rs_i = _map_comp_to_real(float(seg.start), time_map, is_end=False) if time_map else float(seg.start)
        re_i = _map_comp_to_real(float(seg.end), time_map, is_end=True) if time_map else float(seg.end)
        seg_real_spans.append((rs_i, re_i, t_s, estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", t_s))))

    duet_overlap_idxs: set[int] = set()
    for idx_sg in range(len(seg_real_spans) - 1):
        rs_a, re_a, t_a, syl_a = seg_real_spans[idx_sg]
        rs_b, re_b, t_b, syl_b = seg_real_spans[idx_sg + 1]
        has_b_tag = bool(DUET_LEAD_SPEAKER_RE.match(t_b))
        diff_spk = bool(has_b_tag and seg_spk_eff[idx_sg] and seg_spk_eff[idx_sg + 1] and seg_spk_eff[idx_sg] != seg_spk_eff[idx_sg + 1])
        if (diff_spk or _are_parallel_duet_lines(t_a, t_b)) and (re_b - rs_a) >= max(1.2, 0.16 * max(syl_a, syl_b)):
            duet_overlap_idxs.add(idx_sg)
            duet_overlap_idxs.add(idx_sg + 1)

    crushed = 0
    tight_run = 0
    max_tight_run = 0
    low_prob = 0
    prob_checked = 0
    prev_start = -1.0
    prev_was_zero = False
    # Song-adaptive pace baseline so legitimate fast rap (10-15 syl/s) with healthy Whisper prob is NEVER
    # mistaken for a crushed/cut line, while zero-duration / low-prob collapses are still caught!
    norm_paces = [
        (re_ - rs) / max(1.0, ns)
        for rs, re_, _, ns in seg_real_spans
        if ns >= 4.0 and 0.06 <= ((re_ - rs) / max(1.0, ns)) <= 1.20
    ]
    song_med_pace = float(np.median(norm_paces)) if len(norm_paces) >= 6 else 0.25
    crush_syl_thr = min(0.08, max(0.045, 0.45 * song_med_pace))
    tight_syl_thr = min(0.085, max(0.050, 0.48 * song_med_pace))

    exploded_lines = 0
    for idx_sg, seg in enumerate(segs):
        txt = (seg.text or "").strip()
        rs, re_, _, n_syl = seg_real_spans[idx_sg]
        is_backing = bool(backing_paren_re.match(txt)) or (idx_sg in duet_overlap_idxs)
        is_foreign_latin = is_cjk_main and bool(re.search(r"[A-Za-z]", txt)) and not bool(
            re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", txt)
        )
        dur = re_ - rs
        is_zero = dur <= 0.02
        probs = [w.probability for w in (seg.words or []) if w.probability is not None]
        avg_p = (sum(probs) / len(probs)) if probs else 0.0
        if not is_backing:
            is_fast_confident_rap = (not is_zero) and (dur >= 0.30) and (avg_p >= 0.45) and (song_med_pace <= 0.16)
            if not is_fast_confident_rap:
                if dur < max(0.32, crush_syl_thr * n_syl) or (prev_start >= 0 and not prev_was_zero and (rs - prev_start) < 0.22):
                    crushed += 1
                if (n_syl >= 4.0 and dur < 0.42) or (n_syl >= 2.0 and dur < tight_syl_thr * n_syl):
                    tight_run += 1
                    max_tight_run = max(max_tight_run, tight_run)
                else:
                    tight_run = 0
            else:
                tight_run = 0
            if dur >= 11.5 and n_syl <= 14.0:
                exploded_lines += 1
        prev_start = rs
        prev_was_zero = is_zero
        if not is_foreign_latin and not is_backing:
            prob_checked += 1
            if avg_p < prob_floor:
                low_prob += 1

    low_ratio = low_prob / max(1, prob_checked)
    min_crushed = max(3, int(round(len(segs) * 0.08)))
    if crushed >= min_crushed or max_tight_run >= 3:
        return True, f"crushed={crushed},tight_run={max_tight_run}"
    if prob_checked >= 6 and low_ratio >= low_ratio_limit:
        return True, f"low_prob={low_ratio:.2f}"

    # Teaser-Intro / Preview-Clip Structural Anomaly Detector (e.g. uTXRKE5bjTk: 0-30s chorus teaser -> 15s silence
    # -> real Verse 1 starting at 45s!): catches Pass-1 forcing Verse 1 onto a pre-song chorus teaser!
    if len(seg_real_spans) >= 8:
        for k_t in range(min(6, len(seg_real_spans) - 2)):
            gap_k = seg_real_spans[k_t + 1][0] - seg_real_spans[k_t][1]
            if gap_k >= 10.0:
                head_crushed = any(
                    (seg_real_spans[j][1] - seg_real_spans[j][0]) < 0.60 and seg_real_spans[j][3] >= 4.0
                    for j in range(k_t + 1)
                )
                body_exploded = exploded_lines >= 1
                if head_crushed or body_exploded:
                    return True, f"teaser_intro_gap={gap_k:.1f}s@L{k_t},head_crushed={head_crushed},exploded={exploded_lines}"
    if exploded_lines >= 2:
        return True, f"exploded_lines={exploded_lines}"

    # Check uncovered head, uncovered internal singing holes (>=12s gap), AND uncovered tail against REAL vocal energy!
    if len(db_profile) > 0 and audio_dur > 0:
        real_first = _map_comp_to_real(float(segs[0].start), time_map, is_end=False) if time_map else float(segs[0].start)
        real_last = _map_comp_to_real(float(segs[-1].end), time_map, is_end=True) if time_map else float(segs[-1].end)
        cov_thr = _adaptive_vocal_threshold_db(db_profile, margin_db=2.0)

        active_tail_sec = 0.0
        tail_idx = int((real_last + 4.0) / step_sec)
        if tail_idx < len(db_profile):
            active_tail_sec = float(np.sum(db_profile[tail_idx:] > cov_thr)) * step_sec
            if active_tail_sec >= 12.0:
                return True, f"unaligned_tail={active_tail_sec:.1f}s"

        active_head_sec = 0.0
        head_idx = int(max(0.0, real_first - 4.0) / step_sec)
        if head_idx > 0:
            active_head_sec = float(np.sum(db_profile[:head_idx] > cov_thr)) * step_sec
            if active_head_sec >= 14.0:
                return True, f"unaligned_head={active_head_sec:.1f}s"

        active_internal_sec = 0.0
        for idx_g in range(len(seg_real_spans) - 1):
            ge_a = seg_real_spans[idx_g][1]
            gs_b = seg_real_spans[idx_g + 1][0]
            if gs_b - ge_a >= 12.0:
                gi0 = max(0, int((ge_a + 2.0) / step_sec))
                gi1 = min(len(db_profile), int((gs_b - 2.0) / step_sec))
                if gi1 > gi0:
                    g_act = float(np.sum(db_profile[gi0:gi1] > cov_thr)) * step_sec
                    active_internal_sec += g_act
                    if g_act >= 8.0:
                        return True, f"unaligned_internal_hole={g_act:.1f}s@{ge_a:.0f}s"

        if (active_head_sec + active_internal_sec + active_tail_sec) >= 18.0:
            return True, f"unaligned_total={active_head_sec + active_internal_sec + active_tail_sec:.1f}s"

    return False, "ok"


def _join_asr_word_tokens(words: list[dict], is_cjk: bool) -> str:
    """Join ASR word tokens cleanly: spaces between Latin/Korean words, no extra spaces between CJK chars,
    and automatic single space between adjacent ASCII words inside mixed CJK+English lines!
    """
    toks = [(x.get("word") or "").strip() for x in words if (x.get("word") or "").strip()]
    if not toks:
        return ""
    if not is_cjk:
        return " ".join(toks).strip()
    out = toks[0]
    for tk in toks[1:]:
        if out and tk and re.search(r"[A-Za-z0-9]$", out) and re.search(r"^[A-Za-z0-9]", tk):
            out = f"{out} {tk}"
        else:
            out = f"{out}{tk}"
    return out.strip()


def _split_long_asr_segment(
    s_real: float,
    e_real: float,
    txt: str,
    words_mapped: list[dict],
    lang: str,
) -> list[dict]:
    """Break overly long Whisper run-on segments (e.g. 25-40s / 60-char blobs from silence-collapsed audio)
    into natural single-line ASR chunks using word-level pauses, punctuation, or breath ceilings.
    Prevents giant ASR paragraphs from failing length-ratio checks against official lyric lines!
    """
    norm_len = len(_norm_lyrics_cmp(txt))
    is_cjk = lang in ("zh", "yue", "ja")
    max_chars = 14 if is_cjk else 42
    if norm_len <= max_chars + 4 and (e_real - s_real) <= 6.5:
        return [{"start": s_real, "end": e_real, "text": txt, "words": words_mapped}]

    # 1) Preferred: split using Whisper word timestamps on natural pauses (>=0.28s), punctuation, or length ceiling
    if words_mapped and len(words_mapped) >= 3:
        chunks: list[dict] = []
        cur_ws: list[dict] = []
        cur_chars = 0
        for w in words_mapped:
            wt = (w.get("word") or "").strip()
            if not wt:
                continue
            w_norm = len(_norm_lyrics_cmp(wt))
            gap = (float(w["start"]) - float(cur_ws[-1]["end"])) if cur_ws else 0.0
            cur_dur = (float(w["end"]) - float(cur_ws[0]["start"])) if cur_ws else 0.0
            ends_punct = bool(cur_ws and re.search(r"[，。！？、,;!?]$", (cur_ws[-1].get("word") or "").strip()))
            should_cut = bool(cur_ws) and (
                (gap >= 0.28 and cur_chars >= 4)
                or (ends_punct and cur_chars >= 5)
                or (cur_chars + w_norm > max_chars and cur_chars >= 6)
                or (cur_dur >= 5.2 and cur_chars >= 5)
            )
            if should_cut:
                ct = _join_asr_word_tokens(cur_ws, is_cjk)
                ct = to_hk_traditional(ct) if lang in ("zh", "yue") else ct
                if ct:
                    chunks.append({
                        "start": float(cur_ws[0]["start"]),
                        "end": max(float(cur_ws[0]["start"]) + 0.2, float(cur_ws[-1]["end"])),
                        "text": ct,
                        "words": list(cur_ws),
                    })
                cur_ws = [w]
                cur_chars = w_norm
            else:
                cur_ws.append(w)
                cur_chars += w_norm
        if cur_ws:
            ct = _join_asr_word_tokens(cur_ws, is_cjk)
            ct = to_hk_traditional(ct) if lang in ("zh", "yue") else ct
            if ct:
                chunks.append({
                    "start": float(cur_ws[0]["start"]),
                    "end": max(float(cur_ws[0]["start"]) + 0.2, float(cur_ws[-1]["end"])),
                    "text": ct,
                    "words": list(cur_ws),
                })
        if chunks:
            # Orphan-tail guard: never leave a 1-2 CJK char trailing orphan (e.g. '...再擁' / '抱')!
            if is_cjk and len(chunks) >= 2 and len(_norm_lyrics_cmp(chunks[-1]["text"])) <= 2:
                prev_c = chunks[-2]
                tail_c = chunks[-1]
                if len(_norm_lyrics_cmp(prev_c["text"])) <= max_chars + 2 and (tail_c["start"] - prev_c["end"]) <= 2.5:
                    merged_ws = list(prev_c["words"]) + list(tail_c["words"])
                    ct = _join_asr_word_tokens(merged_ws, True)
                    ct = to_hk_traditional(ct) if lang in ("zh", "yue") else ct
                    chunks[-2] = {
                        "start": prev_c["start"],
                        "end": max(prev_c["start"] + 0.2, tail_c["end"]),
                        "text": ct,
                        "words": merged_ws,
                    }
                    chunks.pop()
            return chunks

    # 2) Fallback when word timestamps are unavailable:
    # For CJK, split evenly (never leaving 1-2 char orphans like 14+1!); for EN/KO, wrap on word boundaries.
    parts: list[str] = []
    if is_cjk:
        raw_parts = [p.strip() for p in re.split(r"[\s，。！？、,;!?]+", txt) if p.strip()]
        for p in raw_parts:
            if len(p) <= max_chars + 2:
                parts.append(p)
            else:
                n_chunks = max(2, (len(p) + max_chars - 1) // max_chars)
                step = (len(p) + n_chunks - 1) // n_chunks
                for k in range(0, len(p), step):
                    seg_p = p[k : k + step]
                    if seg_p:
                        parts.append(seg_p)
    else:
        clauses = [p.strip() for p in re.split(r"[，。！？、,;!?]+", txt) if p.strip()]
        for cl in clauses:
            if len(cl) <= max_chars:
                parts.append(cl)
            else:
                cur_line = ""
                for wk in cl.split():
                    cand = f"{cur_line} {wk}".strip() if cur_line else wk
                    if cur_line and len(cand) > max_chars:
                        parts.append(cur_line)
                        cur_line = wk
                    else:
                        cur_line = cand
                if cur_line:
                    parts.append(cur_line)

    if len(parts) <= 1:
        return [{"start": s_real, "end": e_real, "text": txt, "words": words_mapped}]
    total_c = max(1, sum(len(p) for p in parts))
    dur = max(0.4, e_real - s_real)
    cur_t = s_real
    out: list[dict] = []
    for p in parts:
        dt = dur * (len(p) / total_c)
        out.append({"start": round(cur_t, 2), "end": round(cur_t + dt, 2), "text": p, "words": []})
        cur_t += dt
    return out


def _recover_missing_lines_between_anchors(
    cur: dict,
    nxt: dict,
    pl: list[str],
    cur_idx: int,
    nxt_idx: int,
    gap_act_fn,
    song_sec_per_syl: float = 0.0,
) -> tuple[list[dict], Optional[float], Optional[float]]:
    """Syllable-rate-aware gap recovery between two consecutive monotonic anchors `cur` and `nxt`.

    Prevents fast rock/rap/cantopop choruses from silently dropping 1-3 sung lines when Whisper's loose
    segment boundaries bleed slightly across line edges (small `nxt.start - cur.end` even though the full
    span `[cur.start, nxt.end]` has ample active vocal duration for all `missing_n + 2` lines!), while STILL
    skipping genuine live verse cuts (e.g. 6-12 skipped ballad lines in 5 seconds, calibrated to THIS song's
    empirical singing tempo `song_sec_per_syl`!).

    Returns:
      (recovered_mid_lines, optional_updated_cur_end, optional_updated_nxt_start)
    """
    missing_n = (nxt_idx - cur_idx - 1) if (0 <= cur_idx < nxt_idx <= cur_idx + 31) else 0
    if missing_n <= 0:
        return [], None, None

    gap_s, gap_e = float(cur["end"]), float(nxt["start"])
    mid_lines = [pl[cur_idx + 1 + m_i] for m_i in range(missing_n)]
    mid_weights = [max(1.0, estimate_syllable_units(t)) for t in mid_lines]
    mid_syl = sum(mid_weights)

    # Song-tempo-adaptive minimum syllable rate: fast rap stays at 0.072s/syl while slow ballads cannot
    # hallucinate an entire skipped 6-line pre-chorus into a 6-12s chorus/interlude transition!
    if song_sec_per_syl > 0.0:
        min_syl_rate = max(0.085, 0.68 * song_sec_per_syl) if missing_n >= 4 else max(0.072, 0.45 * song_sec_per_syl)
        min_act_rate = max(0.075, 0.62 * song_sec_per_syl) if missing_n >= 4 else max(0.065, 0.38 * song_sec_per_syl)
    else:
        min_syl_rate = 0.072
        min_act_rate = 0.065

    # Case 1: Clean distinct gap between cur.end and nxt.start -> preserve anchor timestamps & fill inside gap
    if (gap_e - gap_s) >= max(0.60, 0.45 * missing_n, min_syl_rate * mid_syl):
        act_sec, v_first, v_last = gap_act_fn(gap_s, gap_e)
        if act_sec >= max(0.40, min_act_rate * mid_syl):
            span_s = max(gap_s, v_first)
            span_e = min(gap_e, max(span_s + 0.35, v_last))
            if (span_e - span_s) >= max(0.50, min_syl_rate * mid_syl):
                out: list[dict] = []
                acc = 0.0
                for txt, wt in zip(mid_lines, mid_weights):
                    s_i = span_s + (span_e - span_s) * (acc / mid_syl)
                    acc += wt
                    e_i = span_s + (span_e - span_s) * (acc / mid_syl)
                    out.append({"start": round(s_i, 2), "end": round(max(s_i + 0.25, e_i), 2), "text": txt, "sim": 0.0})
                return out, None, None

    # Case 2: Touching/bleeding Whisper boundaries (small dead gap) -> test TOTAL span [cur.start, nxt.end]
    # for all (missing_n + 2) lines using song-adaptive syllable-rate physics!
    if missing_n <= 6:
        span_s_all = float(cur["start"])
        span_e_all = float(nxt["end"])
        all_lines = [pl[j] for j in range(cur_idx, nxt_idx + 1)]
        all_weights = [max(1.0, estimate_syllable_units(t)) for t in all_lines]
        total_syl = sum(all_weights)
        total_span = span_e_all - span_s_all
        min_all_rate = max(0.12, 0.52 * song_sec_per_syl) if song_sec_per_syl > 0.0 else 0.12
        min_all_act = max(0.10, 0.44 * song_sec_per_syl) if song_sec_per_syl > 0.0 else 0.10
        if total_span >= max(1.2, min_all_rate * total_syl):
            act_all, v_first_all, v_last_all = gap_act_fn(span_s_all, span_e_all)
            if act_all >= max(0.8, min_all_act * total_syl):
                eff_s = max(span_s_all, v_first_all) if (v_first_all - span_s_all) > 1.0 else span_s_all
                eff_e = min(span_e_all, v_last_all) if (span_e_all - v_last_all) > 1.0 else span_e_all
                if eff_e > eff_s + 0.8:
                    bounds: list[tuple[float, float]] = []
                    acc = 0.0
                    for wt in all_weights:
                        b0 = eff_s + (eff_e - eff_s) * (acc / total_syl)
                        acc += wt
                        b1 = eff_s + (eff_e - eff_s) * (acc / total_syl)
                        bounds.append((round(b0, 2), round(max(b0 + 0.25, b1), 2)))
                    new_cur_end = bounds[0][1]
                    new_nxt_start = bounds[-1][0]
                    mid_out = [
                        {"start": bounds[1 + m_i][0], "end": bounds[1 + m_i][1], "text": mid_lines[m_i], "sim": 0.0}
                        for m_i in range(missing_n)
                    ]
                    return mid_out, new_cur_end, new_nxt_start

    # Case 3 (Live Simultaneous Duet Counterpoint Partner Preservation):
    # When Whisper ASR on a live/medley dual-singer bar only transcribes the louder singer, the simultaneous
    # counterpoint line sits between `cur_idx` and `nxt_idx` with ~0s sequential gap. Preserve it inside its
    # shared bar scaffold so Stage-2 20ms Dual-Track CTC aligns BOTH singers simultaneously instead of dropping it!
    if missing_n in (1, 2) and (gap_e - gap_s) <= 1.5:
        chorus_keys_live = _DUET_ALL_KEYS | {"d"}

        def _eff_pool_speaker(idx_p: int) -> str:
            spk = ""
            for j_p in range(max(0, idx_p - 12), idx_p + 1):
                m_j = DUET_LEAD_SPEAKER_RE.match((pl[j_p] or "").strip())
                if m_j:
                    spk = _norm_speaker_key(m_j.group(1))
            return spk

        def _is_simul_duet_partner(lead_i: int, cand_i: int) -> bool:
            lt = (pl[lead_i] or "").strip()
            ct = (pl[cand_i] or "").strip()
            if DUET_PAREN_SPEAKER_LINE_RE.match(ct):
                return True
            if _are_parallel_duet_lines(lt, ct):
                return True
            m_c = DUET_LEAD_SPEAKER_RE.match(ct)
            if not m_c:
                return False
            c_sp = _norm_speaker_key(m_c.group(1))
            l_sp = _eff_pool_speaker(lead_i)
            if not c_sp or not l_sp or c_sp == l_sp or c_sp in chorus_keys_live or l_sp in chorus_keys_live:
                return False
            syl_l = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", lt))
            syl_c = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", ct))
            return syl_l >= 5.0 and syl_c >= 5.0

        cur_s_f, cur_e_f = float(cur["start"]), float(cur["end"])
        nxt_s_f, nxt_e_f = float(nxt["start"]), float(nxt["end"])
        if missing_n == 1:
            if _is_simul_duet_partner(cur_idx, cur_idx + 1) and (cur_e_f - cur_s_f) >= 1.6:
                mid_t = round(0.5 * (cur_s_f + cur_e_f), 2)
                return [{"start": mid_t, "end": round(cur_e_f, 2), "text": pl[cur_idx + 1], "sim": 0.0}], mid_t, None
            if _is_simul_duet_partner(cur_idx + 1, nxt_idx) and (nxt_e_f - nxt_s_f) >= 1.6:
                mid_t = round(0.5 * (nxt_s_f + nxt_e_f), 2)
                return [{"start": round(nxt_s_f, 2), "end": mid_t, "text": pl[cur_idx + 1], "sim": 0.0}], None, mid_t
        elif missing_n == 2:
            if (
                _is_simul_duet_partner(cur_idx, cur_idx + 1)
                and _is_simul_duet_partner(cur_idx + 2, nxt_idx)
                and (cur_e_f - cur_s_f) >= 1.6
                and (nxt_e_f - nxt_s_f) >= 1.6
            ):
                mid_c = round(0.5 * (cur_s_f + cur_e_f), 2)
                mid_n = round(0.5 * (nxt_s_f + nxt_e_f), 2)
                return (
                    [
                        {"start": mid_c, "end": round(cur_e_f, 2), "text": pl[cur_idx + 1], "sim": 0.0},
                        {"start": round(nxt_s_f, 2), "end": mid_n, "text": pl[cur_idx + 2], "sim": 0.0},
                    ],
                    mid_c,
                    mid_n,
                )

    return [], None, None


def _build_qwen3_windows(
    lines: list[dict],
    target_sec: float = 24.0,
    max_sec: float = 38.0,
    max_lines: int = 12,
    interlude_gap: float = 3.5,
    pause_cut_gap: float = 0.65,
) -> list[tuple[list[int], list[int]]]:
    """Partition lines into compact, VRAM-safe Qwen3 refinement windows with 1-line halo context anchors!

    1. Cuts cleanly at instrumental interludes (>= interlude_gap) or natural phrase pauses (>= pause_cut_gap
       once window >= target_sec or >= 6 lines), and at sustained script switches (e.g. EN rap <-> CJK verse).
    2. When a boundary falls across continuous singing (< interlude_gap), attaches 1 halo anchor line on that
       side so Qwen3 ALWAYS receives full vocal context and NEVER chops boundary lines when Stage-1 drifted!

    Returns list of (core_idx_list, halo_expanded_idx_list).
    """
    if not lines:
        return []

    def _line_is_en_only(txt: str) -> bool:
        return bool(re.search(r"[A-Za-z]{2,}", txt or "")) and not bool(
            re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", txt or "")
        )

    raw_windows: list[list[int]] = []
    cur_win: list[int] = []
    win_start = float(lines[0]["start"])
    for idx, ln in enumerate(lines):
        if not cur_win:
            cur_win = [idx]
            win_start = float(ln["start"])
            continue
        prev_gap = float(ln["start"]) - float(lines[cur_win[-1]]["end"])
        cur_span = float(ln["end"]) - win_start
        # Split cleanly at sustained script transitions (>=3 EN lines <-> >=3 CJK lines) so each gets its native language!
        script_switch = False
        if len(cur_win) >= 3:
            prev_en = _line_is_en_only(lines[cur_win[-1]].get("text", ""))
            cur_en = _line_is_en_only(ln.get("text", ""))
            if prev_en != cur_en:
                prev_run_same = all(_line_is_en_only(lines[j].get("text", "")) == prev_en for j in cur_win[-3:])
                nxt_run_same = idx + 2 < len(lines) and all(
                    _line_is_en_only(lines[j].get("text", "")) == cur_en for j in range(idx, idx + 3)
                )
                if prev_run_same and nxt_run_same:
                    script_switch = True

        must_cut = (prev_gap >= interlude_gap) or (cur_span > max_sec) or (len(cur_win) >= max_lines) or script_switch
        prefer_cut = (prev_gap >= pause_cut_gap) and (cur_span >= target_sec or len(cur_win) >= 6)
        if must_cut or prefer_cut:
            raw_windows.append(cur_win)
            cur_win = [idx]
            win_start = float(ln["start"])
        else:
            cur_win.append(idx)
    if cur_win:
        raw_windows.append(cur_win)

    # Merge tiny trailing 1-line window into prior window when no interlude separates them
    if len(raw_windows) >= 2 and len(raw_windows[-1]) == 1:
        gap_last = float(lines[raw_windows[-1][0]]["start"]) - float(lines[raw_windows[-2][-1]]["end"])
        span_merged = float(lines[raw_windows[-1][-1]]["end"]) - float(lines[raw_windows[-2][0]]["start"])
        if gap_last < interlude_gap and span_merged <= max_sec + 6.0:
            raw_windows[-2].extend(raw_windows.pop())

    out: list[tuple[list[int], list[int]]] = []
    n_total = len(lines)
    for core in raw_windows:
        ext = list(core)
        first_i, last_i = core[0], core[-1]
        if first_i > 0:
            g_left = float(lines[first_i]["start"]) - float(lines[first_i - 1]["end"])
            if g_left < interlude_gap:
                ext.insert(0, first_i - 1)
        if last_i + 1 < n_total:
            g_right = float(lines[last_i + 1]["start"]) - float(lines[last_i]["end"])
            if g_right < interlude_gap:
                ext.append(last_i + 1)
        out.append((core, ext))
    return out


def _is_unaccompanied_spoken_banter_cluster(
    cluster: list[dict],
    matched_lines: list[dict],
    db_voc: np.ndarray,
    db_inst: np.ndarray,
    step_sec: float,
) -> bool:
    """First-principles acoustic detector for live concert MC banter / stage talk between songs.

    Compares an unmatched raw-ASR cluster's accompaniment level & vocal-to-instrumental ratio
    strictly against THIS SAME RECORDING's verified singing sections (self-calibrated, zero
    keyword blacklists):
      - Returns False for a cappella recordings (matched_inst_med <= -36 dB).
      - Returns False for genuine accompanied unknown medley songs (band keeps playing).
      - Returns True ONLY when the band stopped playing (inst dropped >= 10 dB AND voc-inst
        ratio jumped >= +10 dB), proving stage talk / MC banter rather than singing!
    """
    if not cluster or len(matched_lines) < 4 or len(db_voc) == 0 or len(db_inst) == 0 or step_sec <= 0:
        return False

    def _collect_db(segs: list[dict], prof: np.ndarray) -> np.ndarray:
        vals: list[np.ndarray] = []
        n_p = len(prof)
        for seg in segs:
            i0 = max(0, int(float(seg["start"]) / step_sec))
            i1 = min(n_p, max(i0 + 1, int(float(seg["end"]) / step_sec)))
            if i1 > i0:
                vals.append(prof[i0:i1])
        return np.concatenate(vals) if vals else np.array([], dtype=np.float32)

    m_voc = _collect_db(matched_lines, db_voc)
    m_inst = _collect_db(matched_lines, db_inst)
    c_voc = _collect_db(cluster, db_voc)
    c_inst = _collect_db(cluster, db_inst)
    if len(m_voc) < 20 or len(m_inst) < 20 or len(c_voc) < 10 or len(c_inst) < 10:
        return False

    m_voc_med = float(np.median(m_voc))
    m_inst_med = float(np.median(m_inst))
    c_voc_med = float(np.median(c_voc))
    c_inst_med = float(np.median(c_inst))
    if m_inst_med <= -36.0:
        return False
    inst_drop = m_inst_med - c_inst_med
    ratio_jump = (c_voc_med - c_inst_med) - (m_voc_med - m_inst_med)
    return inst_drop >= 10.0 and ratio_jump >= 10.0


def _prune_orphan_noise_runs(song_runs: list[list[dict]]) -> list[list[dict]]:
    """Prune isolated 1-2 anchor low-similarity blips far (>=15s) from a pool's strong verified run(s).

    In live concerts with spoken MC banter or applause between songs, a spoken utterance can weakly
    match a lyric line (sim < 0.65) and pull an adjacent lyric line via sequential bonus. Removing
    such orphan low-similarity blips prevents gap recovery from hallucinating lines across speech,
    while preserving genuine reprises/encores (>=3 lines, OR nearby <15s, OR high sim >= 0.65).
    """
    if len(song_runs) < 2:
        return song_runs
    strong_spans_by_pool: dict[int, list[tuple[float, float]]] = {}
    for r in song_runs:
        if len(r) >= 4:
            pi = int(r[0].get("_pool", -1))
            if pi >= 0:
                strong_spans_by_pool.setdefault(pi, []).append((float(r[0]["start"]), float(r[-1]["end"])))
    if not strong_spans_by_pool:
        return song_runs
    kept: list[list[dict]] = []
    for r in song_runs:
        if 1 <= len(r) <= 2:
            pi = int(r[0].get("_pool", -1))
            max_sim = max((float(it.get("sim") or 0.0) for it in r), default=0.0)
            spans = strong_spans_by_pool.get(pi)
            if spans and max_sim < 0.65:
                rs, re_ = float(r[0]["start"]), float(r[-1]["end"])
                min_dist = min(
                    0.0 if (rs <= se and re_ >= ss) else min(abs(rs - se), abs(ss - re_))
                    for ss, se in spans
                )
                if min_dist >= 15.0:
                    continue
        kept.append(r)
    return kept or song_runs


def _live_section_anchored_align(
    model,
    vocals_path: Path,
    audio_16k: np.ndarray,
    db_profile: np.ndarray,
    step_sec: float,
    official_lines: list[str],
    lang: str,
    first_onset: float,
    use_cuda: bool = False,
    inst_path: Optional[Path] = None,
    shazam_already_tried: bool = False,
    initial_song_pools: Optional[list[list[str]]] = None,
    title_hint: str = "",
    device_mode: str = "auto",
    reject_out: Optional[dict] = None,
    same_song_editions: Optional[list[dict]] = None,
    progress_cb=None,
) -> list[dict]:
    """Live/Concert/Medley-aware alignment:
    1. Transcribes active vocal regions (using GPU BatchedInferencePipeline when available for 4-6x speed!)
       to discover WHICH official lines were actually sung & WHEN.
    2. Groups matched lines into contiguous singing blocks and force-aligns each block on its own
       sliced audio window so skipped sections can NEVER cause drift or crushed timestamps.
    """
    audio_input = audio_16k if len(audio_16k) > 0 else str(vocals_path)
    raw_segments = []
    comp_time_map: list[tuple[float, float, float, float]] = []

    # Fast GPU BatchedInferencePipeline (~2-4s for a 4-min concert on RTX 5060 Ti!)
    # Run on silence-collapsed audio with vad_filter=False & word_timestamps=True so falsetto/reverberant singing
    # is NEVER dropped by speech-trained Silero VAD. Lock Whisper language when all song pools share one language
    # (prevents Cantonese/Mandarin rock concerts from hallucinating random English!); only auto-detect for mixed-language medleys!
    def _resolve_pool_wlang(pl: list[str]) -> str:
        pl_lang = detect_lyrics_language(pl)
        if pl_lang == "zh" and lang == "yue":
            pl_lang = "yue"
        # Whisper TRANSCRIPTION supports native 'yue' directly (ONLY stable-ts model.align() needs yue -> zh)!
        # Keeping 'yue' here fixes Cantonese live/cover/medley anchor recall instead of Mandarin phonetic garble!
        return "yue" if pl_lang == "yue" else _whisper_align_lang(pl_lang)

    pool_wlangs = (
        {_resolve_pool_wlang(p) for p in initial_song_pools if p}
        if initial_song_pools
        else set()
    )
    is_mixed_lang_medley = len(pool_wlangs) >= 2
    whisper_lang = "yue" if lang == "yue" else _whisper_align_lang(lang)
    transcribe_lang = None if is_mixed_lang_medley else (next(iter(pool_wlangs)) if len(pool_wlangs) == 1 else whisper_lang)
    if len(audio_16k) > 0 and len(db_profile) > 0:
        comp_audio, comp_time_map = build_silence_collapsed_audio(audio_16k, db_profile, step_sec, sr=16000)
        if len(comp_audio) == 0 or not comp_time_map:
            comp_audio, comp_time_map = audio_input, []
    else:
        comp_audio, comp_time_map = audio_input, []

    # Audio-grounded language verification BEFORE hard-locking transcribe_lang:
    # Prevents a wrong-language official pool (e.g. English homonym on Cantonese/JP live audio or rewritten lyrics)
    # from locking Whisper to the wrong language and emitting garbled fallback text!
    if transcribe_lang is not None and isinstance(comp_audio, np.ndarray) and len(comp_audio) >= 16000 * 10:
        try:
            _s0 = int(len(comp_audio) * 0.25) if len(comp_audio) >= 16000 * 32 else 0
            _clip_id = comp_audio[_s0 : min(len(comp_audio), _s0 + 16000 * 20)]
            if len(_clip_id) >= 16000 * 6:
                _det_l = ""
                _det_p = 0.0
                if hasattr(model, "transcribe_original"):
                    _, _inf_id = model.transcribe_original(
                        _clip_id, beam_size=1, temperature=0.0, vad_filter=False, condition_on_previous_text=False
                    )
                    _det_l = (getattr(_inf_id, "language", "") or "").lower()
                    _det_p = float(getattr(_inf_id, "language_probability", 0.0) or 0.0)
                else:
                    _res_id = model.transcribe(
                        _clip_id, beam_size=1, temperature=0.0, vad=False, condition_on_previous_text=False, verbose=False
                    )
                    _det_l = (getattr(_res_id, "language", "") or "").lower()
                    _det_p = 0.85 if _det_l else 0.0
                if _det_l and _det_p >= 0.70 and not _lang_codes_compatible(transcribe_lang, _det_l):
                    print(
                        f"[Lyrics] Live-align unlocking mismatched language lock ({transcribe_lang} vs audio={_det_l}, p={_det_p:.2f})",
                        flush=True,
                    )
                    transcribe_lang = None
                    is_mixed_lang_medley = True
        except Exception:
            pass

    if use_cuda and len(audio_16k) > 0:
        try:
            from faster_whisper import BatchedInferencePipeline, WhisperModel
            if isinstance(model, WhisperModel):
                total_comp_sec = (len(comp_audio) / 16000.0) if isinstance(comp_audio, np.ndarray) else 0.0
                clip_ts = build_batched_clip_timestamps(comp_time_map, db_profile, step_sec, total_comp_sec)
                if clip_ts:
                    batched = getattr(model, "batch_inference_pipeline", None) or BatchedInferencePipeline(model=model)
                    b_segs, _ = batched.transcribe(
                        comp_audio,
                        language=transcribe_lang,
                        batch_size=8,
                        beam_size=2,
                        vad_filter=False,
                        clip_timestamps=clip_ts,
                        without_timestamps=False,
                        word_timestamps=True,
                        multilingual=is_mixed_lang_medley,
                        condition_on_previous_text=False,
                        repetition_penalty=1.08,
                        no_repeat_ngram_size=0,
                        compression_ratio_threshold=2.4,
                        no_speech_threshold=0.65,
                    )
                    raw_segments = list(b_segs)
        except Exception as _be:
            print(f"[Lyrics] Batched GPU transcribe fallback: {_be}", flush=True)
            raw_segments = []

    if not raw_segments:
        res = model.transcribe(
            comp_audio,
            language=transcribe_lang,
            beam_size=2 if use_cuda else 1,
            temperature=0.0,
            repetition_penalty=1.08,
            no_repeat_ngram_size=0,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.65,
            vad=False,
            suppress_silence=False,
            regroup=False,
            condition_on_previous_text=False,
            progress_callback=progress_cb,
            verbose=False,
        )
        raw_segments = list(res.segments or [])

    if isinstance(comp_audio, np.ndarray) and len(comp_audio) >= 16000 * 6:
        def _rescue_sub_live(sub_pcm: np.ndarray) -> list:
            if hasattr(model, "transcribe_original"):
                it_s, _ = model.transcribe_original(
                    sub_pcm, language=transcribe_lang, beam_size=2 if use_cuda else 1,
                    temperature=(0.0, 0.2), word_timestamps=True, vad_filter=False,
                    condition_on_previous_text=False,
                )
                return list(it_s)
            r_s = model.transcribe(
                sub_pcm, language=transcribe_lang, beam_size=2 if use_cuda else 1,
                temperature=0.0, vad=False, suppress_silence=False, regroup=False,
                condition_on_previous_text=False, verbose=False,
            )
            return list(r_s.segments or [])

        raw_segments = _unbury_and_rescue_collapsed_asr_gaps(raw_segments, comp_audio, _rescue_sub_live)

    norm_segments: list[dict] = []
    asr_segs = []
    for s in raw_segments:
        raw_t = (s.text or "").strip()
        s_raw, e_raw = float(s.start), float(s.end)
        s_real = _map_comp_to_real(s_raw, comp_time_map, is_end=False) if comp_time_map else s_raw
        e_real = _map_comp_to_real(e_raw, comp_time_map, is_end=True) if comp_time_map else e_raw
        e_real = max(s_real + 0.05, e_real)
        words_mapped = []
        for w in (getattr(s, "words", None) or []):
            ws_r, we_r = float(w.start), float(w.end)
            ws_real = _map_comp_to_real(ws_r, comp_time_map, is_end=False) if comp_time_map else ws_r
            we_real = _map_comp_to_real(we_r, comp_time_map, is_end=True) if comp_time_map else we_r
            words_mapped.append({"word": getattr(w, "word", "") or "", "start": ws_real, "end": max(ws_real, we_real)})
        if not ASR_STANDALONE_HALLUCINATION_RE.match(raw_t):
            norm_segments.append({"start": s_real, "end": e_real, "text": raw_t, "words": words_mapped})

        has_cjk_seg = bool(re.search(r"[\u4e00-\u9fff]", raw_t)) and not bool(re.search(r"[\u3040-\u30ff\uac00-\ud7af]", raw_t))
        txt = to_hk_traditional(raw_t) if (lang in ("zh", "yue") or has_cjk_seg) else raw_t
        if (
            not txt
            or HALLUCINATION_RE.search(txt)
            or ASR_STANDALONE_HALLUCINATION_RE.match(txt)
            or is_foreign_script_asr_hallucination(txt, lang)
            or is_asr_repetition_loop(txt)
        ):
            continue
        if not segment_has_vocal_energy(db_profile, step_sec, s_real, e_real):
            continue
        for sub in _split_long_asr_segment(s_real, e_real, txt, words_mapped, lang):
            sub_t = (sub.get("text") or "").strip()
            if not sub_t or HALLUCINATION_RE.search(sub_t) or is_foreign_script_asr_hallucination(sub_t, lang) or is_asr_repetition_loop(sub_t):
                continue
            if segment_has_vocal_energy(db_profile, step_sec, sub["start"], sub["end"]):
                asr_segs.append({"start": sub["start"], "end": sub["end"], "text": sub_t})

    if not asr_segs:
        return []

    def _match_against_pool(pool_lines: list[str], pools_list: Optional[list[list[str]]] = None) -> tuple[list[dict], list[dict]]:
        u_off = list(dict.fromkeys(pool_lines))
        n_map: dict[str, set[str]] = {}
        for idx in range(len(pool_lines) - 1):
            n_map.setdefault(pool_lines[idx], set()).add(pool_lines[idx + 1])

        # Track which song pool(s) each lyric line belongs to so multi-song medleys keep song continuity
        line_to_pools: dict[str, set[int]] = {}
        if pools_list and len(pools_list) >= 2:
            for pi, pl in enumerate(pools_list):
                for ln in pl:
                    line_to_pools.setdefault(ln, set()).add(pi)

        def _best_single(
            text: str,
            prev_l: Optional[str],
            cur_pool: int = -1,
            restrict_pool: Optional[int] = None,
        ) -> Optional[tuple[float, str, float, bool]]:
            c_len = len(_norm_lyrics_cmp(text))
            if c_len < 2:
                return None
            best = None
            for off in u_off:
                if restrict_pool is not None and restrict_pool not in line_to_pools.get(off, set()):
                    continue
                off_sung = INLINE_SPEAKER_TAG_RE.sub("", off).strip() or off
                o_len = len(_norm_lyrics_cmp(off_sung))
                if o_len == 0 or c_len > o_len * 2.1 or o_len > c_len * 2.6:
                    continue
                sim = _lyric_similarity(text, off_sung)
                is_next = bool(prev_l and off in n_map.get(prev_l, set()))
                bonus = 0.22 if (is_next and sim >= 0.22) else (0.12 if is_next else 0.0)
                if cur_pool >= 0 and cur_pool in line_to_pools.get(off, set()) and sim >= 0.22:
                    bonus += 0.08
                score = sim + bonus
                if best is None or score > best[0]:
                    best = (score, off, sim, is_next)
            return best

        m_out: list[dict] = []
        u_gaps: list[dict] = []
        idx_i = 0
        prev_l: Optional[str] = None
        cur_pool = -1
        while idx_i < len(asr_segs):
            b1 = _best_single(asr_segs[idx_i]["text"], prev_l, cur_pool=cur_pool)
            chosen_span = 1
            chosen = b1

            if idx_i + 1 < len(asr_segs) and (asr_segs[idx_i + 1]["start"] - asr_segs[idx_i]["end"]) <= 1.8:
                comb = f"{asr_segs[idx_i]['text']} {asr_segs[idx_i + 1]['text']}"
                b2 = _best_single(comb, prev_l, cur_pool=cur_pool)
                b_next = _best_single(asr_segs[idx_i + 1]["text"], b1[1] if b1 else prev_l, cur_pool=cur_pool)
                s1_raw = b1[2] if b1 else 0.0
                s_next_raw = b_next[2] if b_next else 0.0
                if b2 and b2[2] > max(s1_raw, s_next_raw) + 0.06:
                    chosen_span = 2
                    chosen = b2

            if chosen and (chosen[2] >= 0.30 or (chosen[3] and chosen[2] >= 0.20)):
                _, off, raw_sim, _ = chosen
                ts = asr_segs[idx_i]["start"]
                te = asr_segs[idx_i + chosen_span - 1]["end"]
                off_pools = line_to_pools.get(off, set())
                if off_pools and cur_pool not in off_pools:
                    cur_pool = min(off_pools)
                # Preserve legitimate back-to-back identical lines (e.g. "Let it go" / "Let it go") when
                # the official lyrics genuinely repeat that line consecutively! Compare speaker-stripped text so
                # '勉強得168.5' and 'MC： 勉強得168.5' collapse cleanly when split across adjacent ASR fragments.
                off_n = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", off))
                prev_m_n = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", m_out[-1]["text"])) if m_out else ""
                is_true_repeat = any(
                    _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", nxt_o)) == off_n
                    for nxt_o in n_map.get(off, set())
                )
                if m_out and off_n and prev_m_n == off_n and (ts - m_out[-1]["end"]) < 7.5 and not is_true_repeat:
                    # Extend the existing line's end timestamp instead of discarding its second half!
                    m_out[-1]["end"] = max(m_out[-1]["end"], te)
                else:
                    m_out.append({
                        "start": ts,
                        "end": te,
                        "text": off,
                        "sim": raw_sim,
                        "_asr_text": " ".join(asr_segs[k]["text"] for k in range(idx_i, idx_i + chosen_span)),
                    })
                    prev_l = off
                idx_i += chosen_span
            else:
                u_gaps.append(asr_segs[idx_i])
                idx_i += 1

        # De-intrude isolated 1-line foreign-song jumps (A -> B -> A) in multi-song medleys!
        if pools_list and len(pools_list) >= 2 and len(m_out) >= 3:
            def _primary_pool(txt: str) -> int:
                ps = line_to_pools.get(txt, set())
                return min(ps) if len(ps) == 1 else -1

            cleaned_m: list[dict] = []
            for i, cur in enumerate(m_out):
                p_cur = _primary_pool(cur["text"])
                p_prev = _primary_pool(m_out[i - 1]["text"]) if i > 0 else -1
                p_next = _primary_pool(m_out[i + 1]["text"]) if i + 1 < len(m_out) else -1
                if p_cur >= 0 and p_prev >= 0 and p_prev == p_next and p_cur != p_prev:
                    # Isolated 1-line foreign intrusion -> re-match strictly inside surrounding song pool p_prev!
                    alt = _best_single(cur.get("_asr_text", ""), m_out[i - 1]["text"], cur_pool=p_prev, restrict_pool=p_prev)
                    if alt and alt[2] >= 0.26:
                        cleaned_m.append({
                            "start": cur["start"],
                            "end": cur["end"],
                            "text": alt[1],
                            "sim": alt[2],
                            "_asr_text": cur.get("_asr_text", ""),
                        })
                    # Otherwise drop the foreign intrusion cleanly so internal gap recovery restores the real line!
                else:
                    cleaned_m.append(dict(cur))
            m_out = cleaned_m

        return m_out, u_gaps

    song_pools: list[list[str]] = (
        [list(p) for p in initial_song_pools if p]
        if initial_song_pools
        else ([list(official_lines)] if official_lines else [])
    )
    # Audio-Grounded Edition Selection (<5ms CPU on already-transcribed asr_segs):
    # When multiple distinct editions of the SAME song exist (e.g. Studio vs Live album vs YT Description),
    # score all editions by Acoustic F1 (recall of sung ASR x precision of sung edition lines) so:
    # - Foreign-concert Live LRC with unsung MC banter loses cleanly on precision,
    # - Exact matching Live album whose extra lines ARE sung wins cleanly on F1!
    if len(song_pools) == 1 and same_song_editions and len(asr_segs) >= 6:
        ed_cands = [{"lines": list(song_pools[0]), "source": "primary"}] + [
            {"lines": _project_duet_lines_to_1d(ed["lines"])[0], "source": ed.get("source", "")}
            for ed in same_song_editions
            if ed.get("lines")
        ]
        win_ed_idx, win_ed_f1 = _select_best_edition_by_asr_f1(ed_cands, asr_segs)
        if win_ed_idx > 0 and ed_cands[win_ed_idx]["lines"]:
            print(
                f"[Lyrics] Audio-grounded Acoustic F1 switched edition -> {ed_cands[win_ed_idx]['source']} "
                f"(F1={win_ed_f1:.3f}, {len(song_pools[0])}L -> {len(ed_cands[win_ed_idx]['lines'])}L).",
                file=sys.stderr,
                flush=True,
            )
            song_pools = [list(ed_cands[win_ed_idx]["lines"])]
    # Structural invariant: official_lines and song_pools MUST share identical line strings (zero split-brain!)
    if song_pools:
        official_lines = [ln for p in song_pools for ln in p]
    matched, unmatched_gaps = _match_against_pool(official_lines, song_pools)
    matched_asr_count = len(asr_segs) - len(unmatched_gaps)

    # Structural Pool Pruning (noise bracket collisions + version-collision dominance):
    if len(song_pools) >= 2 and matched:
        kept_pools = _prune_superseded_song_pools(song_pools, matched)
        if len(kept_pools) < len(song_pools):
            print(
                f"[Lyrics] Pruned {len(song_pools) - len(kept_pools)} non-sung/superseded pool(s); kept {len(kept_pools)} active song pool(s).",
                flush=True,
            )
            song_pools = kept_pools
            official_lines = [ln for p in song_pools for ln in p]
            matched, unmatched_gaps = _match_against_pool(official_lines, song_pools)
            matched_asr_count = len(asr_segs) - len(unmatched_gaps)

    # Smart Shazam rescue: if title-based lyrics poorly matched (<35%) — e.g. clickbait title or unlisted Mashup —
    # run Shazam multi-track fingerprinting and re-match the ALREADY-transcribed ASR segments (0 extra Whisper time!)
    if not shazam_already_tried and (not matched or (len(asr_segs) >= 6 and (matched_asr_count / len(asr_segs)) < 0.35)):
        shz_lines, shz_tracks = shazam_scan_and_fetch_lyrics(
            audio_16k, db_profile, step_sec, inst_path=inst_path, scan_mashup=True
        )
        if shz_lines:
            shz_pools = [tr["official_lines"] for tr in shz_tracks if tr.get("official_lines")] or [list(shz_lines)]
            shz_pools = _preserve_duet_tags_against_duplicates(shz_pools, song_pools)
            shz_combined = [ln for p in shz_pools for ln in p]
            m2, g2 = _match_against_pool(shz_combined, shz_pools)
            if (len(asr_segs) - len(g2)) > matched_asr_count:
                official_lines = shz_combined
                song_pools = shz_pools
                matched, unmatched_gaps = m2, g2
                matched_asr_count = len(asr_segs) - len(unmatched_gaps)

    # Mashup / Medley Lyric-Phrase Rescue: if there is a sustained unrecognized singing cluster (>= 4 segments, >= 16s)
    # — e.g. Song #2 in a live/acoustic Mashup that Shazam couldn't fingerprint — identify it by sung lyric phrases!
    # Strict verification gate: ONLY accept a rescued song if it genuinely matches >=3 (>=4 when title already gave multi-songs)
    # distinct ASR segments in that cluster at high similarity, so noisy rock/English bridges NEVER inject random songs!
    def _find_sustained_unmatched_clusters(gaps: list[dict]) -> list[list[dict]]:
        clusters: list[list[dict]] = []
        for g in gaps:
            if not clusters or (g["start"] - clusters[-1][-1]["end"]) > 10.0:
                clusters.append([g])
            else:
                clusters[-1].append(g)
        return [c for c in clusters if len(c) >= 4 and (c[-1]["end"] - c[0]["start"]) >= 16.0]

    def _verify_rescued_pool(cl: list[dict], rescued_lines: list[str], strict_multi: bool) -> bool:
        min_hits = 4 if strict_multi else 3
        min_sim = 0.48 if strict_multi else 0.42
        hits = 0
        sung_rescued = [INLINE_SPEAKER_TAG_RE.sub("", rl).strip() or rl for rl in rescued_lines]
        for g in cl:
            g_txt = g.get("text", "")
            if len(_norm_lyrics_cmp(g_txt)) < 3:
                continue
            best_s = max((_lyric_similarity(g_txt, rl) for rl in sung_rescued), default=0.0)
            if best_s >= min_sim:
                hits += 1
        return hits >= min_hits

    def _is_duplicate_pool(candidate_lines: list[str], existing_pools: list[list[str]]) -> bool:
        c_set = {
            _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))
            for x in (candidate_lines or [])
            if len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) >= 4
        }
        if len(c_set) < 3:
            return True
        for ep in existing_pools:
            e_set = {
                _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))
                for x in (ep or [])
                if len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) >= 4
            }
            if not e_set:
                continue
            ov = len(c_set & e_set) / max(1, min(len(c_set), len(e_set)))
            if ov >= 0.50:
                return True
        return False

    extra_clusters = _find_sustained_unmatched_clusters(unmatched_gaps)
    if extra_clusters:
        added_pool = False
        has_multi_title = bool(initial_song_pools and len(initial_song_pools) >= 2)
        for cl in extra_clusters[:3]:
            rescued_pools = search_official_lyrics_pools_by_sung_phrases(cl, artist_hint=title_hint)
            for r_pool in rescued_pools:
                if (
                    r_pool
                    and not _is_duplicate_pool(r_pool, song_pools)
                    and _verify_rescued_pool(cl, r_pool, strict_multi=has_multi_title)
                ):
                    official_lines = list(official_lines) + r_pool
                    song_pools.append(list(r_pool))
                    added_pool = True
        if added_pool:
            matched, unmatched_gaps = _match_against_pool(official_lines, song_pools)
            # Re-run Structural Pool Pruning AFTER Phrase Rescue so a rescued true version (e.g. Remix)
            # immediately supersedes a partial-chorus wrong version fetched from the title!
            if len(song_pools) >= 2 and matched:
                kept_after_rescue = _prune_superseded_song_pools(song_pools, matched)
                if len(kept_after_rescue) < len(song_pools):
                    print(
                        f"[Lyrics] Post-rescue pruned {len(song_pools) - len(kept_after_rescue)} superseded pool(s); kept {len(kept_after_rescue)} active song pool(s).",
                        flush=True,
                    )
                    song_pools = kept_after_rescue
                    official_lines = [ln for p in song_pools for ln in p]
                    matched, unmatched_gaps = _match_against_pool(official_lines, song_pools)
            matched_asr_count = len(asr_segs) - len(unmatched_gaps)

    if not matched:
        return []

    # Script-aware Parody / Rewritten-lyrics detection:
    # - For space-delimited EN/KO: use word-set overlap (prevents 45% false char-3gram overlap on English parodies!)
    # - For CJK/Cantonese: use char 3-gram overlap with homophone-tolerant threshold (prevents Cantonese live songs from being falsely discarded!)
    is_cjk_song = lang in ("zh", "yue", "ja")
    if is_cjk_song:
        asr_blob = "".join(_norm_lyrics_cmp(s["text"]) for s in asr_segs)
        off_blob = "".join(_norm_lyrics_cmp(ln) for ln in official_lines)
        overlap_cov = 0.0
        if len(asr_blob) >= 12 and len(off_blob) >= 12:
            asr_3g = {asr_blob[k : k + 3] for k in range(len(asr_blob) - 2)}
            off_3g = {off_blob[k : k + 3] for k in range(len(off_blob) - 2)}
            if asr_3g:
                overlap_cov = len(asr_3g & off_3g) / len(asr_3g)
        match_thr = 0.25 if lang == "yue" else 0.35
        cov_thr = 0.22 if lang == "yue" else 0.35
    else:
        # Use language-agnostic word-bigram overlap (eliminates ~45% false unigram stopword overlap between two
        # unrelated English songs like 'LUV TOWN - Merry Go Round' vs 'MAN WITH A MISSION - Merry-Go-Round'!).
        asr_words = [w for s in asr_segs for w in re.findall(r"[a-z0-9'\uac00-\ud7af]{2,}", (s["text"] or "").lower())]
        off_words_seq = [w for ln in official_lines for w in re.findall(r"[a-z0-9'\uac00-\ud7af]{2,}", (ln or "").lower())]
        asr_bigrams = [(asr_words[k], asr_words[k + 1]) for k in range(len(asr_words) - 1)]
        off_bigrams = {(off_words_seq[k], off_words_seq[k + 1]) for k in range(len(off_words_seq) - 1)}
        overlap_cov = (sum(1 for bg in asr_bigrams if bg in off_bigrams) / max(1, len(asr_bigrams))) if len(asr_bigrams) >= 6 else 1.0
        match_thr = 0.35
        cov_thr = 0.18

    low_anchor_consensus = len(asr_segs) >= 6 and (matched_asr_count < 3 or (matched_asr_count / len(asr_segs)) < 0.20)
    if low_anchor_consensus or (len(asr_segs) >= 6 and (matched_asr_count / len(asr_segs)) < match_thr and overlap_cov < cov_thr):
        # First-Principles ASR Separation of Concerns: when official lyrics fail anchor consensus,
        # hand off to Qwen3-ASR (+ Cantonese-HK) whenever GPU headroom permits instead of emitting
        # raw Stage-1 Whisper homophones! Only emit Whisper direct_lines when CPU-only / <2.15GB VRAM.
        if (
            isinstance(reject_out, dict)
            and device_mode != "cpu"
            and query_free_vram_mb() >= QWEN3_ASR_06B_MIN_VRAM_MB
        ):
            print(
                f"[Lyrics] Low official-lyrics match ({matched_asr_count}/{len(asr_segs)}, cov={overlap_cov:.2f}); "
                "rejecting mismatched official lyrics and routing to Qwen3-ASR.",
                flush=True,
            )
            reject_out["official_rejected"] = True
            return []
        print(
            f"[Lyrics] Low official-lyrics match ({matched_asr_count}/{len(asr_segs)}, cov={overlap_cov:.2f}); "
            "treating as rewritten/adapted lyrics and using actual sung transcript.",
            flush=True,
        )
        direct_lang = detect_lyrics_language([str(s.get("text") or "") for s in norm_segments])
        if direct_lang == "zh" and lang == "yue":
            direct_lang = "yue"
        is_zh_direct = direct_lang in ("zh", "yue")
        direct_lines: list[dict] = []
        for s in norm_segments:
            raw_t = (s["text"] or "").strip()
            txt = to_hk_traditional(raw_t) if is_zh_direct else raw_t
            if not txt or HALLUCINATION_RE.search(txt) or ASR_STANDALONE_HALLUCINATION_RE.match(txt) or is_foreign_script_asr_hallucination(txt, direct_lang):
                continue
            s_start, s_end = float(s["start"]), float(s["end"])
            if s_end < first_onset or not segment_has_vocal_energy(db_profile, step_sec, s_start, s_end):
                continue
            ws_norm_dir = [
                {**w, "word": to_hk_traditional(w["word"]) if is_zh_direct else w["word"]}
                for w in (s.get("words") or [])
            ]
            for sub in _split_long_asr_segment(s_start, s_end, txt, ws_norm_dir, direct_lang):
                stxt = (sub.get("text") or "").strip()
                if not stxt or HALLUCINATION_RE.search(stxt) or ASR_STANDALONE_HALLUCINATION_RE.match(stxt) or is_foreign_script_asr_hallucination(stxt, direct_lang):
                    continue
                words_out = []
                for w in (sub.get("words") or []):
                    wt = (w["word"] or "").strip()
                    if not wt or is_foreign_script_asr_hallucination(wt, direct_lang):
                        continue
                    ws = round(max(first_onset, float(w["start"])), 3)
                    we = round(max(ws, float(w["end"])), 3)
                    words_out.append({
                        "start": ws,
                        "end": we,
                        "word": to_hk_traditional(wt) if is_zh_direct else wt,
                    })
                s_clamped = round(max(first_onset, float(sub["start"])), 2)
                e_clamped = round(max(s_clamped + 0.4, float(sub["end"])), 2)
                direct_lines.append({
                    "start": s_clamped,
                    "end": e_clamped,
                    "text": stxt,
                    "words": words_out or _even_words_for_line(stxt, s_clamped, e_clamped),
                })
        audio_dur = (len(audio_16k) / 16000.0) if len(audio_16k) > 0 else 0.0
        return refine_alignment_with_acoustics(direct_lines, db_profile, step_sec, audio_dur, first_onset)

    total_sec_est = (len(audio_16k) / 16000.0) if len(audio_16k) > 0 else (len(db_profile) * step_sec)
    gap_thr = _adaptive_vocal_threshold_db(db_profile)

    def _active_vocal_span(t_start: float, t_end: float) -> tuple[float, float, float]:
        """Returns (active_vocal_seconds, first_active_t, last_active_t) inside [t_start, t_end]."""
        if len(db_profile) == 0 or t_end <= t_start:
            return (0.0, t_start, t_end)
        i0 = max(0, int(t_start / step_sec))
        i1 = min(len(db_profile), int(t_end / step_sec))
        if i1 <= i0:
            return (0.0, t_start, t_end)
        mask = db_profile[i0:i1] > gap_thr
        active_idx = np.flatnonzero(mask)
        if len(active_idx) == 0:
            return (0.0, t_start, t_end)
        return (
            float(len(active_idx)) * step_sec,
            (i0 + int(active_idx[0])) * step_sec,
            (i0 + int(active_idx[-1]) + 1) * step_sec,
        )

    # Assign each matched anchor to its originating song pool (with normalized fallback so punctuation never splits pools),
    # partition into contiguous song runs, and resolve strictly-monotonic lyric indices via Weighted DP!
    pool_exact_sets: list[set[str]] = [set(pl) for pl in song_pools]
    pool_norm_sets: list[set[str]] = [{_norm_lyrics_cmp(ln) for ln in pl if _norm_lyrics_cmp(ln)} for pl in song_pools]

    raw_song_runs: list[tuple[int, list[dict]]] = []
    cur_pool_i = -1
    for cur in matched:
        txt = cur["text"]
        ntxt = _norm_lyrics_cmp(txt)
        chosen_p = -1
        if 0 <= cur_pool_i < len(song_pools) and (txt in pool_exact_sets[cur_pool_i] or (ntxt and ntxt in pool_norm_sets[cur_pool_i])):
            chosen_p = cur_pool_i
        else:
            # Prefer a pool where this text uniquely belongs before shared lines
            matching_ps = [
                pi for pi in range(len(song_pools))
                if txt in pool_exact_sets[pi] or (ntxt and ntxt in pool_norm_sets[pi])
            ]
            if matching_ps:
                chosen_p = matching_ps[0]
        if chosen_p >= 0:
            cur_pool_i = chosen_p
        if not raw_song_runs or chosen_p != raw_song_runs[-1][0] or chosen_p < 0:
            raw_song_runs.append((chosen_p, [cur]))
        else:
            raw_song_runs[-1][1].append(cur)

    # Apply Weighted Monotonic Anchor Consensus per song run (eliminates isolated out-of-order ASR outliers!)
    song_runs: list[list[dict]] = []
    for pi, r_items in raw_song_runs:
        if pi < 0 or pi >= len(song_pools):
            song_runs.append([{**it, "_pool": -1, "_idx": -1} for it in r_items])
        else:
            for sub_r in _select_monotonic_run_anchors(r_items, song_pools[pi]):
                if sub_r:
                    song_runs.append([{**it, "_pool": pi} for it in sub_r])

    # Load instrumental energy profile once (when available) to reject spoken concert MC banter BEFORE gap recovery!
    db_inst_prof = np.array([], dtype=np.float32)
    if inst_path and inst_path.exists():
        try:
            _, db_inst_prof, _, _ = detect_vocal_energy_profile(inst_path)
        except Exception:
            db_inst_prof = np.array([], dtype=np.float32)
    ref_sing_items = [it for r in song_runs if len(r) >= 4 for it in r]
    if len(db_inst_prof) > 0 and len(song_runs) >= 2 and len(ref_sing_items) >= 4:
        strong_bounds = [(float(r[0]["start"]), float(r[-1]["end"])) for r in song_runs if len(r) >= 4]
        pruned_runs: list[list[dict]] = []
        for r in song_runs:
            is_banter = len(r) <= 4 and _is_unaccompanied_spoken_banter_cluster(
                r, ref_sing_items, db_profile, db_inst_prof, step_sec
            )
            if not is_banter and len(r) <= 2 and strong_bounds:
                rs, re_ = float(r[0]["start"]), float(r[-1]["end"])
                prev_end = max((se for ss, se in strong_bounds if se <= rs), default=0.0)
                next_start = min((ss for ss, se in strong_bounds if ss >= re_), default=total_sec_est)
                if (rs - prev_end) >= 10.0 and (next_start - re_) >= 10.0:
                    ctx_s = max(prev_end + 3.0, rs - 12.0)
                    ctx_e = min(next_start - 3.0, re_ + 12.0)
                    if (ctx_e - ctx_s) >= 8.0 and _is_unaccompanied_spoken_banter_cluster(
                        [{"start": ctx_s, "end": ctx_e}], ref_sing_items, db_profile, db_inst_prof, step_sec
                    ):
                        is_banter = True
            if is_banter:
                print(
                    f"[Lyrics] Pruned spurious spoken-banter anchor run "
                    f"({r[0]['start']:.1f}s-{r[-1]['end']:.1f}s, {len(r)} anchor(s)).",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            pruned_runs.append(r)
        if pruned_runs:
            song_runs = pruned_runs

    before_orphan_n = len(song_runs)
    song_runs = _prune_orphan_noise_runs(song_runs)
    if len(song_runs) < before_orphan_n:
        print(
            f"[Lyrics] Pruned {before_orphan_n - len(song_runs)} isolated low-sim orphan anchor blip(s).",
            file=sys.stderr,
            flush=True,
        )
    ref_sing_items = [it for r in song_runs if len(r) >= 4 for it in r]

    # MACRO-BOUNDARY -> PER-SONG FULL SILENCE-COLLAPSED ALIGNMENT:
    # Coalesce contiguous runs of the same song pool (ignoring tiny <=2-line foreign noise blips or chorus-repeat splits!)
    # so sequential multi-song live sets (e.g. 2-song TV live / concert setlists) ALWAYS engage full per-song alignment!
    macro_pool_runs: list[tuple[int, list[dict]]] = []
    for r in song_runs:
        if not r:
            continue
        pi = r[0].get("_pool", -1)
        if pi < 0:
            continue
        if len(r) <= 2 and macro_pool_runs and macro_pool_runs[-1][0] != pi:
            # Tiny 1-2 line blip between segments of another song: do not split macro song spans!
            continue
        if macro_pool_runs and macro_pool_runs[-1][0] == pi:
            macro_pool_runs[-1][1].extend(r)
        else:
            macro_pool_runs.append((pi, list(r)))
    valid_pool_runs = [items for _, items in macro_pool_runs if len(items) >= 4]
    pool_ids_seq = [r[0]["_pool"] for r in valid_pool_runs]
    is_sequential_distinct_songs = (
        len(valid_pool_runs) >= 2
        and len(valid_pool_runs) == len(set(pool_ids_seq))
        and len(audio_16k) > 0
        and len(db_profile) > 0
    )

    def _find_inter_song_split(t_left: float, t_right: float, rem_left: int, lead_right: int) -> float:
        if t_right <= t_left + 0.4:
            return 0.5 * (t_left + t_right)
        i0 = max(0, int(t_left / step_sec))
        i1 = min(len(db_profile), int(t_right / step_sec))
        if i1 <= i0 + 4:
            frac = max(0.15, min(0.85, (rem_left + 0.5) / max(1.0, rem_left + lead_right + 1.0)))
            return t_left + frac * (t_right - t_left)
        seg_quiet = db_profile[i0:i1] <= gap_thr
        # Find longest quiet gap >= 1.0s inside [t_left, t_right]
        best_len = 0
        best_mid = -1
        cur_s = -1
        for k, q in enumerate(seg_quiet):
            if q and cur_s < 0:
                cur_s = k
            elif not q and cur_s >= 0:
                if (k - cur_s) > best_len:
                    best_len = k - cur_s
                    best_mid = cur_s + (k - cur_s) // 2
                cur_s = -1
        if cur_s >= 0 and (len(seg_quiet) - cur_s) > best_len:
            best_len = len(seg_quiet) - cur_s
            best_mid = cur_s + (len(seg_quiet) - cur_s) // 2
        if best_len * step_sec >= 1.0 and best_mid >= 0:
            return (i0 + best_mid) * step_sec
        # Seamless transition: split proportionally by active vocal frames
        act_idx = np.flatnonzero(~seg_quiet)
        frac = max(0.15, min(0.85, (rem_left + 0.5) / max(1.0, rem_left + lead_right + 1.0)))
        if len(act_idx) >= 2:
            pick = act_idx[min(len(act_idx) - 1, int(round(frac * (len(act_idx) - 1))))]
            return (i0 + int(pick)) * step_sec
        return t_left + frac * (t_right - t_left)

    if is_sequential_distinct_songs:
        # Compute macro boundaries [s_i, e_i] for each sequential song run, trimming long spoken TV host intros/outros!
        macro_slices: list[tuple[float, float, int, list[dict]]] = []
        first_r = valid_pool_runs[0]
        lead_first_idx = max(0, int(first_r[0].get("_idx", 0)))
        tight_s0 = max(0.0, float(first_r[0]["start"]) - 3.0)
        if lead_first_idx == 0:
            start_0 = tight_s0
        else:
            start_0 = max(0.0, float(first_r[0]["start"]) - max(10.0, lead_first_idx * 4.5 + 4.0))
            _, v_lead_s, _ = _contiguous_vocal_span(
                db_profile, step_sec, gap_thr, start_0, float(first_r[0]["start"]), direction="backward", max_silent_gap=12.0
            )
            start_0 = max(start_0, v_lead_s - 2.0)
            if start_0 < tight_s0 - 2.0 and _is_unaccompanied_spoken_banter_cluster(
                [{"start": start_0, "end": float(first_r[0]["start"]) - 1.5}],
                ref_sing_items, db_profile, db_inst_prof, step_sec,
            ):
                start_0 = tight_s0
        if start_0 < 4.0:
            start_0 = 0.0
        split_points: list[float] = [start_0]
        for idx_r in range(len(valid_pool_runs) - 1):
            r_cur = valid_pool_runs[idx_r]
            r_nxt = valid_pool_runs[idx_r + 1]
            pl_cur = song_pools[r_cur[0]["_pool"]]
            rem_cur = max(0, len(pl_cur) - 1 - int(r_cur[-1].get("_idx", len(pl_cur) - 1)))
            lead_nxt = max(0, int(r_nxt[0].get("_idx", 0)))
            sp = _find_inter_song_split(float(r_cur[-1]["end"]), float(r_nxt[0]["start"]), rem_cur, lead_nxt)
            split_points.append(sp)
        last_r = valid_pool_runs[-1]
        pl_last = song_pools[last_r[0]["_pool"]]
        rem_last = max(0, len(pl_last) - 1 - int(last_r[-1].get("_idx", len(pl_last) - 1)))
        tight_el = min(total_sec_est, float(last_r[-1]["end"]) + 3.0)
        if rem_last == 0:
            # Walk forward across contiguous singing decay (<=2.0s silence gap, up to +10s) so slow expressive
            # final words are NEVER clipped by an early Whisper segment end, while still rejecting MC banter!
            tail_probe_e = min(total_sec_est, float(last_r[-1]["end"]) + 10.0)
            _, _, v_end_tail = _contiguous_vocal_span(
                db_profile, step_sec, gap_thr, float(last_r[-1]["end"]), tail_probe_e, direction="forward", max_silent_gap=2.0
            )
            cand_el = min(total_sec_est, max(tight_el, v_end_tail + 1.5))
            if cand_el > tight_el + 1.0 and _is_unaccompanied_spoken_banter_cluster(
                [{"start": float(last_r[-1]["end"]) + 1.0, "end": cand_el}],
                ref_sing_items, db_profile, db_inst_prof, step_sec,
            ):
                end_last = tight_el
            else:
                end_last = cand_el
        else:
            end_last = min(total_sec_est, float(last_r[-1]["end"]) + max(10.0, rem_last * 4.5 + 4.0))
            _, _, v_trail_e = _contiguous_vocal_span(
                db_profile, step_sec, gap_thr, float(last_r[-1]["end"]), end_last, direction="forward", max_silent_gap=12.0
            )
            end_last = min(end_last, v_trail_e + 2.0)
            if end_last > tight_el + 2.0 and _is_unaccompanied_spoken_banter_cluster(
                [{"start": float(last_r[-1]["end"]) + 1.5, "end": end_last}],
                ref_sing_items, db_profile, db_inst_prof, step_sec,
            ):
                end_last = tight_el
        if total_sec_est - end_last < 4.0:
            end_last = total_sec_est
        split_points.append(end_last)

        # Verify each song looks like a full performance (not a tiny 30s abridged snippet!)
        # Also tighten each interior slice boundary toward its verified anchors so long inter-song
        # concert MC banter breaks are trimmed symmetrically just like leading/trailing host talk!
        all_full_songs = True
        for idx_r, r_cur in enumerate(valid_pool_runs):
            pi = r_cur[0]["_pool"]
            pl_cur = song_pools[pi]
            sl_s, sl_e = split_points[idx_r], split_points[idx_r + 1]
            if idx_r > 0:
                lead_cur = max(0, int(r_cur[0].get("_idx", 0)))
                tight_s = max(sl_s, float(r_cur[0]["start"]) - 3.0)
                if lead_cur == 0:
                    lead_probe_s = max(sl_s, float(r_cur[0]["start"]) - 6.0)
                    _, v_head_c, _ = _contiguous_vocal_span(
                        db_profile, step_sec, gap_thr, lead_probe_s, float(r_cur[0]["start"]), direction="backward", max_silent_gap=2.0
                    )
                    cand_s0 = max(sl_s, min(tight_s, v_head_c - 1.5))
                    if cand_s0 < tight_s - 1.0 and _is_unaccompanied_spoken_banter_cluster(
                        [{"start": cand_s0, "end": float(r_cur[0]["start"]) - 1.0}],
                        ref_sing_items, db_profile, db_inst_prof, step_sec,
                    ):
                        sl_s = tight_s
                    else:
                        sl_s = cand_s0
                else:
                    cand_s = max(sl_s, float(r_cur[0]["start"]) - max(10.0, lead_cur * 4.5 + 4.0))
                    _, v_lead_c, _ = _contiguous_vocal_span(
                        db_profile, step_sec, gap_thr, cand_s, float(r_cur[0]["start"]), direction="backward", max_silent_gap=12.0
                    )
                    ext_s = max(cand_s, v_lead_c - 2.0)
                    if ext_s < tight_s - 2.0 and _is_unaccompanied_spoken_banter_cluster(
                        [{"start": ext_s, "end": float(r_cur[0]["start"]) - 1.5}],
                        ref_sing_items, db_profile, db_inst_prof, step_sec,
                    ):
                        sl_s = tight_s
                    else:
                        sl_s = ext_s
            if idx_r < len(valid_pool_runs) - 1:
                rem_cur = max(0, len(pl_cur) - 1 - int(r_cur[-1].get("_idx", len(pl_cur) - 1)))
                tight_e = min(sl_e, float(r_cur[-1]["end"]) + 3.0)
                if rem_cur == 0:
                    tail_probe_c = min(sl_e, float(r_cur[-1]["end"]) + 10.0)
                    _, _, v_tail_c0 = _contiguous_vocal_span(
                        db_profile, step_sec, gap_thr, float(r_cur[-1]["end"]), tail_probe_c, direction="forward", max_silent_gap=2.0
                    )
                    cand_e0 = min(sl_e, max(tight_e, v_tail_c0 + 1.5))
                    if cand_e0 > tight_e + 1.0 and _is_unaccompanied_spoken_banter_cluster(
                        [{"start": float(r_cur[-1]["end"]) + 1.0, "end": cand_e0}],
                        ref_sing_items, db_profile, db_inst_prof, step_sec,
                    ):
                        sl_e = tight_e
                    else:
                        sl_e = cand_e0
                else:
                    cand_e = min(sl_e, float(r_cur[-1]["end"]) + max(10.0, rem_cur * 4.5 + 4.0))
                    _, _, v_trail_c = _contiguous_vocal_span(
                        db_profile, step_sec, gap_thr, float(r_cur[-1]["end"]), cand_e, direction="forward", max_silent_gap=12.0
                    )
                    ext_e = min(cand_e, v_trail_c + 2.0)
                    if ext_e > tight_e + 2.0 and _is_unaccompanied_spoken_banter_cluster(
                        [{"start": float(r_cur[-1]["end"]) + 1.5, "end": ext_e}],
                        ref_sing_items, db_profile, db_inst_prof, step_sec,
                    ):
                        sl_e = tight_e
                    else:
                        sl_e = ext_e
            idxs_r = [int(it.get("_idx", 0)) for it in r_cur if int(it.get("_idx", -1)) >= 0]
            span_cov = ((max(idxs_r) - min(idxs_r) + 1) / max(1, len(pl_cur))) if idxs_r else 0.0
            if (sl_e - sl_s) < 90.0 and span_cov < 0.55:
                all_full_songs = False
                break
            macro_slices.append((sl_s, sl_e, pi, r_cur))

        if all_full_songs and macro_slices:
            macro_out: list[dict] = []
            macro_ok = True
            for sl_s, sl_e, pi, r_cur in macro_slices:
                pl_cur = song_pools[pi]
                s_lang = detect_lyrics_language(pl_cur)
                # Preserve Cantonese ('yue') calibration for literary Cantopop songs (no colloquial markers)!
                if s_lang == "zh" and lang == "yue":
                    s_lang = "yue"
                di0 = max(0, int(sl_s / step_sec))
                di1 = min(len(db_profile), int(sl_e / step_sec))
                a0 = max(0, int(sl_s * 16000))
                a1 = min(len(audio_16k), int(sl_e * 16000))
                slice_audio = audio_16k[a0:a1]
                slice_db = db_profile[di0:di1]
                if len(slice_audio) < 16000 * 5 or len(slice_db) < 10:
                    macro_ok = False
                    break
                # Find local onset inside this song's slice
                sl_thr = _adaptive_vocal_threshold_db(slice_db)
                sl_onset = 0.0
                for k_o in range(max(0, len(slice_db) - 6)):
                    if slice_db[k_o] > sl_thr and int(np.sum(slice_db[k_o : k_o + 6] > sl_thr)) >= 4:
                        sl_onset = max(0.0, k_o * step_sec - 0.15)
                        break
                comp_sl, sl_tmap = build_silence_collapsed_audio(slice_audio, slice_db, step_sec, sr=16000)
                try:
                    al_sl = _safe_stable_align(
                        model,
                        comp_sl,
                        "\n".join(pl_cur),
                        language=_whisper_align_lang(s_lang),
                        original_split=True,
                        fast_mode=True,
                        max_wall_sec=max(60.0, (len(comp_sl) / 16000.0 if isinstance(comp_sl, np.ndarray) else 60.0) * 1.15),
                    )
                except Exception:
                    macro_ok = False
                    break
                sl_needs_live, sl_reason = _alignment_needs_live_rematch(
                    al_sl, len(slice_audio) / 16000.0, slice_db, step_sec, time_map=sl_tmap, lang=s_lang
                )
                if sl_needs_live:
                    print(f"[Lyrics] Macro-slice song #{pi + 1} needs live rematch ({sl_reason}); falling back to section-anchored.", flush=True)
                    macro_ok = False
                    break
                sl_lines: list[dict] = []
                for seg in (al_sl.segments or []):
                    stxt = (seg.text or "").strip()
                    if not stxt:
                        continue
                    rs_l = _map_comp_to_real(float(seg.start), sl_tmap, is_end=False) if sl_tmap else float(seg.start)
                    re_l = _map_comp_to_real(float(seg.end), sl_tmap, is_end=True) if sl_tmap else float(seg.end)
                    abs_s = round(max(first_onset, sl_s + max(sl_onset, rs_l)), 2)
                    abs_e = round(max(abs_s + 0.35, sl_s + re_l), 2)
                    ws_out = []
                    for w in (seg.words or []):
                        wt = (w.word or "").strip()
                        if not wt:
                            continue
                        ws_r = _map_comp_to_real(float(w.start), sl_tmap, is_end=False) if sl_tmap else float(w.start)
                        we_r = _map_comp_to_real(float(w.end), sl_tmap, is_end=True) if sl_tmap else float(w.end)
                        ws_a = round(max(abs_s, sl_s + ws_r), 3)
                        we_a = round(max(ws_a, sl_s + we_r), 3)
                        ws_out.append({"start": ws_a, "end": we_a, "word": wt})
                    sl_lines.append({"start": abs_s, "end": abs_e, "text": stxt, "words": ws_out})
                if len(sl_lines) < 4:
                    macro_ok = False
                    break
                macro_out.extend(sl_lines)
            if macro_ok and len(macro_out) >= 8:
                print(f"[Lyrics] Macro-boundary per-song full alignment succeeded ({len(macro_slices)} songs, {len(macro_out)} lines)!", flush=True)
                return refine_alignment_with_acoustics(macro_out, db_profile, step_sec, total_sec_est, first_onset)

    # Per-pool empirical singing pace (sec/syllable) & recurring-line map (chorus/hook detection without magic rules!)
    pool_med_pace: dict[int, float] = {}
    pool_line_freq: dict[int, dict[str, int]] = {}
    for pi_m, pl_m in enumerate(song_pools):
        f_cnt: dict[str, int] = {}
        for ln_m in pl_m:
            nk_m = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", ln_m))
            if nk_m:
                f_cnt[nk_m] = f_cnt.get(nk_m, 0) + 1
        pool_line_freq[pi_m] = f_cnt
        paces_m: list[float] = []
        for r_m in song_runs:
            if not r_m or r_m[0].get("_pool", -1) != pi_m:
                continue
            for it_m in r_m:
                if float(it_m.get("sim") or 0.0) <= 0.0:
                    continue
                d_m = float(it_m["end"]) - float(it_m["start"])
                s_m = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", it_m.get("text", "")))
                if s_m >= 4.0 and 0.08 <= (d_m / s_m) <= 1.20:
                    paces_m.append(d_m / s_m)
        pool_med_pace[pi_m] = float(np.median(paces_m)) if len(paces_m) >= 4 else 0.28

    seen_pools_before: set[int] = set()
    filled: list[dict] = []
    for r_i, run in enumerate(song_runs):
        pi = run[0]["_pool"]
        if pi < 0 or pi >= len(song_pools):
            filled.extend({k2: v2 for k2, v2 in it.items() if not k2.startswith("_")} for it in run)
            continue
        pl = song_pools[pi]
        is_reprise_run = pi in seen_pools_before
        seen_pools_before.add(pi)
        med_pace = pool_med_pace.get(pi, 0.28)
        l_freq = pool_line_freq.get(pi, {})

        def _is_recurring_line(idx_q: int) -> bool:
            if not (0 <= idx_q < len(pl)):
                return False
            nk_q = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", pl[idx_q]))
            return bool(nk_q and l_freq.get(nk_q, 0) >= 2)

        prev_bound = (song_runs[r_i - 1][-1]["end"] + 0.5) if r_i > 0 else first_onset
        if filled:
            prev_bound = max(prev_bound, float(filled[-1]["end"]) + 0.12)
        next_bound = (song_runs[r_i + 1][0]["start"] - 0.5) if (r_i + 1 < len(song_runs)) else total_sec_est

        # 1) Leading lines recovery:
        #    - First occurrence of song pool: recover 0 .. first_idx - 1 across tight contiguous singing (max 3.5s/5.5s gap)
        #    - Reprise / Encore run: NEVER hallucinate Verse 1 from line 0! Walk backward strictly within contiguous
        #      singing (max 2.0s silent gap) & recurring-chorus boundary, choosing the exact prefix k whose tempo-expected
        #      duration matches the contiguous vocal span!
        run_work = [dict(it) for it in run]
        first_item = run_work[0]
        first_idx = first_item["_idx"]
        lead_recovered = False
        if first_idx > 0 and first_item["start"] - prev_bound >= 1.2 and (first_idx <= 2 or len(run_work) >= 3):
            if is_reprise_run:
                max_k_rep = min(8, first_idx)
                first_is_rec = _is_recurring_line(first_idx)
                cand_ks: list[tuple[int, list[int], list[float], float]] = []
                for k_back in range(1, max_k_rep + 1):
                    cand_i = first_idx - k_back
                    if first_is_rec and not _is_recurring_line(cand_i):
                        break
                    idxs_k = list(range(cand_i, first_idx))
                    wts_k = [max(1.0, estimate_syllable_units(pl[j_k])) for j_k in idxs_k]
                    cand_ks.append((k_back, idxs_k, wts_k, sum(wts_k)))
                if cand_ks:
                    max_rep_win = min(first_item["start"] - prev_bound, max(8.0, cand_ks[-1][3] * med_pace * 1.45))
                    win_s = max(prev_bound, first_item["start"] - max_rep_win)
                    act_sec, v_first, _ = _contiguous_vocal_span(
                        db_profile, step_sec, gap_thr, win_s, first_item["start"], direction="backward", max_silent_gap=2.0
                    )
                    avail_rep = first_item["start"] - max(prev_bound, v_first)
                    if act_sec >= 0.7 and avail_rep >= 0.8:
                        best_rep = None
                        best_rep_err = float("inf")
                        for k_back, idxs_k, wts_k, syl_k in cand_ks:
                            exp_d = syl_k * med_pace
                            if exp_d <= 0.1:
                                continue
                            ratio_d = avail_rep / exp_d
                            if 0.60 <= ratio_d <= 1.65 and act_sec >= max(0.6, 0.42 * exp_d):
                                err_d = abs(ratio_d - 1.0)
                                if err_d < best_rep_err:
                                    best_rep_err = err_d
                                    best_rep = (idxs_k, wts_k, syl_k, exp_d)
                        if best_rep is not None:
                            idxs_k, wts_k, syl_k, exp_d = best_rep
                            span_e = float(first_item["start"])
                            span_s = max(prev_bound, v_first, span_e - exp_d * 1.35)
                            if (span_e - span_s) >= max(0.60, 0.45 * exp_d) and not _is_unaccompanied_spoken_banter_cluster(
                                [{"start": span_s, "end": span_e}], ref_sing_items, db_profile, db_inst_prof, step_sec
                            ):
                                acc = 0.0
                                for idx_m, wt in zip(idxs_k, wts_k):
                                    s_m = span_s + (span_e - span_s) * (acc / syl_k)
                                    acc += wt
                                    e_m = span_s + (span_e - span_s) * (acc / syl_k)
                                    filled.append({
                                        "start": round(s_m, 2),
                                        "end": round(max(s_m + 0.25, e_m), 2),
                                        "text": pl[idx_m],
                                        "sim": 0.0,
                                    })
                                lead_recovered = True
            else:
                lead_n = first_idx
                lead_weights = [max(1.0, estimate_syllable_units(pl[m_i])) for m_i in range(lead_n)]
                lead_syl = sum(lead_weights)
                max_lead_window = min(first_item["start"] - prev_bound, max(12.0, lead_n * 5.2))
                win_s = max(prev_bound, first_item["start"] - max_lead_window)
                lead_gap_lim = 3.5 if lead_n <= 2 else 5.5
                act_sec, v_first, _ = _contiguous_vocal_span(
                    db_profile, step_sec, gap_thr, win_s, first_item["start"], direction="backward", max_silent_gap=lead_gap_lim
                )
                min_lead_rate = max(0.095, 0.42 * med_pace) if lead_n >= 3 else 0.095
                if act_sec >= max(0.7, 0.08 * lead_syl, 0.35 * med_pace * lead_syl if lead_n >= 3 else 0.0):
                    span_s = max(prev_bound, v_first)
                    span_e = first_item["start"]
                    if (span_e - span_s) >= max(0.60, min_lead_rate * lead_syl) and not _is_unaccompanied_spoken_banter_cluster(
                        [{"start": span_s, "end": span_e}], ref_sing_items, db_profile, db_inst_prof, step_sec
                    ):
                        acc = 0.0
                        for m_i, wt in enumerate(lead_weights):
                            s_m = span_s + (span_e - span_s) * (acc / lead_syl)
                            acc += wt
                            e_m = span_s + (span_e - span_s) * (acc / lead_syl)
                            filled.append({
                                "start": round(s_m, 2),
                                "end": round(max(s_m + 0.25, e_m), 2),
                                "text": pl[m_i],
                                "sim": 0.0,
                            })
                        lead_recovered = True

        # Case 1B (ASR-Verified Anchor-Absorbed Leading Line): if Whisper merged pl[0..first_idx] into first_item!
        if (not lead_recovered) and 1 <= first_idx <= 2:
            asr_first = _norm_lyrics_cmp(first_item.get("_asr_text", ""))
            anch_first = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", first_item["text"]))
            miss_lead_txts = [pl[m_i] for m_i in range(first_idx)]
            miss_lead_norm = "".join(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", t)) for t in miss_lead_txts)
            extra_head_len = len(asr_first) - len(anch_first)
            asr_has_lead = bool(
                miss_lead_norm
                and extra_head_len >= max(3, int(0.55 * len(miss_lead_norm)))
                and (
                    _lyric_similarity(asr_first[: max(len(miss_lead_norm) + 2, extra_head_len + 2)], miss_lead_norm) >= 0.35
                    or extra_head_len >= int(0.80 * len(miss_lead_norm))
                )
            )
            if asr_has_lead:
                all_lead_lines = miss_lead_txts + [first_item["text"]]
                all_w = [max(1.0, estimate_syllable_units(t)) for t in all_lead_lines]
                tot_syl = sum(all_w)
                span_s_all = float(first_item["start"])
                span_e_all = float(first_item["end"])
                if (span_e_all - span_s_all) >= max(1.2, 0.12 * tot_syl):
                    act_all, _, _ = _active_vocal_span(span_s_all, span_e_all)
                    if act_all >= max(0.8, 0.10 * tot_syl):
                        acc = 0.0
                        for m_i, wt in enumerate(all_w[:-1]):
                            s_m = span_s_all + (span_e_all - span_s_all) * (acc / tot_syl)
                            acc += wt
                            e_m = span_s_all + (span_e_all - span_s_all) * (acc / tot_syl)
                            filled.append({
                                "start": round(s_m, 2),
                                "end": round(max(s_m + 0.25, e_m), 2),
                                "text": all_lead_lines[m_i],
                                "sim": 0.0,
                            })
                        first_item["start"] = round(span_s_all + (span_e_all - span_s_all) * (acc / tot_syl), 2)
                        first_item["end"] = round(max(first_item["start"] + 0.25, span_e_all), 2)
                        first_item["sim"] = 0.0

        # 2) Anchors + syllable-rate-aware internal gap recovery (handles both clean gaps AND touching Whisper edges!)
        for k, cur in enumerate(run_work):
            cur_entry = {k2: v2 for k2, v2 in cur.items() if not k2.startswith("_")}
            filled.append(cur_entry)
            if k + 1 < len(run_work):
                nxt = run_work[k + 1]
                cur_idx, nxt_idx = cur["_idx"], nxt["_idx"]
                mid_rec, new_cur_end, new_nxt_start = _recover_missing_lines_between_anchors(
                    cur, nxt, pl, cur_idx, nxt_idx, _active_vocal_span, song_sec_per_syl=med_pace
                )
                if mid_rec:
                    if new_cur_end is not None:
                        cur_entry["end"] = new_cur_end
                        # Mark redistributed anchor boundary soft so block aligner can freely refine its exact edge
                        cur_entry["sim"] = 0.0
                    if new_nxt_start is not None:
                        nxt["start"] = new_nxt_start
                        nxt["sim"] = 0.0
                    filled.extend(mid_rec)

        # 3) Trailing lines recovery:
        #    - First occurrence: recover last_idx + 1 .. len(pl) - 1 across contiguous singing (tempo-validated)
        #    - Reprise / Encore run: NEVER recover the entire rest of the song! Cap strictly within contiguous
        #      singing (max 2.0s silent gap), recurring-chorus boundary, and tempo-expected span (preserving room
        #      for the next encore's lead-in when another reprise of the same pool immediately follows!).
        last_item = run_work[-1]
        last_idx = last_item["_idx"]
        trail_n_chk = (len(pl) - 1 - last_idx) if 0 <= last_idx < len(pl) - 1 else 0
        trail_recovered = False
        if trail_n_chk > 0 and next_bound - last_item["end"] >= 1.2 and (trail_n_chk <= 2 or len(run_work) >= 3):
            if is_reprise_run:
                max_k_tr = min(4, trail_n_chk)
                last_is_rec = _is_recurring_line(last_idx)
                cand_trs: list[tuple[int, list[int], list[float], float]] = []
                for k_fwd in range(1, max_k_tr + 1):
                    cand_i = last_idx + k_fwd
                    if last_is_rec and not _is_recurring_line(cand_i):
                        break
                    idxs_k = list(range(last_idx + 1, cand_i + 1))
                    wts_k = [max(1.0, estimate_syllable_units(pl[j_k])) for j_k in idxs_k]
                    cand_trs.append((k_fwd, idxs_k, wts_k, sum(wts_k)))
                if cand_trs:
                    # If the very next run is another reprise of the same song starting mid-chorus, reserve
                    # proportional room for its missing chorus lead-in so trailing recovery never steals it!
                    eff_next_b = next_bound
                    if r_i + 1 < len(song_runs) and song_runs[r_i + 1][0].get("_pool", -1) == pi:
                        nxt_first_idx = int(song_runs[r_i + 1][0].get("_idx", 0))
                        nxt_lead_syl = 0.0
                        if nxt_first_idx > 0 and _is_recurring_line(nxt_first_idx):
                            j_nl = nxt_first_idx - 1
                            while j_nl >= 0 and _is_recurring_line(j_nl) and (nxt_first_idx - j_nl) <= 4:
                                nxt_lead_syl += max(1.0, estimate_syllable_units(pl[j_nl]))
                                j_nl -= 1
                        if nxt_lead_syl > 0.0:
                            gap_tot = max(0.0, float(song_runs[r_i + 1][0]["start"]) - float(last_item["end"]))
                            tr_syl_est = cand_trs[-1][3]
                            share = tr_syl_est / max(1.0, tr_syl_est + nxt_lead_syl)
                            eff_next_b = min(next_bound, float(last_item["end"]) + max(0.8, gap_tot * share))
                    max_tr_win = min(eff_next_b - last_item["end"], max(6.0, cand_trs[-1][3] * med_pace * 1.35))
                    win_e = min(eff_next_b, last_item["end"] + max_tr_win)
                    act_sec, _, v_last = _contiguous_vocal_span(
                        db_profile, step_sec, gap_thr, last_item["end"], win_e, direction="forward", max_silent_gap=2.0
                    )
                    avail_tr = min(eff_next_b, v_last) - float(last_item["end"])
                    if act_sec >= 0.7 and avail_tr >= 0.8:
                        best_tr = None
                        best_tr_err = float("inf")
                        for k_fwd, idxs_k, wts_k, syl_k in cand_trs:
                            exp_d = syl_k * med_pace
                            if exp_d <= 0.1:
                                continue
                            ratio_d = avail_tr / exp_d
                            if 0.55 <= ratio_d <= 1.65 and act_sec >= max(0.6, 0.42 * exp_d):
                                err_d = abs(ratio_d - 1.0)
                                if err_d < best_tr_err:
                                    best_tr_err = err_d
                                    best_tr = (idxs_k, wts_k, syl_k, exp_d)
                        if best_tr is not None:
                            idxs_k, wts_k, syl_k, exp_d = best_tr
                            span_s = float(last_item["end"])
                            span_e = min(eff_next_b, v_last, span_s + exp_d * 1.30)
                            if (span_e - span_s) >= max(0.60, 0.42 * exp_d) and not _is_unaccompanied_spoken_banter_cluster(
                                [{"start": span_s, "end": span_e}], ref_sing_items, db_profile, db_inst_prof, step_sec
                            ):
                                acc = 0.0
                                for idx_m, wt in zip(idxs_k, wts_k):
                                    s_m = span_s + (span_e - span_s) * (acc / syl_k)
                                    acc += wt
                                    e_m = span_s + (span_e - span_s) * (acc / syl_k)
                                    filled.append({
                                        "start": round(s_m, 2),
                                        "end": round(max(s_m + 0.25, e_m), 2),
                                        "text": pl[idx_m],
                                        "sim": 0.0,
                                    })
                                trail_recovered = True
            else:
                trail_n = trail_n_chk
                trail_weights = [max(1.0, estimate_syllable_units(pl[last_idx + 1 + m_i])) for m_i in range(trail_n)]
                trail_syl = sum(trail_weights)
                max_trail_window = min(next_bound - last_item["end"], max(12.0, trail_n * 5.2))
                win_e = min(next_bound, last_item["end"] + max_trail_window)
                trail_gap_lim = 3.5 if (trail_n <= 2 or (r_i + 1 < len(song_runs) and song_runs[r_i + 1][0].get("_pool", -1) == pi)) else 6.0
                act_sec, _, v_last = _contiguous_vocal_span(
                    db_profile, step_sec, gap_thr, last_item["end"], win_e, direction="forward", max_silent_gap=trail_gap_lim
                )
                min_tr_rate = max(0.095, 0.42 * med_pace) if trail_n >= 3 else 0.095
                if act_sec >= max(0.7, 0.08 * trail_syl, 0.35 * med_pace * trail_syl if trail_n >= 3 else 0.0):
                    span_s = last_item["end"]
                    span_e = min(next_bound, v_last)
                    if (span_e - span_s) >= max(0.60, min_tr_rate * trail_syl) and not _is_unaccompanied_spoken_banter_cluster(
                        [{"start": span_s, "end": span_e}], ref_sing_items, db_profile, db_inst_prof, step_sec
                    ):
                        acc = 0.0
                        for m_i, wt in enumerate(trail_weights):
                            s_m = span_s + (span_e - span_s) * (acc / trail_syl)
                            acc += wt
                            e_m = span_s + (span_e - span_s) * (acc / trail_syl)
                            filled.append({
                                "start": round(s_m, 2),
                                "end": round(max(s_m + 0.25, e_m), 2),
                                "text": pl[last_idx + 1 + m_i],
                                "sim": 0.0,
                            })
                        trail_recovered = True

        # Case 3B (ASR-Verified Anchor-Absorbed Trailing Line): if Whisper merged pl[last_idx..end] into last_item!
        if (not trail_recovered) and 1 <= trail_n_chk <= 2 and filled:
            asr_last = _norm_lyrics_cmp(last_item.get("_asr_text", ""))
            anch_last = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", last_item["text"]))
            miss_trail_txts = [pl[last_idx + 1 + m_i] for m_i in range(trail_n_chk)]
            miss_trail_norm = "".join(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", t)) for t in miss_trail_txts)
            extra_tail_len = len(asr_last) - len(anch_last)
            asr_has_trail = bool(
                miss_trail_norm
                and extra_tail_len >= max(3, int(0.55 * len(miss_trail_norm)))
                and (
                    _lyric_similarity(asr_last[-max(len(miss_trail_norm) + 2, extra_tail_len + 2) :], miss_trail_norm) >= 0.35
                    or extra_tail_len >= int(0.80 * len(miss_trail_norm))
                )
            )
            if asr_has_trail:
                all_trail_lines = [last_item["text"]] + miss_trail_txts
                all_w = [max(1.0, estimate_syllable_units(t)) for t in all_trail_lines]
                tot_syl = sum(all_w)
                span_s_all = float(filled[-1]["start"])
                span_e_all = float(filled[-1]["end"])
                if (span_e_all - span_s_all) >= max(1.2, 0.12 * tot_syl):
                    act_all, _, _ = _active_vocal_span(span_s_all, span_e_all)
                    if act_all >= max(0.8, 0.10 * tot_syl):
                        acc = all_w[0]
                        filled[-1]["end"] = round(max(span_s_all + 0.25, span_s_all + (span_e_all - span_s_all) * (acc / tot_syl)), 2)
                        filled[-1]["sim"] = 0.0
                        for m_i, wt in enumerate(all_w[1:]):
                            s_m = span_s_all + (span_e_all - span_s_all) * (acc / tot_syl)
                            acc += wt
                            e_m = span_s_all + (span_e_all - span_s_all) * (acc / tot_syl)
                            filled.append({
                                "start": round(s_m, 2),
                                "end": round(max(s_m + 0.25, e_m), 2),
                                "text": miss_trail_txts[m_i],
                                "sim": 0.0,
                            })

    matched = filled

    # Exclude any unmatched ASR gap whose timestamp was ALREADY covered by recovered official lyrics!
    def _covered_by_matched(t_mid: float) -> bool:
        for m in matched:
            if (m["start"] - 1.0) <= t_mid <= (m["end"] + 1.0):
                return True
        return False

    # First-Principles Unmatched-Cluster Separation of Concerns:
    # - On SINGLE-SONG official performances (`len(song_pools) == 1`), NEVER inject raw Stage-1 Whisper
    #   `unmatched_clusters` (which polluted concert alignments with piano-pad MC banter / 'Zither Harp'
    #   hallucinations as fake sim=0.5 anchors; genuine rewritten verses are handled by Post-CTC Qwen3 Arbiter!).
    # - On MULTI-SONG medleys (`len(song_pools) >= 2`), allow unindexed medley segments ONLY when they prove
    #   sustained harmonic singing (voiced_frac >= 0.40), lexical lyric diversity, and zero banter/script noise,
    #   emitted with sim=0.0 (never fake sim=0.5 anchor authority!).
    if len(song_pools) >= 2:
        remaining_gaps = [g for g in unmatched_gaps if not _covered_by_matched(0.5 * (g["start"] + g["end"]))]
        unmatched_clusters = _find_sustained_unmatched_clusters(remaining_gaps)
        v20_um = _compute_voicing_profile_20ms(audio_16k, 0.02) if len(audio_16k) >= 16000 * 10 else np.array([], dtype=np.float32)
        for cl in unmatched_clusters:
            if _is_unaccompanied_spoken_banter_cluster(cl, matched, db_profile, db_inst_prof, step_sec):
                print(
                    f"[Lyrics] Filtered unaccompanied concert MC banter cluster "
                    f"({cl[0]['start']:.1f}s-{cl[-1]['end']:.1f}s, {len(cl)} spoken segments).",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            cl_txt = " ".join(str(g.get("text") or "") for g in cl)
            if not _is_genuine_lyric_span_text(cl_txt, song_is_cjk=is_cjk_song):
                continue
            if len(v20_um) >= 50:
                f0_u = max(0, int(float(cl[0]["start"]) / 0.02))
                f1_u = min(len(v20_um), int(float(cl[-1]["end"]) / 0.02))
                if f1_u > f0_u + 25 and float(np.mean(v20_um[f0_u:f1_u] >= 0.50)) < 0.40:
                    continue
            for g in cl:
                gt = str(g.get("text") or "").strip()
                if gt and not is_foreign_script_asr_hallucination(gt, lang):
                    matched.append({"start": g["start"], "end": g["end"], "text": gt, "sim": 0.0})
    matched.sort(key=lambda x: x["start"])

    # Group into bounded contiguous singing blocks (split on gaps > 4.5s OR when a continuous block exceeds
    # 55s / 28 lines at a verified anchor boundary) so unconstrained forced alignment never drifts +40s on dense rap!
    blocks: list[list[dict]] = []
    for item in matched:
        if not blocks:
            blocks.append([item])
            continue
        gap_b = float(item["start"]) - float(blocks[-1][-1]["end"])
        blk_span = float(item["end"]) - float(blocks[-1][0]["start"])
        hit_span_cap = (
            (blk_span > 55.0 or len(blocks[-1]) >= 28)
            and float(item.get("sim") or 0.0) > 0.0
            and float(blocks[-1][-1].get("sim") or 0.0) > 0.0
        )
        if gap_b > 4.5 or hit_span_cap:
            blocks.append([item])
        else:
            blocks[-1].append(item)

    total_sec = len(audio_16k) / 16000.0 if len(audio_16k) > 0 else 0.0
    blk_thr_db = _adaptive_vocal_threshold_db(db_profile, margin_db=-1.0) if len(db_profile) > 0 else None
    final_lines: list[dict] = []
    for b_idx, blk in enumerate(blocks):
        prev_end_bound = (blocks[b_idx - 1][-1]["end"] + 0.15) if b_idx > 0 else first_onset
        next_start_bound = (blocks[b_idx + 1][0]["start"] - 0.15) if (b_idx + 1 < len(blocks)) else total_sec
        b_start = max(first_onset, prev_end_bound, blk[0]["start"] - 1.5)
        b_end = min(total_sec, next_start_bound, blk[-1]["end"] + 4.5) if total_sec > 0 else (blk[-1]["end"] + 4.5)
        if len(audio_16k) > 0 and b_end > b_start + 0.5:
            chunk = audio_16k[int(b_start * 16000) : int(b_end * 16000)]
            blk_text = "\n".join(x["text"] for x in blk)
            blk_lang = detect_lyrics_language([x["text"] for x in blk])
            if blk_lang == "zh" and lang == "yue":
                blk_lang = "yue"
            blk_time_map: list[tuple[float, float, float, float]] = []
            align_chunk = chunk
            if (b_end - b_start) >= 20.0 and len(db_profile) > 0:
                di0 = max(0, int(b_start / step_sec))
                di1 = min(len(db_profile), int(b_end / step_sec))
                if di1 > di0 + 20:
                    align_chunk, blk_time_map = build_silence_collapsed_audio(
                        chunk, db_profile[di0:di1], step_sec, thr_db=blk_thr_db
                    )
            try:
                al = _safe_stable_align(
                    model,
                    align_chunk,
                    blk_text,
                    language=_whisper_align_lang(blk_lang),
                    original_split=True,
                    fast_mode=True,
                    max_wall_sec=max(45.0, (b_end - b_start) * 2.5),
                )
                al_segs = list(al.segments or [])
            except Exception:
                al_segs = []
        else:
            al_segs = []
            blk_time_map = []

        # Block-level anchor-drift rejection: if model.align drifted >4.5s or collapsed >=2 verified anchors
        # (or >=25% of anchors), discard the drifted pass and keep the strictly-monotonic anchor scaffold!
        use_al_segs = (len(al_segs) == len(blk))
        if use_al_segs:
            n_anch_b = 0
            n_bad_anch = 0
            for seg_c, ref_c in zip(al_segs, blk):
                if float(ref_c.get("sim") or 0.0) <= 0.0:
                    continue
                n_anch_b += 1
                cs_l = _map_comp_to_real(float(seg_c.start), blk_time_map, is_end=False) if blk_time_map else float(seg_c.start)
                ce_l = _map_comp_to_real(float(seg_c.end), blk_time_map, is_end=True) if blk_time_map else float(seg_c.end)
                if abs((b_start + cs_l) - float(ref_c["start"])) > 4.5 or (ce_l - cs_l) <= 0.15:
                    n_bad_anch += 1
            if n_anch_b >= 2 and (n_bad_anch >= 2 or (n_bad_anch / n_anch_b) >= 0.25):
                use_al_segs = False

        if use_al_segs:
            blk_out: list[tuple[bool, dict, dict]] = []
            for seg, ref in zip(al_segs, blk):
                seg_s = _map_comp_to_real(float(seg.start), blk_time_map, is_end=False) if blk_time_map else float(seg.start)
                seg_e = _map_comp_to_real(float(seg.end), blk_time_map, is_end=True) if blk_time_map else float(seg.end)
                raw_s = b_start + seg_s
                raw_e = b_start + seg_e
                raw_dur = raw_e - raw_s
                n_syl = estimate_syllable_units(ref["text"])
                is_real_anchor = float(ref.get("sim") or 0.0) > 0.0
                # Only drop a collapsed recovered line when its reference span ALSO lacks vocal energy!
                if (not is_real_anchor) and (raw_dur <= 0.12 or (n_syl >= 4.0 and (raw_dur / n_syl) < 0.035)):
                    if not segment_has_vocal_energy(db_profile, step_sec, float(ref["start"]), float(ref["end"])):
                        continue
                    s_abs = round(max(first_onset, float(ref["start"])), 2)
                    e_abs = round(max(s_abs + 0.5, float(ref["end"])), 2)
                    blk_out.append((False, ref, {
                        "start": s_abs,
                        "end": e_abs,
                        "text": ref["text"],
                        "words": _even_words_for_line(ref["text"], s_abs, e_abs),
                    }))
                    continue
                s_abs = round(max(first_onset, raw_s), 2)
                e_abs = round(max(s_abs + 0.35, raw_e), 2)
                anchor_drifted = is_real_anchor and abs(s_abs - ref["start"]) > 4.5
                totally_collapsed = raw_dur <= 0.05
                if anchor_drifted or (is_real_anchor and totally_collapsed):
                    s_abs = round(max(first_onset, ref["start"]), 2)
                    e_abs = round(max(s_abs + 0.6, ref["end"]), 2)
                    words_out = _even_words_for_line(ref["text"], s_abs, e_abs)
                else:
                    words_out = []
                    for w in (seg.words or []):
                        wt = (w.word or "").strip()
                        if not wt:
                            continue
                        ws_l = _map_comp_to_real(float(w.start), blk_time_map, is_end=False) if blk_time_map else float(w.start)
                        we_l = _map_comp_to_real(float(w.end), blk_time_map, is_end=True) if blk_time_map else float(w.end)
                        ws = round(max(s_abs, b_start + ws_l), 3)
                        we = round(max(ws, b_start + we_l), 3)
                        words_out.append({"start": ws, "end": we, "word": wt})
                blk_out.append((is_real_anchor, ref, {"start": s_abs, "end": e_abs, "text": ref["text"], "words": words_out}))

            # Strict non-anchor clamping: a recovered non-anchor line may NEVER overrun a surrounding verified
            # anchor and trigger a domino crush in the monotonic pass below!
            for bi_k, (is_anch_k, ref_k, ln_k) in enumerate(blk_out):
                if is_anch_k:
                    continue
                lo_c = max(
                    (float(blk_out[j][2]["end"]) for j in range(bi_k) if blk_out[j][0]),
                    default=first_onset,
                )
                hi_c = min(
                    (float(blk_out[j][2]["start"]) for j in range(bi_k + 1, len(blk_out)) if blk_out[j][0]),
                    default=(total_sec if total_sec > 0 else float(ln_k["end"]) + 5.0),
                )
                if float(ln_k["start"]) < lo_c - 0.10 or float(ln_k["end"]) > hi_c + 0.10:
                    s_c = round(max(lo_c, min(hi_c - 0.25, float(ref_k["start"]))), 2)
                    e_c = round(max(s_c + 0.25, min(hi_c, float(ref_k["end"]))), 2)
                    ln_k["start"] = s_c
                    ln_k["end"] = e_c
                    ln_k["words"] = _even_words_for_line(ln_k["text"], s_c, e_c)
            for _, _, ln_k in blk_out:
                final_lines.append(ln_k)
        else:
            for ref in blk:
                s_abs = round(max(first_onset, ref["start"]), 2)
                e_abs = round(max(s_abs + 0.6, ref["end"]), 2)
                final_lines.append({
                    "start": s_abs,
                    "end": e_abs,
                    "text": ref["text"],
                    "words": _even_words_for_line(ref["text"], s_abs, e_abs),
                })

    # Ensure strictly monotonic non-overlapping line boundaries before acoustic refinement
    for idx in range(1, len(final_lines)):
        if final_lines[idx]["start"] < final_lines[idx - 1]["start"] + 0.2:
            final_lines[idx]["start"] = round(final_lines[idx - 1]["end"], 2)
            final_lines[idx]["end"] = round(max(final_lines[idx]["start"] + 0.4, final_lines[idx]["end"]), 2)
        elif final_lines[idx]["start"] < final_lines[idx - 1]["end"]:
            final_lines[idx - 1]["end"] = round(max(final_lines[idx - 1]["start"] + 0.3, final_lines[idx]["start"]), 2)

    return refine_alignment_with_acoustics(final_lines, db_profile, step_sec, total_sec, first_onset)


QWEN3_LANG_MAP = {
    "zh": "Chinese",
    "yue": "Cantonese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
}


def _lang_codes_compatible(lang_a: str, lang_b: str) -> bool:
    """True when two ISO/script language codes belong to the same compatible language/script family."""
    a = (lang_a or "").strip().lower().split("-")[0].split("_")[0]
    b = (lang_b or "").strip().lower().split("-")[0].split("_")[0]
    if not a or not b or a == b:
        return True
    zh_fam = {"zh", "yue", "cmn"}
    if a in zh_fam and b in zh_fam:
        return True
    # Only group genuinely mutually-intelligible language code pairs — NEVER conflate English with
    # Spanish/French/Vietnamese/Indonesian/German (which allowed English translation CC to hijack ES/FR/VI MVs!)
    close_fams = ({"id", "ms"}, {"no", "nb", "nn"}, {"hr", "sr", "bs"})
    for fam in close_fams:
        if a in fam and b in fam:
            return True
    return False


def _sub_lang_matches_audio_lang(sub_lang: str, sub_lines: list[dict], audio_lang: str) -> bool:
    """Audio-grounded YouTube CC language contract: verifies that a human subtitle track's actual text script
    matches the language being SUNG in the vocals (blocks English-translated CC on Cantonese/JP/KR MVs and
    Chinese-translated CC on English/JP/KR MVs!), while preserving genuine time-alternating code-switched
    bilingual human CC tracks (e.g. Cantopop/J-Pop/K-Pop verses + full-sentence English choruses!).
    """
    al = (audio_lang or "").strip().lower().split("-")[0].split("_")[0]
    if not al or not sub_lines:
        return True
    cc_lang = detect_lyrics_language([str(ln.get("text") or "") for ln in sub_lines], sub_lang=sub_lang)
    if _lang_codes_compatible(cc_lang, al):
        return True
    # Code-switched bilingual CC invariant: monolingual translations translate ALL lines into one target script
    # (0 pure-Latin multi-word chorus lines in 【中字】 translations; 0 pure-CJK lines in English translations).
    # When a track genuinely alternates >=4 pure-CJK/JP/KR lines (>=15%) AND >=3 multi-word pure-Latin lines (>=10%),
    # it explicitly contains both scripts and is compatible when audio probes land on the English chorus!
    n_sub = len(sub_lines)
    if n_sub >= 10 and cc_lang in ("zh", "yue", "ja", "ko") and _lang_codes_compatible(al, "en"):
        pure_asian = 0
        pure_latin = 0
        for ln in sub_lines:
            t_s = str(ln.get("text") or "")
            has_asian = bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", t_s))
            has_lat3 = len(re.findall(r"[A-Za-z']{2,}", t_s)) >= 3
            if has_asian and not has_lat3 and len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", t_s)) >= 3:
                pure_asian += 1
            elif has_lat3 and not has_asian:
                pure_latin += 1
        if pure_asian >= 4 and (pure_asian / n_sub) >= 0.15 and pure_latin >= 3 and (pure_latin / n_sub) >= 0.10:
            return True
    return False


def _detect_sung_audio_language(
    audio_16k: np.ndarray,
    db_profile: Optional[np.ndarray],
    step_sec: float,
    first_onset: float,
    device_mode: str,
    expected_lang: str = "",
    preloaded_model=None,
) -> tuple[str, float]:
    """Fast unbiased audio-language ID on silence-collapsed active singing (~0.15s GPU).
    Samples 24s at ~25% of active singing; if it disagrees with `expected_lang`, confirms on a second 24s window
    at ~60% so bilingual songs (e.g. Cantopop with 1 English chorus) NEVER trigger false rejections!
    """
    if len(audio_16k) < 16000 * 8:
        return "", 0.0
    comp_a = audio_16k
    if db_profile is not None and len(db_profile) > 0 and step_sec > 0:
        ca, _ = build_silence_collapsed_audio(audio_16k, db_profile, step_sec, sr=16000)
        if len(ca) >= 16000 * 8:
            comp_a = ca
    else:
        s0_raw = int(max(0.0, first_onset) * 16000)
        if len(audio_16k) - s0_raw >= 16000 * 8:
            comp_a = audio_16k[s0_raw:]

    n_c = len(comp_a)
    win_n = 16000 * 24
    s1 = int(n_c * 0.22) if n_c > win_n * 1.6 else 0
    clip1 = comp_a[s1 : min(n_c, s1 + win_n)]
    if len(clip1) < 16000 * 5:
        return "", 0.0

    m_owned = None
    try:
        def _id_clip(m_obj, clip_arr: np.ndarray) -> tuple[str, float]:
            if hasattr(m_obj, "transcribe_original"):
                _, inf = m_obj.transcribe_original(
                    clip_arr, beam_size=1, temperature=0.0, vad_filter=False, condition_on_previous_text=False
                )
                return (getattr(inf, "language", "") or "").lower(), float(getattr(inf, "language_probability", 0.0) or 0.0)
            if hasattr(m_obj, "detect_language"):
                _, inf = m_obj.transcribe(
                    clip_arr, beam_size=1, temperature=0.0, vad_filter=False, condition_on_previous_text=False
                )
                return (getattr(inf, "language", "") or "").lower(), float(getattr(inf, "language_probability", 0.0) or 0.0)
            res_i = m_obj.transcribe(
                clip_arr, beam_size=1, temperature=0.0, vad=False, condition_on_previous_text=False, verbose=False
            )
            return (getattr(res_i, "language", "") or "").lower(), 0.85

        m_use = preloaded_model
        if m_use is None:
            add_nvidia_dll_dirs()
            free_mb = query_free_vram_mb()
            dev = "cuda" if (device_mode != "cpu" and (device_mode == "gpu" or free_mb >= WHISPER_MIN_VRAM_MB)) else "cpu"
            try:
                m_owned = _load_faster_whisper_model(dev)
            except Exception:
                m_owned = _load_faster_whisper_model("cpu")
            m_use = m_owned

        lang1, prob1 = _id_clip(m_use, clip1)
        if not lang1:
            return "", 0.0
        # Low-confidence single-slice guard: if the 22% slice landed on an instrumental hum, vocalizing chant,
        # or short hook (prob1 < 0.70), sample opening singing (2%) and second half (58%) and pick consensus/max!
        if prob1 < 0.70 and n_c >= int(win_n * 1.4):
            cands: list[tuple[str, float]] = [(lang1, prob1)]
            for frac, dur_s in ((0.02, 24), (0.58, 24)):
                st_c = int(n_c * frac)
                cl_c = comp_a[st_c : min(n_c, st_c + 16000 * dur_s)]
                if len(cl_c) >= 16000 * 8:
                    lc, pc = _id_clip(m_use, cl_c)
                    if lc:
                        cands.append((lc, pc))
            # Pick language with highest total probability mass across sampled windows
            score_by_l: dict[str, float] = {}
            max_by_l: dict[str, float] = {}
            for lc, pc in cands:
                score_by_l[lc] = score_by_l.get(lc, 0.0) + pc
                max_by_l[lc] = max(max_by_l.get(lc, 0.0), pc)
            best_l = max(score_by_l, key=lambda k: score_by_l[k])
            lang1, prob1 = best_l, max_by_l[best_l]
        # Two-window confirmation on disagreement: prevents a single English chorus inside a Cantonese/JP/KR song
        # from ever causing a false mismatch!
        if expected_lang and not _lang_codes_compatible(expected_lang, lang1) and n_c >= int(win_n * 2.2):
            s2 = int(n_c * 0.58)
            clip2 = comp_a[s2 : min(n_c, s2 + win_n)]
            if len(clip2) >= 16000 * 8:
                lang2, prob2 = _id_clip(m_use, clip2)
                if lang2 and _lang_codes_compatible(expected_lang, lang2):
                    return lang2, prob2
                # In standard Pop form (V1 0-18% -> C1 18-38% -> V2 38-54% -> C2 54-74%), BOTH 22% and 58%
                # land on English Choruses 1 & 2! Check Verse 1 opening (2%) before declaring script mismatch.
                clip0 = comp_a[int(n_c * 0.02) : min(n_c, s1, int(n_c * 0.02) + 16000 * 18)]
                if len(clip0) >= 16000 * 8:
                    lang0, prob0 = _id_clip(m_use, clip0)
                    if lang0 and _lang_codes_compatible(expected_lang, lang0):
                        return lang0, prob0
                if lang2 and _lang_codes_compatible(lang1, lang2):
                    return lang1, max(prob1, prob2)
        return lang1, prob1
    except Exception:
        return "", 0.0
    finally:
        _unload_whisper_model(m_owned)
        m_owned = None


def _detect_cantonese_vs_mandarin_audio(
    audio_16k: np.ndarray,
    first_onset: float,
    lines: list[dict],
    sub_lang: str = "",
    meta_lang: str = "",
    preloaded_model=None,
    db_profile: Optional[np.ndarray] = None,
    step_sec: float = 0.1,
) -> str:
    """Resolve Chinese lyrics ('zh' vs 'yue') so Mandarin songs use Qwen3 'Chinese' and Cantonese songs use 'Cantonese'!
    Samples actual mid-song CJK singing (skipping intro banter/English intros & instrumental solos!) and reuses any already-loaded Whisper model.
    """
    lang_hint = sub_lang or meta_lang
    base = detect_lyrics_language([ln.get("text", "") for ln in lines], sub_lang=lang_hint)
    if base != "zh":
        return base
    # If meta_lang explicitly indicates Cantonese (yue / zh-HK), resolve immediately (0s)
    ml = (meta_lang or "").strip().lower()
    if ml.startswith("yue") or (ml.startswith("zh") and "hk" in ml):
        return "yue"

    # For literary Chinese (e.g. 林夕/黃偉文 Cantopop vs Mandopop), run a fast 24s Whisper language-ID check.
    if len(audio_16k) >= 16000 * 10:
        m_owned = None
        try:
            # Prefer silence-collapsed active vocals so sampling at 25% NEVER lands in an instrumental solo!
            src_audio = audio_16k
            if db_profile is not None and len(db_profile) > 0 and step_sec > 0:
                ca, _ = build_silence_collapsed_audio(audio_16k, db_profile, step_sec, sr=16000)
                if len(ca) >= 16000 * 8:
                    src_audio = ca
            audio_dur_s = len(src_audio) / 16000.0
            if src_audio is audio_16k:
                cjk_starts = [
                    float(ln["start"])
                    for ln in lines
                    if isinstance(ln, dict) and ln.get("start") is not None and re.search(r"[\u4e00-\u9fff]", ln.get("text", ""))
                ]
                if len(set(round(x, 1) for x in cjk_starts)) >= 4:
                    sample_start = cjk_starts[len(cjk_starts) // 4]
                else:
                    sample_start = max(first_onset, min(audio_dur_s - 24.0, first_onset + max(0.0, (audio_dur_s - first_onset) * 0.25)))
            else:
                sample_start = max(0.0, min(audio_dur_s - 24.0, audio_dur_s * 0.22))
            s0 = int(max(0.0, sample_start) * 16000)
            if len(src_audio) - s0 < 16000 * 8:
                s0 = 0 if src_audio is not audio_16k else int(max(0.0, first_onset) * 16000)
            s1 = min(len(src_audio), s0 + 16000 * 24)
            clip = src_audio[s0:s1]
            if len(clip) >= 16000 * 5:
                det = ""
                if preloaded_model is not None:
                    if hasattr(preloaded_model, "transcribe_original"):
                        _, info = preloaded_model.transcribe_original(
                            clip, beam_size=1, temperature=0.0, vad_filter=False, condition_on_previous_text=False
                        )
                        det = (getattr(info, "language", "") or "").lower()
                    else:
                        res_id = preloaded_model.transcribe(
                            clip, beam_size=1, temperature=0.0, vad=False, condition_on_previous_text=False, verbose=False
                        )
                        det = (getattr(res_id, "language", "") or "").lower()
                else:
                    add_nvidia_dll_dirs()
                    free_mb = query_free_vram_mb()
                    dev = "cuda" if free_mb >= WHISPER_MIN_VRAM_MB else "cpu"
                    m_owned = _load_faster_whisper_model(dev)
                    _, info = m_owned.transcribe(clip, beam_size=1, temperature=0.0, vad_filter=False, condition_on_previous_text=False)
                    det = (getattr(info, "language", "") or "").lower()
                if det == "yue":
                    return "yue"
        except Exception:
            pass
        finally:
            _unload_whisper_model(m_owned)
            m_owned = None
    return "zh"


_CTC_ROMANIZERS: dict = {}

# Top uniquely-Cantonese colloquial morphemes whose Mandarin pypinyin phonemes are acoustically alien
# (e.g. 係/喺: /hai/ vs 'xi', 唔: /m/ vs 'wu', 佢: /keoi/ vs 'qu', 諗: /nam/ vs 'shen', 睇: /tai/ vs 'di')
_YUE_COLLOQUIAL_CTC_MAP: dict[str, str] = {
    "係": "hai", "喺": "hai", "唔": "m", "佢": "keoi", "諗": "nam", "睇": "tai",
    "嚟": "lai", "冇": "mou", "畀": "bei", "俾": "bei", "撳": "gam", "咗": "zo",
    "嘅": "ge", "啲": "di", "乜": "mat", "咁": "gam", "嗰": "go", "嘢": "je",
    "㗎": "ga", "咩": "me", "哋": "dei", "晒": "sai", "曬": "sai", "噃": "bo",
    "𡃁": "leng", "𠱁": "tam", "𨳒": "diu", "𨳍": "cat", "𨶙": "lan",
}
_EN_LETTER_SPOKEN: dict[str, str] = {
    "a": "ei", "b": "bi", "c": "si", "d": "di", "e": "i", "f": "ef", "g": "ji",
    "h": "eich", "i": "ai", "j": "jei", "k": "kei", "l": "el", "m": "em", "n": "en",
    "o": "ou", "p": "pi", "q": "kyu", "r": "ar", "s": "es", "t": "ti", "u": "yu",
    "v": "vi", "w": "dabyu", "x": "eks", "y": "wai", "z": "zi",
}
_DIGIT_SPOKEN_BY_LANG: dict[str, dict[str, str]] = {
    "yue": {"0": "ling", "1": "yat", "2": "yi", "3": "saam", "4": "sei", "5": "ng", "6": "luk", "7": "cat", "8": "baat", "9": "gau"},
    "zh": {"0": "ling", "1": "yi", "2": "er", "3": "san", "4": "si", "5": "wu", "6": "liu", "7": "qi", "8": "ba", "9": "jiu"},
    "ja": {"0": "zero", "1": "ichi", "2": "ni", "3": "san", "4": "yon", "5": "go", "6": "roku", "7": "nana", "8": "hachi", "9": "kyu"},
    "en": {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"},
}
_CYRILLIC_TO_LATIN: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "ye", "ё": "yo", "ж": "zh",
    "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts",
    "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    "і": "i", "ї": "yi", "є": "ye", "ґ": "g",
}
_BOPOMOFO_TO_LATIN: dict[str, str] = {
    "ㄅ": "b", "ㄆ": "p", "ㄇ": "m", "ㄈ": "f", "ㄉ": "d", "ㄊ": "t", "ㄋ": "n", "ㄌ": "l",
    "ㄍ": "g", "ㄎ": "k", "ㄏ": "h", "ㄐ": "j", "ㄑ": "q", "ㄒ": "x", "ㄓ": "zh", "ㄔ": "ch",
    "ㄕ": "sh", "ㄖ": "r", "ㄗ": "z", "ㄘ": "c", "ㄙ": "s", "ㄧ": "i", "ㄨ": "u", "ㄩ": "u",
    "ㄚ": "a", "ㄛ": "o", "ㄜ": "e", "ㄝ": "e", "ㄞ": "ai", "ㄟ": "ei", "ㄠ": "ao", "ㄡ": "ou",
    "ㄢ": "an", "ㄣ": "en", "ㄤ": "ang", "ㄥ": "eng", "ㄦ": "er",
}


def _romanize_token_for_ctc(tok: str, valid_chars: set[str], lang_hint: str = "") -> str:
    """Convert multilingual KTV token into MMS_FA Latin phoneme symbols (`a-z'` or `*` wildcard).

    Handles:
    - Accented European Latin via Unicode NFKD diacritic folding (`corazón`->`corazon`, `người`->`nguoi`).
    - Numbers (`1874`, `520`, `58`) & vowel-less uppercase acronyms (`MTV`, `CD`, `Y2K`, `5G`) via spoken expansion.
    - Colloquial Cantonese morphemes (`係/喺/唔/佢/諗/睇/嚟`) when `lang_hint == "yue"`.
    - Taiwanese Bopomofo (`ㄍㄧㄥ`->`ging`), Cyrillic (`привет`->`privyet`), Japanese Kana (`pykakasi`),
      Korean Hangul (`hangul-romanize`), and CJK Hanzi (`pypinyin` matching Meta `uroman`).
    """
    import unicodedata

    if not tok:
        return "*"
    lh = (lang_hint or "").strip().lower().split("-")[0].split("_")[0]
    # 0) Colloquial Cantonese single-char acoustic override (fixes >50% syllable target mismatch on HK Cantopop/Rap!)
    if len(tok) == 1 and tok in _YUE_COLLOQUIAL_CTC_MAP and (lh == "yue" or tok in ("𡃁", "𠱁", "𨳒", "𨳍", "𨶙", "冇", "嘅", "咗", "啲", "唔", "佢", "喺", "嚟", "諗", "睇")):
        clean_y = "".join(c for c in _YUE_COLLOQUIAL_CTC_MAP[tok] if c in valid_chars)
        if clean_y:
            return clean_y
    # 0B) Taiwanese Bopomofo (e.g. 'ㄍㄧㄥ' -> 'ging', 'ㄆㄚ' -> 'pa')
    if re.search(r"[\u3105-\u312F]", tok):
        bp = "".join(_BOPOMOFO_TO_LATIN.get(ch, "") for ch in tok)
        bp = bp.replace("ieng", "ing").replace("ueng", "ong").replace("ien", "in")
        clean_bp = "".join(c for c in bp if c in valid_chars)
        if clean_bp:
            return clean_bp
    # 0C) Cyrillic (Russian / Ukrainian / Slavic)
    if re.search(r"[\u0400-\u04FF]", tok):
        cy = "".join(_CYRILLIC_TO_LATIN.get(ch, ch) for ch in tok.lower())
        clean_cy = "".join(c for c in cy if c in valid_chars)
        if clean_cy:
            return clean_cy
    # 1) Japanese Kana (Hiragana / Katakana, including sokuon っ/ッ)
    if re.search(r"[\u3040-\u30ff]", tok):
        try:
            kks = _CTC_ROMANIZERS.get("kakasi")
            if kks is None:
                import pykakasi
                kks = pykakasi.kakasi()
                _CTC_ROMANIZERS["kakasi"] = kks
            rom = "".join(item.get("hepburn", "") for item in kks.convert(tok)).lower()
            clean = "".join(c for c in rom if c in valid_chars)
            if clean:
                return clean
        except Exception:
            pass
    # 2) Korean Hangul
    if re.search(r"[\uac00-\ud7af]", tok):
        try:
            ko_tr = _CTC_ROMANIZERS.get("hangul")
            if ko_tr is None:
                from hangul_romanize import Transliter
                from hangul_romanize.rule import academic
                ko_tr = Transliter(academic)
                _CTC_ROMANIZERS["hangul"] = ko_tr
            rom = ko_tr.translit(tok).lower()
            clean = "".join(c for c in rom if c in valid_chars)
            if clean:
                return clean
        except Exception:
            pass
    # 3) Chinese Hanzi (Cantonese + Mandarin + Japanese Kanji fallback)
    if re.search(r"[\u4e00-\u9fff\u3400-\u4dbf]", tok):
        try:
            lazy_py = _CTC_ROMANIZERS.get("pypinyin")
            if lazy_py is None:
                from pypinyin import lazy_pinyin, Style
                lazy_py = (lazy_pinyin, Style.NORMAL)
                _CTC_ROMANIZERS["pypinyin"] = lazy_py
            py = "".join(lazy_py[0](tok, style=lazy_py[1])).lower()
            clean = "".join(c for c in py if c in valid_chars)
            if clean:
                return clean
        except Exception:
            pass
    # 4) Numbers & alphanumeric hooks / vowel-less uppercase acronyms ('1874', '520', 'Y2K', '5G', 'MTV', 'CD', 'KTV')
    if any(ch.isdigit() for ch in tok) or (2 <= len(tok) <= 5 and tok.isupper() and not re.search(r"[AEIOU]", tok)):
        d_map = _DIGIT_SPOKEN_BY_LANG.get(lh if lh in _DIGIT_SPOKEN_BY_LANG else "en", _DIGIT_SPOKEN_BY_LANG["en"])
        is_alnum_acronym = (
            all(ch.isdigit() for ch in tok)
            or (len(tok) <= 5 and any(ch.isdigit() for ch in tok) and any(ch.isalpha() for ch in tok))
            or (2 <= len(tok) <= 5 and tok.isupper() and not re.search(r"[AEIOU]", tok))
        )
        if is_alnum_acronym:
            pieces: list[str] = []
            for ch in tok:
                if ch.isdigit():
                    pieces.append(d_map.get(ch, ""))
                elif ch.isalpha():
                    pieces.append(_EN_LETTER_SPOKEN.get(ch.lower(), ch.lower()))
            clean_ac = "".join(c for c in "".join(pieces) if c in valid_chars)
            if clean_ac:
                return clean_ac
    # 5) English / Accented European Latin via Unicode NFKD diacritic folding ('corazón'->'corazon', 'déjà'->'deja')
    folded = unicodedata.normalize("NFKD", tok).encode("ascii", "ignore").decode("ascii").lower()
    clean = "".join(c for c in folded if c in valid_chars)
    return clean or "*"


def _tokenize_and_romanize_line_for_ctc(
    text: str,
    valid_chars: set[str],
    is_ja: bool = False,
    lang_hint: str = "",
    valid_speaker_keys: Optional[set[str]] = None,
) -> list[tuple[str, str]]:
    """Tokenize & romanize a lyric line for MMS_FA CTC forced alignment.
    For Japanese lines containing Kanji, runs full-phrase `pykakasi` BEFORE token splitting so compound Kanji
    readings (`今日`->`kyou`, `世界`->`sekai`, `大人`->`otona`) use authentic Japanese Hepburn phonemes instead of
    wrong Mandarin `pypinyin` readings, while strictly preserving solo narrative colons (`他說：`, `Baby:`)!
    """
    body = _strip_verified_speaker_tags(text or "", valid_speaker_keys=valid_speaker_keys)
    if any(b in body for b in "[【(（"):
        body = _LANG_OR_VOCAL_TAG_RE.sub(" ", body)
    if not body.strip():
        return []
    if is_ja and re.search(r"[\u4e00-\u9fff\u3400-\u4dbf]", body):
        try:
            kks = _CTC_ROMANIZERS.get("kakasi")
            if kks is None:
                import pykakasi
                kks = pykakasi.kakasi()
                _CTC_ROMANIZERS["kakasi"] = kks
            items = kks.convert(body)
            out_ja: list[tuple[str, str]] = []
            for it in items:
                orig = str(it.get("orig") or "")
                if not orig or not _CTC_TOKEN_RE.search(orig):
                    continue
                if re.search(r"[\u4e00-\u9fff\u3400-\u4dbf]", orig):
                    hep = (it.get("hepburn") or "").lower()
                    clean = "".join(c for c in hep if c in valid_chars)
                    orig_clean = orig.strip()
                    if orig_clean:
                        out_ja.append((orig_clean, clean or _romanize_token_for_ctc(orig_clean, valid_chars, lang_hint="ja")))
                else:
                    for tk in _CTC_TOKEN_RE.findall(orig):
                        out_ja.append((tk, _romanize_token_for_ctc(tk, valid_chars, lang_hint="ja")))
            if out_ja:
                return out_ja
        except Exception:
            pass
    return [
        (tk, _romanize_token_for_ctc(tk, valid_chars, lang_hint=lang_hint))
        for tk in _tokenize_line_for_ctc(text or "", valid_speaker_keys=valid_speaker_keys)
    ]


def _compute_voicing_profile_20ms(audio_16k: np.ndarray, step_sec: float = 0.02) -> np.ndarray:
    """Fast FFT-accelerated 20ms vocal harmonicity / periodicity profile in [0, 1] over [85 Hz, 800 Hz].
    Physically separates sustained human singing notes (periodic vocal-fold vibration: 0.60..0.99)
    from broadband unvoiced concert crowd applause, cheers, and stage noise (<0.35)!
    """
    if audio_16k is None or len(audio_16k) < 1024:
        return np.zeros(0, dtype=np.float32)
    hop = max(1, int(round(step_sec * 16000)))
    win = 640
    tau_min = 20   # ~800 Hz
    tau_max = 188  # ~85 Hz
    n_frames = max(0, len(audio_16k) // hop)
    out = np.zeros(n_frames, dtype=np.float32)
    n_fft = 2048
    for fi in range(n_frames):
        pos = fi * hop
        if pos + win + tau_max > len(audio_16k):
            break
        x = audio_16k[pos : pos + win].astype(np.float64)
        e0 = float(np.dot(x, x))
        if e0 < 1e-6:
            continue
        w_ext = audio_16k[pos : pos + win + tau_max].astype(np.float64)
        csum = np.concatenate(([0.0], np.cumsum(w_ext * w_ext)))
        e_tau = csum[win : win + tau_max + 1] - csum[0 : tau_max + 1]
        fx = np.fft.rfft(x[::-1], n=n_fft)
        fw = np.fft.rfft(w_ext, n=n_fft)
        conv = np.fft.irfft(fx * fw, n=n_fft)[win - 1 : win - 1 + tau_max + 1]
        denom = np.sqrt(np.maximum(1e-12, e0 * e_tau[tau_min : tau_max + 1]))
        r = conv[tau_min : tau_max + 1] / denom
        out[fi] = float(max(0.0, np.max(r)))
    return out


def _local_vocal_tail_offset(
    s: float,
    limit_e: float,
    db20: np.ndarray,
    global_thr: float,
    step_sec: float = 0.02,
    voice20: Optional[np.ndarray] = None,
) -> float:
    """Walk forward on 20ms isolated-vocal RMS strictly from `s + 0.10s` (NEVER from stretched ctc_end!)
    using a local peak-decay floor `max(global_thr, word_peak - 16.0 dB)` and 160ms (8-frame) silence stop.
    When `voice20` harmonicity is provided, sustained tails past `s + 0.50s` MUST also remain harmonically
    voiced (`voice20 >= 0.44`), physically stopping before unvoiced concert crowd applause/cheers while
    preserving 100% of genuine held notes and short unvoiced consonants!
    """
    if limit_e <= s + 0.06:
        return max(s + 0.04, limit_e)
    # Human-lung sustained-syllable ceiling (6.5s): prevents continuous concert crowd sing-alongs / reverb tails
    # from stretching a single final syllable across 15-20 seconds!
    limit_e = min(limit_e, s + 6.5)
    n_db = len(db20)
    if n_db == 0:
        return min(limit_e, s + 0.35)
    n_v = len(voice20) if voice20 is not None else 0
    p0 = max(0, int(s / step_sec))
    p1 = min(n_db, max(p0 + 1, int(np.ceil((s + 0.35) / step_sec))))
    peak = float(np.max(db20[p0:p1])) if p1 > p0 else global_thr
    thr = max(global_thr, peak - 16.0)
    t = s + 0.10
    best = min(limit_e, t)
    quiet = 0
    while t < limit_e:
        idx = int(t / step_sec)
        if idx >= n_db:
            break
        is_voiced = (n_v == 0) or (t < s + 0.50) or (idx >= n_v) or (float(voice20[idx]) >= 0.44)
        if db20[idx] > thr and is_voiced:
            quiet = 0
            best = t + step_sec
        else:
            quiet += 1
            if quiet >= 8:
                break
        t += step_sec
    return min(limit_e, best)


def _build_ctc_blocks(
    lines: list[dict],
    interlude_gap: float = 3.0,
    max_span_sec: float = 65.0,
    db20: Optional[np.ndarray] = None,
    global_thr: Optional[float] = None,
) -> list[tuple[list[int], bool]]:
    """Partition lines into monotonic CTC alignment blocks: `(line_indices, is_isolated_backing)`.

    1. Isolates simultaneous parenthetical backing vocals (e.g. `（怎判斷我最後結果）`, `(GAME ON)`)
       into their own bounded single-line local windows so overlapping harmony/backing vocals NEVER
       scramble the monotonic Viterbi alignment of lead-vocal lines!
    2. Splits main-vocal blocks cleanly at ACOUSTICALLY VERIFIED instrumental interludes (`gap >= 3.0s`
       that actually contain vocal silence — NEVER splitting across a fake Stage-1 drift gap filled with
       continuous singing!), span ceilings (`> 65s`), and sustained script switches.
    """
    if not lines:
        return []

    def _is_en_only(txt: str) -> bool:
        return bool(re.search(r"[A-Za-z]{2,}", txt or "")) and not bool(
            re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", txt or "")
        )

    n_lines = len(lines)
    backing_flags: list[bool] = []
    solo_duet_paren_flags: list[bool] = []
    for idx, ln in enumerate(lines):
        txt_s = (ln.get("text") or "").strip()
        is_paren = bool(BACKING_PAREN_LINE_RE.match(txt_s))
        is_duet_paren = bool(DUET_PAREN_SPEAKER_LINE_RE.match(txt_s))
        is_adj_backing = False
        is_solo_duet_p = False
        if is_paren:
            prev_gap = (float(ln["start"]) - float(lines[idx - 1]["end"])) if idx > 0 else 999.0
            next_gap = (float(lines[idx + 1]["start"]) - float(ln["end"])) if (idx + 1 < n_lines) else 999.0
            if (prev_gap < 1.2) or (next_gap < 1.2):
                is_adj_backing = True
            elif is_duet_paren:
                # Standalone opposite-speaker paren line: keep in its own non-backing block so monotonic CTC
                # never fuses it with the preceding lead line's tail, while still granting full normal padding!
                is_solo_duet_p = True
        backing_flags.append(is_adj_backing)
        solo_duet_paren_flags.append(is_solo_duet_p)
    # Only treat parenthetical lines as simultaneous backing vocals if they are a minority of the song
    if sum(backing_flags) >= max(4, int(len(lines) * 0.40)):
        backing_flags = [False] * len(lines)

    blocks: list[tuple[list[int], bool]] = []
    cur: list[int] = []
    for idx, ln in enumerate(lines):
        if backing_flags[idx]:
            if cur:
                blocks.append((cur, False))
                cur = []
            blocks.append(([idx], True))
            continue
        if solo_duet_paren_flags[idx]:
            if cur:
                blocks.append((cur, False))
                cur = []
            blocks.append(([idx], False))
            continue

        if not cur:
            cur = [idx]
            continue

        prev_i = cur[-1]
        gap = float(ln["start"]) - float(lines[prev_i]["end"])
        span = float(ln["end"]) - float(lines[cur[0]]["start"])
        script_switch = False
        if len(cur) >= 2:
            prev_en = _is_en_only(lines[prev_i].get("text", ""))
            cur_en = _is_en_only(ln.get("text", ""))
            if prev_en != cur_en:
                prev_same = all(_is_en_only(lines[j].get("text", "")) == prev_en for j in cur[-2:])
                nxt_same = (idx + 1 < len(lines)) and (not backing_flags[idx + 1]) and (
                    _is_en_only(lines[idx + 1].get("text", "")) == cur_en
                )
                if prev_same and nxt_same:
                    script_switch = True

        def _gap_is_real_interlude(t_a: float, t_b: float) -> bool:
            if db20 is None or global_thr is None or len(db20) == 0:
                return True
            f0 = max(0, int((t_a + 0.25) / 0.02))
            f1 = min(len(db20), int((t_b - 0.25) / 0.02))
            if f1 <= f0 + 15:
                return True
            sil = db20[f0:f1] <= global_thr
            if float(np.mean(sil)) >= 0.50:
                return True
            # Also split if there is a contiguous >= 1.80s (90 frames) silent break inside the gap
            run = 0
            for is_s in sil:
                if is_s:
                    run += 1
                    if run >= 90:
                        return True
                else:
                    run = 0
            return False

        span_break = (span > max_span_sec and gap >= 0.55) or (span > 95.0)
        is_interlude_break = (gap >= interlude_gap) and _gap_is_real_interlude(float(lines[prev_i]["end"]), float(ln["start"]))
        if is_interlude_break or span_break or script_switch:
            blocks.append((cur, False))
            cur = [idx]
        else:
            cur.append(idx)

    if cur:
        blocks.append((cur, False))
    return blocks


def _enforce_strict_monotonic_bounds(
    lines: list[dict],
    first_onset: float,
    audio_dur: float,
) -> list[dict]:
    """Enforce strictly monotonic, non-overlapping line & word bounds WITHOUT distorting healthy CTC timing.
    Preserves exact 20ms CTC word onsets, intentional 0.02s speaker-tag visual anchors, and explicit
    simultaneous duet pairs (`duet_track == 'lead'` + `'counter'`), while guaranteeing ZERO non-pair
    overlaps and ZERO degenerate 0.00s boundary-clamped sung words.
    """
    if not lines:
        return lines
    floor_t = max(0.0, float(first_onset))
    ceil_t = float(audio_dur) if audio_dur > 0 else 1e9

    def _is_spk_anchor(w: dict) -> bool:
        wd = str(w.get("word") or "").strip()
        return wd.endswith((":", "：")) or bool(SPEAKER_PREFIX_RE.fullmatch(wd))

    def _repair_clamped_zero_words(ln: dict) -> None:
        ws = ln.get("words") or []
        if not ws:
            return
        ls, le = float(ln["start"]), float(ln["end"])
        n = len(ws)
        span = max(0.01, le - ls)
        # First clamp strictly inside [ls, le]
        prev_we = ls
        for wi, w in enumerate(ws):
            ws_i = max(prev_we, min(le, float(w.get("start", prev_we))))
            we_i = max(ws_i, min(le, float(w.get("end", ws_i))))
            if wi == n - 1:
                we_i = le
            w["start"] = round(ws_i, 3)
            w["end"] = round(we_i, 3)
            prev_we = we_i
        # If boundary clamping squeezed any real SUNG words to degenerate <=0.021s, redistribute ONLY the collapsed run
        # (never stretching intentional 0.02s speaker-tag anchors like '男：' into real singing time!).
        sung_cnt = max(1, sum(1 for w in ws if not _is_spk_anchor(w)))
        min_w = min(0.04, span / sung_cnt)
        i_w = 0
        while i_w < n:
            if (not _is_spk_anchor(ws[i_w])) and (ws[i_w]["end"] - ws[i_w]["start"]) <= 0.021 and min_w > 0.021:
                j_w = i_w + 1
                while j_w < n and (not _is_spk_anchor(ws[j_w])) and (ws[j_w]["end"] - ws[j_w]["start"]) <= 0.021:
                    j_w += 1
                r_s, r_e = i_w, j_w
                # Expand minimally into touching non-anchor neighbors until the run has at least min_w per word
                while ((le if r_e == n else ws[r_e]["start"]) - (ls if r_s == 0 else ws[r_s - 1]["end"])) < (min_w * (r_e - r_s)) - 1e-4:
                    can_l = r_s > 0 and not _is_spk_anchor(ws[r_s - 1])
                    can_r = r_e < n and not _is_spk_anchor(ws[r_e])
                    if not can_l and not can_r:
                        break
                    left_d = (ws[r_s - 1]["end"] - ws[r_s - 1]["start"]) if can_l else -1.0
                    right_d = (ws[r_e]["end"] - ws[r_e]["start"]) if can_r else -1.0
                    if can_l and (not can_r or left_d >= right_d):
                        r_s -= 1
                    elif can_r:
                        r_e += 1
                seg_s = ls if r_s == 0 else ws[r_s - 1]["end"]
                seg_e = le if r_e == n else ws[r_e]["start"]
                if seg_e > seg_s + 0.01:
                    wts = [max(1.0, estimate_syllable_units(str(w.get("word") or ""))) for w in ws[r_s:r_e]]
                    tot_wt = float(sum(wts))
                    acc = 0.0
                    for w, wt in zip(ws[r_s:r_e], wts):
                        u0 = acc / tot_wt
                        acc += wt
                        u1 = acc / tot_wt
                        w["start"] = round(seg_s + (seg_e - seg_s) * u0, 3)
                        w["end"] = round(seg_s + (seg_e - seg_s) * u1, 3)
                i_w = max(j_w, r_e)
            else:
                i_w += 1

    for i, ln in enumerate(lines):
        ls = max(floor_t, min(ceil_t, float(ln["start"])))
        le = max(ls + 0.15, min(ceil_t, float(ln["end"])))
        is_counter_pair = (
            i > 0
            and ln.get("duet_track") == "counter"
            and lines[i - 1].get("duet_track") == "lead"
        )
        is_allowed_overlap = i > 0 and bool(ln.get("_allow_overlap_prev"))
        if is_counter_pair:
            # Simultaneous duet counter line: NEVER start before lead (keeps content.js linear scan deterministic),
            # while intentionally preserving genuine overlapping [ls, le] counterpoint!
            lead_s = float(lines[i - 1]["start"])
            if ls < lead_s:
                ls = lead_s
                le = max(ls + 0.15, le)
        elif is_allowed_overlap:
            # Verified cross-sentence early-entry overlap (e.g. Singer B enters on Singer A's held tail):
            # preserve monotonic start order (>= prev.start + 0.15s) WITHOUT truncating prev.end!
            prev_s = float(lines[i - 1]["start"])
            if ls < prev_s + 0.15:
                ls = prev_s + 0.15
                le = max(ls + 0.15, le)
            # Still respect non-overlap against the same track (i - 2) so 2-slot rendering stays disjoint!
            if i >= 2:
                prev2_e = float(lines[i - 2]["end"])
                if ls < prev2_e:
                    ls = max(ls, prev2_e)
                    le = max(ls + 0.15, le)
        elif i > 0:
            prev_idxs = (
                [i - 2, i - 1]
                if (i >= 2 and lines[i - 1].get("duet_track") == "counter" and lines[i - 2].get("duet_track") == "lead")
                else [i - 1]
            )
            prev_max_end = max(float(lines[pi]["end"]) for pi in prev_idxs)
            if ls < prev_max_end:
                overlapping_pis = [pi for pi in prev_idxs if float(lines[pi]["end"]) > ls]
                if overlapping_pis and all(ls >= float(lines[pi]["start"]) + 0.20 for pi in overlapping_pis):
                    for pi in overlapping_pis:
                        lines[pi]["end"] = round(ls, 2)
                        _repair_clamped_zero_words(lines[pi])
                else:
                    ls = prev_max_end
                    le = max(ls + 0.15, le)
        ln["start"] = round(ls, 2)
        ln["end"] = round(le, 2)
        _repair_clamped_zero_words(ln)
    return lines


def _chorus_line_similar(a: str, b: str) -> bool:
    """Character-overlap + normalized equality check for repeated-chorus matching (tolerant of 1-2 char typos)."""
    na = _norm_lyrics_cmp(a)
    nb = _norm_lyrics_cmp(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if min(len(na), len(nb)) < 4:
        return False
    # Fast positional/multiset char overlap (handles e.g. '貪高興狠心不起' vs '貪高興狠心敷衍' -> 5/7 = 0.71!)
    from collections import Counter
    ca, cb = Counter(na), Counter(nb)
    inter = sum((ca & cb).values())
    overlap = inter / max(len(na), len(nb))
    return overlap >= 0.68


def _strip_repeated_chorus_overlay_parens(
    lines: list[dict],
    db20: np.ndarray,
    global_thr: float,
) -> tuple[list[dict], int]:
    """Strip simultaneous parenthetical backing-vocal overlays ONLY when time-conservation physics proves
    they were interleaved onto an exact repeated chorus that appeared paren-free earlier in the same song.

    Guarantees ZERO false deletions on genuine sequential/call-and-response parenthetical lines
    (e.g. solo English verses in parens or sequential call-and-response bridges).
    Also extends a trailing overlay chorus to the actual contiguous vocal offset so finales never black out early.
    """
    if len(lines) < 8:
        return [dict(ln) for ln in lines], 0

    n = len(lines)
    in_multi = False
    stripped: list[tuple[int, str, bool]] = []
    for idx, ln in enumerate(lines):
        s = str(ln.get("text") or "")
        out_ch: list[str] = []
        had_p = False
        i = 0
        while i < len(s):
            ch = s[i]
            if in_multi:
                had_p = True
                if ch in (")", "）"):
                    in_multi = False
                i += 1
                continue
            if ch in ("(", "（"):
                cpos, depth = -1, 1
                for j in range(i + 1, len(s)):
                    if s[j] in ("(", "（"):
                        depth += 1
                    elif s[j] in (")", "）"):
                        depth -= 1
                        if depth == 0:
                            cpos = j
                            break
                if cpos != -1:
                    inner = s[i + 1 : cpos].strip()
                    # NEVER strip explicit speaker-tagged duet counterpoint (e.g. '（男：...）', '（女：...）')!
                    if DUET_LEAD_SPEAKER_RE.match(inner):
                        out_ch.append(s[i : cpos + 1])
                        i = cpos + 1
                        continue
                    had_p = True
                    i = cpos + 1
                    continue
                if any(
                    any(c in (")", "）") for c in str(lines[k].get("text") or ""))
                    for k in range(idx + 1, min(n, idx + 3))
                ):
                    had_p = True
                    in_multi = True
                    break
            out_ch.append(ch)
            i += 1
        stripped.append((idx, re.sub(r"\s+", " ", "".join(out_ch)).strip(), had_p))

    clean_run_starts = [i for i in range(n - 3) if all(not stripped[i + k][2] for k in range(4))]
    if not clean_run_starts:
        return [dict(ln) for ln in lines], 0

    non_empty = [(orig_i, txt, had_p) for orig_i, txt, had_p in stripped if txt]
    strip_orig_range: set[int] = set()
    keep_clean_map: dict[int, str] = {}

    pos = 0
    while pos <= len(non_empty) - 4:
        best_match: Optional[tuple[int, int]] = None
        for ref_s in clean_run_starts:
            if ref_s <= non_empty[pos][0] < ref_s + 4:
                continue
            if not all(_chorus_line_similar(non_empty[pos + k][1], lines[ref_s + k]["text"]) for k in range(4)):
                continue
            k = 4
            while (
                pos + k < len(non_empty)
                and ref_s + k < n
                and not stripped[ref_s + k][2]
                and _chorus_line_similar(non_empty[pos + k][1], lines[ref_s + k]["text"])
            ):
                k += 1
            if best_match is None or k > best_match[0]:
                best_match = (k, ref_s)

        if best_match is not None:
            k, ref_start = best_match
            orig_lo = non_empty[pos][0]
            orig_hi = non_empty[pos + k - 1][0]
            while orig_hi + 1 < n and stripped[orig_hi + 1][2] and not stripped[orig_hi + 1][1]:
                orig_hi += 1
            overlay_items = [oi for oi in range(orig_lo, orig_hi + 1) if stripped[oi][2]]
            has_inline_overlay = any(stripped[oi][2] and bool(stripped[oi][1]) for oi in overlay_items)
            ref_core_dur = max(1.0, float(lines[ref_start + k - 2]["end"]) - float(lines[ref_start]["start"]))
            tgt_core_dur = max(1.0, float(lines[non_empty[pos + k - 2][0]]["end"]) - float(lines[orig_lo]["start"]))
            standalone_durs = [
                float(lines[oi]["end"]) - float(lines[oi]["start"])
                for oi in overlay_items
                if not stripped[oi][1]
            ]
            median_standalone = float(np.median(standalone_durs)) if standalone_durs else 0.0
            if (
                len(overlay_items) >= 2
                and (tgt_core_dur <= ref_core_dur * 1.25)
                and (has_inline_overlay or median_standalone < 1.35)
            ):
                for oi in range(orig_lo, orig_hi + 1):
                    strip_orig_range.add(oi)
                for m in range(k):
                    keep_clean_map[non_empty[pos + m][0]] = lines[ref_start + m]["text"]
                pos += k
                continue
        pos += 1

    if not strip_orig_range:
        return [dict(ln) for ln in lines], 0

    out: list[dict] = []
    removed_lines = 0
    i = 0
    while i < n:
        if i in strip_orig_range:
            j = i
            while j < n and j in strip_orig_range:
                j += 1
            span_s = float(lines[i]["start"])
            span_e = float(lines[j - 1]["end"])
            # If this overlay chorus sits at the end of the song, walk contiguous vocals forward so it never blacks out early!
            if j == n and len(db20) > 0:
                audio_dur = len(db20) * 0.02
                t_walk, best_e, quiet = span_e, span_e, 0
                while t_walk < min(audio_dur, span_e + 18.0):
                    idx_f = int(t_walk / 0.02)
                    if idx_f >= len(db20):
                        break
                    if db20[idx_f] > global_thr:
                        quiet = 0
                        best_e = t_walk + 0.02
                    else:
                        quiet += 1
                        if quiet >= 75:  # 1.5s continuous silence -> vocal truly ended
                            break
                    t_walk += 0.02
                span_e = max(span_e, round(best_e, 2))
            kept_texts = [keep_clean_map[oi] for oi in range(i, j) if oi in keep_clean_map]
            removed_lines += (j - i) - len(kept_texts)
            wts = [max(1.0, estimate_syllable_units(t)) for t in kept_texts]
            tot_w = float(sum(wts)) or 1.0
            acc = 0.0
            for t, wt in zip(kept_texts, wts):
                ls = span_s + (span_e - span_s) * (acc / tot_w)
                acc += wt
                le = span_s + (span_e - span_s) * (acc / tot_w)
                out.append({
                    "start": round(ls, 2),
                    "end": round(max(ls + 0.25, le), 2),
                    "text": t,
                    "words": _even_words_for_line(t, ls, max(ls + 0.25, le)),
                })
            i = j
        else:
            out.append(dict(lines[i]))
            i += 1
    return out, removed_lines


def _chorus_block_health(sub: list[dict], c_scores: list[float]) -> tuple[float, int, int, int, float]:
    """Structural + acoustic health score for picking the cleanest repeated-chorus reference twin."""
    crushed = 0
    hogs = 0
    bursts = 0
    rates: list[float] = []
    for k, ln in enumerate(sub):
        d = max(0.05, float(ln["end"]) - float(ln["start"]))
        txt = str(ln.get("text") or "").strip()
        is_paren_line = bool(BACKING_PAREN_LINE_RE.match(txt))
        syl = max(1.0, estimate_syllable_units(txt))
        if not is_paren_line:
            rates.append(d / syl)
            if syl >= 5.0 and (d < 0.80 or (d / syl) < 0.11):
                crushed += 1
        if k < len(sub) - 1 and (
            (d > 7.5 and (d / syl) > 0.70)
            or (d > 8.0 and syl >= 8.0)
            or (is_paren_line and d > 3.0)
        ):
            hogs += 1
        ws = ln.get("words") or []
        if len(ws) >= 4:
            wdurs = [max(0.01, float(w["end"]) - float(w["start"])) for w in ws]
            if max(wdurs[:-1]) >= 1.6 and (min(wdurs) <= 0.08 or max(wdurs[:-1]) >= 2.5):
                bursts += 1
    mean_sc = float(np.mean(c_scores)) if c_scores else 0.0
    rate_cv = float(np.std(rates) / max(0.05, float(np.mean(rates)))) if len(rates) >= 2 else 0.0
    health = mean_sc - 0.50 * crushed - 0.50 * hogs - 0.35 * bursts - 0.10 * rate_cv
    return health, crushed, hogs, bursts, mean_sc


def _rescue_drifted_repeated_choruses(
    lines: list[dict],
    line_scores: list[float],
    audio_dur: float,
    db20: np.ndarray,
    global_thr: float,
    align_single_fn,
) -> tuple[list[dict], int]:
    """Same-song cross-chorus self-consistency rescue (Hybrid Guided 20ms CTC -> Clean Twin Projection).

    1. Finds maximal repeated chorus families (>=4 matching lines) across the same recording.
    2. Selects the cleanest high-confidence occurrence as reference twin (never a broken twin!).
    3. Strictly protects healthy expressive slow/rubato outros (never triggers when tgt_cr==0,
       tgt_hg==0, tgt_bs==0, and tgt_sc>=0.13) AND never stretches across >=12s instrumental solos.
    4. Runs Twin-Prior Guided local CTC first to preserve live rubato; falls back to smooth Twin
       Projection only if guided CTC stays low-confidence or distorted, behind a strict Pareto gate.
    """
    out = [dict(ln) for ln in lines]
    n = len(out)
    if n < 8:
        return out, 0

    def _voc_hit_ratio(sub_lns: list[dict]) -> float:
        if len(db20) == 0:
            return 1.0
        ok = tot = 0
        for ln in sub_lns:
            for w in (ln.get("words") or []):
                i0 = max(0, int(float(w["start"]) / 0.02))
                i1 = min(len(db20), max(i0 + 1, int(float(w["end"]) / 0.02)))
                tot += 1
                if i1 > i0 and float(np.max(db20[i0:i1])) > global_thr:
                    ok += 1
        return (ok / tot) if tot > 0 else 1.0

    norm_txts = [_norm_lyrics_cmp(ln.get("text", "")) for ln in out]
    ng4: dict[tuple[str, ...], list[int]] = {}
    for i in range(n - 3):
        key = tuple(norm_txts[i : i + 4])
        if all(len(x) >= 3 for x in key):
            ng4.setdefault(key, []).append(i)

    visited: set[int] = set()
    families: list[tuple[int, list[int]]] = []
    for i in range(n - 3):
        if i in visited:
            continue
        key = tuple(norm_txts[i : i + 4])
        occs = [s for s in ng4.get(key, []) if s >= i]
        if len(occs) < 2:
            continue
        clean_occs = [occs[0]]
        for s in occs[1:]:
            if s >= clean_occs[-1] + 4:
                clean_occs.append(s)
        if len(clean_occs) < 2:
            continue
        max_k = 4
        while True:
            if clean_occs[0] + max_k >= n:
                break
            t0 = out[clean_occs[0] + max_k]["text"]
            ok = True
            for oi_idx, s in enumerate(clean_occs):
                if s + max_k >= n or not _chorus_line_similar(out[s + max_k]["text"], t0):
                    ok = False
                    break
                if oi_idx + 1 < len(clean_occs) and s + max_k >= clean_occs[oi_idx + 1]:
                    ok = False
                    break
            if not ok:
                break
            max_k += 1
        for s in clean_occs:
            for off in range(max_k):
                visited.add(s + off)
        families.append((max_k, clean_occs))

    rescued_count = 0
    for blk_len, occs in families:
        occ_info = []
        for s in occs:
            sub = out[s : s + blk_len]
            sc_sub = [line_scores[idx] if idx < len(line_scores) else 0.0 for idx in range(s, s + blk_len)]
            max_igap = max(
                (float(sub[m + 1]["start"]) - float(sub[m]["end"]) for m in range(blk_len - 1)),
                default=0.0,
            )
            h, cr, hg, bs, msc = _chorus_block_health(sub, sc_sub)
            occ_info.append((h, cr, hg, bs, msc, max_igap, s))

        occ_info.sort(key=lambda x: x[0], reverse=True)
        ref_h, ref_cr, ref_hg, ref_bs, ref_sc, ref_igap, ref_s = occ_info[0]
        ref_is_clean_fx = (
            ref_cr == 0 and ref_hg == 0 and ref_bs == 0
            and 0.04 <= ref_sc < 0.11
            and _voc_hit_ratio(out[ref_s : ref_s + blk_len]) >= 0.85
        )
        if ref_cr > 0 or ref_hg > 0 or ref_bs > 0 or (ref_sc < 0.11 and not ref_is_clean_fx) or ref_igap >= 12.0:
            continue
        ref_sub = out[ref_s : ref_s + blk_len]
        ref_t0 = float(ref_sub[0]["start"])
        ref_full_span = max(0.5, float(ref_sub[-1]["end"]) - ref_t0)

        for tgt_h, tgt_cr, tgt_hg, tgt_bs, tgt_sc, tgt_igap, tgt_s in occ_info[1:]:
            tgt_sub = out[tgt_s : tgt_s + blk_len]
            # Interlude-split chorus (e.g. >=12s guitar solo inside chorus):
            # First check if Stage 1 accidentally tore a CONTIGUOUS chorus across a silent solo (crushed lines on one side
            # while the other side has a contiguous active-vocal island matching `ref_full_span`, e.g. 戀愛腦之死 L29..L34!).
            # Only fall through to full-chorus Guided CTC on that clean island if it fits >=0.72*ref_full_span;
            # otherwise rescue ONLY individually exploded line(s) locally without ever stretching across the solo!
            relocated_island: Optional[tuple[float, float]] = None
            if tgt_igap >= 12.0:
                ref_max_igap = max(
                    (float(ref_sub[m + 1]["start"]) - float(ref_sub[m]["end"]) for m in range(blk_len - 1)),
                    default=0.0,
                )
                split_m = max(range(blk_len - 1), key=lambda m: float(tgt_sub[m + 1]["start"]) - float(tgt_sub[m]["end"]))
                gap_s = float(tgt_sub[split_m]["end"])
                gap_e = float(tgt_sub[split_m + 1]["start"])
                prev_b_chk = float(out[tgt_s - 1]["end"]) if tgt_s > 0 else 0.0
                next_b_chk = float(out[tgt_s + blk_len]["start"]) if (tgt_s + blk_len < n) else audio_dur
                if ref_max_igap < 4.0 and tgt_cr > 0 and len(db20) > 0:
                    # Find first active vocal onset after gap_s (where post-solo singing really starts!)
                    post_onset = gap_e
                    i_gs = max(0, int((gap_s + 2.0) / 0.02))
                    i_ge = min(len(db20), int(next_b_chk / 0.02))
                    # Walk backward from gap_e to catch any active vocals right before tgt_sub[split_m+1]["start"]
                    i_back = min(len(db20) - 1, int(gap_e / 0.02))
                    while i_back > i_gs and db20[i_back] > global_thr:
                        i_back -= 1
                    # Also scan forward from mid-gap if gap_e missed earlier post-solo onset
                    if i_back < int(gap_e / 0.02) - 5:
                        post_onset = max(gap_s + 2.0, (i_back + 1) * 0.02)
                    else:
                        # Find first >=0.6s continuous active vocal island inside [gap_s + 5s, next_b_chk]
                        run_len = 0
                        for idx_f in range(max(i_gs, int((gap_s + 5.0) / 0.02)), i_ge):
                            if db20[idx_f] > global_thr:
                                run_len += 1
                                if run_len >= 30:
                                    post_onset = (idx_f - 29) * 0.02
                                    break
                            else:
                                run_len = 0
                    pre_start_est = max(prev_b_chk, float(tgt_sub[0]["start"]) - 2.0)
                    post_span = next_b_chk - post_onset
                    pre_span = gap_s - pre_start_est
                    # Prefer the contiguous island whose duration best fits `ref_full_span` (>= 0.72x)!
                    if post_span >= ref_full_span * 0.72 and post_span >= pre_span:
                        relocated_island = (post_onset, min(next_b_chk, post_onset + ref_full_span * 1.15))
                    elif pre_span >= ref_full_span * 0.72 and pre_span > post_span:
                        relocated_island = (max(pre_start_est, gap_s - ref_full_span * 1.15), gap_s)

                if relocated_island is None:
                    for m in range(blk_len):
                        da = max(0.15, float(ref_sub[m]["end"]) - float(ref_sub[m]["start"]))
                        db = max(0.15, float(tgt_sub[m]["end"]) - float(tgt_sub[m]["start"]))
                        if db > max(7.5, da * 2.0):
                            ls0 = float(tgt_sub[m]["start"])
                            lim_e = min(float(tgt_sub[m]["end"]), ls0 + da * 1.45)
                            res1 = align_single_fn(tgt_s + m, tgt_sub[m], max(0.0, ls0 - 0.3), min(audio_dur, lim_e + 0.3))
                            if res1 is not None:
                                out[tgt_s + m] = res1[0]
                                rescued_count += 1
                    continue

            # Adjacent Empty-Island Relocation: when an entire repeated chorus (`tgt_igap < 12.0`) was compressed
            # AFTER an uncovered active-vocal gap (e.g. Children Song MV L39..L42 crushed into 6.0s right after a 16.3s
            # uncovered chorus island!) or BEFORE one, relocate onto the contiguous active vocal span matching `ref_full_span`!
            if relocated_island is None and tgt_cr > 0 and len(db20) > 0:
                cur_s0 = float(tgt_sub[0]["start"])
                cur_e1 = float(tgt_sub[-1]["end"])
                cur_span = max(0.5, cur_e1 - cur_s0)
                prev_b_adj = float(out[tgt_s - 1]["end"]) if tgt_s > 0 else 0.0
                next_b_adj = float(out[tgt_s + blk_len]["start"]) if (tgt_s + blk_len < n) else audio_dur
                if cur_span < ref_full_span * 0.65:
                    if (cur_s0 - prev_b_adj) >= 5.0:
                        scan_lo = max(0, int(max(prev_b_adj + 0.08, cur_e1 - ref_full_span * 1.22) / 0.02))
                        scan_hi = min(len(db20), int(cur_s0 / 0.02))
                        pre_act_s: Optional[float] = None
                        for idx_f in range(scan_lo, max(scan_lo, scan_hi - 35)):
                            if db20[idx_f] > global_thr and int(np.sum(db20[idx_f : idx_f + 35] > global_thr)) >= 25:
                                pre_act_s = idx_f * 0.02
                                break
                        if pre_act_s is not None:
                            i_p0, i_p1 = int(pre_act_s / 0.02), scan_hi
                            act_frac = float(np.mean(db20[i_p0:i_p1] > global_thr)) if i_p1 > i_p0 else 0.0
                            cand_span = cur_e1 - pre_act_s
                            if cand_span >= ref_full_span * 0.72 and act_frac >= 0.35:
                                relocated_island = (
                                    pre_act_s,
                                    min(next_b_adj, max(cur_e1, pre_act_s + ref_full_span * 1.06)),
                                )
                    if relocated_island is None and (next_b_adj - cur_e1) >= 5.0:
                        scan_lo = max(0, int(cur_e1 / 0.02))
                        scan_hi = min(len(db20), int(min(next_b_adj - 0.08, cur_s0 + ref_full_span * 1.22) / 0.02))
                        last_act_e: Optional[float] = None
                        for idx_f in range(scan_hi - 1, min(scan_hi - 1, scan_lo + 34), -1):
                            if db20[idx_f] > global_thr and int(np.sum(db20[idx_f - 34 : idx_f + 1] > global_thr)) >= 25:
                                last_act_e = (idx_f + 1) * 0.02
                                break
                        if last_act_e is not None:
                            i_p0, i_p1 = scan_lo, int(last_act_e / 0.02)
                            act_frac = float(np.mean(db20[i_p0:i_p1] > global_thr)) if i_p1 > i_p0 else 0.0
                            cand_span = last_act_e - cur_s0
                            if cand_span >= ref_full_span * 0.72 and act_frac >= 0.35:
                                relocated_island = (cur_s0, min(next_b_adj, last_act_e))

            max_rat = 1.0
            max_gap_dev = 0.0
            for m in range(blk_len):
                da = max(0.15, float(ref_sub[m]["end"]) - float(ref_sub[m]["start"]))
                db = max(0.15, float(tgt_sub[m]["end"]) - float(tgt_sub[m]["start"]))
                if m < blk_len - 1:
                    max_rat = max(max_rat, da / db, db / da)
                    g_ref = float(ref_sub[m + 1]["start"]) - float(ref_sub[m]["end"])
                    g_tgt = float(tgt_sub[m + 1]["start"]) - float(tgt_sub[m]["end"])
                    max_gap_dev = max(max_gap_dev, abs(g_tgt - g_ref))
                else:
                    # Symmetric final-line held-note exemption: Chorus 1 may hold a 5s final note before an interlude
                    # while Chorus 3 goes straight into a bridge (2s). Only count da/db if target final line is crushed!
                    last_syl_m = max(1.0, estimate_syllable_units(tgt_sub[m].get("text", "")))
                    if db < max(0.90, last_syl_m * 0.14):
                        max_rat = max(max_rat, da / db)

            # Expressive Slow-Outro Protection: NEVER touch a healthy high-confidence chorus!
            if relocated_island is None and tgt_cr == 0 and tgt_hg == 0 and tgt_bs == 0 and tgt_sc >= 0.13:
                continue

            has_structural_defect = (
                (relocated_island is not None)
                or (tgt_cr > 0) or (tgt_hg > 0) or (tgt_bs > 0)
                or (max_rat >= 2.0)
                or (max_gap_dev >= 2.2)
            )

            if ref_is_clean_fx:
                needs_rescue = (
                    (relocated_island is not None)
                    or ((tgt_cr > 0 or tgt_hg > 0 or tgt_bs > 0) and max_rat >= 1.8)
                    or (max_rat >= 2.2 and tgt_sc < ref_sc)
                )
            else:
                needs_rescue = (
                    (relocated_island is not None)
                    or (tgt_sc < min(0.10, ref_sc * 0.55))
                    or (max_rat >= 2.1 and (tgt_cr > 0 or tgt_hg > 0 or tgt_bs > 0 or tgt_sc < ref_sc * 0.85))
                )
            if not needs_rescue:
                continue

            prev_bound = float(out[tgt_s - 1]["end"]) if tgt_s > 0 else 0.0
            next_bound = float(out[tgt_s + blk_len]["start"]) if (tgt_s + blk_len < n) else audio_dur
            if relocated_island is not None:
                tgt_t0 = max(prev_bound, relocated_island[0])
                tgt_t1 = min(next_bound, relocated_island[1])
            else:
                shifts = []
                for m in range(blk_len):
                    da = max(0.15, float(ref_sub[m]["end"]) - float(ref_sub[m]["start"]))
                    db = max(0.15, float(tgt_sub[m]["end"]) - float(tgt_sub[m]["start"]))
                    sc_m = line_scores[tgt_s + m] if (tgt_s + m) < len(line_scores) else 0.0
                    if 0.70 <= (db / da) <= 1.45 and (sc_m >= 0.09 or tgt_sc < 0.09):
                        shifts.append(float(tgt_sub[m]["start"]) - (float(ref_sub[m]["start"]) - ref_t0))
                raw_t0 = float(tgt_sub[0]["start"])
                tgt_t0 = float(np.median(shifts)) if len(shifts) >= max(2, blk_len // 3) else raw_t0
                # Physical onset invariant: NEVER allow median shift to jump >1.2s past active singing at raw_t0
                # (prevents late-drifted low-confidence middle lines from pulling a chorus onset 3-4s late!).
                if tgt_t0 > raw_t0 + 1.2 and len(db20) > 0:
                    da0 = max(0.15, float(ref_sub[0]["end"]) - float(ref_sub[0]["start"]))
                    db0 = max(0.15, float(tgt_sub[0]["end"]) - float(tgt_sub[0]["start"]))
                    i_a = max(0, int(raw_t0 / 0.02))
                    i_b = min(len(db20), int(tgt_t0 / 0.02))
                    skipped_active_s = float(np.sum(db20[i_a:i_b] > global_thr)) * 0.02 if i_b > i_a else 0.0
                    if (0.70 <= (db0 / da0) <= 1.45) or skipped_active_s >= 1.2:
                        tgt_t0 = raw_t0
                tgt_t0 = max(prev_bound, tgt_t0)
                tgt_t1 = min(next_bound, float(tgt_sub[-1]["end"]))
            # If a low-confidence final chorus was truncated early while contiguous singing continues, walk to true vocal end!
            if tgt_s + blk_len == n and tgt_sc < 0.10 and len(db20) > 0:
                t_walk, best_e, quiet = tgt_t1, tgt_t1, 0
                while t_walk < min(next_bound, tgt_t1 + 15.0):
                    idx_f = int(t_walk / 0.02)
                    if idx_f >= len(db20):
                        break
                    if db20[idx_f] > global_thr:
                        quiet = 0
                        best_e = t_walk + 0.02
                    else:
                        quiet += 1
                        if quiet >= 35:  # 0.70s silence ends contiguous finale singing
                            break
                    t_walk += 0.02
                tgt_t1 = max(tgt_t1, min(next_bound, round(best_e, 2)))

            # First-Principles Tempo Scale: use internal onset-to-onset span (excluding the arbitrary held final note
            # of ref_sub[-1]["end"] before an interlude!) so a 4.7s sustained belt on Chorus 1 never compresses
            # every line of Chorus 3 early by 1.5-2.2s!
            ref_onset_span = max(0.0, float(ref_sub[-1]["start"]) - ref_t0)
            tgt_onset_span = max(0.0, float(tgt_sub[-1]["start"]) - tgt_t0)
            tgt_full_span = max(0.5, tgt_t1 - tgt_t0)
            use_onset_scale = (
                relocated_island is None
                and blk_len >= 3
                and ref_onset_span >= 4.0
                and tgt_onset_span >= 2.0
                and tgt_cr == 0
                and max_gap_dev < 2.2
            )
            raw_scale = (tgt_onset_span / ref_onset_span) if use_onset_scale else (tgt_full_span / ref_full_span)
            if tgt_s + blk_len == n and raw_scale > 1.15:
                # Allow slow rubato final choruses up to 1.25x instead of premature clamping at 1.08x!
                scale = min(1.25, raw_scale)
            else:
                scale = max(0.90, min(1.12, raw_scale))

            proj_lines: list[dict] = []
            for m, rln in enumerate(ref_sub):
                ls = tgt_t0 + (float(rln["start"]) - ref_t0) * scale
                le = tgt_t0 + (float(rln["end"]) - ref_t0) * scale
                if m == blk_len - 1:
                    le = min(next_bound, max(ls + 0.4, tgt_t1))
                elif le > next_bound - 0.2:
                    le = max(ls + 0.2, next_bound - 0.2)
                rws = rln.get("words") or []
                r_dur = max(0.05, float(rln["end"]) - float(rln["start"]))
                pws: list[dict] = []
                if rws and _norm_lyrics_cmp(rln["text"]) == _norm_lyrics_cmp(tgt_sub[m]["text"]):
                    for rw in rws:
                        u0 = max(0.0, min(1.0, (float(rw["start"]) - float(rln["start"])) / r_dur))
                        u1 = max(u0, min(1.0, (float(rw["end"]) - float(rln["start"])) / r_dur))
                        pws.append({
                            "word": rw["word"],
                            "start": round(ls + (le - ls) * u0, 3),
                            "end": round(ls + (le - ls) * u1, 3),
                        })
                else:
                    pws = _even_words_for_line(tgt_sub[m]["text"], ls, le)
                proj_lines.append({
                    **tgt_sub[m],
                    "start": round(ls, 2),
                    "end": round(le, 2),
                    "text": tgt_sub[m]["text"],
                    "words": pws,
                    "_ctc_conf": round(float(ref_sub[m].get("_ctc_conf", ref_sc)), 4),
                })

            # Step 1: Try Twin-Prior Guided Local CTC first (preserves live 20ms vocal rubato!)
            guided: list[dict] = []
            g_scores: list[float] = []
            for m, pln in enumerate(proj_lines):
                p_prev = float(guided[-1]["end"]) if m > 0 else prev_bound
                p_next = float(proj_lines[m + 1]["start"]) + 0.50 if (m + 1 < blk_len) else min(next_bound, float(pln["end"]) + 0.6)
                res_m = align_single_fn(
                    tgt_s + m,
                    pln,
                    max(p_prev, float(pln["start"]) - 0.60),
                    min(p_next, float(pln["end"]) + 0.60),
                )
                if res_m is not None:
                    guided.append(res_m[0])
                    g_scores.append(res_m[1])
                else:
                    guided.append(pln)
                    g_scores.append(0.0)

            _, g_cr, g_hg, g_bs, g_sc = _chorus_block_health(guided, g_scores)
            g_rat = max(
                (
                    max(
                        (float(ref_sub[m]["end"]) - float(ref_sub[m]["start"])) / max(0.15, float(guided[m]["end"]) - float(guided[m]["start"])),
                        ((float(guided[m]["end"]) - float(guided[m]["start"])) / max(0.15, float(ref_sub[m]["end"]) - float(ref_sub[m]["start"]))) if m < blk_len - 1 else 1.0,
                    )
                    for m in range(blk_len)
                ),
                default=1.0,
            )
            # Strict Pareto Acceptance Gate:
            # - Evaluate Guided CTC first (preserves live rubato); when target chorus has NO structural defect
            #   (only low raw CTC due to arena choir/reverb/harmony!), require Guided CTC to strictly improve
            #   phonetic confidence AND NEVER overwrite real 20ms CTC with an unverified blind linear copy!
            # - Allow blind Twin Projection fallback ONLY when target chorus actually suffers a structural defect
            #   (crushed/hog/burst lines, huge phantom gap, severe duration distortion, or relocated island).
            cands_m2h: list[list[dict]] = []
            guided_min_sc = 0.09 if has_structural_defect else max(0.09, tgt_sc + 0.035)
            if g_sc >= guided_min_sc and g_cr == 0 and g_hg == 0 and g_bs == 0 and g_rat < 1.80:
                cands_m2h.append(guided)
            if has_structural_defect:
                cands_m2h.append(proj_lines)

            old_voc = _voc_hit_ratio(tgt_sub)
            for cand_m2h in cands_m2h:
                _, new_cr, new_hg, new_bs, _ = _chorus_block_health(cand_m2h, [0.15] * blk_len)
                new_rat = max(
                    (
                        max(
                            (float(ref_sub[m]["end"]) - float(ref_sub[m]["start"])) / max(0.15, float(cand_m2h[m]["end"]) - float(cand_m2h[m]["start"])),
                            ((float(cand_m2h[m]["end"]) - float(cand_m2h[m]["start"])) / max(0.15, float(ref_sub[m]["end"]) - float(ref_sub[m]["start"]))) if m < blk_len - 1 else 1.0,
                        )
                        for m in range(blk_len)
                    ),
                    default=1.0,
                )
                new_voc = _voc_hit_ratio(cand_m2h)
                if (
                    new_cr <= tgt_cr
                    and new_hg <= tgt_hg
                    and new_bs <= tgt_bs
                    and (new_rat <= max_rat or tgt_sc < 0.10)
                    and new_voc >= old_voc - 0.025
                ):
                    out[tgt_s : tgt_s + blk_len] = cand_m2h
                    rescued_count += 1
                    break

    return out, rescued_count


def _apply_single_line_acoustic_safeguards(
    lines: list[dict],
    audio_dur: float,
    db20: np.ndarray,
    global_thr: float,
    align_single_fn,
) -> tuple[list[dict], int]:
    """Universal single-line acoustic safeguards (zero-twin fallback):
    1. Crushed final-line rescue: extends into real trailing singing when the last line ended prematurely.
    2. Intra-line word freeze-burst de-jitter: smooths severe >=18x non-final freeze+burst collapses via vocal energy CDF.
    """
    out = [dict(ln) for ln in lines]
    fixes = 0
    if not out:
        return out, 0

    # (a) Crushed final line with continuing vocals right after it (skip simultaneous 'counter' track!)
    last = out[-1]
    last_syl = max(1.0, estimate_syllable_units(last.get("text", "")))
    last_dur = float(last["end"]) - float(last["start"])
    if last.get("duet_track") != "counter" and len(db20) > 0 and last_syl >= 5.0 and (last_dur < 0.85 or (last_dur / last_syl) < 0.11):
        t_walk = float(last["end"])
        best_e = t_walk
        quiet = 0
        while t_walk < min(audio_dur, float(last["start"]) + max(6.0, last_syl * 0.65)):
            idx_f = int(t_walk / 0.02)
            if idx_f >= len(db20):
                break
            if db20[idx_f] > global_thr:
                quiet = 0
                best_e = t_walk + 0.02
            else:
                quiet += 1
                if quiet >= 20:
                    break
            t_walk += 0.02
        if best_e > float(last["end"]) + 0.4:
            res_tail = align_single_fn(len(out) - 1, last, float(last["start"]), min(audio_dur, best_e + 0.4))
            if res_tail is not None and (float(res_tail[0]["end"]) - float(res_tail[0]["start"])) > last_dur + 0.4:
                out[-1] = res_tail[0]
                fixes += 1

    # (b) Intra-line word freeze-burst de-jitter (max_nonfinal >= 1.6s & min_w <= 0.08s & ratio >= 18x)
    # Sustained-Note Protection (P1-4): NEVER overwrite genuine high-confidence held singing notes whose
    # vocal energy stays active across the sustained word!
    for ln in out:
        ws = ln.get("words") or []
        if len(ws) < 4:
            continue
        wdurs = [max(0.01, float(w["end"]) - float(w["start"])) for w in ws]
        max_nf = max(wdurs[:-1])
        if max_nf >= 1.6 and min(wdurs) <= 0.08 and (max_nf / min(wdurs)) >= 18.0:
            ln_ctc = float(ln.get("_ctc_conf") or 0.0)
            max_idx = wdurs[:-1].index(max_nf)
            if ln_ctc >= 0.25 and len(db20) > 0:
                wf0 = max(0, int(float(ws[max_idx]["start"]) / 0.02))
                wf1 = min(len(db20), int(float(ws[max_idx]["end"]) / 0.02))
                if wf1 > wf0 + 10 and float(np.mean(db20[wf0:wf1] > global_thr)) >= 0.75:
                    continue
            ls, le = float(ln["start"]), float(ln["end"])
            new_ws = [{"word": w["word"], "start": ls, "end": ls} for w in ws]
            _distribute_by_vocal_energy_cdf(new_ws, ls, le, db20, 0.02)
            ln["words"] = new_ws
            fixes += 1

    return out, fixes


def _rescue_uncovered_voiced_holes(
    lines: list[dict],
    audio_dur: float,
    db20: np.ndarray,
    global_thr: float,
    voice20: np.ndarray,
    align_single_fn,
) -> tuple[list[dict], int]:
    """First-principles Vocal-Mass Conservation across inter-line holes (runs BEFORE M4 duet expansion):
    When both Stage-1 and Block CTC leave a >=2.2s hole between consecutive lead lines that is filled with
    sustained harmonically-voiced singing (act>=75%, voiced>=55%, >=1.8s — zero applause/instrumentals!),
    AND the 1..3 immediately following lines are compressed late relative to the song's median singing pace,
    re-aligns those 1..3 lines across `[gap_start, run_end]` via syllable-proportional guided local CTC!
    """
    if not lines or len(lines) < 4 or len(db20) < 20 or len(voice20) < 20:
        return lines, 0
    out = [dict(ln) for ln in lines]
    paces: list[float] = []
    for ln in out:
        syl = estimate_syllable_units(ln.get("text", ""))
        dur = float(ln["end"]) - float(ln["start"])
        if syl >= 4.0 and 0.12 <= (dur / syl) <= 1.20:
            paces.append(dur / syl)
    if len(paces) < 4:
        return out, 0
    med_pace = float(np.median(paces))
    n_db = len(db20)
    n_v = len(voice20)
    rescued = 0

    i = 1
    while i < len(out):
        gap_s = float(out[i - 1]["end"])
        gap_e = float(out[i]["start"])
        gap = gap_e - gap_s
        if gap < 2.2 or gap > 14.0:
            i += 1
            continue
        f0 = max(0, int((gap_s + 0.15) / 0.02))
        f1 = min(n_db, n_v, int((gap_e - 0.15) / 0.02))
        if f1 - f0 < 90:
            i += 1
            continue
        act_mask = db20[f0:f1] > global_thr
        voiced_mask = act_mask & (voice20[f0:f1] >= 0.50)
        act_frac = float(np.mean(act_mask))
        voiced_frac = float(np.mean(voiced_mask))
        voiced_sec = float(np.sum(voiced_mask)) * 0.02
        if act_frac < 0.75 or voiced_frac < 0.55 or voiced_sec < 1.8:
            i += 1
            continue

        # Find best following compressed prefix of 1..3 contiguous lines
        best_k = 0
        best_err = float("inf")
        for k in range(1, min(4, len(out) - i + 1)):
            if k >= 2 and (float(out[i + k - 1]["start"]) - float(out[i + k - 2]["end"])) >= 1.5:
                break
            sub = out[i : i + k]
            tot_syl = sum(max(1.0, estimate_syllable_units(x.get("text", ""))) for x in sub)
            cur_span = max(0.2, float(sub[-1]["end"]) - float(sub[0]["start"]))
            new_span = max(0.2, float(sub[-1]["end"]) - (gap_s + 0.08))
            cur_pace = cur_span / tot_syl
            new_pace = new_span / tot_syl
            if cur_pace < 0.78 * med_pace and new_pace <= 1.35 * med_pace:
                err_new = abs(new_pace - med_pace)
                err_cur = abs(cur_pace - med_pace)
                if err_new < err_cur and err_new < best_err:
                    best_err = err_new
                    best_k = k

        if best_k <= 0:
            # Symmetric Right-Edge Tail-Crush Conservation (e.g. '是否願意今生 ... [3s dramatic pause] ... 陪我一陣'):
            # When the preceding line `out[i-1]` has >=5 word tokens and its final 3 tokens were crushed into <=0.55s
            # right against `gap_s` because the singer paused mid-line and sang the second half inside `[gap_s, gap_e]`,
            # re-align `out[i-1]` across `[out[i-1].start, gap_e - 0.08]`!
            prev_ln = out[i - 1]
            prev_ws = prev_ln.get("words") or []
            if len(prev_ws) >= 5 and not prev_ln.get("duet_track"):
                tail3_span = float(prev_ws[-1]["end"]) - float(prev_ws[-3]["start"])
                dist_to_edge = abs(gap_s - float(prev_ws[-1]["end"]))
                if tail3_span <= 0.55 and dist_to_edge <= 0.35:
                    win_p_s = float(prev_ln["start"])
                    win_p_e = min(audio_dur, gap_e - 0.08)
                    res_p = align_single_fn(i - 1, prev_ln, win_p_s, win_p_e)
                    if res_p is not None:
                        ln_p_new = res_p[0]
                        p_syl = max(1.0, estimate_syllable_units(prev_ln.get("text", "")))
                        if (
                            abs(float(ln_p_new["start"]) - win_p_s) <= 0.8
                            and (float(ln_p_new["end"]) - gap_s) >= 1.0
                            and (float(ln_p_new["end"]) - float(ln_p_new["start"])) >= max(0.5, 0.14 * p_syl)
                        ):
                            out[i - 1] = ln_p_new
                            rescued += 1
            i += 1
            continue

        sub = out[i : i + best_k]
        span_start = gap_s + 0.08
        span_end = float(sub[-1]["end"])
        syls = [max(1.0, estimate_syllable_units(x.get("text", ""))) for x in sub]
        tot_s = float(sum(syls))
        acc = 0.0
        realigned: list[dict] = []
        new_ctc_scores: list[float] = []
        prev_e_loc = span_start
        ok_all = True
        for m in range(best_k):
            est_s = span_start + (span_end - span_start) * (acc / tot_s)
            acc += syls[m]
            est_e = span_start + (span_end - span_start) * (acc / tot_s)
            win_s = max(span_start, prev_e_loc - 0.10, est_s - 0.65)
            win_e = min(audio_dur, span_end + 0.25, est_e + 0.65)
            res_m = align_single_fn(i + m, sub[m], win_s, win_e)
            if res_m is None:
                ok_all = False
                break
            ln_new = res_m[0]
            dur_m = float(ln_new["end"]) - float(ln_new["start"])
            if dur_m < max(0.35, 0.14 * syls[m]):
                ok_all = False
                break
            realigned.append(ln_new)
            new_ctc_scores.append(float(res_m[1]))
            prev_e_loc = float(ln_new["end"])

        # Mandatory CTC Phoneme Pareto Gate (P1-4): prevents wordless harmonically voiced 'oh-oh-oh' / 'la-la-la'
        # bridges from pulling healthy high-CTC fast verses backwards into non-lyric audio!
        if ok_all and len(realigned) == best_k and (float(sub[0]["start"]) - float(realigned[0]["start"])) >= 1.2:
            old_ctc_vals = [float(x.get("_ctc_conf") or 0.0) for x in sub]
            mean_old_ctc = float(np.mean(old_ctc_vals)) if old_ctc_vals else 0.0
            mean_new_ctc = float(np.mean(new_ctc_scores)) if new_ctc_scores else 0.0
            phoneme_ok = (mean_old_ctc < 0.08) or (mean_new_ctc >= max(0.08, mean_old_ctc * 0.78))
            if phoneme_ok:
                for m in range(best_k):
                    out[i + m] = realigned[m]
                rescued += best_k
                i += best_k
                continue
        i += 1

    return out, rescued


def _rescue_cross_line_boundary_dipoles(
    lines: list[dict],
    audio_dur: float,
    align_multi_fn,
) -> tuple[list[dict], int]:
    """First-principles Cross-Line Boundary Dipole Conservation (M2k):
    When a Stage-1 scaffold seam or `exploded` local clamp splits across a mid-line dramatic pause
    (e.g. '是否願意今生 ... [2.8s pause] ... 陪我一陣' followed by '橫豎你也是得一個人'), it creates a
    unique physical dipole across `(out[i-1], out[i])`:
      - Left pole (`out[i-1]`): >=5 word tokens with the final 3 tokens crushed into `<= 0.60s`.
      - Right pole (`out[i]`): >=3 word tokens with `gap < 2.5s` and its opening token hogging `>= 1.80s`
        (or `cur_ws[1].start - cur_ws[0].start >= 2.20s`) because `out[i]` swallowed `out[i-1]`'s second half!
    Jointly re-aligns `[out[i-1], out[i]]` as a 2-line CTC pair and accepts ONLY when Pareto-verified
    (left tail un-crushes by `> +0.40s` AND right head releases by `> 0.60s` — zero trade-offs!).
    """
    if not lines or len(lines) < 2 or align_multi_fn is None:
        return lines, 0
    out = [dict(ln) for ln in lines]
    rescued = 0
    for i in range(1, len(out)):
        prev_ln = out[i - 1]
        cur_ln = out[i]
        if prev_ln.get("duet_track") or cur_ln.get("duet_track"):
            continue
        prev_ws = prev_ln.get("words") or []
        cur_ws = cur_ln.get("words") or []
        if len(prev_ws) < 5 or len(cur_ws) < 3:
            continue
        gap = float(cur_ln["start"]) - float(prev_ln["end"])
        if gap < -0.15 or gap >= 2.50:
            continue
        old_tail3 = float(prev_ws[-1]["end"]) - float(prev_ws[-3]["start"])
        old_head0_dur = float(cur_ws[0]["end"]) - float(cur_ws[0]["start"])
        old_head0_span = float(cur_ws[1]["start"]) - float(cur_ws[0]["start"])
        if old_tail3 > 0.60 or (old_head0_dur < 1.80 and old_head0_span < 2.20):
            continue

        left_bound = (float(out[i - 2]["end"]) + 0.04) if i >= 2 else 0.0
        right_bound = (float(out[i + 1]["start"]) - 0.04) if (i + 1 < len(out)) else audio_dur
        win_s = max(left_bound, float(prev_ln["start"]) - 0.20)
        win_e = min(audio_dur, right_bound, float(cur_ln["end"]) + 0.25)
        if win_e - win_s < 1.50:
            continue
        pair_res = align_multi_fn([prev_ln.get("text", ""), cur_ln.get("text", "")], win_s, win_e, right_bound)
        if not pair_res:
            continue
        pair_scores: Optional[list[float]] = None
        if isinstance(pair_res, tuple) and len(pair_res) == 2:
            pair_ws, pair_scores = pair_res
        else:
            pair_ws = pair_res
        if not pair_ws or len(pair_ws) != 2 or len(pair_ws[0]) < 5 or len(pair_ws[1]) < 3:
            continue
        nw0, nw1 = pair_ws[0], pair_ws[1]
        new_tail3 = float(nw0[-1]["end"]) - float(nw0[-3]["start"])
        new_head0_span = float(nw1[1]["start"]) - float(nw1[0]["start"])
        if new_tail3 >= old_tail3 + 0.40 and new_head0_span <= old_head0_span - 0.60:
            upd_prev = {
                **prev_ln,
                "start": round(float(nw0[0]["start"]), 2),
                "end": round(max(float(nw0[0]["start"]) + 0.15, float(nw0[-1]["end"])), 2),
                "words": nw0,
            }
            upd_cur = {
                **cur_ln,
                "start": round(float(nw1[0]["start"]), 2),
                "end": round(max(float(nw1[0]["start"]) + 0.15, float(nw1[-1]["end"])), 2),
                "words": nw1,
            }
            if pair_scores and len(pair_scores) == 2:
                upd_prev["_ctc_conf"] = round(float(pair_scores[0]), 4)
                upd_cur["_ctc_conf"] = round(float(pair_scores[1]), 4)
            out[i - 1] = upd_prev
            out[i] = upd_cur
            rescued += 1
    return out, rescued


def _find_ctc_evacuated_subruns(
    blk: list[int],
    lines: list[dict],
    by_line: dict[int, list[dict]],
    db20: np.ndarray,
    global_thr: float,
) -> list[tuple[int, int, float]]:
    """First-principles Vocal-Mass Conservation detector for Stage-2 Block CTC:
    Finds contiguous sub-runs `(pos_a, pos_b, uncovered_active_sec)` inside `blk` where block CTC
    either displaced line(s) off their active-singing scaffold `[orig_s, orig_e]` (`overlap < 25%`)
    OR crushed them (`ctc_dur < 0.55 * orig_dur` and `< 0.13s/syl`) WHILE leaving `>= 1.1s` of active
    singing inside `[orig_s, orig_e]` completely uncovered by ANY line in the block!
    Zero-tradeoff property: legitimately shifted lines (whose old scaffold was silent OR is now covered
    by an adjacent line in the block) NEVER trigger this detector.
    """
    if not blk or len(db20) < 20:
        return []
    n_db = len(db20)
    block_cov = np.zeros(n_db, dtype=bool)
    for li in blk:
        ws = by_line.get(li) or []
        if not ws:
            continue
        f0 = max(0, int((float(ws[0]["start"]) - 0.15) / 0.02))
        f1 = min(n_db, int((float(ws[-1]["end"]) + 0.15) / 0.02) + 1)
        block_cov[f0:f1] = True

    def _uncov_active_sec(t0: float, t1: float, cov_arr: np.ndarray) -> tuple[float, float]:
        f0 = max(0, int(t0 / 0.02))
        f1 = min(n_db, int(t1 / 0.02))
        if f1 <= f0 + 10:
            return 0.0, 0.0
        act = db20[f0:f1] > global_thr
        act_frac = float(np.mean(act))
        uncov = float(np.sum(act & (~cov_arr[f0:f1]))) * 0.02
        return uncov, act_frac

    n_blk = len(blk)
    evacuated = [False] * n_blk
    crushed_flag = [False] * n_blk
    for pos, li in enumerate(blk):
        ws = by_line.get(li) or []
        if not ws:
            continue
        orig_s = float(lines[li]["start"])
        orig_e = float(lines[li]["end"])
        orig_dur = orig_e - orig_s
        if orig_dur < 0.45:
            continue
        ctc_s = float(ws[0]["start"])
        ctc_e = float(ws[-1]["end"])
        ctc_dur = max(0.05, ctc_e - ctc_s)
        n_syl = max(1.0, estimate_syllable_units(lines[li].get("text", "")))
        ov_sec = max(0.0, min(orig_e, ctc_e) - max(orig_s, ctc_s))
        is_displaced = (ov_sec / orig_dur) < 0.25
        is_crushed = (orig_dur >= 1.0) and (ctc_dur < 0.55 * orig_dur) and ((ctc_dur / n_syl) < 0.145)
        crushed_flag[pos] = is_displaced or is_crushed
        if orig_dur < 1.0 or not (is_displaced or is_crushed):
            continue
        uncov_s, act_f = _uncov_active_sec(orig_s, orig_e, block_cov)
        if act_f >= 0.50 and uncov_s >= 1.1:
            evacuated[pos] = True

    runs: list[tuple[int, int, float]] = []
    pos = 0
    while pos < n_blk:
        if evacuated[pos]:
            a = pos
            b = pos
            while a > 0 and crushed_flag[a - 1]:
                a -= 1
            while b + 1 < n_blk and (evacuated[b + 1] or crushed_flag[b + 1]):
                b += 1
            span_s = float(lines[blk[a]]["start"])
            span_e = float(lines[blk[b]]["end"])
            uncov_tot, _ = _uncov_active_sec(span_s, span_e, block_cov)
            if uncov_tot >= 1.1:
                runs.append((a, b, uncov_tot))
            pos = b + 1
        else:
            pos += 1
    return runs


def _m2i_candidate_preserves_phonemes(
    sub_blk: list[int],
    old_means: list[float],
    old_geoms: list[float],
    new_means: dict[int, float],
    new_geoms: dict[int, float],
) -> bool:
    """First-principles Acoustic-Phonetic Pareto Gate for M2i Evacuation Rescue:
    Vocal energy (`db20 > thr`) is only a proxy for sung lyrics — wordless humming (`嗯~~~`),
    vocalizing (`ooh-aah`), and crowd noise also produce high vocal energy with ZERO lyric phonemes!
    Reject any M2i candidate that trades confident Block-CTC phoneme matches for non-lyric audio.
    """
    if not sub_blk:
        return False
    old_m = [float(old_means[li]) if li < len(old_means) else 0.0 for li in sub_blk]
    old_g = [float(old_geoms[li]) if li < len(old_geoms) else 0.0 for li in sub_blk]
    new_m = [float(new_means.get(li, 0.0)) for li in sub_blk]
    new_g = [float(new_geoms.get(li, 0.0)) for li in sub_blk]

    old_avg_m = float(np.mean(old_m))
    old_avg_g = float(np.mean(old_g))
    # When Block CTC itself had no confident phoneme lock (<0.08, e.g. crushed rock scream), allow rescue!
    if old_avg_m < 0.08:
        return True

    new_avg_m = float(np.mean(new_m))
    new_avg_g = float(np.mean(new_g))
    if new_avg_m < old_avg_m * 0.60 or (old_avg_g >= 0.05 and new_avg_g < old_avg_g * 0.55):
        return False

    # Never collapse any line that Block CTC ALREADY matched cleanly onto phonetic noise/humming!
    for om, og, nm, ng in zip(old_m, old_g, new_m, new_g):
        if om >= 0.18 and og >= 0.14 and (nm < 0.08 or ng < 0.06):
            return False
    return True


def refine_lines_with_ctc(
    lines: list[dict],
    audio_16k: np.ndarray,
    db_profile: np.ndarray,
    step_sec: float,
    device_mode: str,
    first_onset: float,
    require_all_windows: bool = False,
    progress_cb=None,
    title_hint: str = "",
    detected_lang: str = "",
    sub_lang: str = "",
) -> tuple[list[dict], bool]:
    """Primary Stage-2 20ms Multilingual CTC Forced Aligner (`torchaudio.pipelines.MMS_FA`).

    Architecture:
    1. Repeated-chorus simultaneous overlay-paren stripping (`_strip_repeated_chorus_overlay_parens`)
       + unsung speaker-tag skipping (`SPEAKER_PREFIX_RE`).
    2. Exact 20ms word onsets via MMS_FA CTC forced alignment on isolated vocals.
    3. Parenthetical backing-vocal isolation + interlude/script block partitioning (`_build_ctc_blocks`).
    4. Per-line explosion guard + exact 20ms peak-decay vocal tails (`_local_vocal_tail_offset`).
    5. Same-song cross-chorus self-consistency rescue (`_rescue_drifted_repeated_choruses`: Guided CTC -> Twin Projection)
       + single-line acoustic safeguards (`_apply_single_line_acoustic_safeguards`).
    6. Runs on GPU (~2s/song) AND falls back cleanly to CPU (~5s/song) instead of skipping on busy VRAM!
    """
    if not lines or len(lines) < 2 or len(audio_16k) < 16000:
        return lines, False

    audio_dur = len(audio_16k) / 16000.0
    db20 = _compute_db_profile_20ms(audio_16k, 0.02)
    if len(db20) < 10:
        return lines, False
    global_thr = _adaptive_vocal_threshold_db(db20)
    voice20 = _compute_voicing_profile_20ms(audio_16k, 0.02)

    # M1: Strip simultaneous parenthetical backing overlays ONLY when time-conservation proves they sit on a repeated chorus!
    work_lines, stripped_overlay_cnt = _strip_repeated_chorus_overlay_parens(lines, db20, global_thr)
    if stripped_overlay_cnt > 0:
        print(
            f"[Lyrics] Stripped {stripped_overlay_cnt} simultaneous overlay-paren line(s) from repeated chorus.",
            file=sys.stderr,
            flush=True,
        )
    lines = _project_synced_duet_lines_to_1d(work_lines)

    blocks = _build_ctc_blocks(lines, db20=db20, global_thr=global_thr)
    if not blocks:
        return lines, False

    model = None
    try:
        _apply_cpu_thread_limits()
        import torch
        import torchaudio

        bundle = torchaudio.pipelines.MMS_FA
        dictionary = bundle.get_dict()
        valid_chars = set(dictionary.keys()) - {"-"}

        free_mb = query_free_vram_mb()
        use_cuda = (device_mode != "cpu") and torch.cuda.is_available() and (device_mode == "gpu" or free_mb >= 1200)
        dev = "cuda" if use_cuda else "cpu"
        try:
            model = bundle.get_model(with_star=True).to(dev).eval()
        except Exception as _load_err:
            if dev == "cuda":
                print(f"[Lyrics] MMS_FA CUDA load fallback to CPU: {_load_err}", file=sys.stderr, flush=True)
                dev = "cpu"
                _release_torch_vram()
                model = bundle.get_model(with_star=True).to("cpu").eval()
            else:
                raise

        song_lang_ctc = (detected_lang or "").strip().lower() or detect_lyrics_language(
            [ln.get("text", "") for ln in lines], sub_lang=sub_lang
        )
        is_ja_song = (song_lang_ctc == "ja")
        song_spk_keys = _collect_song_speaker_keys(lines)

        def _align_segment_ctc(
            seg_audio: np.ndarray,
            seg_start: float,
            line_indices: list[int],
            next_bound_s: float,
            text_override: Optional[dict[int, str]] = None,
        ) -> Optional[tuple[dict[int, list[dict]], dict[int, float]]]:
            nonlocal model, dev
            if len(seg_audio) < 1600:
                return None
            tok_meta: list[tuple[int, str, int, int]] = []
            flat_ids: list[int] = []
            for li in line_indices:
                txt_li = text_override[li] if (text_override and li in text_override) else lines[li].get("text", "")
                is_ja_li = is_ja_song or bool(re.search(r"[\u3040-\u30ff]", txt_li or ""))
                for tk, rom in _tokenize_and_romanize_line_for_ctc(
                    txt_li, valid_chars, is_ja=is_ja_li, lang_hint=song_lang_ctc, valid_speaker_keys=song_spk_keys
                ):
                    c0 = len(flat_ids)
                    for ch in rom:
                        cid = dictionary.get(ch)
                        if cid is not None:
                            flat_ids.append(cid)
                    if len(flat_ids) > c0:
                        tok_meta.append((li, tk, c0, len(flat_ids)))
            if not flat_ids or not tok_meta:
                return None

            seg_contig = np.ascontiguousarray(seg_audio, dtype=np.float32)
            try:
                with torch.inference_mode():
                    wav_t = torch.from_numpy(seg_contig).unsqueeze(0).to(dev)
                    emission, _ = model(wav_t)
                    emission = torch.log_softmax(emission, dim=-1)
                t_frames = int(emission.shape[1])
                if t_frames <= len(flat_ids) + 4:
                    return None
                targets = torch.tensor([flat_ids], dtype=torch.int32, device=dev)
                aligned_tokens, scores = torchaudio.functional.forced_align(emission, targets, blank=0)
                spans = torchaudio.functional.merge_tokens(aligned_tokens[0].cpu(), scores[0].exp().cpu())
            except RuntimeError as _rt_err:
                if dev == "cuda":
                    print(f"[Lyrics] MMS_FA CUDA error ({_rt_err}); falling back to CPU for remaining blocks.", file=sys.stderr, flush=True)
                    model = model.to("cpu").eval()
                    dev = "cpu"
                    _release_torch_vram()
                    with torch.inference_mode():
                        wav_t = torch.from_numpy(seg_contig).unsqueeze(0)
                        emission, _ = model(wav_t)
                        emission = torch.log_softmax(emission, dim=-1)
                    t_frames = int(emission.shape[1])
                    if t_frames <= len(flat_ids) + 4:
                        return None
                    targets = torch.tensor([flat_ids], dtype=torch.int32)
                    aligned_tokens, scores = torchaudio.functional.forced_align(emission, targets, blank=0)
                    spans = torchaudio.functional.merge_tokens(aligned_tokens[0], scores[0].exp())
                else:
                    raise

            if len(spans) != len(flat_ids):
                return None

            ratio = (len(seg_contig) / 16000.0) / t_frames
            blk_words: list[dict] = [
                {
                    "li": li,
                    "word": tk,
                    "start": seg_start + spans[c0].start * ratio,
                    "ctc_end": seg_start + spans[c1 - 1].end * ratio,
                    "score": float(np.mean([spans[k].score for k in range(c0, c1)])),
                }
                for li, tk, c0, c1 in tok_meta
            ]
            for k, bw in enumerate(blk_words):
                s = bw["start"]
                same_line_next = (k + 1 < len(blk_words)) and (blk_words[k + 1]["li"] == bw["li"])
                nxt_w_s = blk_words[k + 1]["start"] if (k + 1 < len(blk_words)) else min(next_bound_s, audio_dur)
                if same_line_next and (nxt_w_s - s) <= 0.40:
                    end_t = max(s + 0.04, nxt_w_s)
                else:
                    limit_e = max(s + 0.06, nxt_w_s - (0.04 if same_line_next else 0.08))
                    # Walk vocal tail strictly from `s + 0.10s` (NEVER trusting stretched ctc_end across silence/applause!)
                    best_e = _local_vocal_tail_offset(s, limit_e, db20, global_thr, voice20=voice20)
                    if same_line_next and (nxt_w_s - best_e) <= 0.22:
                        end_t = max(s + 0.04, nxt_w_s)
                    else:
                        end_t = max(s + 0.06, min(limit_e, best_e))
                bw["end"] = end_t

            by_line: dict[int, list[dict]] = {}
            scores_by_line: dict[int, list[float]] = {}
            for bw in blk_words:
                by_line.setdefault(bw["li"], []).append({
                    "word": bw["word"],
                    "start": round(bw["start"], 3),
                    "end": round(bw["end"], 3),
                })
                scores_by_line.setdefault(bw["li"], []).append(bw["score"])
            mean_scores = {li: float(np.mean(vs)) for li, vs in scores_by_line.items() if vs}
            geom_scores = {
                li: float(np.exp(np.mean(np.log(np.maximum(1e-4, np.asarray(vs, dtype=np.float64))))))
                for li, vs in scores_by_line.items()
                if vs
            }
            return by_line, mean_scores, geom_scores

        out_lines = [dict(ln) for ln in lines]
        line_ctc_scores = [0.0 for _ in out_lines]
        line_ctc_geoms = [0.0 for _ in out_lines]
        refined_blocks = 0
        refined_line_count = 0

        for bi, (blk, is_isolated_backing) in enumerate(blocks):
            if progress_cb is not None:
                try:
                    progress_cb(bi + 1, len(blocks))
                except Exception:
                    pass

            prev_is_backing = (bi > 0) and blocks[bi - 1][1]
            nxt_is_backing = (bi + 1 < len(blocks)) and blocks[bi + 1][1]
            prev_e = float(out_lines[blocks[bi - 1][0][-1]]["end"]) if bi > 0 else 0.0
            nxt_s = float(lines[blocks[bi + 1][0][0]]["start"]) if (bi + 1 < len(blocks)) else audio_dur

            if is_isolated_backing:
                b_s = max(prev_e, float(lines[blk[0]]["start"]) - 0.15)
                b_e = min(nxt_s, float(lines[blk[-1]]["end"]) + 0.15)
                next_bound = b_e
            else:
                left_pad = 0.25 if prev_is_backing else 2.0
                right_pad = 0.25 if nxt_is_backing else 2.5
                b_s = max(prev_e, float(lines[blk[0]]["start"]) - left_pad)
                # Active-phrase head walk: ONLY for pre-timed LRC/CC scaffolds (`require_all_windows=True`) where a
                # late human/LRC block boundary can sit mid-phrase! For Whisper-anchored Stage-1 scaffolds, walking
                # 5.5s backward pulls lyrics prematurely into preceding wordless live vocalizing ('oh-oh / woo~~~')!
                if require_all_windows and (not prev_is_backing) and b_s > prev_e + 0.05 and len(db20) > 0:
                    f_cur = min(len(db20) - 1, int(b_s / 0.02))
                    if db20[f_cur] > global_thr:
                        f_lim = max(0, int(max(prev_e, b_s - 3.5) / 0.02))
                        sil_cnt = 0
                        f_best = f_cur
                        for f_walk in range(f_cur, f_lim - 1, -1):
                            if db20[f_walk] > global_thr:
                                sil_cnt = 0
                                f_best = f_walk
                            else:
                                sil_cnt += 1
                                if sil_cnt >= 12:  # 0.24s clean silence stops the walk
                                    break
                        b_s = max(prev_e, f_best * 0.02 - 0.12)
                b_e = min(nxt_s, float(lines[blk[-1]]["end"]) + right_pad)
                next_bound = b_e if nxt_is_backing else nxt_s

            if b_e - b_s < 0.35:
                continue
            seg = audio_16k[int(b_s * 16000) : int(b_e * 16000)]
            seg_res = _align_segment_ctc(seg, b_s, blk, next_bound)
            if not seg_res:
                continue
            by_line, seg_scores, seg_geoms = seg_res

            block_ok = False
            for li in blk:
                ws = by_line.get(li) or []
                if not ws:
                    continue
                sc_li = seg_scores.get(li, 0.0)
                gm_li = seg_geoms.get(li, 0.0)

                if not is_isolated_backing:
                    orig_s = float(lines[li]["start"])
                    orig_e = float(lines[li]["end"])
                    orig_dur = max(0.35, orig_e - orig_s)
                    ctc_core_span = float(ws[-1]["start"]) - float(ws[0]["start"])
                    ctc_total_dur = float(ws[-1]["end"]) - float(ws[0]["start"])
                    n_syl = max(1.0, estimate_syllable_units(lines[li].get("text", "")))
                    exploded = (
                        orig_dur >= 1.5
                        and (
                            (ctc_core_span > orig_dur * 2.0 and (ctc_core_span / max(1.0, n_syl - 1.0)) > 0.52)
                            or ctc_total_dur > max(9.5, orig_dur * 2.4)
                            or ctc_core_span > max(9.0, 1.35 * n_syl + 2.5)
                        )
                    )
                    if exploded:
                        loc_s = max(0.0, orig_s - 0.8)
                        loc_e = min(audio_dur, orig_e + 0.8)
                        loc_seg = audio_16k[int(loc_s * 16000) : int(loc_e * 16000)]
                        loc_res = _align_segment_ctc(loc_seg, loc_s, [li], loc_e)
                        loc_ws = (loc_res[0].get(li) if loc_res else None) or []
                        if loc_ws and (float(loc_ws[-1]["end"]) - float(loc_ws[0]["start"])) <= max(9.5, orig_dur * 2.1):
                            ws = loc_ws
                            sc_li = loc_res[1].get(li, sc_li) if loc_res else sc_li
                            gm_li = loc_res[2].get(li, gm_li) if loc_res else gm_li
                        else:
                            if not lines[li].get("words"):
                                out_lines[li]["words"] = _even_words_for_line(lines[li].get("text", ""), orig_s, orig_e)
                            continue

                    # Zero-Confidence CTC Distortion Guard for pre-timed human scaffolds (require_all_windows=True):
                    # When MMS_FA is acoustically blind (sc_li < 0.04 on heavy vocoder/FX/unromanizable symbols) AND
                    # materially crushes, bloats, or shifts the human line, NEVER overwrite human timing with noise!
                    low_conf_distorted = (
                        require_all_windows
                        and sc_li < 0.04
                        and orig_dur >= 0.80
                        and (
                            ctc_total_dur < orig_dur * 0.48
                            or ctc_total_dur > orig_dur * 1.55
                            or abs(float(ws[0]["start"]) - orig_s) > 0.85
                        )
                    )
                    if low_conf_distorted:
                        loc_s = max(0.0, orig_s - 0.35)
                        loc_e = min(audio_dur, orig_e + 0.35)
                        loc_seg = audio_16k[int(loc_s * 16000) : int(loc_e * 16000)]
                        loc_res = _align_segment_ctc(loc_seg, loc_s, [li], loc_e)
                        loc_ws = (loc_res[0].get(li) if loc_res else None) or []
                        loc_sc = loc_res[1].get(li, 0.0) if loc_res else 0.0
                        loc_dur = (float(loc_ws[-1]["end"]) - float(loc_ws[0]["start"])) if loc_ws else 0.0
                        if (
                            loc_ws
                            and loc_sc >= 0.05
                            and (orig_dur * 0.48) <= loc_dur <= (orig_dur * 1.55)
                            and abs(float(loc_ws[0]["start"]) - orig_s) <= 0.70
                        ):
                            ws = loc_ws
                            sc_li = loc_sc
                            gm_li = loc_res[2].get(li, gm_li) if loc_res else gm_li
                        else:
                            out_lines[li]["start"] = round(orig_s, 2)
                            out_lines[li]["end"] = round(orig_e, 2)
                            out_lines[li]["words"] = _even_words_for_line(lines[li].get("text", ""), orig_s, orig_e)
                            out_lines[li]["_ctc_conf"] = round(float(sc_li), 4)
                            line_ctc_scores[li] = sc_li
                            line_ctc_geoms[li] = gm_li
                            refined_line_count += 1
                            block_ok = True
                            continue

                out_lines[li]["start"] = round(ws[0]["start"], 2)
                out_lines[li]["end"] = round(max(ws[0]["start"] + 0.15, ws[-1]["end"]), 2)
                out_lines[li]["words"] = ws
                out_lines[li]["_ctc_conf"] = round(float(sc_li), 4)
                line_ctc_scores[li] = sc_li
                line_ctc_geoms[li] = gm_li
                refined_line_count += 1
                block_ok = True

            if block_ok:
                refined_blocks += 1

        if refined_blocks == 0:
            return lines, False
        if require_all_windows and refined_blocks < len(blocks):
            missing_lns = [
                (li_m, ln_m) for li_m, ln_m in enumerate(out_lines)
                if not ln_m.get("words") and _tokenize_line_for_ctc(ln_m.get("text", ""), valid_speaker_keys=song_spk_keys)
            ]
            # Partial tolerance (P1-4): never throw away 95%+ valid 20ms CTC just because 1-2 tiny (<0.40s)
            # backing-vocal lines skipped CTC! Fill those tiny lines with even word timing and keep the song!
            max_miss = max(2, int(len(out_lines) * 0.05))
            if len(missing_lns) > max_miss or any(
                (float(ln_m.get("end", 0.0)) - float(ln_m.get("start", 0.0))) >= 0.80 and len(missing_lns) > 1
                for _, ln_m in missing_lns
            ):
                return lines, False
            for _li_m, ln_m in missing_lns:
                ln_m["words"] = _even_words_for_line(
                    ln_m.get("text", ""), float(ln_m.get("start", 0.0)), float(ln_m.get("end", 0.4))
                )

        out_lines = _enforce_strict_monotonic_bounds(out_lines, first_onset, audio_dur)

        # Single-line local CTC helper shared by M2h (Guided CTC) and M3 (Trailing rescue)
        def _align_single_local(li_idx: int, ln_obj: dict, win_s: float, win_e: float) -> Optional[tuple[dict, float]]:
            ws_cl = max(0.0, float(win_s))
            we_cl = min(audio_dur, float(win_e))
            if we_cl - ws_cl < 0.35:
                return None
            seg_loc = audio_16k[int(ws_cl * 16000) : int(we_cl * 16000)]
            r_loc = _align_segment_ctc(seg_loc, ws_cl, [li_idx], we_cl, text_override={li_idx: ln_obj.get("text", "")})
            if not r_loc:
                return None
            lws = r_loc[0].get(li_idx) or []
            if not lws:
                return None
            return (
                {
                    **ln_obj,
                    "start": round(lws[0]["start"], 2),
                    "end": round(max(lws[0]["start"] + 0.15, lws[-1]["end"]), 2),
                    "text": ln_obj.get("text", ""),
                    "words": lws,
                    "_ctc_conf": round(float(r_loc[1].get(li_idx, 0.0)), 4),
                },
                r_loc[1].get(li_idx, 0.0),
            )

        # M2h: Same-song cross-chorus self-consistency rescue (Guided CTC -> Twin Projection, Pareto-gated)
        out_lines, rescued_choruses = _rescue_drifted_repeated_choruses(
            out_lines, line_ctc_scores, audio_dur, db20, global_thr, _align_single_local
        )
        # Keep line_ctc_scores strictly synchronized with updated _ctc_conf across M2h -> M2i -> M2j -> M2l -> M2k!
        if rescued_choruses > 0:
            for li_sync in range(min(len(out_lines), len(line_ctc_scores))):
                if "_ctc_conf" in out_lines[li_sync]:
                    line_ctc_scores[li_sync] = float(out_lines[li_sync]["_ctc_conf"])

        # M2i: Post-Exploded / Post-Chorus Vocal-Mass Conservation Gate (zero-tradeoff rescue):
        # When an exploded neighbor line (or chorus-rescued line) gets shrunk back to its true span, any victim
        # line(s) that block CTC shoved/crushed out of their active-singing scaffold leave an exposed blackout hole!
        # Re-align each violated sub-run locally inside its scaffold bounds and accept ONLY if it strictly reduces
        # uncovered active vocal time by >= 0.50s (Pareto-gated, zero tradeoff!).
        evac_rescued = 0
        for bi_e, (blk_e, is_b_e) in enumerate(blocks):
            if is_b_e or len(blk_e) < 2:
                continue
            cur_by = {
                li_e: (
                    out_lines[li_e].get("words")
                    or [{"start": float(out_lines[li_e]["start"]), "end": float(out_lines[li_e]["end"])}]
                )
                for li_e in blk_e
            }
            evac_runs = _find_ctc_evacuated_subruns(blk_e, lines, cur_by, db20, global_thr)
            if not evac_runs:
                continue
            prev_blk_e = float(out_lines[blocks[bi_e - 1][0][-1]]["end"]) if bi_e > 0 else 0.0
            nxt_blk_s = float(out_lines[blocks[bi_e + 1][0][0]]["start"]) if (bi_e + 1 < len(blocks)) else audio_dur
            for pos_a, pos_b, old_uncov in evac_runs:
                sub_blk = blk_e[pos_a : pos_b + 1]
                left_lim = float(out_lines[blk_e[pos_a - 1]]["end"]) if pos_a > 0 else prev_blk_e
                right_lim = float(out_lines[blk_e[pos_b + 1]]["start"]) if (pos_b + 1 < len(blk_e)) else nxt_blk_s
                sub_s = max(prev_blk_e, min(left_lim, float(lines[sub_blk[0]]["start"]) - 0.40), float(lines[sub_blk[0]]["start"]) - 0.65)
                sub_e = min(audio_dur, nxt_blk_s, max(right_lim, float(lines[sub_blk[-1]]["end"]) + 0.40), float(lines[sub_blk[-1]]["end"]) + 0.65)
                if sub_e <= sub_s + 0.45:
                    continue
                def _measure_sub_uncov(cand_map: dict[int, list[dict]]) -> float:
                    cand_cov = np.zeros(len(db20), dtype=bool)
                    for li_c in blk_e:
                        ws_c = cand_map.get(li_c) if li_c in cand_map else cur_by.get(li_c)
                        if not ws_c:
                            continue
                        fc0 = max(0, int((float(ws_c[0]["start"]) - 0.15) / 0.02))
                        fc1 = min(len(db20), int((float(ws_c[-1]["end"]) + 0.15) / 0.02) + 1)
                        cand_cov[fc0:fc1] = True
                    fs0 = max(0, int(float(lines[sub_blk[0]]["start"]) / 0.02))
                    fs1 = min(len(db20), int(float(lines[sub_blk[-1]]["end"]) / 0.02))
                    if fs1 <= fs0:
                        return old_uncov
                    return float(np.sum((db20[fs0:fs1] > global_thr) & (~cand_cov[fs0:fs1]))) * 0.02

                best_by: Optional[dict[int, list[dict]]] = None
                best_sc: dict[int, float] = {}
                best_gm: dict[int, float] = {}
                best_uncov = old_uncov

                sub_seg = audio_16k[int(sub_s * 16000) : int(sub_e * 16000)]
                sub_res = _align_segment_ctc(sub_seg, sub_s, sub_blk, sub_e)
                if (
                    sub_res
                    and all(sub_res[0].get(li_s) for li_s in sub_blk)
                    and _m2i_candidate_preserves_phonemes(sub_blk, line_ctc_scores, line_ctc_geoms, sub_res[1], sub_res[2])
                ):
                    u_multi = _measure_sub_uncov(sub_res[0])
                    if u_multi <= best_uncov - 0.50:
                        best_by, best_sc, best_gm, best_uncov = sub_res[0], sub_res[1], sub_res[2], u_multi

                # If multi-line local CTC STILL evacuated >= 1.5s of active vocals (e.g. rapid rock/rap scream
                # collapsing 6 lines into 5s), run per-line bounded local CTC inside each line's own scaffold!
                if len(sub_blk) >= 2 and best_uncov >= 1.50:
                    pl_by: dict[int, list[dict]] = {}
                    pl_sc: dict[int, float] = {}
                    pl_gm: dict[int, float] = {}
                    pl_ok = True
                    run_prev_e = left_lim
                    for k_sub, li_s in enumerate(sub_blk):
                        os_i = float(lines[li_s]["start"])
                        oe_i = float(lines[li_s]["end"])
                        nxt_os = float(lines[sub_blk[k_sub + 1]]["start"]) if (k_sub + 1 < len(sub_blk)) else right_lim
                        ls_i = max(prev_blk_e, run_prev_e - 0.10, os_i - 0.45)
                        le_i = min(audio_dur, nxt_blk_s, max(oe_i + 0.45, nxt_os + 0.15), oe_i + 0.55)
                        if le_i <= ls_i + 0.30:
                            pl_ok = False
                            break
                        seg_i = audio_16k[int(ls_i * 16000) : int(le_i * 16000)]
                        res_i = _align_segment_ctc(seg_i, ls_i, [li_s], le_i)
                        ws_i = (res_i[0].get(li_s) if res_i else None) or []
                        if not ws_i:
                            pl_ok = False
                            break
                        pl_by[li_s] = ws_i
                        if res_i and li_s in res_i[1]:
                            pl_sc[li_s] = res_i[1][li_s]
                        if res_i and li_s in res_i[2]:
                            pl_gm[li_s] = res_i[2][li_s]
                        run_prev_e = max(run_prev_e, float(ws_i[-1]["end"]))
                    if pl_ok and _m2i_candidate_preserves_phonemes(sub_blk, line_ctc_scores, line_ctc_geoms, pl_sc, pl_gm):
                        u_perline = _measure_sub_uncov(pl_by)
                        if u_perline <= best_uncov - 0.50:
                            best_by, best_sc, best_gm, best_uncov = pl_by, pl_sc, pl_gm, u_perline

                if best_by is not None:
                    for li_s in sub_blk:
                        ws_new = best_by[li_s]
                        out_lines[li_s]["start"] = round(ws_new[0]["start"], 2)
                        out_lines[li_s]["end"] = round(max(ws_new[0]["start"] + 0.15, ws_new[-1]["end"]), 2)
                        out_lines[li_s]["words"] = ws_new
                        cur_by[li_s] = ws_new
                        if li_s in best_sc:
                            line_ctc_scores[li_s] = best_sc[li_s]
                        if li_s in best_gm:
                            line_ctc_geoms[li_s] = best_gm[li_s]
                        evac_rescued += 1
        if evac_rescued > 0:
            out_lines = _enforce_strict_monotonic_bounds(out_lines, first_onset, audio_dur)

        # M2j: Vocal-Mass Conservation across uncovered voiced singing holes BEFORE M4 duet expansion
        out_lines, hole_rescued = _rescue_uncovered_voiced_holes(
            out_lines, audio_dur, db20, global_thr, voice20, _align_single_local
        )
        if hole_rescued > 0:
            for li_sync in range(min(len(out_lines), len(line_ctc_scores))):
                if "_ctc_conf" in out_lines[li_sync]:
                    line_ctc_scores[li_sync] = float(out_lines[li_sync]["_ctc_conf"])
            out_lines = _enforce_strict_monotonic_bounds(out_lines, first_onset, audio_dur)

        # M2l: Interlude-Edge CTC Disambiguation (Pareto-gated):
        # When an unanchored/single line sits stuck on ONE edge of a long interlude (>= 8s, e.g. sucked onto a
        # held note + choir vocalizing tail), test the opposite edge with the loaded 20ms CTC model and relocate
        # ONLY when the opposite edge decisively wins phoneme log-likelihood & vocal presence!
        interlude_relocated = 0
        n_ol = len(out_lines)
        for li_ie in range(n_ol):
            ln_ie = out_lines[li_ie]
            if ln_ie.get("duet_track") in ("lead", "counter"):
                continue
            ls_ie = float(ln_ie["start"])
            le_ie = float(ln_ie["end"])
            prev_e_ie = float(out_lines[li_ie - 1]["end"]) if li_ie > 0 else 0.0
            next_s_ie = float(out_lines[li_ie + 1]["start"]) if (li_ie + 1 < n_ol) else audio_dur
            gap_before = ls_ie - prev_e_ie if li_ie > 0 else 0.0
            gap_after = next_s_ie - le_ie if (li_ie + 1 < n_ol) else 0.0
            n_syl_ie = max(1.0, estimate_syllable_units(ln_ie.get("text", "")))
            cur_sc_ie = float(line_ctc_scores[li_ie]) if li_ie < len(line_ctc_scores) else 0.0
            cand_win = None
            move_dir = ""
            if gap_after >= 8.0 and (li_ie == 0 or gap_before <= 1.5) and (li_ie + 1 < n_ol):
                # Stuck on LEFT edge of interlude -> test RIGHT edge right before next line
                w_dur = min(gap_after * 0.45, max(5.5, 0.90 * n_syl_ie + 2.5))
                cand_win = (max(le_ie + 2.0, next_s_ie - w_dur), next_s_ie)
                move_dir = "right"
            elif gap_before >= 8.0 and (li_ie == n_ol - 1 or gap_after <= 1.5) and li_ie > 0:
                # Stuck on RIGHT edge of interlude -> test LEFT edge right after prev line
                w_dur = min(gap_before * 0.45, max(5.5, 0.90 * n_syl_ie + 2.5))
                cand_win = (prev_e_ie, min(ls_ie - 2.0, prev_e_ie + w_dur))
                move_dir = "left"
            if not cand_win or (cand_win[1] - cand_win[0]) < 1.2:
                continue
            # Require real vocal activity in opposite edge window before running CTC
            f_c0 = max(0, int(cand_win[0] / 0.02))
            f_c1 = min(len(db20), int(cand_win[1] / 0.02))
            if f_c1 <= f_c0 or int(np.sum(db20[f_c0:f_c1] > global_thr)) < 20:
                continue
            c_res = _align_single_local(li_ie, ln_ie, cand_win[0], cand_win[1])
            if not c_res:
                continue
            c_ln, c_sc = c_res
            c_dur = float(c_ln["end"]) - float(c_ln["start"])
            if c_dur > max(9.0, 1.35 * n_syl_ie + 2.5):
                continue
            strong_win = (c_sc >= 0.25 and c_sc >= cur_sc_ie + 0.08) or (cur_sc_ie < 0.15 and c_sc >= cur_sc_ie + 0.05 and c_sc >= 0.18)
            if not strong_win:
                continue
            out_lines[li_ie]["start"] = c_ln["start"]
            out_lines[li_ie]["end"] = c_ln["end"]
            out_lines[li_ie]["words"] = c_ln["words"]
            out_lines[li_ie]["_ctc_conf"] = round(float(c_sc), 4)
            line_ctc_scores[li_ie] = float(c_sc)
            interlude_relocated += 1
            # If we freed a line from the LEFT edge, let the preceding line recover its natural held vocal tail!
            if move_dir == "right" and li_ie > 0:
                prev_ln = out_lines[li_ie - 1]
                prev_ws = prev_ln.get("words") or []
                if prev_ws:
                    last_w = prev_ws[-1]
                    lim_tail = min(float(c_ln["start"]) - 0.15, float(last_w["start"]) + 6.5)
                    nat_tail = _local_vocal_tail_offset(float(last_w["start"]), lim_tail, db20, global_thr, voice20=voice20)
                    if nat_tail > float(last_w["end"]) + 0.10:
                        last_w["end"] = round(nat_tail, 3)
                        prev_ln["end"] = round(nat_tail, 2)
            print(
                f"[Lyrics] Interlude-Edge CTC relocated L{li_ie} ({move_dir}, {ls_ie:.2f}s->{c_ln['start']:.2f}s, ctc {cur_sc_ie:.3f}->{c_sc:.3f}): {ln_ie.get('text','')}",
                file=sys.stderr,
                flush=True,
            )
        if interlude_relocated > 0:
            out_lines = _enforce_strict_monotonic_bounds(out_lines, first_onset, audio_dur)

        # M4: Speaker-tag visual anchors + Dual-Track Simultaneous Counterpoint Duet Alignment (runs BEFORE M3 smoothing!)
        def _align_text_local(text_str: str, win_s: float, win_e: float, next_bound_s: float) -> Optional[tuple[list[dict], float, float]]:
            ws_cl = max(0.0, float(win_s))
            we_cl = min(audio_dur, float(win_e))
            if we_cl - ws_cl < 0.35:
                return None
            seg_loc = audio_16k[int(ws_cl * 16000) : int(we_cl * 16000)]
            r_loc = _align_segment_ctc(seg_loc, ws_cl, [0], min(we_cl, float(next_bound_s)), text_override={0: text_str})
            if not r_loc:
                return None
            lws = r_loc[0].get(0) or []
            if not lws:
                return None
            return lws, r_loc[1].get(0, 0.0), r_loc[2].get(0, 0.0)

        def _align_multi_local(text_list: list[str], win_s: float, win_e: float, next_bound_s: float) -> Optional[list[list[dict]]]:
            ws_cl = max(0.0, float(win_s))
            we_cl = min(audio_dur, float(win_e))
            if not text_list or we_cl - ws_cl < 0.35:
                return None
            seg_loc = audio_16k[int(ws_cl * 16000) : int(we_cl * 16000)]
            idxs_loc = list(range(len(text_list)))
            ovr_loc = {k: t for k, t in enumerate(text_list)}
            r_loc = _align_segment_ctc(seg_loc, ws_cl, idxs_loc, min(we_cl, float(next_bound_s)), text_override=ovr_loc)
            if not r_loc:
                return None
            out_ws_list = []
            for k in idxs_loc:
                kw = r_loc[0].get(k) or []
                if not kw:
                    return None
                out_ws_list.append(kw)
            return out_ws_list

        def _align_multi_local_with_scores(text_list: list[str], win_s: float, win_e: float, next_bound_s: float) -> Optional[tuple[list[list[dict]], list[float]]]:
            ws_cl = max(0.0, float(win_s))
            we_cl = min(audio_dur, float(win_e))
            if not text_list or we_cl - ws_cl < 0.35:
                return None
            seg_loc = audio_16k[int(ws_cl * 16000) : int(we_cl * 16000)]
            idxs_loc = list(range(len(text_list)))
            ovr_loc = {k: t for k, t in enumerate(text_list)}
            r_loc = _align_segment_ctc(seg_loc, ws_cl, idxs_loc, min(we_cl, float(next_bound_s)), text_override=ovr_loc)
            if not r_loc:
                return None
            out_ws_list = []
            out_sc_list = []
            for k in idxs_loc:
                kw = r_loc[0].get(k) or []
                if not kw:
                    return None
                out_ws_list.append(kw)
                out_sc_list.append(float(r_loc[1].get(k, 0.0)))
            return out_ws_list, out_sc_list

        # M2k: Cross-line boundary dipole conservation (un-crushes mid-line pause tails & preserves fresh _ctc_conf!)
        out_lines, dipole_rescued = _rescue_cross_line_boundary_dipoles(out_lines, audio_dur, _align_multi_local_with_scores)
        if dipole_rescued > 0:
            for li_sync in range(min(len(out_lines), len(line_ctc_scores))):
                if "_ctc_conf" in out_lines[li_sync]:
                    line_ctc_scores[li_sync] = float(out_lines[li_sync]["_ctc_conf"])
            out_lines = _enforce_strict_monotonic_bounds(out_lines, first_onset, audio_dur)

        out_lines, duet_pairs = _expand_and_align_duet_counterpoint(
            out_lines, audio_dur, first_onset, _align_text_local,
            title_hint=title_hint, align_multi_fn=_align_multi_local,
            db20=db20, global_thr=global_thr,
        )
        # M3: Single-line acoustic safeguards (crushed final-line trailing rescue + intra-line freeze-burst de-jitter)
        out_lines, single_fixes = _apply_single_line_acoustic_safeguards(
            out_lines, audio_dur, db20, global_thr, _align_single_local
        )
        out_lines = _trim_and_split_interlude_spanning_lines(out_lines, db20, global_thr)
        out_lines = _normalize_duet_speakers_and_clean_text(out_lines, audio_16k=audio_16k)
        out_lines = _enforce_strict_monotonic_bounds(out_lines, first_onset, audio_dur)

        print(
            f"[Lyrics] MMS_FA 20ms CTC ({dev}) refined {refined_blocks}/{len(blocks)} blocks "
            f"({refined_line_count}/{len(out_lines)} lines, chorus_rescue={rescued_choruses}, "
            f"single_fixes={single_fixes}, duet_pairs={duet_pairs})",
            file=sys.stderr,
            flush=True,
        )
        return out_lines, True
    except Exception as exc:
        print(f"[Lyrics] MMS_FA 20ms CTC refinement skipped: {exc}", file=sys.stderr, flush=True)
        return lines, False
    finally:
        if model is not None:
            del model
        _release_torch_vram()


def _refine_stage2_words(
    lines: list[dict],
    audio_16k: np.ndarray,
    db_profile: np.ndarray,
    step_sec: float,
    device_mode: str,
    first_onset: float,
    max_pad_sec: float = 1.5,
    require_all_windows: bool = False,
    sub_lang: str = "",
    meta_lang: str = "",
    detected_lang: str = "",
    progress_cb=None,
    title_hint: str = "",
) -> tuple[list[dict], str]:
    """Unified Stage-2 Word-Level Refiner:
    Runs 20ms Multilingual CTC (`MMS_FA`, GPU + CPU fallback) first; falls back to `Qwen3-ForcedAligner`
    ONLY if MMS_FA is unavailable. Returns `(refined_lines, engine)` where engine is `'ctc'`, `'qwen3'`, or `''`.
    """
    ctc_lines, ctc_ok = refine_lines_with_ctc(
        lines, audio_16k, db_profile, step_sec, device_mode, first_onset,
        require_all_windows=require_all_windows, progress_cb=progress_cb,
        title_hint=title_hint, detected_lang=detected_lang, sub_lang=sub_lang,
    )
    if ctc_ok and ctc_lines:
        return ctc_lines, "ctc"

    q_lines, q_ok = refine_lines_with_qwen3(
        lines, audio_16k, db_profile, step_sec, device_mode, first_onset,
        max_pad_sec=max_pad_sec, require_all_windows=require_all_windows,
        sub_lang=sub_lang, meta_lang=meta_lang, detected_lang=detected_lang,
        progress_cb=progress_cb,
    )
    if q_ok and q_lines:
        return q_lines, "qwen3"
    return lines, ""


def refine_lines_with_qwen3(
    lines: list[dict],
    audio_16k: np.ndarray,
    db_profile: np.ndarray,
    step_sec: float,
    device_mode: str,
    first_onset: float,
    max_pad_sec: float = 1.5,
    require_all_windows: bool = False,
    sub_lang: str = "",
    meta_lang: str = "",
    detected_lang: str = "",
    progress_cb=None,
    max_total_sec: Optional[float] = None,
) -> tuple[list[dict], bool]:
    """Windowed batched Cantonese/multilingual word-level timestamp refinement using Qwen3-ForcedAligner-0.6B.

    Takes globally scaffolded lines (from stable-ts, which already resolves repeated choruses & live cuts),
    groups them into bounded ~32-38s windows (<=10 lines, zero WDDM VRAM spillover!), and runs Qwen3-ForcedAligner
    under a strict wall-clock budget so optional polish NEVER stalls the user for minutes.
    """
    if not lines or len(lines) < 2 or device_mode == "cpu" or len(audio_16k) == 0:
        return lines, False

    free_mb = query_free_vram_mb()
    if device_mode != "gpu" and free_mb < 2200:
        return lines, False

    if detected_lang and detected_lang in QWEN3_LANG_MAP:
        lang = detected_lang
    else:
        lang = _detect_cantonese_vs_mandarin_audio(
            audio_16k, first_onset, lines, sub_lang=sub_lang, meta_lang=meta_lang,
            db_profile=db_profile, step_sec=step_sec,
        )
    qwen_lang = QWEN3_LANG_MAP.get(lang)
    if not qwen_lang:
        return lines, False

    if _should_isolate_qwen3():
        iso_res = _run_qwen3_isolated_job(
            "stage2_align",
            {
                "lines": lines,
                "step_sec": float(step_sec),
                "device_mode": device_mode,
                "first_onset": float(first_onset),
                "max_pad_sec": float(max_pad_sec),
                "require_all_windows": bool(require_all_windows),
                "sub_lang": sub_lang,
                "meta_lang": meta_lang,
                "detected_lang": lang,
                "max_total_sec": max_total_sec,
            },
            {"audio_16k": audio_16k, "db_profile": db_profile},
            timeout_sec=240.0,
        )
        if iso_res and iso_res.get("ok") and iso_res.get("lines"):
            return iso_res["lines"], True
        return lines, False

    audio_dur = len(audio_16k) / 16000.0

    # Pause-aware, script-aware compact windows (<=38s / <=12 lines) with 1-line halo anchors on continuous edges
    # so Qwen3 NEVER chops boundary audio when Stage-1 drifted, AND never spills into Windows Shared GPU RAM!
    windows = _build_qwen3_windows(lines)

    qwen_t0 = time.monotonic()
    aligner = None
    try:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "8")
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "25")
        import torch
        if not torch.cuda.is_available():
            return lines, False

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        aligner = _load_qwen3_forced_aligner_model(dtype)

        refined = [dict(ln) for ln in lines]
        refined_windows = 0

        eff_budget_sec = float(max_total_sec) if max_total_sec is not None else max(45.0, min(95.0, audio_dur * 0.25))
        for wi, (core_idxs, ext_idxs) in enumerate(windows):
            if (time.monotonic() - qwen_t0) > eff_budget_sec:
                print(
                    f"[Lyrics] Qwen3-ForcedAligner hit {eff_budget_sec:.0f}s budget at window {wi}/{len(windows)}; keeping {refined_windows} refined windows.",
                    file=sys.stderr,
                    flush=True,
                )
                break
            if progress_cb is not None:
                try:
                    progress_cb(wi + 1, len(windows))
                except Exception:
                    pass
            # Compute generous audio bounds around the halo-expanded window so edge lines NEVER lose their vocals!
            has_left_halo = ext_idxs[0] < core_idxs[0]
            has_right_halo = ext_idxs[-1] > core_idxs[-1]
            left_anchor_s = float(refined[ext_idxs[0]]["start"]) if has_left_halo else float(lines[ext_idxs[0]]["start"])
            right_anchor_e = float(lines[ext_idxs[-1]]["end"])
            prev_outer_end = float(refined[ext_idxs[0] - 1]["end"]) if ext_idxs[0] > 0 else 0.0
            next_outer_start = float(lines[ext_idxs[-1] + 1]["start"]) if (ext_idxs[-1] + 1) < len(lines) else audio_dur
            has_compressed = any(
                (float(lines[i]["end"]) - float(lines[i]["start"])) / estimate_syllable_units(lines[i].get("text", "")) < 0.07
                for i in core_idxs
            )
            eff_pad = min(5.0, max(max_pad_sec, 4.0)) if has_compressed else max(max_pad_sec, 2.0)
            if has_left_halo:
                w_t0 = max(prev_outer_end, left_anchor_s - 0.35)
            else:
                pad_left = min(eff_pad, max(0.5, (left_anchor_s - prev_outer_end) * 0.65))
                w_t0 = max(prev_outer_end if ext_idxs[0] > 0 else 0.0, left_anchor_s - pad_left)
            pad_right = min(eff_pad, max(0.5, (next_outer_start - right_anchor_e) * 0.65))
            w_t1 = min(audio_dur, right_anchor_e + pad_right)
            if (w_t1 - w_t0) > 65.0 and (has_left_halo or has_right_halo):
                # Fall back to core-only bounds rather than dropping the entire window
                ext_idxs = list(core_idxs)
                w_t0 = max(0.0, float(lines[core_idxs[0]]["start"]) - min(2.0, eff_pad))
                w_t1 = min(audio_dur, float(lines[core_idxs[-1]]["end"]) + min(2.0, eff_pad))
            if w_t1 - w_t0 < 0.35 or w_t1 - w_t0 > 70.0:
                continue

            s0 = int(round(w_t0 * 16000))
            s1 = int(round(w_t1 * 16000))
            chunk_audio = audio_16k[s0:s1]
            if len(chunk_audio) < 8000:
                continue

            # Per-window language override for bilingual songs / multi-language medleys (based on CORE lines!)
            core_texts = [(lines[i].get("text") or "").strip() for i in core_idxs]
            win_lang = detect_lyrics_language(core_texts)
            if win_lang == "zh" and lang == "yue":
                win_lang = "yue"
            win_qwen_lang = QWEN3_LANG_MAP.get(win_lang, qwen_lang)

            core_set = set(core_idxs)
            valid_pairs: list[tuple[int, str, int]] = []
            for idx in ext_idxs:
                txt = (lines[idx].get("text") or "").strip()
                wlist, _ = aligner.aligner_processor.encode_timestamp(txt, win_qwen_lang)
                if wlist:
                    valid_pairs.append((idx, txt, len(wlist)))
            if not valid_pairs:
                continue

            win_text = "\n".join(p[1] for p in valid_pairs)
            try:
                res = aligner.align(audio=(chunk_audio, 16000), text=win_text, language=win_qwen_lang)
            except Exception as _we:
                print(f"[Lyrics] Qwen3 window {wi + 1}/{len(windows)} skipped: {_we}", file=sys.stderr, flush=True)
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                continue
            items = list(res[0].items) if (res and len(res) > 0) else []
            expected_n = sum(p[2] for p in valid_pairs)
            if not items or len(items) != expected_n:
                continue

            # Commit ONLY interior CORE lines (discarding halo boundary context lines!) with collapse & stretch guards
            cand_updates: list[tuple[int, dict]] = []
            cursor = 0
            squished = 0
            exploded = 0
            core_checked = 0
            for idx, txt, n_tok in valid_pairs:
                tok_slice = items[cursor: cursor + n_tok]
                cursor += n_tok
                if idx not in core_set or not tok_slice:
                    continue
                core_checked += 1
                local_s = float(tok_slice[0].start_time)
                local_e = float(tok_slice[-1].end_time)
                q_dur = local_e - local_s
                n_syl = estimate_syllable_units(txt)
                orig_dur = max(0.35, float(lines[idx]["end"]) - float(lines[idx]["start"]))
                is_squished = q_dur <= max(0.18, 0.04 * n_syl)
                is_exploded = q_dur > max(9.5, orig_dur * 2.4)
                if is_squished:
                    squished += 1
                if is_exploded:
                    exploded += 1
                # Per-line protection: never replace a Stage-1 line with a Qwen3 collapse or interlude blow-up!
                if (is_squished and (orig_dur >= 0.65 or q_dur < orig_dur * 0.75)) or is_exploded:
                    continue
                abs_s = round(max(first_onset, w_t0 + local_s), 2)
                abs_e = round(max(abs_s + 0.35, w_t0 + local_e), 2)
                words_out = []
                for it in tok_slice:
                    wt = (it.text or "").strip()
                    if not wt:
                        continue
                    ws = round(max(abs_s, min(abs_e, w_t0 + float(it.start_time))), 3)
                    we = round(max(ws, min(abs_e, w_t0 + float(it.end_time))), 3)
                    words_out.append({"start": ws, "end": we, "word": wt})
                cand_updates.append((idx, {"start": abs_s, "end": abs_e, "text": txt, "words": words_out}))

            # Accept healthy core lines in this window even if 1 outlier line exploded/squished (<=20% anomaly rate)
            if cand_updates and ((squished + exploded) / max(1, core_checked)) <= 0.20:
                for idx, upd in cand_updates:
                    refined[idx] = upd
                refined_windows += 1

        if refined_windows == 0 or (require_all_windows and refined_windows < len(windows)):
            return lines, False

        # Resolve window-edge overlaps & line-level hog-then-burst crushes WITHOUT 0.25s domino clamping!
        refined = _resolve_line_overlaps_and_crushes(refined, db_profile, step_sec, first_onset)
        refined = refine_alignment_with_acoustics(refined, db_profile, step_sec, audio_dur, first_onset, conservative=True)
        print(f"[Lyrics] Qwen3-ForcedAligner refined {refined_windows}/{len(windows)} windows ({len(refined)} lines)", file=sys.stderr, flush=True)
        return refined, True
    except Exception as exc:
        print(f"[Lyrics] Qwen3-ForcedAligner refinement skipped: {exc}", file=sys.stderr, flush=True)
        return lines, False
    finally:
        if aligner is not None:
            del aligner
        _release_torch_vram()


def _align_official_lyrics_with_global_ctc(
    align_audio,
    time_map: list[tuple[float, float, float, float]],
    lead_official_lines: list[str],
    lang: str,
    first_onset: float,
    audio_dur: float,
    db_profile: np.ndarray,
    step_sec: float,
    device_mode: str,
    progress_cb=None,
) -> tuple[Optional[list[dict]], str, float]:
    """Bounded-memory global 20ms MMS_FA CTC Stage-1 fallback when stable-ts stalls or fails.

    Extracts exact 20ms-aligned emissions in 24s chunks with 1.0s overlap context (O(1) peak memory)
    and runs one global linear-time `forced_align` DP over all official lines.
    """
    if not isinstance(align_audio, np.ndarray) or len(align_audio) < 1600 or not lead_official_lines:
        return None, "cpu", 0.0

    mms_model = None
    dev = "cpu"
    try:
        import torch
        import torchaudio

        mms_model, dictionary, _labels, dev = _load_mms_fa_model(device_mode)
        valid_chars = set(dictionary.keys()) - {"-"}
        song_spk_keys = _collect_song_speaker_keys([{"text": t} for t in lead_official_lines])

        tok_meta: list[tuple[int, str, int, int]] = []
        flat_ids: list[int] = []
        for li, txt_li in enumerate(lead_official_lines):
            is_ja_li = (lang == "ja") or bool(re.search(r"[\u3040-\u30ff]", txt_li or ""))
            for tk, rom in _tokenize_and_romanize_line_for_ctc(
                txt_li, valid_chars, is_ja=is_ja_li, lang_hint=lang, valid_speaker_keys=song_spk_keys
            ):
                c0 = len(flat_ids)
                for ch in rom:
                    cid = dictionary.get(ch)
                    if cid is not None:
                        flat_ids.append(cid)
                if len(flat_ids) > c0:
                    tok_meta.append((li, tk, c0, len(flat_ids)))
        if not flat_ids or not tok_meta:
            return None, dev, 0.0

        pcm = np.ascontiguousarray(align_audio, dtype=np.float32)
        n_samples = len(pcm)
        stride_samples = 320
        ctx_frames = 50
        step_frames = 1200  # 24.0s core per chunk -> exact 20ms frame grid, <120 MB peak RAM
        left_ctx_samples = ctx_frames * stride_samples
        right_ctx_samples = ctx_frames * stride_samples + 80
        total_frames = max(1, (n_samples + stride_samples - 1) // stride_samples)
        padded_core_samples = total_frames * stride_samples
        pad_right = (padded_core_samples - n_samples) + right_ctx_samples
        padded = np.pad(pcm, (left_ctx_samples, pad_right), mode="constant")

        em_chunks: list[torch.Tensor] = []
        for f_off in range(0, total_frames, step_frames):
            core_f = min(step_frames, total_frames - f_off)
            s0 = f_off * stride_samples
            s1 = s0 + left_ctx_samples + core_f * stride_samples + right_ctx_samples
            chunk_np = np.ascontiguousarray(padded[s0:s1], dtype=np.float32)
            try:
                with torch.inference_mode():
                    wav_t = torch.from_numpy(chunk_np).unsqueeze(0).to(dev)
                    em_c, _ = mms_model(wav_t)
                    em_c = torch.log_softmax(em_c, dim=-1)
                    em_chunks.append(em_c[:, ctx_frames : ctx_frames + core_f, :].cpu())
            except RuntimeError as rt_err:
                if dev == "cuda":
                    print(f"[Lyrics] Global CTC CUDA error ({rt_err}); falling back to CPU.", file=sys.stderr, flush=True)
                    mms_model = mms_model.to("cpu").eval()
                    dev = "cpu"
                    _release_torch_vram()
                    with torch.inference_mode():
                        wav_t = torch.from_numpy(chunk_np).unsqueeze(0)
                        em_c, _ = mms_model(wav_t)
                        em_c = torch.log_softmax(em_c, dim=-1)
                        em_chunks.append(em_c[:, ctx_frames : ctx_frames + core_f, :].cpu())
                else:
                    raise
            if progress_cb is not None:
                try:
                    progress_cb(float(f_off + core_f) * 0.02, float(total_frames) * 0.02)
                except Exception:
                    pass

        full_em = torch.cat(em_chunks, dim=1)
        t_frames = int(full_em.shape[1])
        if t_frames <= len(flat_ids) + 4:
            return None, dev, 0.0

        targets = torch.tensor([flat_ids], dtype=torch.int32)
        aligned_tokens, scores = torchaudio.functional.forced_align(full_em, targets, blank=0)
        spans = torchaudio.functional.merge_tokens(aligned_tokens[0], scores[0].exp())
        if len(spans) != len(flat_ids):
            return None, dev, 0.0

        ratio = (padded_core_samples / 16000.0) / float(t_frames)
        by_line: dict[int, list[dict]] = {}
        scores_by_line: dict[int, list[float]] = {}
        for li, tk, c0, c1 in tok_meta:
            ws_comp = spans[c0].start * ratio
            we_comp = spans[c1 - 1].end * ratio
            ws_r = _map_comp_to_real(ws_comp, time_map, is_end=False) if time_map else ws_comp
            we_r = _map_comp_to_real(we_comp, time_map, is_end=True) if time_map else we_comp
            ws_a = round(max(first_onset, ws_r), 3)
            we_a = round(max(ws_a + 0.04, we_r), 3)
            by_line.setdefault(li, []).append({"start": ws_a, "end": we_a, "word": tk})
            scores_by_line.setdefault(li, []).append(float(np.mean([spans[k].score for k in range(c0, c1)])))

        lines_out: list[dict] = []
        line_confs: list[float] = []
        for li, txt_raw in enumerate(lead_official_lines):
            txt = (txt_raw or "").strip()
            if not txt:
                continue
            ws_li = by_line.get(li) or []
            if not ws_li:
                continue
            start_s = round(max(first_onset, float(ws_li[0]["start"])), 2)
            end_s = round(max(start_s + 0.4, float(ws_li[-1]["end"])), 2)
            conf_li = float(np.mean(scores_by_line[li])) if scores_by_line.get(li) else 0.0
            line_confs.append(conf_li)
            lines_out.append({
                "start": start_s,
                "end": end_s,
                "text": txt,
                "words": ws_li,
                "_ctc_conf": round(conf_li, 4),
            })

        if len(lines_out) < 2:
            return None, dev, 0.0
        lines_out = refine_alignment_with_acoustics(lines_out, db_profile, step_sec, audio_dur, first_onset)
        med_ctc = float(np.median(line_confs)) if line_confs else 0.0
        print(
            f"[Lyrics] Global 20ms MMS_FA CTC ({dev}) aligned {len(lines_out)}/{len(lead_official_lines)} lines "
            f"(median_ctc={med_ctc:.3f})",
            file=sys.stderr,
            flush=True,
        )
        return lines_out, dev, med_ctc
    except Exception as exc:
        print(f"[Lyrics] Global 20ms MMS_FA CTC recovery skipped: {exc}", file=sys.stderr, flush=True)
        return None, dev, 0.0
    finally:
        if mms_model is not None:
            del mms_model
        _release_torch_vram()


def align_official_lyrics_with_stable_ts(
    vocals_path: Path,
    audio_16k: np.ndarray,
    db_profile: np.ndarray,
    step_sec: float,
    official_lines: list[str],
    device_mode: str,
    first_onset: float,
    prefer_live: bool = False,
    inst_path: Optional[Path] = None,
    shazam_already_tried: bool = False,
    initial_song_pools: Optional[list[list[str]]] = None,
    sub_lang: str = "",
    meta_lang: str = "",
    lang_out: Optional[dict] = None,
    title_hint: str = "",
    verified_ground_truth: bool = False,
    same_song_editions: Optional[list[dict]] = None,
    progress_cb=None,
    device_cb=None,
) -> tuple[list[dict], str, bool]:
    """Force-align 100% REAL official lyrics text directly onto isolated vocals.mp3.
    Automatically detects mid-song starts, skipped/swapped concert verses, or encores and
    engages Section-Anchored Live Alignment on the same loaded model!
    Always releases Whisper VRAM before returning so Qwen3 Stage-2 has full GPU headroom.
    """
    ensure_ffmpeg_in_path()
    add_nvidia_dll_dirs()

    free_mb = query_free_vram_mb()
    use_cuda = (device_mode != "cpu") and (device_mode == "gpu" or free_mb >= WHISPER_MIN_VRAM_MB)
    # 1D Timeline Projection: detach explicit parenthesized simultaneous duet overlays BEFORE 1D Whisper & Block CTC
    # so dense multi-line duet choruses align strictly 1-to-1 with wall-clock bars (re-expanded in M4!).
    lead_official_lines, proj_counters_by_idx = _project_duet_lines_to_1d(official_lines)
    proj_pools: Optional[list[list[str]]] = None
    if initial_song_pools:
        proj_pools = [_project_duet_lines_to_1d(pl)[0] for pl in initial_song_pools if pl]
    lang = detect_lyrics_language(lead_official_lines, sub_lang=sub_lang or meta_lang)
    whisper_lang = _whisper_align_lang(lang)
    text_block = "\n".join(lead_official_lines)
    audio_dur = (len(audio_16k) / 16000.0) if len(audio_16k) > 0 else 0.0

    def _notify_dev(dev_name: str) -> None:
        if device_cb is not None:
            try:
                device_cb(dev_name)
            except Exception:
                pass

    last_cb_ts = [0.0]

    def _throttled_pbar_cb(seek: float, total: float) -> None:
        if progress_cb is None or not total or total <= 0:
            return
        now_cb = time.monotonic()
        if (now_cb - last_cb_ts[0]) < 2.0 and seek < total:
            return
        last_cb_ts[0] = now_cb
        try:
            progress_cb(float(seek), float(total))
        except Exception:
            pass

    used_dev = "cuda" if use_cuda else "cpu"
    _notify_dev(used_dev)
    print(
        f"[Lyrics] Stage-1 align ({used_dev}, lines={len(lead_official_lines)}, prefer_live={prefer_live}, free_vram={free_mb:.0f}MB)",
        file=sys.stderr,
        flush=True,
    )
    model = None
    try:
        try:
            model = _load_stable_whisper_model(used_dev)
        except Exception as e:
            if used_dev == "cuda":
                print(f"[Lyrics] Load CUDA fallback to CPU: {e}", file=sys.stderr, flush=True)
                used_dev = "cpu"
                _notify_dev("cpu")
                model = _load_stable_whisper_model("cpu")
            else:
                raise

        # Reuse the already-loaded Stage-1 Whisper model for instant ~0.15s Cantonese vs Mandarin ID
        # (saves ~3s duplicate model load inside Qwen3 AND calibrates Cantonese rematch thresholds!)
        if lang == "zh" and len(audio_16k) >= 16000 * 10:
            probe_lines = [{"start": first_onset, "text": t} for t in official_lines[:20]]
            lang = _detect_cantonese_vs_mandarin_audio(
                audio_16k, first_onset, probe_lines,
                sub_lang=sub_lang, meta_lang=meta_lang, preloaded_model=model,
            )
            whisper_lang = _whisper_align_lang(lang)
        if lang_out is not None:
            lang_out["lang"] = lang

        def _switch_to_cpu_model(reason_msg: str) -> None:
            nonlocal model, used_dev
            print(reason_msg, file=sys.stderr, flush=True)
            used_dev = "cpu"
            _notify_dev("cpu")
            _unload_whisper_model(model)
            model = None
            model = _load_stable_whisper_model("cpu")

        def _run_live_safe() -> list[dict]:
            nonlocal model, used_dev
            try:
                if used_dev == "cuda" and device_mode != "gpu":
                    rem_mb = query_free_vram_mb()
                    if 0.0 < rem_mb < 700.0:
                        _switch_to_cpu_model(f"[Lyrics] Live-align VRAM dipped ({rem_mb:.0f}MB < 700MB) -> switching to CPU")
                if model is None:
                    model = _load_stable_whisper_model(used_dev)
                res_lv = _live_section_anchored_align(
                    model, vocals_path, audio_16k, db_profile, step_sec, lead_official_lines, lang, first_onset,
                    use_cuda=(used_dev == "cuda"), inst_path=inst_path, shazam_already_tried=shazam_already_tried,
                    initial_song_pools=proj_pools, title_hint=title_hint,
                    device_mode=device_mode, reject_out=lang_out,
                    same_song_editions=same_song_editions,
                    progress_cb=_throttled_pbar_cb,
                )
                return _attach_projected_duet_counters(res_lv, lead_official_lines, proj_counters_by_idx)
            except Exception as e:
                if used_dev == "cuda":
                    _switch_to_cpu_model(f"[Lyrics] Live-align CUDA fallback to CPU: {e}")
                    res_lv = _live_section_anchored_align(
                        model, vocals_path, audio_16k, db_profile, step_sec, lead_official_lines, lang, first_onset,
                        use_cuda=False, inst_path=inst_path, shazam_already_tried=shazam_already_tried,
                        initial_song_pools=proj_pools, title_hint=title_hint,
                        device_mode=device_mode, reject_out=lang_out,
                        same_song_editions=same_song_editions,
                        progress_cb=_throttled_pbar_cb,
                    )
                    return _attach_projected_duet_counters(res_lv, lead_official_lines, proj_counters_by_idx)
                raise

        # Only bypass silence-collapsed full-song align for genuine Mashups/Medleys (multiple songs!).
        # Full-song covers/lives ALWAYS try Silence-Collapsed Pass 1 first (~2.4s, 0% dropped lines!)
        if prefer_live:
            live_lines = _run_live_safe()
            if len(live_lines) >= 4:
                return live_lines, used_dev, True

        # Pillar 1: Collapse silent instrumental interludes (>1.6s) before m.align() so Whisper's 30s
        # sliding window NEVER hallucinates lyrics into instrumental breaks!
        if len(audio_16k) > 0 and len(db_profile) > 0:
            align_audio, time_map = build_silence_collapsed_audio(audio_16k, db_profile, step_sec, sr=16000)
        else:
            align_audio, time_map = str(vocals_path), []

        if used_dev == "cuda" and device_mode != "gpu":
            rem_mb = query_free_vram_mb()
            if 0.0 < rem_mb < 700.0:
                _switch_to_cpu_model(f"[Lyrics] Stage-1 VRAM dipped before align ({rem_mb:.0f}MB < 700MB) -> switching to CPU")

        align_dur_est = (len(align_audio) / 16000.0) if isinstance(align_audio, np.ndarray) else max(60.0, audio_dur)
        stage1_wall_budget = max(75.0, align_dur_est * 0.65) if used_dev == "cuda" else max(120.0, align_dur_est * 1.15)
        aligned = None
        stage1_stall_exc: Optional[Exception] = None
        try:
            aligned = _safe_stable_align(
                model,
                align_audio,
                text_block,
                language=whisper_lang,
                original_split=True,
                fast_mode=(used_dev == "cpu"),
                progress_callback=_throttled_pbar_cb,
                max_wall_sec=stage1_wall_budget,
            )
        except _AlignStallError as stall_err:
            stage1_stall_exc = stall_err
        except Exception as e:
            if used_dev == "cuda":
                _switch_to_cpu_model(f"[Lyrics] Forced-align CUDA fallback to CPU: {e}")
                cpu_wall_budget = max(120.0, align_dur_est * 1.15)
                try:
                    aligned = _safe_stable_align(
                        model,
                        align_audio,
                        text_block,
                        language=whisper_lang,
                        original_split=True,
                        fast_mode=True,
                        progress_callback=_throttled_pbar_cb,
                        max_wall_sec=cpu_wall_budget,
                    )
                except Exception as cpu_err:
                    stage1_stall_exc = cpu_err
            else:
                stage1_stall_exc = e

        if aligned is None:
            print(
                f"[Lyrics] Stage-1 stable-ts aborted ({stage1_stall_exc}); engaging Global 20ms MMS_FA CTC Stage-1 recovery...",
                file=sys.stderr,
                flush=True,
            )
            _unload_whisper_model(model)
            model = None
            ctc_lines, ctc_dev, ctc_med = _align_official_lyrics_with_global_ctc(
                align_audio, time_map, lead_official_lines, lang, first_onset,
                audio_dur, db_profile, step_sec, device_mode,
                progress_cb=_throttled_pbar_cb,
            )
            if ctc_lines and (verified_ground_truth or ctc_med >= 0.045):
                ctc_lines = _attach_projected_duet_counters(ctc_lines, lead_official_lines, proj_counters_by_idx)
                return ctc_lines, ctc_dev, False
            if not verified_ground_truth:
                live_lines = _run_live_safe()
                if isinstance(lang_out, dict) and lang_out.get("official_rejected"):
                    return [], used_dev, True
                if len(live_lines) >= 4:
                    return live_lines, used_dev, True
            if ctc_lines:
                ctc_lines = _attach_projected_duet_counters(ctc_lines, lead_official_lines, proj_counters_by_idx)
                return ctc_lines, ctc_dev, False
            if stage1_stall_exc is not None:
                raise stage1_stall_exc
            raise RuntimeError("Stage-1 alignment failed")

        needs_live, reason = (
            (False, "verified_ground_truth")
            if verified_ground_truth
            else _alignment_needs_live_rematch(aligned, audio_dur, db_profile, step_sec, time_map=time_map, lang=lang)
        )
        if needs_live:
            print(f"[Lyrics] Detected non-standard live/abridged structure ({reason}); engaging section-anchored live alignment...", flush=True)
            live_lines = _run_live_safe()
            if isinstance(lang_out, dict) and lang_out.get("official_rejected"):
                return [], used_dev, True
            if len(live_lines) >= 4:
                return live_lines, used_dev, True

        lines = []
        for seg in aligned.segments:
            txt = (seg.text or "").strip()
            if not txt:
                continue
            raw_s = _map_comp_to_real(float(seg.start), time_map, is_end=False) if time_map else float(seg.start)
            raw_e = _map_comp_to_real(float(seg.end), time_map, is_end=True) if time_map else float(seg.end)
            start_s = round(max(first_onset, raw_s), 2)
            end_s = round(max(start_s + 0.4, raw_e), 2)

            # Preserve raw aligner timestamps (including 0.00s collapsed tokens!) so refine_alignment_with_acoustics
            # can detect exact aligner degeneracy (raw_dur <= 0.02s) without confusing it with fast singing/rap!
            words_out = []
            for w in (seg.words or []):
                wt = (w.word or "").strip()
                if not wt:
                    continue
                ws_r = _map_comp_to_real(float(w.start), time_map, is_end=False) if time_map else float(w.start)
                we_r = _map_comp_to_real(float(w.end), time_map, is_end=True) if time_map else float(w.end)
                ws = round(max(start_s, ws_r), 3)
                we = round(max(ws, we_r), 3)
                words_out.append({"start": ws, "end": we, "word": wt})

            lines.append({"start": start_s, "end": end_s, "text": txt, "words": words_out})

        lines = refine_alignment_with_acoustics(lines, db_profile, step_sec, audio_dur, first_onset)
        lines = _attach_projected_duet_counters(lines, lead_official_lines, proj_counters_by_idx)
        return lines, used_dev, False
    finally:
        _unload_whisper_model(model)
        model = None


def _probe_matches_official_lyrics(
    probe_segs: list[dict],
    official_lines: list[str],
    require_all_windows: bool = False,
) -> tuple[bool, dict]:
    """First-principles Semantic Identity Gate for unmatched-artist / ambiguous-sibling official lyrics:
    Verifies whether the actual sung audio probe (`probe_segs`) genuinely sings `official_lines`
    BEFORE any forced alignment (Tier 0 YRC, LRC fast-path, or Stage-1 CTC) can overwrite the audio.
    When `require_all_windows=True` (e.g. parody / alternate-language title vs unadapted official track),
    EVERY populated probe window (verse + chorus) must independently match so half-rewritten covers
    (e.g. rewritten Cantonese verses keeping original chorus) NEVER overwrite rewritten verses!
    Uses script-aware char 3-gram/2-gram overlap for CJK/JA and stopword-immune word-bigram overlap
    for space-delimited languages (EN/KO/European). Zero hardcoded song/artist names.
    """
    if not probe_segs or not official_lines:
        return True, {"reason": "insufficient_probe", "score": 0.0}

    if require_all_windows:
        by_win: dict[int, list[dict]] = {}
        for s in probe_segs:
            if "win" in s and str(s.get("text") or "").strip():
                by_win.setdefault(int(s["win"]), []).append(s)
        pop_wins = [
            (wi, segs)
            for wi, segs in sorted(by_win.items())
            if len("".join(_norm_lyrics_cmp(str(x.get("text") or "")) for x in segs)) >= 12
        ]
        if len(pop_wins) >= 2:
            win_scores: list[float] = []
            for wi, wsegs in pop_wins:
                w_ok, w_st = _probe_matches_official_lyrics(wsegs, official_lines, require_all_windows=False)
                win_scores.append(float(w_st.get("score") or 0.0))
                if not w_ok:
                    return False, {
                        "reason": "partial_rewrite_window_mismatch",
                        "failed_win": wi,
                        "failed_stats": w_st,
                        "score": round(min(win_scores), 4),
                    }
            return True, {"reason": "all_windows_matched", "win_scores": win_scores, "score": round(float(np.mean(win_scores)), 4)}

    sung_off = [INLINE_SPEAKER_TAG_RE.sub("", ln).strip() for ln in official_lines if (ln or "").strip()]
    sung_off = [ln for ln in sung_off if ln]
    if not sung_off:
        return False, {"reason": "empty_official", "score": 0.0}

    is_cjk_off = detect_lyrics_language(sung_off) in ("zh", "yue", "ja")
    probe_txts = [str(s.get("text") or "").strip() for s in probe_segs if str(s.get("text") or "").strip()]
    if not probe_txts:
        return True, {"reason": "insufficient_probe", "score": 0.0}

    # First-Principles Cross-Script Invariant (fires even on a single long merged Whisper segment!):
    # NEVER fail open when the sung audio probe clearly sings in a completely different script from official lyrics!
    probe_all_txt = " ".join(probe_txts)
    off_all_txt = " ".join(sung_off)
    probe_cjk = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff]", probe_all_txt))
    probe_kana = len(re.findall(r"[\u3040-\u30ff]", probe_all_txt))
    probe_lat = len(re.findall(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]", probe_all_txt))
    probe_hangul = len(re.findall(r"[\uac00-\ud7af]", probe_all_txt))
    probe_other_script = len(re.findall(r"[\u0400-\u04FF\u0E00-\u0E7F\u0600-\u06FF\u0900-\u097F]", probe_all_txt))
    probe_total = probe_cjk + probe_lat + probe_hangul + probe_other_script
    off_cjk = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff]", off_all_txt))
    off_kana = len(re.findall(r"[\u3040-\u30ff]", off_all_txt))
    off_lat = len(re.findall(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]", off_all_txt))
    off_hangul = len(re.findall(r"[\uac00-\ud7af]", off_all_txt))
    off_other_script = len(re.findall(r"[\u0400-\u04FF\u0E00-\u0E7F\u0600-\u06FF\u0900-\u097F]", off_all_txt))
    off_total = off_cjk + off_lat + off_hangul + off_other_script
    if probe_cjk >= 10 and (probe_cjk / max(1, probe_total)) >= 0.50 and (off_cjk / max(1, off_total)) < 0.08:
        return False, {"reason": "script_mismatch_cjk_audio_vs_non_cjk_official", "probe_cjk": probe_cjk, "off_cjk": off_cjk, "score": 0.0}
    if probe_lat >= 24 and (probe_cjk / max(1, probe_total)) < 0.08 and (off_cjk / max(1, off_total)) >= 0.55:
        return False, {"reason": "script_mismatch_latin_audio_vs_cjk_official", "probe_lat": probe_lat, "off_cjk": off_cjk, "score": 0.0}
    if probe_hangul >= 10 and (probe_hangul / max(1, probe_total)) >= 0.45 and (off_hangul / max(1, off_total)) < 0.08:
        return False, {"reason": "script_mismatch_ko_audio_vs_non_ko_official", "probe_hangul": probe_hangul, "off_hangul": off_hangul, "score": 0.0}
    # Japanese Kana vs pure Chinese Hanzi orthogonality (e.g. Chinese translyric cover of a Japanese song or vice versa)
    if off_kana >= 10 and (off_kana / max(1, off_total)) >= 0.18 and probe_kana == 0 and probe_cjk >= 10:
        return False, {"reason": "script_mismatch_zh_audio_vs_ja_official", "probe_cjk": probe_cjk, "off_kana": off_kana, "score": 0.0}
    if probe_kana >= 10 and (probe_kana / max(1, probe_total)) >= 0.18 and off_kana == 0 and off_cjk >= 10:
        return False, {"reason": "script_mismatch_ja_audio_vs_zh_official", "probe_kana": probe_kana, "off_cjk": off_cjk, "score": 0.0}

    if len(probe_txts) < 2 and probe_total < 16:
        return True, {"reason": "insufficient_probe", "score": 0.0}

    line_sims: list[float] = []
    for pt in probe_txts:
        if len(_norm_lyrics_cmp(pt)) < 3:
            continue
        best_s = max((_lyric_similarity(pt, ol) for ol in sung_off), default=0.0)
        line_sims.append(best_s)
    best_line_sim = max(line_sims, default=0.0)
    good_lines = sum(1 for v in line_sims if v >= 0.35)

    if is_cjk_off:
        asr_blob = "".join(_norm_lyrics_cmp(pt) for pt in probe_txts)
        off_blob = "".join(_norm_lyrics_cmp(ol) for ol in sung_off)
        if len(asr_blob) < 8 or len(off_blob) < 8:
            return True, {"reason": "short_cjk_probe", "score": 0.0}
        asr_3g = {asr_blob[k : k + 3] for k in range(len(asr_blob) - 2)}
        off_3g = {off_blob[k : k + 3] for k in range(len(off_blob) - 2)}
        ov3 = (len(asr_3g & off_3g) / max(1, len(asr_3g))) if asr_3g else 0.0
        asr_2g = {asr_blob[k : k + 2] for k in range(len(asr_blob) - 1)}
        off_2g = {off_blob[k : k + 2] for k in range(len(off_blob) - 1)}
        ov2 = (len(asr_2g & off_2g) / max(1, len(asr_2g))) if asr_2g else 0.0
        ok = (
            (ov3 >= 0.08)
            or (good_lines >= 2 and best_line_sim >= 0.45 and ov2 >= 0.08)
            or (ov2 >= 0.16 and best_line_sim >= 0.35 and good_lines >= 1)
            or (best_line_sim >= 0.72 and ov2 >= 0.08)
        )
        score = round(0.50 * ov3 + 0.25 * ov2 + 0.25 * best_line_sim, 4)
        return ok, {"script": "cjk", "ov3": round(ov3, 3), "ov2": round(ov2, 3), "best_sim": round(best_line_sim, 3), "good_lines": good_lines, "score": score}

    asr_words = [
        w for pt in probe_txts
        for w in re.findall(r"[a-z0-9'\u00c0-\u024f\u1e00-\u1eff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff\u0900-\u097f]{2,}", pt.lower())
    ]
    off_words = [
        w for ol in sung_off
        for w in re.findall(r"[a-z0-9'\u00c0-\u024f\u1e00-\u1eff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff\u0900-\u097f]{2,}", ol.lower())
    ]
    asr_bg = [(asr_words[k], asr_words[k + 1]) for k in range(len(asr_words) - 1)]
    off_bg = {(off_words[k], off_words[k + 1]) for k in range(len(off_words) - 1)}
    if len(asr_bg) < 5:
        if probe_total < 15:
            return True, {"reason": "short_en_probe", "score": 0.0}
        return False, {"reason": "non_latin_probe_no_en_bigrams", "probe_total": probe_total, "score": 0.0}
    bg_ov = sum(1 for bg in asr_bg if bg in off_bg) / max(1, len(asr_bg))
    ok = (bg_ov >= 0.08) or (best_line_sim >= 0.48 and good_lines >= 2) or (good_lines >= 3)
    score = round(0.55 * bg_ov + 0.45 * best_line_sim, 4)
    return ok, {"script": "space", "bg_ov": round(bg_ov, 3), "best_sim": round(best_line_sim, 3), "good_lines": good_lines, "score": score}


def _whisper_title_prompt(title_hint: str) -> Optional[str]:
    """Build a language-safe Whisper initial_prompt from the clean song title (never injects Chinese
    prefix onto Japanese/Korean/English songs, while giving Whisper title-hook vocabulary across all languages!).
    """
    clean_t = clean_search_title(title_hint or "")
    if not clean_t or len(clean_t) < 2 or len(clean_t) > 64:
        return None
    is_zh_title = bool(re.search(r"[\u4e00-\u9fff]", clean_t)) and not _is_non_chinese_cjk(clean_t)
    if is_zh_title:
        return f"以下係繁體中文歌詞：{clean_t}"
    return clean_t


def _qwen3_probe_windows(
    clips: list[np.ndarray],
    device_mode: str,
    title_hint: str = "",
    lang_out: Optional[dict] = None,
) -> Optional[list[dict]]:
    """Fast GPU vocal probe using adaptive VRAM-tiered Qwen3-ASR (1.7B >=5.6GB, 0.6B >=2.6GB),
    automatically upgrading Cantonese probes to `koelony/Qwen3-ASR-*-Cantonese-HK`.
    Returns None when CUDA/VRAM is insufficient so caller falls back cleanly to Whisper.
    """
    if device_mode == "cpu" or not clips:
        return None
    free_mb = query_free_vram_mb()
    if free_mb < QWEN3_ASR_06B_MIN_VRAM_MB:
        return None
    if _should_isolate_qwen3():
        valid_clips = [c for c in clips if len(c) >= 16000 * 2]
        if not valid_clips:
            return None
        iso_res = _run_qwen3_isolated_job(
            "probe",
            {
                "n_clips": len(valid_clips),
                "device_mode": device_mode,
                "title_hint": title_hint,
                "want_lang_out": isinstance(lang_out, dict),
            },
            {f"clip_{i}": c for i, c in enumerate(valid_clips)},
            timeout_sec=180.0,
        )
        if iso_res and iso_res.get("ok"):
            if isinstance(lang_out, dict) and isinstance(iso_res.get("lang_out"), dict):
                lang_out.update(iso_res["lang_out"])
            return iso_res.get("out")
        return None
    use_17b = free_mb >= QWEN3_ASR_17B_MIN_VRAM_MB
    base_repo = QWEN3_ASR_BASE_MODEL if use_17b else QWEN3_ASR_BASE_MODEL_06B
    hk_repo = QWEN3_ASR_CANTONESE_MODEL if use_17b else QWEN3_ASR_CANTONESE_MODEL_06B
    try:
        import torch
        if not torch.cuda.is_available():
            return None
    except Exception:
        return None

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    batch_audio = [(c, 16000) for c in clips if len(c) >= 16000 * 2]
    if not batch_audio:
        return None

    def _load(repo_id: str):
        bs = min(len(batch_audio), 4 if use_17b else (2 if free_mb >= 3200 else 1))
        return _load_qwen3_asr_model(repo_id, dtype, batch_size=bs, max_new_tokens=256)

    has_yue_title = bool(re.search(r"(粵語|粤语|廣東話|广东话|cantonese|cantopop)", title_hint or "", re.IGNORECASE))
    raw_texts: list[str] = []
    raw_langs: list[str] = []
    used_hk = False
    is_yue = False

    m = None
    try:
        m = _load(base_repo)
        res = m.transcribe(audio=batch_audio, language=None, return_time_stamps=False)
        for r in res:
            raw_langs.append(str(getattr(r, "language", "") or "").strip())
            raw_texts.append(str(getattr(r, "text", "") or "").strip())
    except Exception:
        return None
    finally:
        if m is not None:
            del m
        _release_torch_vram()

    joined_trad = to_hk_traditional(" ".join(raw_texts))
    yue_markers = len(_HK_CANTONESE_EXTRA_RE.findall(joined_trad))
    has_yue_lang = any(lg.lower() == "cantonese" for lg in raw_langs)
    is_yue = has_yue_lang or yue_markers >= 2 or (has_yue_title and any(lg.lower() in ("chinese", "cantonese") for lg in raw_langs))

    if is_yue:
        m_hk = None
        try:
            m_hk = _load(hk_repo)
            res_hk = m_hk.transcribe(audio=batch_audio, language="Cantonese", return_time_stamps=False)
            hk_texts = [str(getattr(r, "text", "") or "").strip() for r in res_hk]
            if sum(len(t) for t in hk_texts) >= max(6, int(0.45 * sum(len(t) for t in raw_texts))):
                raw_texts = hk_texts
                raw_langs = ["Cantonese"] * len(batch_audio)
                used_hk = True
        except Exception:
            pass
        finally:
            if m_hk is not None:
                del m_hk
            _release_torch_vram()

    # Map detected language to ISO code for downstream semantic/alignment gates
    top_lang = (raw_langs[0].lower() if raw_langs else "")
    iso_map = {"cantonese": "yue", "chinese": "zh", "english": "en", "japanese": "ja", "korean": "ko"}
    iso_lang = "yue" if is_yue else iso_map.get(top_lang, top_lang[:2])
    if isinstance(lang_out, dict):
        lang_out["lang"] = iso_lang
        lang_out["prob"] = 0.95 if iso_lang else 0.0

    # Split probe text into clean clause-sized segments (~8-16 CJK chars / phrases) tagged with source window index
    # Use whole-song `_is_non_chinese_cjk()` so pure-Kanji Japanese chunks are NEVER converted by Chinese OpenCC!
    probe_is_non_zh = _is_non_chinese_cjk(" ".join(raw_texts)) or (iso_lang in ("ja", "ko", "ru", "th", "ar", "hi"))
    out: list[dict] = []
    for wi, (txt, lg) in enumerate(zip(raw_texts, raw_langs)):
        if not txt or is_asr_repetition_loop(txt):
            continue
        is_cjk = (not probe_is_non_zh) and (lg.lower() in ("chinese", "cantonese") or bool(re.search(r"[\u3400-\u9fff]", txt)))
        if is_cjk:
            txt = to_hk_traditional(txt)
        parts = [p.strip() for p in re.split(r"[。！？!?，、；;\n]+", txt) if p.strip()]
        for p in parts:
            if HALLUCINATION_RE.search(p) or ASR_STANDALONE_HALLUCINATION_RE.match(p) or is_foreign_script_asr_hallucination(p, iso_lang):
                continue
            if is_cjk and len(p) > 22:
                # Split long unpunctuated Cantonese-HK output into overlapping ~10-char phrase probes
                for k in range(0, len(p), 10):
                    sub = p[k : k + 12].strip()
                    if len(sub) >= 4:
                        out.append({"text": sub, "win": wi})
            else:
                out.append({"text": p, "win": wi})
    return out


def fast_probe_transcribe_for_rescue(
    audio_16k: np.ndarray,
    first_onset: float,
    device_mode: str,
    title_hint: str = "",
    probe_sec: float = 48.0,
    db_profile: Optional[np.ndarray] = None,
    step_sec: float = 0.1,
    lang_out: Optional[dict] = None,
) -> list[dict]:
    """Transcribe ~46s of active singing across TWO separated windows using adaptive Qwen3-ASR (+ Cantonese-HK)
    on CUDA (falling back to faster-whisper on low VRAM / CPU) so:
    1. Speech-trained Silero VAD NEVER drops falsetto/reverberant singing into empty fail-open probes.
    2. 40s Story MV spoken intros or concert MC openings NEVER monopolize the probe (samples 12% AND 55%!).
    3. Cantonese & singing-voice probes achieve ~10x lower CER than stock Whisper!
    """
    if len(audio_16k) < 16000 * 6:
        return []
    add_nvidia_dll_dirs()

    clip: Optional[np.ndarray] = None
    probe_windows: list[np.ndarray] = []
    if db_profile is not None and len(db_profile) > 0:
        comp_a, _ = build_silence_collapsed_audio(audio_16k, db_profile, step_sec, sr=16000)
        if len(comp_a) >= 16000 * 5:
            if len(comp_a) > 16000 * 65:
                w1_s = int(len(comp_a) * 0.12)
                w1 = comp_a[w1_s : min(len(comp_a), w1_s + int(22.0 * 16000))]
                w2_s = int(len(comp_a) * 0.55)
                w2 = comp_a[w2_s : min(len(comp_a), w2_s + int(24.0 * 16000))]
                probe_windows = [w1, w2]
                pad_sil = np.zeros(int(0.35 * 16000), dtype=np.float32)
                clip = np.concatenate([w1, pad_sil, w2])
            else:
                clip = comp_a[: int(probe_sec * 16000)]
                probe_windows = [clip]
    if clip is None:
        s0 = int(max(0.0, first_onset) * 16000)
        s1 = min(len(audio_16k), s0 + int(probe_sec * 16000))
        clip = audio_16k[s0:s1]
        probe_windows = [clip]
    if len(clip) < 16000 * 5:
        return []

    # Primary GPU probe: Qwen3-ASR (+ koelony Cantonese-HK auto-upgrade)
    q_probe = _qwen3_probe_windows(probe_windows, device_mode, title_hint=title_hint, lang_out=lang_out)
    if q_probe is not None and len(q_probe) > 0:
        return q_probe

    free_mb = query_free_vram_mb()
    use_cuda = (device_mode != "cpu") and (device_mode == "gpu" or free_mb >= WHISPER_MIN_VRAM_MB)

    def _run(dev: str):
        m = _load_faster_whisper_model(dev)
        try:
            segs, inf = m.transcribe(
                clip,
                beam_size=1 if dev == "cpu" else 2,
                word_timestamps=False,
                vad_filter=False,
                initial_prompt=None,
                condition_on_previous_text=False,
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
                compression_ratio_threshold=2.0,
                no_speech_threshold=0.65,
            )
            return list(segs), inf
        finally:
            _unload_whisper_model(m)

    try:
        segments, info = _run("cuda" if use_cuda else "cpu")
    except Exception:
        segments, info = _run("cpu")

    det_lang = (getattr(info, "language", "") or "").lower()
    det_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
    if isinstance(lang_out, dict):
        lang_out["lang"] = det_lang
        lang_out["prob"] = det_prob
    is_cjk = det_lang in ("zh", "yue")
    w1_cut_sec = (len(probe_windows[0]) / 16000.0) if len(probe_windows) >= 2 else 1e9
    out = []
    for seg in segments:
        txt = (seg.text or "").strip()
        if not txt or HALLUCINATION_RE.search(txt) or ASR_STANDALONE_HALLUCINATION_RE.match(txt) or is_foreign_script_asr_hallucination(txt, det_lang):
            continue
        wi = 0 if float(getattr(seg, "start", 0.0)) < w1_cut_sec else 1
        out.append({"text": to_hk_traditional(txt) if is_cjk else txt, "win": wi})
    return out


def _recover_unsubtitled_mv_encore_tail(
    yt_lines: list[dict],
    enc_pool: list[str],
    audio_16k: np.ndarray,
    db_profile: np.ndarray,
    step_sec: float,
    device_mode: str,
) -> list[dict]:
    """First-principles Story-MV Post-Drama Encore Recovery:
    When human YouTube CC covers the main song up to `yt_lines[-1].end` and >=12s of active vocal energy follows
    (e.g. after a 50s Story-MV acting scene), transcribes ONLY the uncovered tail slice `[tail_s .. end]` and
    accepts ONLY monotonically advancing phrases that match existing song lines in `enc_pool` (`>=2` anchors at
    `sim >= 0.42`, `>=8` chars — strictly rejecting spoken acting, wordless vocalizing, and channel outros!).
    """
    if not yt_lines or not enc_pool or len(audio_16k) < 16000 * 25:
        return []
    tail_s = float(yt_lines[-1]["end"]) + 1.5
    audio_dur = len(audio_16k) / 16000.0
    if audio_dur - tail_s < 8.0:
        return []
    s0 = max(0, int(tail_s * 16000))
    tail_pcm = audio_16k[s0:]
    di0 = max(0, int(tail_s / step_sec))
    tail_db = db_profile[di0:] if len(db_profile) > di0 else np.array([], dtype=np.float32)
    comp_tail, tail_tmap = (
        build_silence_collapsed_audio(tail_pcm, tail_db, step_sec, sr=16000)
        if len(tail_db) >= 10
        else (tail_pcm, [])
    )
    if len(comp_tail) < 16000 * 4:
        return []

    add_nvidia_dll_dirs()
    lyr_lang = detect_lyrics_language(enc_pool)
    has_cjk_p = any(re.search(r"[\u4e00-\u9fff]", x) for x in enc_pool)
    has_lat_p = any(re.search(r"[A-Za-z]{3,}", x) for x in enc_pool)
    w_lang = None if (has_cjk_p and has_lat_p) else ("yue" if lyr_lang == "yue" else _whisper_align_lang(lyr_lang))
    free_mb = query_free_vram_mb()
    use_cuda = (device_mode != "cpu") and (device_mode == "gpu" or free_mb >= WHISPER_MIN_VRAM_MB)

    def _run_tail(dev: str):
        m = _load_faster_whisper_model(dev)
        try:
            segs, _ = m.transcribe(
                comp_tail,
                language=w_lang,
                beam_size=1 if dev == "cpu" else 2,
                word_timestamps=True,
                vad_filter=False,
                condition_on_previous_text=False,
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
                compression_ratio_threshold=2.0,
                no_speech_threshold=0.65,
            )
            return list(segs)
        finally:
            _unload_whisper_model(m)

    try:
        raw_segs = _run_tail("cuda" if use_cuda else "cpu")
    except Exception:
        try:
            raw_segs = _run_tail("cpu")
        except Exception:
            return []

    is_cjk_l = lyr_lang in ("zh", "yue")
    asr_subs: list[dict] = []
    for seg in raw_segs:
        rt = (seg.text or "").strip()
        if not rt or HALLUCINATION_RE.search(rt) or is_foreign_script_asr_hallucination(rt, lyr_lang):
            continue
        sr_l = _map_comp_to_real(float(seg.start), tail_tmap, is_end=False) if tail_tmap else float(seg.start)
        er_l = _map_comp_to_real(float(seg.end), tail_tmap, is_end=True) if tail_tmap else float(seg.end)
        abs_s = tail_s + sr_l
        abs_e = max(abs_s + 0.10, tail_s + er_l)
        txt_t = to_hk_traditional(rt) if is_cjk_l else rt
        w_mapped = []
        for w in (getattr(seg, "words", None) or []):
            ws_l = _map_comp_to_real(float(w.start), tail_tmap, is_end=False) if tail_tmap else float(w.start)
            we_l = _map_comp_to_real(float(w.end), tail_tmap, is_end=True) if tail_tmap else float(w.end)
            w_mapped.append({"word": getattr(w, "word", "") or "", "start": tail_s + ws_l, "end": max(tail_s + ws_l, tail_s + we_l)})
        for sub in _split_long_asr_segment(abs_s, abs_e, txt_t, w_mapped, lyr_lang):
            st = (sub.get("text") or "").strip()
            if st and not HALLUCINATION_RE.search(st) and segment_has_vocal_energy(db_profile, step_sec, sub["start"], sub["end"]):
                asr_subs.append({"start": float(sub["start"]), "end": float(sub["end"]), "text": st})

    if len(asr_subs) < 2:
        return []

    u_pool = list(dict.fromkeys(enc_pool))
    matched_tail: list[dict] = []
    for sub in asr_subs:
        st = sub["text"]
        if len(_norm_lyrics_cmp(st)) < 2:
            continue
        best_m = None
        for off in u_pool:
            off_s = INLINE_SPEAKER_TAG_RE.sub("", off).strip() or off
            sim = _lyric_similarity(st, off_s)
            if sim >= 0.42 and (best_m is None or sim > best_m[0]):
                best_m = (sim, off)
        if best_m is not None:
            if matched_tail and _norm_lyrics_cmp(matched_tail[-1]["text"]) == _norm_lyrics_cmp(best_m[1]) and (sub["start"] - matched_tail[-1]["end"]) < 5.0:
                matched_tail[-1]["end"] = max(matched_tail[-1]["end"], sub["end"])
            else:
                matched_tail.append({"start": sub["start"], "end": sub["end"], "text": best_m[1], "sim": best_m[0]})

    if len(matched_tail) < 2:
        return []
    mono_runs = _select_monotonic_run_anchors(matched_tail, enc_pool)
    if not mono_runs:
        return []
    best_run = max(mono_runs, key=len)
    tot_chars = sum(len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x["text"]))) for x in best_run)
    if len(best_run) < 2 or tot_chars < 8:
        return []

    gap_thr = _adaptive_vocal_threshold_db(db_profile) if len(db_profile) > 0 else -38.0

    def _tail_gap_act(ts_a: float, te_b: float) -> tuple[float, float, float]:
        if len(db_profile) == 0 or te_b <= ts_a:
            return (0.0, ts_a, te_b)
        i0 = max(0, int(ts_a / step_sec))
        i1 = min(len(db_profile), int(te_b / step_sec))
        if i1 <= i0:
            return (0.0, ts_a, te_b)
        act_idx = np.flatnonzero(db_profile[i0:i1] > gap_thr)
        if len(act_idx) == 0:
            return (0.0, ts_a, te_b)
        return (
            float(len(act_idx)) * step_sec,
            (i0 + int(act_idx[0])) * step_sec,
            (i0 + int(act_idx[-1]) + 1) * step_sec,
        )

    out_enc: list[dict] = []
    run_w = [dict(x) for x in best_run]
    # Also recover up to 2 contiguous leading chorus lines immediately before best_run[0] inside the same active burst!
    f_idx = int(run_w[0].get("_idx", -1))
    if f_idx >= 1 and (float(run_w[0]["start"]) - tail_s) >= 1.5:
        for try_n in (2, 1):
            if f_idx < try_n:
                continue
            lead_ls = [enc_pool[f_idx - try_n + k] for k in range(try_n)]
            lead_w = [max(1.0, estimate_syllable_units(t)) for t in lead_ls]
            lead_syl = sum(lead_w)
            win_s_l = max(tail_s, float(run_w[0]["start"]) - min(12.0, try_n * 5.2))
            act_l, vf_l, _ = _contiguous_vocal_span(
                db_profile, step_sec, gap_thr, win_s_l, float(run_w[0]["start"]), direction="backward", max_silent_gap=2.5
            )
            sp_s = max(tail_s, vf_l)
            sp_e = float(run_w[0]["start"])
            if act_l >= max(0.9, 0.11 * lead_syl) and (sp_e - sp_s) >= max(1.0, 0.12 * lead_syl):
                acc_l = 0.0
                for lt_i, wt_i in zip(lead_ls, lead_w):
                    sm = round(sp_s + (sp_e - sp_s) * (acc_l / lead_syl), 2)
                    acc_l += wt_i
                    em = round(max(sm + 0.30, sp_s + (sp_e - sp_s) * (acc_l / lead_syl)), 2)
                    out_enc.append({"start": sm, "end": em, "text": lt_i, "words": []})
                break

    yt_rates = [
        (float(x["end"]) - float(x["start"])) / max(1.0, estimate_syllable_units(x.get("text", "")))
        for x in yt_lines
        if (float(x["end"]) - float(x["start"])) >= 0.4 and estimate_syllable_units(x.get("text", "")) >= 3.0
    ]
    encore_sec_per_syl = float(np.clip(float(np.median(yt_rates)), 0.12, 0.55)) if len(yt_rates) >= 4 else 0.0
    for k_r, cur_r in enumerate(run_w):
        cur_ln = {"start": round(float(cur_r["start"]), 2), "end": round(max(float(cur_r["start"]) + 0.4, float(cur_r["end"])), 2), "text": cur_r["text"], "words": []}
        out_enc.append(cur_ln)
        if k_r + 1 < len(run_w):
            nxt_r = run_w[k_r + 1]
            mid_rec, new_ce, new_ns = _recover_missing_lines_between_anchors(
                cur_r, nxt_r, enc_pool, int(cur_r["_idx"]), int(nxt_r["_idx"]), _tail_gap_act,
                song_sec_per_syl=encore_sec_per_syl,
            )
            if mid_rec:
                if new_ce is not None:
                    cur_ln["end"] = new_ce
                if new_ns is not None:
                    nxt_r["start"] = new_ns
                for mr in mid_rec:
                    out_enc.append({"start": mr["start"], "end": mr["end"], "text": mr["text"], "words": []})
    return out_enc


QWEN3_ASR_17B_MIN_VRAM_MB = 5600  # Qwen3-ASR-1.7B BF16 (~5.1 GB peak VRAM) + safe WDDM headroom
QWEN3_ASR_06B_MIN_VRAM_MB = 2150  # Qwen3-ASR-0.6B BF16 (~1.83 GB peak VRAM at bs=1) without WDDM spill
QWEN3_ASR_BASE_MODEL = "Qwen/Qwen3-ASR-1.7B"
QWEN3_ASR_CANTONESE_MODEL = "koelony/Qwen3-ASR-1.7B-Cantonese-HK"
QWEN3_ASR_BASE_MODEL_06B = "Qwen/Qwen3-ASR-0.6B"
QWEN3_ASR_CANTONESE_MODEL_06B = "koelony/Qwen3-ASR-0.6B-Cantonese-HK"
_HK_CANTONESE_EXTRA_RE = re.compile(r"[嘅唔係喺咗啲冇佢咁哋睇諗嗰乜嘢嚟㗎咩晒撚屌閪]")


def _split_audio_for_qwen3_asr(
    audio_16k: np.ndarray,
    db_profile: np.ndarray,
    step_sec: float,
    first_onset: float,
    max_sec: float = 28.0,
) -> list[tuple[float, float, np.ndarray]]:
    """Partition isolated vocals into <=28s pause-bounded chunks at silence troughs (skipping dead air)."""
    sr = 16000
    total_sec = len(audio_16k) / float(sr)
    if total_sec < 1.0 or len(db_profile) == 0:
        return []
    n_frames = len(db_profile)
    # Adaptive dynamic-range-aware floor (replaces rigid p85 - 22dB so quiet/whisper verses on ballads are preserved!)
    active_thresh = max(-52.0, _adaptive_vocal_threshold_db(db_profile, margin_db=-2.0))
    chunks: list[tuple[float, float, np.ndarray]] = []
    t = max(0.0, first_onset - 0.3)
    while t < total_sec - 0.4:
        f0 = max(0, int(t / step_sec))
        while f0 < n_frames and db_profile[f0] < active_thresh:
            f0 += 1
        if f0 >= n_frames:
            break
        start_sec = max(0.0, f0 * step_sec - 0.25)
        end_limit = min(total_sec, start_sec + max_sec)
        if end_limit >= total_sec - 0.5:
            end_sec = total_sec
        else:
            s_lo = max(f0 + 1, int((start_sec + 14.0) / step_sec))
            s_hi = min(n_frames - 1, int(end_limit / step_sec))
            if s_hi > s_lo:
                best_f = s_lo + int(np.argmin(db_profile[s_lo : s_hi + 1]))
                end_sec = best_f * step_sec
            else:
                end_sec = end_limit
        s_idx = int(round(start_sec * sr))
        e_idx = int(round(end_sec * sr))
        if e_idx - s_idx >= int(sr * 0.6):
            chunks.append((start_sec, end_sec, audio_16k[s_idx:e_idx]))
        # Never skip 0.4s after a short chunk; advance cleanly to end_sec (with guaranteed forward progress)
        t = max(end_sec, start_sec + 0.5)
    return chunks


def _join_aligned_tokens(words: list[dict]) -> str:
    """Join aligned word tokens cleanly: tight join for CJK, single space between Latin words."""
    out = []
    for w in words:
        tok = (w.get("word") or "").strip()
        if not tok:
            continue
        if not out:
            out.append(tok)
            continue
        prev = out[-1]
        prev_cjk = bool(re.search(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff]$", prev))
        cur_cjk = bool(re.match(r"^[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff]", tok))
        if prev_cjk and cur_cjk:
            out.append(tok)
        elif prev[-1] in "（([「『" or tok[0] in "，。！？、；：.,!?;:)）]」』":
            out.append(tok)
        else:
            out.append(" " + tok)
    return "".join(out).strip()


def _split_aligned_words_to_ktv_lines(
    words: list[dict],
    is_cjk: bool,
    first_onset: float,
    song_lang: str = "",
) -> list[dict]:
    """Split aligned per-word timestamps into singable KTV lines using natural vocal pauses and length caps."""
    if not words:
        return []
    max_units = 15 if is_cjk else 44
    soft_units = 9 if is_cjk else 24

    def _units(ws: list[dict]) -> int:
        if is_cjk:
            return sum(len(re.sub(r"[\s，。！？、；：.,!?;:]", "", w.get("word", ""))) for w in ws)
        return len(_join_aligned_tokens(ws))

    groups: list[list[dict]] = []
    cur: list[dict] = []
    for i, w in enumerate(words):
        if not cur:
            cur.append(w)
            continue
        gap = float(w["start"]) - float(cur[-1]["end"])
        cur_u = _units(cur)
        prev_punct = bool(re.search(r"[。！？!?，、；;]$", (cur[-1].get("word") or "").strip()))
        # Split on clear breath/musical pause or sentence punctuation
        if gap >= 0.65 and cur_u >= (3 if is_cjk else 8):
            groups.append(cur)
            cur = [w]
        elif gap >= 0.34 and cur_u >= (5 if is_cjk else 14):
            groups.append(cur)
            cur = [w]
        elif prev_punct and cur_u >= (4 if is_cjk else 12) and gap >= 0.08:
            groups.append(cur)
            cur = [w]
        elif cur_u >= soft_units and gap >= 0.18:
            groups.append(cur)
            cur = [w]
        else:
            cur.append(w)
    if cur:
        groups.append(cur)

    # Secondary pass: split any still-overlong unpunctuated group at its largest internal inter-word gap
    final_groups: list[list[dict]] = []
    stack = list(reversed(groups))
    while stack:
        g = stack.pop()
        if len(g) >= 6 and _units(g) > max_units:
            lo = max(2, int(len(g) * 0.30))
            hi = min(len(g) - 2, int(len(g) * 0.75))
            if hi > lo:
                best_k = max(range(lo, hi + 1), key=lambda k: float(g[k]["start"]) - float(g[k - 1]["end"]))
                stack.append(g[best_k:])
                stack.append(g[:best_k])
                continue
        final_groups.append(g)

    # Orphan-tail guard: never emit a dangling 1-2 CJK char line (e.g. '...再擁' / '抱')
    if is_cjk and len(final_groups) >= 2:
        merged_groups: list[list[dict]] = []
        for g in final_groups:
            if (
                merged_groups
                and _units(g) <= 2
                and _units(merged_groups[-1]) + _units(g) <= max_units + 2
                and (float(g[0]["start"]) - float(merged_groups[-1][-1]["end"])) <= 2.5
            ):
                merged_groups[-1] = merged_groups[-1] + g
            else:
                merged_groups.append(g)
        final_groups = merged_groups

    out_lines: list[dict] = []
    for g in final_groups:
        txt = _join_aligned_tokens(g)
        txt = re.sub(r"^[，。！？、；：,\.!?;:\s]+|[，、；：\s]+$", "", txt).strip()
        if not txt or HALLUCINATION_RE.search(txt) or ASR_STANDALONE_HALLUCINATION_RE.match(txt) or is_foreign_script_asr_hallucination(txt, song_lang):
            continue
        s_t = round(max(first_onset, float(g[0]["start"])), 2)
        e_t = round(max(s_t + 0.35, float(g[-1]["end"])), 2)
        clean_w = [
            {
                "start": round(max(s_t, float(w["start"])), 3),
                "end": round(max(s_t, min(e_t, float(w["end"]))), 3),
                "word": (w.get("word") or "").strip(),
            }
            for w in g
            if (w.get("word") or "").strip()
        ]
        out_lines.append({
            "start": s_t,
            "end": e_t,
            "text": txt,
            "words": clean_w or _even_words_for_line(txt, s_t, e_t),
        })
    return out_lines


_ZH_COVER_EXPLICIT_RE = re.compile(
    r"(中文版|粵語版|粤语版|廣東話版|广东话版|國語版|国语版|中文翻唱|中国语|中国語|中國語|中文填詞|中文填词|粵語翻唱|粤语翻唱|廣東話翻唱|广东话翻唱)",
    re.IGNORECASE,
)
_EN_COVER_EXPLICIT_RE = re.compile(
    r"(english\s*(?:ver\.?|version|cover|dub)|eng\.?\s*(?:ver\.?|cover)|英文版|英語翻唱|英语翻唱)",
    re.IGNORECASE,
)


def _infer_non_chinese_meta_lang(
    title_hint: str = "",
    desc_hint: str = "",
    sub_lang: str = "",
    meta_lang: str = "",
) -> str:
    """Return canonical Qwen3 language name ('Japanese' | 'Korean' | 'English') when metadata/script
    unambiguously identifies a non-Chinese track (and title does NOT declare a Chinese/English cover).
    Returns '' when ambiguous or Chinese/Cantonese.
    """
    is_zh_cover = bool(_ZH_COVER_EXPLICIT_RE.search(title_hint or ""))
    is_en_cover = bool(_EN_COVER_EXPLICIT_RE.search(title_hint or ""))
    if is_en_cover:
        return "English"
    for raw_l in (sub_lang, meta_lang):
        sl = (raw_l or "").strip().lower().split("-")[0].split("_")[0]
        if not sl:
            continue
        if sl in ("ja", "jpn", "japanese"):
            return "" if is_zh_cover else "Japanese"
        if sl in ("ko", "kor", "korean"):
            return "" if is_zh_cover else "Korean"
        if sl in ("en", "eng", "english") and not re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", title_hint or ""):
            return "English"
    if not is_zh_cover:
        t_txt = title_hint or ""
        if re.search(r"[\u3040-\u30ff]", t_txt):
            return "Japanese"
        if re.search(r"[\uac00-\ud7af]", t_txt):
            return "Korean"
        # Description script check requires meaningful ratio (>=8% and >=6 chars) AND must NOT contradict a
        # Hanzi-heavy Chinese title (prevents '編曲：タカハシ' in a Cantonese MV description from locking Japanese!)
        d_txt = re.sub(r"https?://\S+", "", (desc_hint or "")[:800])
        d_compact = re.sub(r"[\s\W_]+", "", d_txt)
        d_tot = max(1, len(d_compact))
        d_kana = len(re.findall(r"[\u3040-\u30ff]", d_compact))
        d_hangul = len(re.findall(r"[\uac00-\ud7af]", d_compact))
        t_hanzi = len(re.findall(r"[\u4e00-\u9fff]", t_txt))
        d_hanzi = len(re.findall(r"[\u4e00-\u9fff]", d_compact))
        if d_kana >= 6 and (d_kana / d_tot) >= 0.08 and not (t_hanzi >= 4 and d_hanzi > d_kana * 3):
            return "Japanese"
        if d_hangul >= 6 and (d_hangul / d_tot) >= 0.08 and not (t_hanzi >= 4 and d_hanzi > d_hangul * 3):
            return "Korean"
    return ""


def _is_verified_chinese_or_cantonese_song(
    audio_16k: Optional[np.ndarray],
    db_profile: Optional[np.ndarray],
    step_sec: float,
    first_onset: float,
    device_mode: str,
    detected_lang: str = "",
    title_hint: str = "",
    desc_hint: str = "",
    sub_lang: str = "",
    meta_lang: str = "",
) -> tuple[bool, str]:
    """STRICT FAIL-CLOSED gate for Chinese/Cantonese-only ASR models (FireRedASR2-AED & FireRed2 x koelony).

    NEVER fails open on empty/unknown detected_lang, NEVER runs on Japanese/Korean/English songs even if their
    YouTube title is in English (e.g. anime ending songs with Japanese description or Japanese vocals), and
    verifies actual sung audio via _detect_sung_audio_language before permitting Chinese-only decoding.
    """
    is_zh_cover = bool(_ZH_COVER_EXPLICIT_RE.search(title_hint or ""))
    # 1) Reject explicit non-Chinese ISO metadata codes
    for raw_l in (sub_lang, meta_lang):
        sl = (raw_l or "").strip().lower().split("-")[0].split("_")[0]
        if sl and sl not in ("zh", "yue", "cmn", "chinese", "cantonese") and not is_zh_cover:
            return False, f"meta_{sl}"

    # 2) Reject Japanese Kana / Korean Hangul in title or YouTube description (unless explicit Chinese cover)
    non_zh_meta = _infer_non_chinese_meta_lang(
        title_hint=title_hint, desc_hint=desc_hint, sub_lang=sub_lang, meta_lang=meta_lang
    )
    if non_zh_meta in ("Japanese", "Korean"):
        return False, f"script_{non_zh_meta.lower()}"

    # 3) Reject non-Chinese caller-supplied detected_lang
    dl = (detected_lang or "").strip().lower()
    if dl and dl not in ("yue", "zh", "cantonese", "chinese"):
        return False, f"caller_{dl}"

    # 4) Mandatory ground-truth acoustic language ID on actual vocals audio (fail-closed!)
    audio_lang = ""
    if audio_16k is not None and len(audio_16k) >= 16000 * 8:
        try:
            audio_lang, _prob = _detect_sung_audio_language(
                audio_16k, db_profile, step_sec, first_onset, device_mode, expected_lang="zh"
            )
            audio_lang = (audio_lang or "").strip().lower()
        except Exception:
            audio_lang = ""

    if audio_lang:
        if audio_lang in ("zh", "yue", "cantonese", "chinese"):
            eff = "yue" if (audio_lang in ("yue", "cantonese") or dl in ("yue", "cantonese")) else "zh"
            return True, eff
        return False, f"audio_{audio_lang}"

    # Audio ID unavailable/short: fail-closed unless positive Chinese language + Hanzi title proof!
    if dl in ("yue", "zh", "cantonese", "chinese") and re.search(r"[\u4e00-\u9fff]", title_hint or ""):
        return True, ("yue" if dl in ("yue", "cantonese") else "zh")
    return False, "unverified_lang"


def _transcribe_with_qwen3_asr(
    audio_16k: np.ndarray,
    device_mode: str,
    db_profile: np.ndarray,
    step_sec: float,
    first_onset: float,
    title_hint: str = "",
    pre_chunks: Optional[list[tuple[float, float, np.ndarray]]] = None,
    desc_hint: str = "",
    sub_lang: str = "",
    meta_lang: str = "",
    acoustic_lang_lock: str = "",
    progress_cb=None,
    device_cb=None,
) -> tuple[list[dict], str]:
    """SOTA Singing-Aware Free Transcription using adaptive VRAM-tiered Qwen3-ASR:
    - Tier 1 (>=5.6 GB free VRAM): Qwen3-ASR-1.7B + koelony/Qwen3-ASR-1.7B-Cantonese-HK
    - Tier 2 (2.15–5.6 GB free VRAM, e.g. GPU shared with local LLM/game): Qwen3-ASR-0.6B + koelony/Qwen3-ASR-0.6B-Cantonese-HK
    - Word-level alignment via Qwen3-ForcedAligner-0.6B (~1.4 GB VRAM).
    Releases all CUDA weights between stages; returns ([], "") to fall back to Whisper on <2.15 GB VRAM / CPU.
    """
    if device_mode == "cpu" or (pre_chunks is None and (audio_16k is None or len(audio_16k) < 16000 * 3)):
        return [], ""
    free_mb = query_free_vram_mb()
    if free_mb < QWEN3_ASR_06B_MIN_VRAM_MB:
        return [], ""
    # First-principles Pre-Decode Acoustic Language ID (runs BEFORE isolated Qwen3 subprocess):
    # Catches non-CJK / accented singing uploaded with translated Chinese/English titles (e.g. Russian Katyusha
    # with Chinese title, French/Spanish/Thai songs) so Qwen3 locks to the true sung language — or hands off
    # cleanly to 99-language Whisper when the sung language is outside Qwen3's supported set!
    resolved_acoustic_lock = (acoustic_lang_lock or "").strip()
    if (
        not resolved_acoustic_lock
        and not _IN_QWEN3_SUBPROC
        and audio_16k is not None
        and len(audio_16k) >= 16000 * 8
    ):
        _pre_meta = _infer_non_chinese_meta_lang(
            title_hint=title_hint, desc_hint=desc_hint, sub_lang=sub_lang, meta_lang=meta_lang
        )
        if not _pre_meta:
            try:
                _a_lang, _a_prob = _detect_sung_audio_language(
                    audio_16k, db_profile, step_sec, first_onset, device_mode, expected_lang=""
                )
                _a_iso = (_a_lang or "").strip().lower().split("-")[0].split("_")[0]
                if _a_iso and _a_iso not in ("zh", "yue", "cmn") and _a_prob >= 0.55:
                    if _a_iso in QWEN3_LANG_MAP:
                        if _a_iso != "en" or _a_prob >= 0.88:
                            resolved_acoustic_lock = QWEN3_LANG_MAP[_a_iso]
                            print(
                                f"[Lyrics] Acoustic language ID locked Qwen3-ASR to {resolved_acoustic_lock} "
                                f"({_a_iso}, prob={_a_prob:.2f}).",
                                file=sys.stderr,
                                flush=True,
                            )
                    elif _a_prob >= 0.65:
                        print(
                            f"[Lyrics] Acoustic language ID detected unsupported Qwen3 language '{_a_iso}' "
                            f"(prob={_a_prob:.2f}); routing directly to 99-language Whisper.",
                            file=sys.stderr,
                            flush=True,
                        )
                        return [], ""
            except Exception:
                pass

    if _should_isolate_qwen3():
        arrays: dict[str, np.ndarray] = {"db_profile": db_profile}
        if audio_16k is not None:
            arrays["audio_16k"] = audio_16k
        chunk_times: list[list[float]] = []
        if pre_chunks is not None:
            for ci, (cs, ce, cpcm) in enumerate(pre_chunks):
                chunk_times.append([float(cs), float(ce)])
                arrays[f"chunk_{ci}"] = cpcm
        iso_res = _run_qwen3_isolated_job(
            "transcribe",
            {
                "device_mode": device_mode,
                "step_sec": float(step_sec),
                "first_onset": float(first_onset),
                "title_hint": title_hint,
                "has_pre_chunks": pre_chunks is not None,
                "chunk_times": chunk_times,
                "desc_hint": desc_hint,
                "sub_lang": sub_lang,
                "meta_lang": meta_lang,
                "acoustic_lang_lock": resolved_acoustic_lock,
            },
            arrays,
            timeout_sec=360.0,
        )
        if iso_res:
            return iso_res.get("lines") or [], str(iso_res.get("eng") or "")
        return [], ""
    use_17b = free_mb >= QWEN3_ASR_17B_MIN_VRAM_MB
    base_repo = QWEN3_ASR_BASE_MODEL if use_17b else QWEN3_ASR_BASE_MODEL_06B
    hk_repo = QWEN3_ASR_CANTONESE_MODEL if use_17b else QWEN3_ASR_CANTONESE_MODEL_06B
    tier_tag = "1.7B" if use_17b else "0.6B"
    try:
        import torch
        if not torch.cuda.is_available():
            return [], ""
    except Exception:
        return [], ""

    chunks = pre_chunks if pre_chunks is not None else _split_audio_for_qwen3_asr(audio_16k, db_profile, step_sec, first_onset, max_sec=28.0)
    if not chunks:
        return [], ""

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    batch_audio = [(seg, 16000) for (_, _, seg) in chunks]

    def _load_asr(repo_id: str):
        bs = 8 if use_17b else (2 if free_mb >= 3200 else 1)
        return _load_qwen3_asr_model(repo_id, dtype, batch_size=bs, max_new_tokens=512)

    has_yue_title = bool(re.search(r"(粵語|粤语|廣東話|广东话|cantonese|cantopop)", title_hint or "", re.IGNORECASE))
    meta_non_zh = _infer_non_chinese_meta_lang(
        title_hint=title_hint, desc_hint=desc_hint, sub_lang=sub_lang, meta_lang=meta_lang
    )

    # Stage A (100% full-song majority-vote multilingual pass — NEVER gamble on 1 scout chunk or any() hijack!):
    # Transcribe all chunks with base multilingual Qwen3-ASR first, then:
    # 1) Apply majority-language consistency: if the song is predominantly Japanese/Korean/English (or metadata
    #    confirms Japanese/Korean and stray chunks flipped to Chinese/Cantonese on fast loanwords), re-decode
    #    ONLY those script-incompatible outlier chunks with the dominant language!
    # 2) Switch to Cantonese-HK (koelony) ONLY when Chinese/Cantonese is a strict majority AND non-Chinese
    #    metadata does not contradict it.
    chunk_texts: list[str] = []
    chunk_langs: list[str] = []
    is_cantonese = False
    used_cantonese_hk = False

    model = None
    try:
        model = _load_asr(base_repo)
        # When YouTube metadata/description unambiguously confirms Japanese or Korean (and NOT a Chinese/English cover),
        # lock the Qwen3 decoder directly to that language on Pass 1 so fast Katakana loanwords (e.g. world currencies
        # or anime lyrics) decode natively in Japanese/Korean instead of drifting into English/Chinese hallucinations!
        forced_pass1_lang = (
            resolved_acoustic_lock
            if resolved_acoustic_lock in QWEN3_LANG_MAP.values()
            else (meta_non_zh if meta_non_zh in ("Japanese", "Korean") else None)
        )
        res_base = model.transcribe(audio=batch_audio, language=forced_pass1_lang, return_time_stamps=False)
        for r in res_base:
            chunk_langs.append(forced_pass1_lang or str(getattr(r, "language", "") or "").strip())
            chunk_texts.append(str(getattr(r, "text", "") or "").strip())

        if forced_pass1_lang is None:
            # Majority-language consistency repair for script-incompatible outlier chunks
            non_empty_idx = [k for k, t in enumerate(chunk_texts) if len(re.sub(r"\s+", "", t)) >= 2]
            lang_counts: dict[str, int] = {}
            for k in non_empty_idx:
                lg = (chunk_langs[k] or "").strip()
                if lg:
                    lang_counts[lg] = lang_counts.get(lg, 0) + 1
            tot_ne = max(1, len(non_empty_idx))
            dom_lang = max(lang_counts, key=lambda k: lang_counts[k]) if lang_counts else ""
            dom_cnt = lang_counts.get(dom_lang, 0)

            non_zh_qwen = set(QWEN3_LANG_MAP.values()) - {"Chinese", "Cantonese"}
            if dom_lang in non_zh_qwen and (
                dom_cnt / float(tot_ne) >= 0.40
                or (dom_lang not in ("English",) and dom_cnt >= 2 and tot_ne <= 6)
            ):
                # For Japanese/Korean keep genuine English loanword chunks; for Russian/European/other non-CJK
                # languages re-decode ALL disagreeing chunks (eliminates English mondegreen drift on Russian songs!)
                allow_en = dom_lang in ("Japanese", "Korean")
                outlier_idx = [
                    k for k in range(len(batch_audio))
                    if (chunk_langs[k] or "").lower() not in (
                        (dom_lang.lower(), "english") if allow_en else (dom_lang.lower(),)
                    )
                ]
                if outlier_idx:
                    res_fix = model.transcribe(
                        audio=[batch_audio[k] for k in outlier_idx],
                        language=dom_lang,
                        return_time_stamps=False,
                    )
                    for k, r in zip(outlier_idx, res_fix):
                        fix_t = str(getattr(r, "text", "") or "").strip()
                        if fix_t:
                            chunk_texts[k] = fix_t
                            chunk_langs[k] = dom_lang
                    print(
                        f"[Lyrics] Qwen3-ASR majority-language consistency re-decoded {len(outlier_idx)}/{len(batch_audio)} "
                        f"outlier chunks as {dom_lang}.",
                        file=sys.stderr,
                        flush=True,
                    )
    except Exception as exc:
        print(f"[Lyrics] Qwen3-ASR-{tier_tag} skipped (fallback to Whisper): {exc}", file=sys.stderr, flush=True)
        return [], ""
    finally:
        _unload_whisper_model(model)
        model = None

    # Strict majority gate for Cantonese-HK specialization (NEVER trigger from 1 stray chunk on a JP/KR/EN song!)
    ne_langs = [(lg or "").lower() for lg, tx in zip(chunk_langs, chunk_texts) if len(re.sub(r"\s+", "", tx)) >= 2]
    tot_ne = max(1, len(ne_langs))
    yue_cnt = sum(1 for lg in ne_langs if lg == "cantonese")
    zh_cnt = sum(1 for lg in ne_langs if lg == "chinese")
    zh_yue_cnt = yue_cnt + zh_cnt
    other_max = max(
        sum(1 for lg in ne_langs if lg == "japanese"),
        sum(1 for lg in ne_langs if lg == "korean"),
        sum(1 for lg in ne_langs if lg == "english"),
    )
    joined_trad = to_hk_traditional(" ".join(chunk_texts))
    yue_markers = len(_HK_CANTONESE_EXTRA_RE.findall(joined_trad))
    kana_hangul_n = len(re.findall(r"[\u3040-\u30ff\uac00-\ud7af]", " ".join(chunk_texts)))
    is_zh_majority = (zh_yue_cnt / float(tot_ne) >= 0.50) and (zh_yue_cnt > other_max)
    if meta_non_zh not in ("Japanese", "Korean", "English") and is_zh_majority and kana_hangul_n < 6:
        is_cantonese = (
            yue_cnt >= max(1, int(round(zh_yue_cnt * 0.40)))
            or yue_markers >= 3
            or has_yue_title
        )

    if is_cantonese:
        hk_model = None
        try:
            hk_model = _load_asr(hk_repo)
            res_hk = hk_model.transcribe(audio=batch_audio, language="Cantonese", return_time_stamps=False)
            hk_texts = [str(getattr(r, "text", "") or "").strip() for r in res_hk]
            min_len = max(8, int(0.5 * sum(len(t) for t in chunk_texts)))
            if sum(len(t) for t in hk_texts) >= min_len:
                chunk_texts = hk_texts
                chunk_langs = ["Cantonese"] * len(chunks)
                used_cantonese_hk = True
        except Exception as exc:
            print(f"[Lyrics] Qwen3-ASR-{tier_tag}-Cantonese-HK skipped (keeping base Qwen3-ASR): {exc}", file=sys.stderr, flush=True)
        finally:
            if hk_model is not None:
                del hk_model
            _release_torch_vram()

    # Stage C: Word-level forced alignment with Qwen3-ForcedAligner-0.6B (~1.4 GB VRAM, ~1.5s)
    aligner = None
    all_lines: list[dict] = []
    try:
        aligner = _load_qwen3_forced_aligner_model(dtype)

        for (s_sec, e_sec, seg_pcm), raw_txt, raw_lang in zip(chunks, chunk_texts, chunk_langs):
            txt = (raw_txt or "").strip()
            lg_low = raw_lang.lower()
            lg_iso = {"chinese": "zh", "cantonese": "yue", "japanese": "ja", "korean": "ko", "english": "en", "russian": "ru", "thai": "th", "arabic": "ar", "hindi": "hi"}.get(lg_low, lg_low[:2])
            if (
                not txt
                or is_asr_repetition_loop(txt)
                or HALLUCINATION_RE.search(txt)
                or ASR_STANDALONE_HALLUCINATION_RE.match(txt)
                or is_foreign_script_asr_hallucination(txt, lg_iso)
            ):
                continue
            is_cjk = lg_low in ("chinese", "cantonese", "japanese", "korean") or bool(re.search(r"[\u4e00-\u9fff]", txt))
            if lg_low in ("chinese", "cantonese"):
                txt = to_hk_traditional(txt)
            q_lang = "Cantonese" if (is_cantonese or lg_low == "cantonese") else (
                raw_lang if raw_lang in QWEN3_LANG_MAP.values() else ("Chinese" if is_cjk else "English")
            )
            try:
                ares = aligner.align(audio=(seg_pcm, 16000), text=txt, language=q_lang)
                aitems = list(ares[0].items) if (ares and len(ares) > 0) else []
            except Exception:
                aitems = []

            if aitems:
                words_abs = []
                for it in aitems:
                    wt = (it.text or "").strip()
                    if not wt or is_foreign_script_asr_hallucination(wt, lg_iso):
                        continue
                    if lg_low in ("chinese", "cantonese"):
                        wt = to_hk_traditional(wt)
                    ws = round(max(first_onset, s_sec + float(it.start_time)), 3)
                    we = round(max(ws + 0.03, s_sec + float(it.end_time)), 3)
                    words_abs.append({"start": ws, "end": we, "word": wt})
                all_lines.extend(_split_aligned_words_to_ktv_lines(words_abs, is_cjk=is_cjk, first_onset=first_onset, song_lang=lg_iso))
            else:
                # Fallback even word distribution if aligner declined a short/noisy chunk
                s_cl = round(max(first_onset, s_sec), 2)
                e_cl = round(max(s_cl + 0.4, e_sec), 2)
                all_lines.append({
                    "start": s_cl,
                    "end": e_cl,
                    "text": txt,
                    "words": _even_words_for_line(txt, s_cl, e_cl),
                })
    except Exception as exc:
        print(f"[Lyrics] Qwen3-ASR alignment fallback skipped: {exc}", file=sys.stderr, flush=True)
        return [], ""
    finally:
        if aligner is not None:
            del aligner
        _release_torch_vram()

    if not all_lines:
        return [], ""
    audio_dur = (len(db_profile) * step_sec) if len(db_profile) > 0 else (len(audio_16k) / 16000.0)
    all_lines = refine_alignment_with_acoustics(all_lines, db_profile, step_sec, audio_dur, first_onset)
    eng_tag = "cuda:qwen3_cantonese_hk" if used_cantonese_hk else "cuda:qwen3_asr"
    print(f"[Lyrics] Free ASR transcribed {len(all_lines)} lines via {eng_tag}", flush=True)
    return all_lines, eng_tag


_VOCALIZING_FILLERS = {
    "i", "o", "oh", "ooh", "oooh", "ah", "aah", "aaah", "eh", "uh", "um", "hm", "hmm", "mm", "mmm",
    "yeah", "yea", "ya", "yah", "hey", "ha", "hah", "la", "na", "da", "woah", "whoa", "woo", "ay", "ayy",
}


def _is_genuine_lyric_span_text(txt: str, song_is_cjk: bool = False) -> bool:
    """First-principles lexical-entropy gate rejecting wordless vocalizing / ad-lib runs
    (e.g. 'I I I yeah I I I yeah', 'oh ah oh ah', 'la la la') from ever being spliced into
    official lyrics by the Post-CTC Arbiter.
    """
    raw = (txt or "").strip()
    if not raw:
        return False
    cjk_chars = re.findall(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]", raw)
    if len(cjk_chars) >= 6:
        uniq_cjk = len(set(cjk_chars))
        return uniq_cjk >= 6 and (uniq_cjk / len(cjk_chars)) >= 0.35
    words = re.findall(r"[a-zA-Z0-9']+", raw.lower())
    if not words:
        return False
    content_words = [w for w in words if w not in _VOCALIZING_FILLERS and len(w) >= 2]
    uniq_content = len(set(content_words))
    min_uniq = 6 if song_is_cjk else 4
    ttr = len(set(words)) / max(1, len(words))
    return uniq_content >= min_uniq and ttr >= 0.45


def _arbitrate_low_confidence_spans_with_qwen3_asr(
    lines: list[dict],
    audio_16k: np.ndarray,
    db_profile: np.ndarray,
    step_sec: float,
    device_mode: str,
    first_onset: float,
    title_hint: str = "",
    allow_local_patch: bool = True,
) -> tuple[list[dict], bool, int]:
    """First-Principles Post-CTC Acoustic-Text Arbiter:
    Zero cost (0ms, 0 VRAM) on healthy official songs. Fires ONLY when CTC phoneme confidence collapses on:
      (a) >=50% of the song (median < 0.10) -> samples collapsed audio with Qwen3-ASR; if similarity < 0.22,
          rejects the wrong official lyrics (`global_rejected=True`) so caller runs full Qwen3-ASR!
      (b) Contiguous local collapsed spans (>=3 lines, >=6.0s, `_ctc_conf < 0.08` while song median >= 0.14)
          -> transcribes ONLY that collapsed span with Qwen3-ASR (+ Cantonese-HK); if similarity < 0.22
          (proving singer changed lyrics / live rewrite / unindexed medley segment), splices aligned Qwen3-ASR
          lines into that span while preserving 100% spelling-exact official lyrics everywhere else!
    Returns `(lines, global_rejected, patched_span_count)`.
    """
    if device_mode == "cpu" or not lines or audio_16k is None or len(audio_16k) < 16000 * 10:
        return lines, False, 0
    scored = [(i, float(ln["_ctc_conf"])) for i, ln in enumerate(lines) if "_ctc_conf" in ln]
    if len(scored) < 6:
        return lines, False, 0

    vals = [s for _, s in scored]
    med_sc = float(np.median(vals))
    low_global_cnt = sum(1 for s in vals if s < 0.09)
    is_global_collapse = (med_sc < 0.10) and (low_global_cnt >= int(0.50 * len(vals)))

    # Detect contiguous local collapsed runs (>=3 lines, >=6.0s) in otherwise healthy songs
    # using a signal-derived threshold relative to the song's own median CTC confidence!
    # Structural invariant: when CTC ran on the song (`len(scored) >= 6`), a line MISSING `_ctc_conf`
    # means CTC alignment FAILED completely on that block -> score = 0.0 (NOT 1.0!).
    local_spans: list[tuple[int, int]] = []
    if allow_local_patch and not is_global_collapse and med_sc >= 0.14:
        local_thr = min(0.14, max(0.06, 0.42 * med_sc))
        bridge_thr = min(0.16, max(0.08, 0.48 * med_sc))
        n_ln = len(lines)
        sc_arr = [float(ln["_ctc_conf"]) if "_ctc_conf" in ln else 0.0 for ln in lines]
        is_low = [sc < local_thr for sc in sc_arr]
        # Bridge isolated single borderline lines (< bridge_thr) flanked by collapsed lines
        for i in range(1, n_ln - 1):
            if not is_low[i] and sc_arr[i] < bridge_thr and is_low[i - 1] and is_low[i + 1]:
                is_low[i] = True
        run_s = -1
        for i, low_i in enumerate(is_low):
            if low_i:
                if run_s < 0:
                    run_s = i
            else:
                if run_s >= 0:
                    if (i - run_s) >= 3 and (float(lines[i - 1]["end"]) - float(lines[run_s]["start"])) >= 6.0:
                        local_spans.append((run_s, i - 1))
                    run_s = -1
        if run_s >= 0 and (n_ln - run_s) >= 3 and (float(lines[-1]["end"]) - float(lines[run_s]["start"])) >= 6.0:
            local_spans.append((run_s, n_ln - 1))

    if not is_global_collapse and not local_spans:
        return lines, False, 0

    free_mb = query_free_vram_mb()
    if free_mb < QWEN3_ASR_06B_MIN_VRAM_MB:
        return lines, False, 0

    audio_dur = len(audio_16k) / 16000.0

    # Case A: Global mismatch verification (2 bounded collapsed slices)
    if is_global_collapse:
        pick_idxs = [int(len(lines) * 0.20), int(len(lines) * 0.60)]
        clips: list[np.ndarray] = []
        clip_bounds: list[tuple[float, float]] = []
        ref_blobs: list[str] = []
        for pi in pick_idxs:
            lo = max(0, pi - 2)
            hi = min(len(lines) - 1, pi + 4)
            s_t = max(0.0, float(lines[lo]["start"]) - 0.3)
            e_t = min(audio_dur, float(lines[hi]["end"]) + 0.3, s_t + 24.0)
            if e_t - s_t >= 4.0:
                clips.append(audio_16k[int(s_t * 16000) : int(e_t * 16000)])
                clip_bounds.append((s_t, e_t))
                ref_blobs.append(" ".join((lines[k].get("text") or "") for k in range(lo, hi + 1)))
        if not clips:
            return lines, False, 0
        probe_lang_a: dict = {}
        prev_iso = getattr(_QWEN3_ISOLATE_TLS, "force", False)
        _QWEN3_ISOLATE_TLS.force = True
        try:
            probe_out = _qwen3_probe_windows(clips, device_mode, title_hint=title_hint, lang_out=probe_lang_a)
        finally:
            _QWEN3_ISOLATE_TLS.force = prev_iso
        if not probe_out:
            return lines, False, 0
        asr_text = " ".join(p.get("text", "") for p in probe_out)
        ref_text = " ".join(ref_blobs)
        sim = _lyric_similarity(asr_text, ref_text)
        if sim < 0.22 and len(_norm_lyrics_cmp(asr_text)) >= 12:
            # Symmetric Acoustic-Evidence Gate (P0-7): NEVER discard 100% official lyrics (e.g. Taiwanese Hokkien,
            # distorted metal/rock, heavy vocoder) just because BOTH CTC and Qwen3-ASR failed to understand them!
            # Require the Qwen3-ASR replacement itself to prove materially stronger CTC acoustic match!
            asr_by_win: dict[int, list[str]] = {}
            for p in probe_out:
                asr_by_win.setdefault(int(p.get("win", 0)), []).append(str(p.get("text") or ""))
            eval_specs = [
                (cb[0], cb[1], " ".join(asr_by_win.get(wi, [])))
                for wi, cb in enumerate(clip_bounds)
                if asr_by_win.get(wi)
            ]
            asr_ctc = _score_text_with_mms_ctc(
                audio_16k, eval_specs, device_mode=device_mode, lang_hint=str(probe_lang_a.get("lang") or "")
            )
            if asr_ctc is not None and asr_ctc < max(0.16, med_sc + 0.10):
                print(
                    f"[Lyrics] Post-CTC Arbiter KEPT official lyrics (symmetric evidence guard: "
                    f"old_ctc={med_sc:.3f}, asr_ctc={asr_ctc:.3f}, asr_sim={sim:.3f} -> dialect/FX/screamo protected).",
                    file=sys.stderr,
                    flush=True,
                )
                return lines, False, 0
            print(
                f"[Lyrics] Post-CTC Qwen3-ASR Arbiter REJECTED mismatched official lyrics "
                f"(median_ctc={med_sc:.3f}, asr_ctc={asr_ctc}, asr_sim={sim:.3f}); routing to full Qwen3-ASR.",
                file=sys.stderr,
                flush=True,
            )
            return lines, True, 0
        return lines, False, 0

    # Case B: Local span hybrid patching (up to 3 collapsed spans, cleanly chunked <= 28s up to 90s each!)
    # Single-load batching: ALL chunks across ALL collapsed spans run in ONE Qwen3-ASR load,
    # and every accepted splice is re-aligned at 20ms CTC precision so it inherits true word timestamps & _ctc_conf!
    song_all_txt = " ".join((ln.get("text") or "") for ln in lines)
    song_cjk_cnt = len(re.findall(r"[\u3400-\u9fff\u3040-\u30ff]", song_all_txt))
    song_lat_cnt = len(re.findall(r"[A-Za-z]", song_all_txt))
    song_is_cjk = song_cjk_cnt >= 20 and song_cjk_cnt >= song_lat_cnt

    valid_specs: list[tuple[int, int, float, float, list[tuple[float, float, np.ndarray]]]] = []
    for a, b in local_spans[:3]:
        sp_s = max(0.0, float(lines[a]["start"]) - 0.25)
        sp_e = min(audio_dur, float(lines[b]["end"]) + 0.25)
        if b + 1 < len(lines):
            nxt_s = float(lines[b + 1]["start"]) - 0.10
            if nxt_s > sp_e + 1.5 and (nxt_s - sp_s) <= 90.0 and segment_has_vocal_energy(db_profile, step_sec, sp_e, nxt_s):
                sp_e = min(audio_dur, nxt_s)
        if sp_e - sp_s < 5.0 or sp_e - sp_s > 90.0:
            continue
        if not segment_has_vocal_energy(db_profile, step_sec, sp_s, sp_e):
            continue
        span_pcm = audio_16k[int(sp_s * 16000) : int(sp_e * 16000)]
        if (sp_e - sp_s) <= 28.0:
            sub_chunks = [(sp_s, sp_e, span_pcm)]
        else:
            d0_s = max(0, int(sp_s / step_sec))
            d1_s = min(len(db_profile), max(d0_s + 1, int(sp_e / step_sec)))
            rel_chunks = _split_audio_for_qwen3_asr(span_pcm, db_profile[d0_s:d1_s], step_sec, 0.0, max_sec=28.0)
            if rel_chunks:
                sub_chunks = [(sp_s + cs, sp_s + ce, cpcm) for (cs, ce, cpcm) in rel_chunks]
            else:
                # Uniform 25s sub-chunk fallback if db_profile slice was too short
                sub_chunks = []
                cur_t = sp_s
                while cur_t < sp_e - 0.5:
                    nxt_t = min(sp_e, cur_t + 25.0)
                    sub_chunks.append((cur_t, nxt_t, audio_16k[int(cur_t * 16000) : int(nxt_t * 16000)]))
                    cur_t = nxt_t
        if sub_chunks:
            valid_specs.append((a, b, sp_s, sp_e, sub_chunks))

    if not valid_specs:
        return lines, False, 0

    span_cand_map: dict[int, tuple[list[dict], bool]] = {}
    prev_iso = getattr(_QWEN3_ISOLATE_TLS, "force", False)
    _QWEN3_ISOLATE_TLS.force = True
    try:
        all_pre_chunks = [ck for (_, _, _, _, cks) in valid_specs for ck in cks]
        if len(all_pre_chunks) >= 2:
            all_batched, _ = _transcribe_with_qwen3_asr(
                audio_16k, device_mode, db_profile, step_sec, first_onset=first_onset,
                title_hint=title_hint, pre_chunks=all_pre_chunks,
            )
            for idx_s, (_, _, sp_s, sp_e, _) in enumerate(valid_specs):
                bucket = [
                    cl for cl in all_batched
                    if float(cl["start"]) >= sp_s - 0.5 and float(cl["start"]) <= sp_e + 0.5
                ]
                span_cand_map[idx_s] = (bucket, True)
        else:
            _, _, sp_s0, sp_e0, cks0 = valid_specs[0]
            pcm0 = cks0[0][2]
            slice_db0 = db_profile[int(sp_s0 / step_sec) : max(int(sp_s0 / step_sec) + 1, int(sp_e0 / step_sec))]
            c0, _ = _transcribe_with_qwen3_asr(
                pcm0, device_mode, slice_db0, step_sec, first_onset=0.0, title_hint=title_hint
            )
            span_cand_map[0] = (c0, False)
    finally:
        _QWEN3_ISOLATE_TLS.force = prev_iso

    patched_spans = 0
    replacements: list[tuple[int, int, list[dict]]] = []
    for idx_s, (a, b, sp_s, sp_e, _) in enumerate(valid_specs):
        cand_lines, is_abs_ts = span_cand_map.get(idx_s, ([], False))
        if not cand_lines:
            continue
        asr_span_txt = " ".join(x.get("text", "") for x in cand_lines)
        off_span_txt = " ".join((lines[k].get("text") or "") for k in range(a, b + 1))
        sim = _lyric_similarity(asr_span_txt, off_span_txt)
        if sim >= 0.22:
            # Official lyrics actually match (singer just sang softly/belted) -> keep 100% spelling-exact text!
            continue
        if not _is_genuine_lyric_span_text(asr_span_txt, song_is_cjk=song_is_cjk):
            # Wordless vocalizing / ad-lib humming (e.g. 'I I I yeah I I I'): NEVER splice into lyrics!
            # Only trim a trailing phantom outro when CTC completely collapsed (mean < 0.05) AND sim < 0.10
            # (protects belted high-note final choruses whose CTC sits at 0.06..0.12 while still trimming true phantom outros!).
            old_tail_ctc = float(np.mean([float(lines[k].get("_ctc_conf") or 0.0) for k in range(a, b + 1)]))
            if b == len(lines) - 1 and a >= int(0.75 * len(lines)) and sim < 0.10 and old_tail_ctc < 0.05:
                replacements.append((a, b, []))
                patched_spans += 1
                print(
                    f"[Lyrics] Post-CTC Qwen3-ASR Arbiter trimmed trailing vocalizing-outro phantom span "
                    f"[{sp_s:.1f}s-{sp_e:.1f}s] (lines {a}..{b}, old_ctc={old_tail_ctc:.3f}, asr_sim={sim:.3f}).",
                    file=sys.stderr,
                    flush=True,
                )
            continue
        # Symmetric CTC-Gain Evidence Gate for Case B local patching (P0-7):
        # Only splice ASR over official text when ASR proves genuinely stronger acoustic phoneme match!
        old_span_ctc = float(np.mean([float(lines[k].get("_ctc_conf") or 0.0) for k in range(a, b + 1)]))
        asr_span_lang = detect_lyrics_language([asr_span_txt])
        asr_span_ctc = _score_text_with_mms_ctc(
            audio_16k, [(sp_s, sp_e, asr_span_txt)], device_mode=device_mode, lang_hint=asr_span_lang
        )
        if asr_span_ctc is not None and asr_span_ctc < max(0.18, old_span_ctc + 0.10):
            print(
                f"[Lyrics] Post-CTC Arbiter KEPT official local span [{sp_s:.1f}s-{sp_e:.1f}s] "
                f"(old_ctc={old_span_ctc:.3f}, asr_ctc={asr_span_ctc:.3f}, asr_sim={sim:.3f}).",
                file=sys.stderr,
                flush=True,
            )
            continue
        # Shift slice-local timestamps back to song absolute timeline cleanly clamped inside [sp_s, sp_e]
        base_off = 0.0 if is_abs_ts else sp_s
        shifted: list[dict] = []
        for cl in cand_lines:
            ns = round(max(sp_s, min(sp_e - 0.35, base_off + float(cl["start"]))), 2)
            ne = round(max(ns + 0.35, min(sp_e, base_off + float(cl["end"]))), 2)
            sw = [
                {
                    "start": round(max(ns, min(ne, base_off + float(w["start"]))), 3),
                    "end": round(max(ns, min(ne, base_off + float(w["end"]))), 3),
                    "word": w["word"],
                }
                for w in (cl.get("words") or [])
            ]
            shifted.append({
                "start": ns,
                "end": ne,
                "text": cl["text"],
                "words": sw or _even_words_for_line(cl["text"], ns, ne),
                "_ctc_conf": round(float(asr_span_ctc or 0.0), 4),
            })
        if shifted:
            # 20ms MMS_FA CTC re-alignment on the spliced span so spliced lines inherit true 20ms word precision
            # AND genuine per-line `_ctc_conf` (instead of 80ms ForcedAligner words with 0.0 confidence!).
            if len(shifted) >= 2:
                try:
                    ctc_sp, ctc_sp_ok = refine_lines_with_ctc(
                        shifted, audio_16k, db_profile, step_sec, device_mode, sp_s,
                        detected_lang=asr_span_lang, title_hint=title_hint,
                    )
                    if ctc_sp_ok and len(ctc_sp) == len(shifted):
                        shifted = [
                            {
                                **cl_c,
                                "start": round(max(sp_s, min(sp_e - 0.25, float(cl_c["start"]))), 2),
                                "end": round(max(sp_s + 0.25, min(sp_e, float(cl_c["end"]))), 2),
                            }
                            for cl_c in ctc_sp
                        ]
                except Exception:
                    pass
            replacements.append((a, b, shifted))
            patched_spans += 1
            print(
                f"[Lyrics] Post-CTC Qwen3-ASR Arbiter patched local span [{sp_s:.1f}s-{sp_e:.1f}s] "
                f"(lines {a}..{b}, asr_sim={sim:.3f} -> {len(shifted)} real-voice 20ms CTC lines).",
                file=sys.stderr,
                flush=True,
            )

    if not replacements:
        return lines, False, 0

    merged: list[dict] = []
    cur_i = 0
    for a, b, rep in replacements:
        merged.extend(lines[cur_i:a])
        merged.extend(rep)
        cur_i = b + 1
    merged.extend(lines[cur_i:])
    merged = _enforce_strict_monotonic_bounds(merged, first_onset, audio_dur)
    return merged, False, patched_spans


FIRERED2_AED_REPO = "FireRedTeam/FireRedASR2-AED"
FIRERED2_AED_MIN_VRAM_MB = 2600  # FireRedASR2-AED BF16 (~2.3 GB peak VRAM) + safe WDDM headroom


def _align_asr_chunks_with_qwen3_aligner(
    chunks: list[tuple[float, float, np.ndarray]],
    chunk_texts: list[str],
    chunk_langs: list[str],
    first_onset: float,
    dtype,
) -> list[dict]:
    """Align per-chunk ASR transcripts to word-level timestamps using Qwen3-ForcedAligner-0.6B
    and split cleanly into singable KTV lines (reused by FireRedASR2-AED & Qwen3-ASR).
    """
    aligner = None
    all_lines: list[dict] = []
    try:
        aligner = _load_qwen3_forced_aligner_model(dtype)

        for (s_sec, e_sec, seg_pcm), raw_txt, raw_lang in zip(chunks, chunk_texts, chunk_langs):
            txt = (raw_txt or "").strip()
            lg_low = raw_lang.lower()
            lg_iso = {"chinese": "zh", "cantonese": "yue", "japanese": "ja", "korean": "ko", "english": "en", "russian": "ru", "thai": "th", "arabic": "ar", "hindi": "hi"}.get(lg_low, lg_low[:2])
            if (
                not txt
                or is_asr_repetition_loop(txt)
                or HALLUCINATION_RE.search(txt)
                or ASR_STANDALONE_HALLUCINATION_RE.match(txt)
                or is_foreign_script_asr_hallucination(txt, lg_iso)
            ):
                continue
            is_cjk = lg_low in ("chinese", "cantonese", "japanese", "korean") or bool(re.search(r"[\u4e00-\u9fff]", txt))
            if lg_low in ("chinese", "cantonese"):
                txt = to_hk_traditional(txt)
            q_lang = (
                "Cantonese" if lg_low == "cantonese"
                else ("Chinese" if lg_low == "chinese"
                else ("Japanese" if lg_low == "japanese"
                else ("Korean" if lg_low == "korean"
                else ("English" if lg_low == "english" else "Chinese"))))
            )
            try:
                aln = aligner.align(audio=(seg_pcm, 16000), text=txt, language=q_lang)
                items = aln[0] if aln else []
                chunk_words = []
                for it in items:
                    w_txt = str(getattr(it, "text", "") or "").strip()
                    if not w_txt:
                        continue
                    ws_t = s_sec + float(getattr(it, "start_time", 0.0) or 0.0)
                    we_t = s_sec + float(getattr(it, "end_time", 0.0) or 0.0)
                    chunk_words.append({"start": ws_t, "end": max(ws_t + 0.03, we_t), "word": w_txt})
                if chunk_words:
                    all_lines.extend(_split_aligned_words_to_ktv_lines(chunk_words, is_cjk, first_onset, song_lang=lg_iso))
                    continue
            except Exception:
                pass
            # Fallback within chunk if ForcedAligner skips a line
            all_lines.extend(_split_long_asr_segment(s_sec, e_sec, txt, [], "yue" if lg_low == "cantonese" else ("zh" if is_cjk else "en")))
    except Exception as exc:
        print(f"[Lyrics] Qwen3-ForcedAligner fallback skipped: {exc}", file=sys.stderr, flush=True)
        for (s_sec, e_sec, _), raw_txt, raw_lang in zip(chunks, chunk_texts, chunk_langs):
            lg_low = raw_lang.lower()
            lg_iso = {"chinese": "zh", "cantonese": "yue", "japanese": "ja", "korean": "ko", "english": "en", "russian": "ru", "thai": "th", "arabic": "ar", "hindi": "hi"}.get(lg_low, lg_low[:2])
            txt = to_hk_traditional(raw_txt.strip()) if lg_low in ("chinese", "cantonese") else raw_txt.strip()
            if (
                txt
                and not is_asr_repetition_loop(txt)
                and not HALLUCINATION_RE.search(txt)
                and not ASR_STANDALONE_HALLUCINATION_RE.match(txt)
                and not is_foreign_script_asr_hallucination(txt, lg_iso)
            ):
                all_lines.extend(_split_long_asr_segment(s_sec, e_sec, txt, [], "yue" if lg_low == "cantonese" else ("zh" if lg_low == "chinese" else (lg_iso or "en"))))
    finally:
        if aligner is not None:
            del aligner
        _release_torch_vram()
    return all_lines


def _transcribe_with_fireredasr2_aed(
    audio_16k: np.ndarray,
    device_mode: str,
    db_profile: np.ndarray,
    step_sec: float,
    first_onset: float,
    detected_lang: str = "yue",
    title_hint: str = "",
    desc_hint: str = "",
    sub_lang: str = "",
    meta_lang: str = "",
    acoustic_lang_lock: str = "",
    progress_cb=None,
    device_cb=None,
) -> tuple[list[dict], str]:
    """Data-proven SOTA local Cantonese/Mandarin singing transcriber (FireRedTeam/FireRedASR2-AED).

    Empirically achieved 7.62% Macro CER across 10 diverse Cantopop genres (vs koelony 9.51% / base Qwen3 12.69%)
    while using only ~2.3 GB VRAM in BF16. Strictly fail-closed to verified Chinese/Cantonese songs only!
    """
    if device_mode == "cpu" or audio_16k is None or len(audio_16k) < 16000 * 3:
        return [], ""
    if _IN_QWEN3_SUBPROC and (detected_lang or "").strip().lower() in ("zh", "yue", "chinese", "cantonese"):
        eff_zh_lang = "yue" if (detected_lang or "").strip().lower() in ("yue", "cantonese") else "zh"
    else:
        ok_zh, eff_zh_lang = _is_verified_chinese_or_cantonese_song(
            audio_16k, db_profile, step_sec, first_onset, device_mode,
            detected_lang=detected_lang, title_hint=title_hint,
            desc_hint=desc_hint, sub_lang=sub_lang, meta_lang=meta_lang,
        )
        if not ok_zh:
            return [], ""
    detected_lang = eff_zh_lang
    free_mb = query_free_vram_mb()
    if free_mb < FIRERED2_AED_MIN_VRAM_MB:
        return [], ""
    if _should_isolate_qwen3():
        iso_res = _run_qwen3_isolated_job(
            "firered2",
            {
                "device_mode": device_mode,
                "step_sec": float(step_sec),
                "first_onset": float(first_onset),
                "detected_lang": detected_lang,
                "title_hint": title_hint,
                "desc_hint": desc_hint,
                "sub_lang": sub_lang,
                "meta_lang": meta_lang,
            },
            {"audio_16k": audio_16k, "db_profile": db_profile},
            timeout_sec=360.0,
        )
        if iso_res:
            return iso_res.get("lines") or [], str(iso_res.get("eng") or "")
        return [], ""

    try:
        import torch
        if not torch.cuda.is_available():
            return [], ""
        from huggingface_hub import snapshot_download
        from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config
    except Exception:
        return [], ""

    chunks = _split_audio_for_qwen3_asr(audio_16k, db_profile, step_sec, first_onset, max_sec=28.0)
    if not chunks:
        return [], ""

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    fr_model = None
    chunk_texts: list[str] = []
    try:
        try:
            model_dir = snapshot_download(FIRERED2_AED_REPO, local_files_only=True)
        except Exception:
            model_dir = snapshot_download(FIRERED2_AED_REPO)
        cfg = FireRedAsr2Config(use_gpu=True, use_half=True, beam_size=3, return_timestamp=False)
        fr_model = FireRedAsr2.from_pretrained("aed", model_dir, cfg)
        # Pass in-memory (16000, int16_pcm) tuples directly — zero temp WAV disk overhead!
        batch_size = 4 if free_mb >= 4500 else 2
        for bi in range(0, len(chunks), batch_size):
            sub = chunks[bi : bi + batch_size]
            uttids = [f"c{bi + k}" for k in range(len(sub))]
            wav_datas = [(16000, (np.clip(seg, -1.0, 1.0) * 32767.0).astype(np.int16)) for (_, _, seg) in sub]
            res = fr_model.transcribe(uttids, wav_datas)
            for r in res:
                chunk_texts.append(str(r.get("text") or "").strip())
    except Exception as exc:
        print(f"[Lyrics] FireRedASR2-AED skipped (fallback to Qwen3-ASR): {exc}", file=sys.stderr, flush=True)
        return [], ""
    finally:
        if fr_model is not None:
            del fr_model
        _release_torch_vram()

    joined_raw = " ".join(chunk_texts)
    if len(re.sub(r"\s+", "", joined_raw)) < 8:
        return [], ""

    # Align chunks cleanly to word timestamps with Qwen3-ForcedAligner-0.6B
    lang_tag = "Cantonese" if detected_lang.lower() in ("yue", "cantonese") else "Chinese"
    chunk_langs = [lang_tag] * len(chunks)
    all_lines = _align_asr_chunks_with_qwen3_aligner(chunks, chunk_texts, chunk_langs, first_onset, dtype)
    if not all_lines:
        return [], ""
    print(
        f"[Lyrics] FireRedASR2-AED transcribed {len(all_lines)} lines ({len(chunks)} chunks, lang={lang_tag}).",
        file=sys.stderr,
        flush=True,
    )
    return all_lines, "cuda:firered2_aed"


def _format_free_asr_source(used_dev: str, s2_eng: str) -> str:
    """Canonical source tag for free-transcribed lyrics across all 4 engines (Gemini / FireRed2 / Qwen3 / Whisper)."""
    if used_dev == "cloud:gemini_free":
        return "gemini_flash_ctc_ai" if s2_eng == "ctc" else "gemini_flash_ai"
    if used_dev == "cuda:firered2_aed":
        return "firered2_ctc_ai" if s2_eng == "ctc" else "firered2_ai"
    if used_dev == "cuda:qwen3_cantonese_hk":
        return "qwen3_cantonese_hk_ctc_ai" if s2_eng == "ctc" else "qwen3_cantonese_hk_ai"
    if used_dev == "cuda:qwen3_asr":
        return "qwen3_asr_ctc_ai" if s2_eng == "ctc" else "qwen3_asr_ai"
    return "whisper_ctc_ai" if s2_eng == "ctc" else ("whisper_qwen3_ai" if s2_eng == "qwen3" else "whisper_ai")


def fallback_free_transcribe(
    vocals_path: Path,
    device_mode: str,
    db_profile: np.ndarray,
    step_sec: float,
    first_onset: float,
    title_hint: str = "",
    audio_16k: Optional[np.ndarray] = None,
    detected_lang: str = "",
    desc_hint: str = "",
    sub_lang: str = "",
    meta_lang: str = "",
    acoustic_lang_lock: str = "",
    progress_cb=None,
    device_cb=None,
) -> tuple[list[dict], str]:
    """Tiered free transcription used ONLY when NO official or description lyrics exist:
    1. Optional Zero-Cost Free-Tier Gemini 2.5 Flash (ONLY if billing-disabled GEMINI_API_KEY configured & circuit OK),
       aligned onto vocals with Stage-1 + 20ms CTC. Auto-falls back silently on 429/403/18+ refusal/timeout!
    2. Local GPU Champion for Cantonese/Mandarin singing: FireRedASR2-AED (7.62% Macro CER, ~2.3 GB VRAM),
       with automatic HK explicit-slang handoff to koelony/Qwen3-ASR-1.7B-Cantonese-HK.
    3. Local GPU Multilingual Engine: Qwen3-ASR-1.7B (+ koelony Cantonese-HK, 9.51% Macro CER, 52 languages).
    4. CPU / Low-VRAM fallback: faster-whisper.
    """
    add_nvidia_dll_dirs()

    # Step 0: Optional Free-Tier Gemini 2.5 Flash (0 MB local VRAM, 100% fail-open to local GPU!)
    if os.environ.get("GEMINI_API_KEY", "").strip() and vocals_path and vocals_path.exists() and audio_16k is not None and len(audio_16k) > 0:
        try:
            from gemini_lyrics import transcribe_vocals_with_gemini_free_tier
            rt_dir = Path(os.environ.get("KARAOKE_RUNTIME_DIR") or str(Path(__file__).resolve().parent))
            quota_path = rt_dir / "tmp" / "gemini_quota.json"
            active_sec = 0.0
            if len(db_profile) > 0 and step_sec > 0:
                thr = _adaptive_vocal_threshold_db(db_profile)
                active_sec = float(np.sum(db_profile > thr)) * step_sec
            gem_lines = transcribe_vocals_with_gemini_free_tier(
                vocals_path, quota_path, active_vocal_sec=active_sec, title_hint=title_hint
            )
            if gem_lines and len(gem_lines) >= 4:
                gem_aligned, _, _ = align_official_lyrics_with_stable_ts(
                    vocals_path, audio_16k, db_profile, step_sec, gem_lines,
                    device_mode, first_onset, prefer_live=False,
                    shazam_already_tried=True, title_hint=title_hint,
                    verified_ground_truth=True,
                )
                if gem_aligned and len(gem_aligned) >= 4:
                    return gem_aligned, "cloud:gemini_free"
        except Exception as exc:
            print(f"[Lyrics] Gemini Free-Tier stage skipped ({exc}); using local GPU ASR.", file=sys.stderr, flush=True)

    # Step 1: Data-proven Local GPU Singing Champion (FireRedASR2-AED) for verified Cantonese / Mandarin ONLY!
    if audio_16k is not None and len(audio_16k) > 0 and device_mode != "cpu":
        fr_lines, fr_dev = _transcribe_with_fireredasr2_aed(
            audio_16k, device_mode, db_profile, step_sec, first_onset,
            detected_lang=(detected_lang or "").strip().lower(),
            title_hint=title_hint,
            desc_hint=desc_hint,
            sub_lang=sub_lang,
            meta_lang=meta_lang,
        )
        if fr_lines:
            return fr_lines, fr_dev

    # Step 2: Multilingual Local GPU SOTA (Qwen3-ASR-1.7B + majority-voted Cantonese-HK, 52 languages)
    if audio_16k is not None and len(audio_16k) > 0:
        q_lines, q_dev = _transcribe_with_qwen3_asr(
            audio_16k, device_mode, db_profile, step_sec, first_onset,
            title_hint=title_hint, desc_hint=desc_hint, sub_lang=sub_lang, meta_lang=meta_lang,
        )
        if q_lines:
            return q_lines, q_dev

    free_mb = query_free_vram_mb()
    use_cuda = (device_mode != "cpu") and (device_mode == "gpu" or free_mb >= WHISPER_MIN_VRAM_MB)
    prompt = None

    comp_time_map: list[tuple[float, float, float, float]] = []
    if audio_16k is not None and len(audio_16k) > 0 and len(db_profile) > 0:
        transcribe_input, comp_time_map = build_silence_collapsed_audio(audio_16k, db_profile, step_sec, sr=16000)
        if len(transcribe_input) == 0 or not comp_time_map:
            transcribe_input, comp_time_map = str(vocals_path), []
    else:
        transcribe_input = str(vocals_path)

    # Audio-grounded mid-song language check before Whisper transcription (reuses the single loaded Whisper model
    # inside `_run(dev)` — zero duplicate model loads!) so an English intro/rap on a CJK/JP/KR song never locks 'en'.
    forced_whisper_lang: Optional[str] = None
    if audio_16k is not None and len(audio_16k) >= 16000 * 10:
        dl_hint = (detected_lang or "").strip().lower().split("-")[0].split("_")[0]
        if dl_hint in ("zh", "yue", "ja", "ko", "en", "es", "fr", "de", "it", "pt", "vi", "id", "ru", "uk", "th", "ar", "hi"):
            forced_whisper_lang = dl_hint

    def _run(dev: str):
        nonlocal forced_whisper_lang
        m = _load_faster_whisper_model(dev)
        try:
            if forced_whisper_lang is None and audio_16k is not None and len(audio_16k) >= 16000 * 10:
                det_mid_l, det_mid_p = _detect_sung_audio_language(
                    audio_16k, db_profile, step_sec, first_onset, device_mode, preloaded_model=m
                )
                if det_mid_l and det_mid_p >= 0.72:
                    forced_whisper_lang = det_mid_l
            if dev == "cuda" and isinstance(transcribe_input, np.ndarray) and len(transcribe_input) > 0:
                try:
                    from faster_whisper import BatchedInferencePipeline
                    clip_ts = build_batched_clip_timestamps(
                        comp_time_map, db_profile, step_sec, len(transcribe_input) / 16000.0
                    )
                    if clip_ts:
                        batched = BatchedInferencePipeline(model=m)
                        segs, inf = batched.transcribe(
                            transcribe_input,
                            language=forced_whisper_lang,
                            batch_size=8,
                            beam_size=2,
                            vad_filter=False,
                            clip_timestamps=clip_ts,
                            without_timestamps=False,
                            word_timestamps=True,
                            initial_prompt=prompt,
                            repetition_penalty=1.08,
                            no_repeat_ngram_size=0,
                            no_speech_threshold=0.65,
                            log_prob_threshold=-1.0,
                            compression_ratio_threshold=2.4,
                            condition_on_previous_text=False,
                        )
                        raw_b = list(segs)
                        raw_b = _unbury_and_rescue_collapsed_asr_gaps(
                            raw_b,
                            transcribe_input,
                            lambda sub_pcm: list(
                                m.transcribe(
                                    sub_pcm, language=forced_whisper_lang, beam_size=3, temperature=(0.0, 0.2), word_timestamps=True,
                                    vad_filter=False, condition_on_previous_text=False,
                                )[0]
                            ),
                        )
                        return raw_b, inf
                except Exception:
                    pass
            segs, inf = m.transcribe(
                transcribe_input,
                language=forced_whisper_lang,
                beam_size=2 if dev == "cpu" else 5,
                temperature=(0.0, 0.2),
                word_timestamps=True,
                vad_filter=False,
                initial_prompt=prompt,
                repetition_penalty=1.08,
                no_repeat_ngram_size=0,
                no_speech_threshold=0.65,
                log_prob_threshold=-1.0,
                compression_ratio_threshold=2.4,
                condition_on_previous_text=False,
            )
            raw_s = list(segs)
            if isinstance(transcribe_input, np.ndarray) and len(transcribe_input) >= 16000 * 6:
                raw_s = _unbury_and_rescue_collapsed_asr_gaps(
                    raw_s,
                    transcribe_input,
                    lambda sub_pcm: list(
                        m.transcribe(
                            sub_pcm, language=forced_whisper_lang, beam_size=2 if dev == "cpu" else 3, temperature=(0.0, 0.2),
                            word_timestamps=True, vad_filter=False, condition_on_previous_text=False,
                        )[0]
                    ),
                )
            return raw_s, inf
        finally:
            _unload_whisper_model(m)

    used_dev = "cuda" if use_cuda else "cpu"
    if device_cb is not None:
        try:
            device_cb(used_dev)
        except Exception:
            pass
    print(f"[Lyrics] Whisper free transcribe ({used_dev}, free_vram={free_mb:.0f}MB)", file=sys.stderr, flush=True)
    try:
        segments, info = _run(used_dev)
    except Exception:
        used_dev = "cpu"
        if device_cb is not None:
            try:
                device_cb("cpu")
            except Exception:
                pass
        segments, info = _run("cpu")

    det_lang = (forced_whisper_lang or getattr(info, "language", "") or "").lower()
    is_cjk = det_lang in ("zh", "yue")
    split_lang = det_lang if det_lang in ("zh", "yue", "ja", "ko", "en") else ("zh" if is_cjk else "en")
    lines = []
    for seg in segments:
        s_raw = float(seg.start)
        e_raw = float(seg.end)
        s_start = _map_comp_to_real(s_raw, comp_time_map, is_end=False) if comp_time_map else s_raw
        s_end = _map_comp_to_real(e_raw, comp_time_map, is_end=True) if comp_time_map else e_raw
        s_end = max(s_start + 0.05, s_end)
        # Strict RMS energy gate: NEVER emit lyrics during silent intros/outros!
        if s_end < first_onset or not segment_has_vocal_energy(db_profile, step_sec, s_start, s_end):
            continue
        txt = (seg.text or "").strip()
        if (
            not txt
            or is_asr_repetition_loop(txt)
            or HALLUCINATION_RE.search(txt)
            or ASR_STANDALONE_HALLUCINATION_RE.match(txt)
            or is_foreign_script_asr_hallucination(txt, det_lang)
        ):
            continue
        if is_cjk:
            txt = to_hk_traditional(txt)
        words_mapped = []
        for w in (seg.words or []):
            wt = (w.word or "").strip()
            if not wt or is_foreign_script_asr_hallucination(wt, det_lang):
                continue
            ws_r = _map_comp_to_real(float(w.start), comp_time_map, is_end=False) if comp_time_map else float(w.start)
            we_r = _map_comp_to_real(float(w.end), comp_time_map, is_end=True) if comp_time_map else float(w.end)
            ws = round(max(first_onset, ws_r), 3)
            we = round(max(ws, we_r), 3)
            words_mapped.append({
                "start": ws,
                "end": we,
                "word": to_hk_traditional(wt) if is_cjk else wt,
            })

        # Split long run-on ASR segments cleanly into singable KTV lines
        sub_chunks = _split_long_asr_segment(s_start, s_end, txt, words_mapped, split_lang)
        for sub in sub_chunks:
            stxt = (sub.get("text") or "").strip()
            if (
                not stxt
                or is_asr_repetition_loop(stxt)
                or HALLUCINATION_RE.search(stxt)
                or ASR_STANDALONE_HALLUCINATION_RE.match(stxt)
                or is_foreign_script_asr_hallucination(stxt, det_lang)
            ):
                continue
            s_clamped = round(max(first_onset, float(sub["start"])), 2)
            e_clamped = round(max(s_clamped + 0.4, float(sub["end"])), 2)
            sub_words = [
                w for w in words_mapped
                if w["start"] >= s_clamped - 0.12 and w["end"] <= e_clamped + 0.12
            ]
            lines.append({
                "start": s_clamped,
                "end": e_clamped,
                "text": stxt,
                "words": sub_words or _even_words_for_line(stxt, s_clamped, e_clamped),
            })

    audio_dur = (len(db_profile) * step_sec) if len(db_profile) > 0 else 0.0
    lines = refine_alignment_with_acoustics(lines, db_profile, step_sec, audio_dur, first_onset)
    return lines, used_dev


from atomic_io import write_json_atomic

from lyrics_text import (
    ASR_STANDALONE_HALLUCINATION_RE,
    BACKING_PAREN_LINE_RE,
    CANTONESE_MARKERS_RE,
    CREDIT_LINE_RE,
    DUET_ARTIST_SEP_RE,
    DUET_BARE_PAREN_COUNTERPOINT_RE,
    DUET_GLOBAL_COLLAB_RE,
    DUET_INLINE_COUNTERPOINT_RE,
    DUET_INLINE_SPK_CAP_RE,
    DUET_LEAD_SPEAKER_RE,
    DUET_MIDLINE_PAREN_RE,
    DUET_PAREN_SPEAKER_LINE_RE,
    DUET_SLASH_COUNTERPOINT_RE,
    GARBAGE_CHARS_RE,
    HALLUCINATION_RE,
    INLINE_SPEAKER_TAG_RE,
    LEGAL_BOILERPLATE_RE,
    LIVE_KEYWORDS_RE,
    LIVE_RECORDING_TAG_RE,
    LONG_ONLY_MASHUP_KEYWORDS_RE,
    MASHUP_KEYWORDS_RE,
    NON_LIVE_VERSION_TAG_RE,
    PARODY_OR_ALT_LANG_RE,
    SECTION_HEADER_RE,
    SPEAKER_PREFIX_RE,
    SPEED_ALTERED_RE,
    VERSION_TAG_RE,
    YRC_LINE_RE,
    YRC_WORD_RE,
    _CANON_BRACKET_SPK_PAT,
    _CANON_SPK_WORD_PAT,
    _CC_STAGE_CUE_RE,
    _CREDIT_PAREN_QUAL_PAT,
    _CTC_TOKEN_RE,
    _DUET_ALL_KEYS,
    _DUET_DRAMA_OR_SHOW_BRACKET_RE,
    _DUET_FEMALE_KEYS,
    _DUET_MALE_KEYS,
    _EN_CREDIT_ROLE_PAT,
    _INLINE_HTML_TAG_RE,
    _KTV_QUOTE_CHARS_RE,
    _KTV_SEP_PUNCT_RE,
    _KV_EDGE_CREDIT_RE,
    _LANG_OR_VOCAL_TAG_RE,
    _OPENING_DUET_CREDIT_RE,
    _OPENING_TITLE_ARTIST_RE,
    _SPK_ATOM_PAT,
    _SPK_LABEL_PAT,
    _STANDALONE_CANON_SPK_RE,
    _STANDALONE_COLON_SPK_RE,
    _ZH_CREDIT_ROLE_PAT,
    _are_parallel_duet_lines,
    _clean_inline_lyric_markup,
    _collect_song_speaker_keys,
    _drop_edge_credit_blocks,
    _even_words_for_line,
    _extract_standalone_speaker_prefix,
    _is_collab_duet_title,
    _is_instrumental_placeholder,
    _is_non_chinese_cjk,
    _iter_duet_spk_matches,
    _line_script_kind,
    _lyric_similarity,
    _norm_lyrics_cmp,
    _norm_speaker_key,
    _normalize_ktv_display_punctuation,
    _sanitize_subtitle_lines,
    _select_primary_bilingual_idx,
    _split_long_official_line,
    _strip_lyric_question_marks,
    _strip_unmatched_brackets_on_line,
    _strip_verified_speaker_tags,
    _tokenize_line_for_ctc,
    censor_mask_score,
    clean_lyric_lines,
    detect_lyrics_language,
    estimate_syllable_units,
    extract_lyrics_from_description,
    is_asr_repetition_loop,
    is_foreign_script_asr_hallucination,
    parse_lrc,
    parse_yrc,
    to_hk_traditional,
    to_simplified,
)
from lyrics_diarizer import (
    _CAMPPLUS_HF_FILE,
    _CAMPPLUS_HF_REPO,
    _CAMPPLUS_LOAD_FAILED,
    _CAMPPLUS_SESS_CACHE,
    _CAMPPLUS_SESS_LOCK,
    _cluster_speaker_embeddings_core_trimmed,
    _estimate_segment_chest_ratio,
    _estimate_segment_pitch_hz,
    _extract_campplus_embedding,
    _get_campplus_speaker_session,
    _infer_untagged_duet_speakers_from_audio,
    _infer_untagged_duet_speakers_with_campplus,
)
from lyrics_duet import (
    _attach_ctc_speaker_anchors,
    _attach_projected_duet_counters,
    _expand_and_align_duet_counterpoint,
    _normalize_duet_speakers_and_clean_text,
    _project_duet_lines_to_1d,
    _project_synced_duet_lines_to_1d,
)


def write_status(status_file: Path, payload: dict) -> None:
    write_json_atomic(status_file, payload, stamp_updated_at=True)


def _romanize_for_chorus_voting(text: str) -> str:
    """Language-agnostic phonetic signature for whole-song cross-chorus self-voting."""
    toks = _tokenize_and_romanize_line_for_ctc(text or "", set("abcdefghijklmnopqrstuvwxyz'"), is_ja=bool(re.search(r"[\u3040-\u30ff]", text or "")))
    return "".join(rom for _, rom in toks)


def _run_dual_local_ensemble_refinement(
    audio_16k: np.ndarray,
    device_mode: str,
    db_profile: np.ndarray,
    step_sec: float,
    first_onset: float,
    detected_lang: str,
    title_hint: str,
    sub_lang: str = "",
    meta_lang: str = "",
    desc_hint: str = "",
) -> tuple[list[dict], str]:
    """Pillar-2 Local Idle Refinement: orthogonal dual-architecture ASR ensemble
    (FireRedASR2-AED Conformer-AED x koelony Qwen3-ASR-1.7B Cantonese-HK LLM)
    + whole-song cross-chorus self-voting + 20ms MMS_FA CTC alignment.
    Strictly fail-closed to acoustically verified Chinese/Cantonese songs ONLY!
    """
    from lyrics_refiner import (
        _cantonese_colloquial_ratio,
        apply_cross_chorus_self_voting,
        merge_dual_asr_texts,
    )

    if device_mode == "cpu" or audio_16k is None or len(audio_16k) < 16000 * 3:
        return [], ""
    free_mb = query_free_vram_mb()
    if free_mb < FIRERED2_AED_MIN_VRAM_MB:
        return [], ""
    if _IN_QWEN3_SUBPROC and (detected_lang or "").strip().lower() in ("zh", "yue", "chinese", "cantonese"):
        eff_zh_reason = "yue" if (detected_lang or "").strip().lower() in ("yue", "cantonese") else "zh"
    else:
        ok_zh, eff_zh_reason = _is_verified_chinese_or_cantonese_song(
            audio_16k, db_profile, step_sec, first_onset, device_mode,
            detected_lang=detected_lang, title_hint=title_hint,
            desc_hint=desc_hint, sub_lang=sub_lang, meta_lang=meta_lang,
        )
        if not ok_zh:
            print(
                f"[LyricsRefine] Skipping Chinese/Cantonese dual ensemble (non-Chinese song: {eff_zh_reason}).",
                file=sys.stderr,
                flush=True,
            )
            return [], ""
    if _should_isolate_qwen3():
        iso_res = _run_qwen3_isolated_job(
            "ensemble",
            {
                "device_mode": device_mode,
                "step_sec": float(step_sec),
                "first_onset": float(first_onset),
                "detected_lang": eff_zh_reason,
                "title_hint": title_hint,
                "sub_lang": sub_lang,
                "meta_lang": meta_lang,
                "desc_hint": desc_hint,
            },
            {"audio_16k": audio_16k, "db_profile": db_profile},
            timeout_sec=480.0,
        )
        if iso_res:
            return iso_res.get("lines") or [], str(iso_res.get("src") or "")
        return [], ""

    chunks = _split_audio_for_qwen3_asr(audio_16k, db_profile, step_sec, first_onset, max_sec=28.0)
    if not chunks:
        return [], ""

    import torch
    if not torch.cuda.is_available():
        return [], ""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    # Pass A: FireRedASR2-AED (Conformer-AED, ~2.3 GB VRAM)
    fr_texts: list[str] = [""] * len(chunks)
    fr_model = None
    try:
        from huggingface_hub import snapshot_download
        from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

        try:
            model_dir = snapshot_download(FIRERED2_AED_REPO, local_files_only=True)
        except Exception:
            model_dir = snapshot_download(FIRERED2_AED_REPO)
        cfg = FireRedAsr2Config(use_gpu=True, use_half=True, beam_size=3, return_timestamp=False)
        fr_model = FireRedAsr2.from_pretrained("aed", model_dir, cfg)
        batch_size = 4 if free_mb >= 4500 else 2
        idx_cursor = 0
        for bi in range(0, len(chunks), batch_size):
            sub = chunks[bi : bi + batch_size]
            uttids = [f"r{bi + k}" for k in range(len(sub))]
            wav_datas = [(16000, (np.clip(seg, -1.0, 1.0) * 32767.0).astype(np.int16)) for (_, _, seg) in sub]
            res = fr_model.transcribe(uttids, wav_datas)
            for r in res:
                if idx_cursor < len(fr_texts):
                    fr_texts[idx_cursor] = str(r.get("text") or "").strip()
                    idx_cursor += 1
    except Exception as exc:
        print(f"[LyricsRefine] FireRedASR2-AED pass skipped: {exc}", file=sys.stderr, flush=True)
    finally:
        if fr_model is not None:
            del fr_model
        _release_torch_vram()

    # Pass B: Language-Matched LLM-Audio Peer (P0-1: STRICTLY run koelony Cantonese-HK ONLY on acoustically
    # verified Cantonese 'yue' songs; for Mandarin 'zh' songs, run Qwen3-ASR Base with language='Chinese'!)
    is_yue_ens = (eff_zh_reason == "yue")
    ens_qwen_lang = "Cantonese" if is_yue_ens else "Chinese"
    hk_texts: list[str] = [""] * len(chunks)
    hk_model = None
    free_after_a = query_free_vram_mb()
    if free_after_a >= QWEN3_ASR_06B_MIN_VRAM_MB:
        use_17b = free_after_a >= QWEN3_ASR_17B_MIN_VRAM_MB
        if is_yue_ens:
            hk_repo = QWEN3_ASR_CANTONESE_MODEL if use_17b else QWEN3_ASR_CANTONESE_MODEL_06B
        else:
            hk_repo = QWEN3_ASR_BASE_MODEL if use_17b else QWEN3_ASR_BASE_MODEL_06B
        try:
            bs = 8 if use_17b else 2
            hk_model = _load_qwen3_asr_model(hk_repo, dtype, batch_size=bs, max_new_tokens=512)
            batch_audio = [(seg, 16000) for (_, _, seg) in chunks]
            res_hk = hk_model.transcribe(audio=batch_audio, language=ens_qwen_lang, return_time_stamps=False)
            for k, r in enumerate(res_hk):
                if k < len(hk_texts):
                    t_r = str(getattr(r, "text", "") or "").strip()
                    hk_texts[k] = "" if is_asr_repetition_loop(t_r) else t_r
        except Exception as exc:
            print(f"[LyricsRefine] Qwen3 ({ens_qwen_lang}) pass skipped: {exc}", file=sys.stderr, flush=True)
        finally:
            if hk_model is not None:
                del hk_model
            _release_torch_vram()

    # Strip any runaway repetition loops from FireRedASR2-AED chunks too
    fr_texts = ["" if is_asr_repetition_loop(t) else t for t in fr_texts]
    has_fr = sum(len(t) for t in fr_texts) >= 8
    has_hk = sum(len(t) for t in hk_texts) >= 8
    if not has_fr and not has_hk:
        return [], ""

    song_colloq = _cantonese_colloquial_ratio(" ".join(hk_texts if has_hk else fr_texts)) if is_yue_ens else 0.0
    merged_texts: list[str] = []
    tot_disagree = 0
    for ft, ht in zip(fr_texts, hk_texts):
        if has_fr and has_hk:
            mt, nd = merge_dual_asr_texts(ft, ht, song_colloquial_ratio=song_colloq)
            merged_texts.append(mt)
            tot_disagree += nd
        else:
            merged_texts.append(to_hk_traditional(ft or ht))

    chunk_langs = [ens_qwen_lang] * len(chunks)
    aligned = _align_asr_chunks_with_qwen3_aligner(chunks, merged_texts, chunk_langs, first_onset, dtype)
    if not aligned:
        return [], ""

    # Stage 2: 20ms MMS_FA CTC forced alignment -> yields exact per-line `_ctc_conf`
    refined_lines, s2_eng = _refine_stage2_words(
        aligned, audio_16k, db_profile, step_sec, device_mode, first_onset,
        sub_lang=sub_lang, meta_lang=meta_lang, detected_lang=("yue" if is_yue_ens else "zh"), title_hint=title_hint,
    )
    # Whole-song cross-chorus self-voting using acoustic CTC confidence weights!
    voted_lines, chorus_fixes = apply_cross_chorus_self_voting(refined_lines, _romanize_for_chorus_voting)
    if chorus_fixes > 0:
        print(
            f"[LyricsRefine] Cross-chorus self-voting fixed {chorus_fixes} repeated-chorus line(s); re-aligning 20ms CTC.",
            file=sys.stderr,
            flush=True,
        )
        voted_lines, s2_eng = _refine_stage2_words(
            voted_lines, audio_16k, db_profile, step_sec, device_mode, first_onset,
            sub_lang=sub_lang, meta_lang=meta_lang, detected_lang=("yue" if is_yue_ens else "zh"), title_hint=title_hint,
        )
    print(
        f"[LyricsRefine] Dual ensemble completed (lang={ens_qwen_lang}, fr={has_fr}, hk={has_hk}, colloq={song_colloq:.3f}, "
        f"resolved={tot_disagree}, chorus_fixes={chorus_fixes}, lines={len(voted_lines)}, eng={s2_eng}).",
        file=sys.stderr,
        flush=True,
    )
    if is_yue_ens:
        ens_tag = "ensemble_firered_koelony_ctc_ai" if s2_eng == "ctc" else "ensemble_firered_koelony_ai"
    else:
        ens_tag = "ensemble_firered_qwen3_ctc_ai" if s2_eng == "ctc" else "ensemble_firered_qwen3_ai"
    return voted_lines, ens_tag


def main() -> int:
    _apply_cpu_thread_limits()
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-id", default="")
    parser.add_argument("--vocals-path", default="")
    parser.add_argument("--out-file", default="")
    parser.add_argument("--status-file", default="")
    parser.add_argument("--device-mode", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--force-ai", choices=["0", "1"], default="0")
    parser.add_argument("--refine-mode", choices=["0", "1"], default="0")
    parser.add_argument("--custom-lyrics-file", default="")
    parser.add_argument("--title", default="")
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--inst-path", default="")
    parser.add_argument("--meta-file", default="")
    parser.add_argument("--qwen3-job", default="")
    args = parser.parse_args()

    if args.qwen3_job:
        return _handle_qwen3_isolated_job(Path(args.qwen3_job))
    # Enforce order-independent subprocess isolation for Qwen3/FireRed2 stages in real worker runs
    # so PyTorch/Transformers CUDA and CTranslate2 never share the same Windows process in either order.
    os.environ.setdefault("KARAOKE_QWEN3_SUBPROC", "1")
    if not (args.video_id and args.vocals_path and args.out_file and args.status_file):
        parser.error("--video-id, --vocals-path, --out-file, and --status-file are required")

    status_file = Path(args.status_file)
    out_file = Path(args.out_file)
    vocals_path = Path(args.vocals_path)
    inst_path = Path(args.inst_path) if args.inst_path else None
    meta_file = Path(args.meta_file) if args.meta_file else None
    custom_lyrics_file = Path(args.custom_lyrics_file) if args.custom_lyrics_file else None
    force_ai = args.force_ai == "1"
    refine_mode = args.refine_mode == "1"
    started = time.time()

    meta_data: dict = {}
    if meta_file and meta_file.exists():
        try:
            meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            meta_data = {}

    last_state = {"status": "running", "progress": 10, "stage_text": "載入歌詞中...", "device_used": args.device_mode, "error": None}
    state_lock = threading.Lock()
    hb_stop = threading.Event()

    def update(status: str, progress: int, stage_text: str, error: Optional[str] = None):
        with state_lock:
            last_state.update({"status": status, "progress": progress, "stage_text": stage_text, "error": error})
            if status in ("ready", "error"):
                hb_stop.set()
            snap = {
                "video_id": args.video_id,
                "status": status,
                "progress": progress,
                "stage_text": stage_text,
                "device_used": last_state["device_used"],
                "error": error,
                "elapsed_sec": round(time.time() - started, 1),
            }
        write_status(status_file, snap)

    def _set_device_used(dev_label: str) -> None:
        with state_lock:
            last_state["device_used"] = dev_label
            if last_state["status"] != "running":
                return
            snap = {
                "video_id": args.video_id,
                "status": last_state["status"],
                "progress": last_state["progress"],
                "stage_text": last_state["stage_text"],
                "device_used": dev_label,
                "error": last_state["error"],
                "elapsed_sec": round(time.time() - started, 1),
            }
        try:
            write_status(status_file, snap)
        except Exception:
            pass

    def _make_stage_progress_cb(lo_pct: int, hi_pct: int, label_txt: str):
        def _cb(seek: float, total: float) -> None:
            if not total or total <= 0:
                return
            frac = max(0.0, min(1.0, float(seek) / float(total)))
            pct = int(lo_pct + frac * max(1, hi_pct - lo_pct))
            update("running", pct, f"{label_txt} {int(round(frac * 100))}%")
        return _cb

    def _heartbeat_loop() -> None:
        """Keep updated_at fresh during long CPU alignments (e.g. 8-10 min medleys) so monitors never false-alarm."""
        while not hb_stop.wait(25.0):
            with state_lock:
                if hb_stop.is_set() or last_state["status"] != "running":
                    return
                snap = {
                    "video_id": args.video_id,
                    "status": last_state["status"],
                    "progress": last_state["progress"],
                    "stage_text": last_state["stage_text"],
                    "device_used": last_state["device_used"],
                    "error": last_state["error"],
                    "elapsed_sec": round(time.time() - started, 1),
                }
            try:
                write_status(status_file, snap)
            except Exception:
                pass

    threading.Thread(target=_heartbeat_loop, daemon=True, name="lyrics-heartbeat").start()

    try:
        update("running", 10, "載入歌詞中...")
        yt_track = (meta_data.get("track") or "").strip()
        yt_artist = (meta_data.get("artist") or "").strip()
        yt_channel = (meta_data.get("channel") or "").strip()
        yt_desc = meta_data.get("description") or ""
        yt_video_lang = (meta_data.get("language") or "").strip()
        title = (meta_data.get("title") or args.title or "").strip()
        duration = float(meta_data.get("duration") or args.duration or 0.0)

        # Canonical First-Principles Engine (`lyrics_v2`, default ON; set KARAOKE_LYRICS_ENGINE=v1 to fallback)
        if not refine_mode and vocals_path.exists() and os.environ.get("KARAOKE_LYRICS_ENGINE", "v2").strip().lower() != "v1":
            from lyrics_v2.pipeline import run_v2_pipeline

            custom_txt = None
            if custom_lyrics_file and custom_lyrics_file.exists():
                custom_txt = custom_lyrics_file.read_text(encoding="utf-8", errors="replace")
            v2_payload, _v2_rep = run_v2_pipeline(
                video_id=args.video_id,
                vocals_path=vocals_path,
                title=title,
                duration=duration,
                device_mode=args.device_mode,
                force_ai=force_ai,
                meta_data=meta_data,
                inst_path=inst_path,
                custom_lyrics_text=custom_txt,
                progress_cb=lambda pct, msg: update("running", int(pct), str(msg)),
            )
            v2_payload["lines"] = _sanitize_lyric_lines_output(
                v2_payload.get("lines") or [],
                audio_16k=None,
                title_hint=v2_payload.get("title") or title,
                yt_artist=yt_artist,
                yt_channel=yt_channel,
            )
            out_file.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(out_file, v2_payload, stamp_updated_at=False)
            update("finalizing", 98, "載入歌詞中...")
            return 0

        yt_lines = None
        yt_lang = ""

        # Zero-duplicate yt-dlp: reuse metadata + cached subtitle lines captured during worker.py's single YouTube fetch!
        # Even when force_ai=True ("AI 對齊"), ALWAYS preserve YouTube metadata (desc/track/artist/channel) and keep
        # verified human CC as a last-resort text pool if Layer 2 DB lookup finds nothing (e.g. indie/unlisted tracks)!
        yt_subs_all: dict = {}
        yt_subs_urls: dict[str, str] = {}
        if meta_data.get("yt_meta_present"):
            yt_lang = meta_data.get("subtitles_lang") or ""
            raw_urls = meta_data.get("subtitles_urls")
            if isinstance(raw_urls, dict):
                yt_subs_urls = {str(k): str(v) for k, v in raw_urls.items() if k and v}
            cached_subs = meta_data.get("yt_sub_lines")
            if isinstance(cached_subs, list) and len(cached_subs) >= 4:
                yt_lines = cached_subs
            elif meta_data.get("subtitles_url"):
                yt_lines = _download_json3_subtitles(meta_data["subtitles_url"], yt_lang)
                if not yt_lines:
                    # Signed YouTube timedtext URLs expire after ~6h on older meta.json items -> re-fetch fresh CC URLs
                    _fb_subs: dict = {}
                    yt_lines, _fb_l, _, _, _, _, _, _ = fetch_youtube_human_subtitles(args.video_id, subs_out=_fb_subs)
                    if _fb_l:
                        yt_lang = _fb_l
        else:
            subs_info_out: dict = {}
            yt_lines, yt_lang, fetched_title, fetched_dur, yt_desc, yt_track, yt_artist, yt_channel = fetch_youtube_human_subtitles(
                args.video_id, subs_out=subs_info_out
            )
            yt_subs_all = subs_info_out.get("subtitles") or {}
            for _lk, _lfmts in yt_subs_all.items():
                if isinstance(_lk, str) and _lk.lower() != "live_chat" and isinstance(_lfmts, list):
                    _u = next((f.get("url") for f in _lfmts if isinstance(f, dict) and f.get("ext") == "json3" and f.get("url")), "")
                    if _u:
                        yt_subs_urls[_lk] = _u
            if subs_info_out.get("video_lang") and not yt_video_lang:
                yt_video_lang = subs_info_out["video_lang"]
            if fetched_title and fetched_title != args.video_id:
                title = fetched_title
            if fetched_dur > 0:
                duration = fetched_dur

        if yt_lines:
            yt_lines = _sanitize_subtitle_lines(yt_lines)

        full_title_hint = f"{title} {yt_artist}".strip()
        cached_vocal_profile = None

        def _emit_lyrics_result(
            source_id: str,
            label_txt: str,
            raw_lines_out: list[dict],
            audio_ref: Optional[np.ndarray] = None,
            db_ref: Optional[np.ndarray] = None,
            step_ref: float = 0.1,
            quality_override: Optional[str] = None,
        ) -> int:
            """Single canonical output gate across ALL lyrics exit paths: guarantees 100% consistent
            speaker-role normalization, untagged-duet YIN F0 fallback, '?' sanitization, objective
            quality-state stamping ('draft'|'refined'|'official'|'verified') & atomic JSON write.
            """
            from lyrics_refiner import classify_initial_lyrics_quality, compute_lyrics_quality_score

            eff_db = db_ref
            eff_step = step_ref
            if eff_db is None and cached_vocal_profile is not None:
                eff_db = cached_vocal_profile[1]
                eff_step = cached_vocal_profile[2]
            q_metrics = compute_lyrics_quality_score(raw_lines_out, db_profile=eff_db, step_sec=eff_step)
            qual = quality_override or classify_initial_lyrics_quality(source_id, q_metrics)
            now_ts = time.time()
            result = {
                "video_id": args.video_id,
                "title": title,
                "source": source_id,
                "source_label": label_txt,
                "quality": qual,
                "quality_score": q_metrics["score"],
                "ctc_median": q_metrics["ctc_median"],
                "ctc_p25": q_metrics["ctc_p25"],
                "vocal_coverage": q_metrics["vocal_coverage"],
                "lines": _sanitize_lyric_lines_output(
                    raw_lines_out, audio_16k=audio_ref, title_hint=title,
                    yt_artist=yt_artist, yt_channel=yt_channel,
                ),
                "created_at": now_ts,
            }
            if qual == "refined":
                result["refined_at"] = now_ts
            elif qual == "verified":
                result["verified_at"] = now_ts
            out_file.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(out_file, result, stamp_updated_at=False)
            update("finalizing", 98, "載入歌詞中...")
            return 0

        # Pillar 3 (Physical 100.0% Ground-Truth Ceiling): Admin/User Verified Custom Lyrics Text -> 2s 20ms CTC Auto-Align!
        if custom_lyrics_file and custom_lyrics_file.exists():
            raw_custom = custom_lyrics_file.read_text(encoding="utf-8", errors="ignore")
            custom_lines = [
                re.sub(r"[\x00-\x1f\x7f]+", " ", ln).strip()
                for ln in raw_custom.splitlines()
                if ln and ln.strip()
            ]
            if len(custom_lines) < 2:
                raise RuntimeError("自訂歌詞行數過少（最少 2 行）")
            if not vocals_path.exists():
                raise RuntimeError("找不到人聲檔，無法自動對齊時間軸")
            update("running", 30, "對齊已驗證歌詞中...")
            audio_16k_v, db_prof_v, step_v, onset_v = detect_vocal_energy_profile(vocals_path)
            if len(audio_16k_v) < 16000:
                raise RuntimeError("人聲檔過短，無法對齊")
            lang_out_v: dict = {}
            v_lines, _, _ = align_official_lyrics_with_stable_ts(
                vocals_path, audio_16k_v, db_prof_v, step_v, custom_lines,
                args.device_mode, onset_v, prefer_live=False,
                inst_path=inst_path, shazam_already_tried=True,
                sub_lang=yt_lang, meta_lang=yt_video_lang, lang_out=lang_out_v,
                title_hint=full_title_hint,
                verified_ground_truth=True,
                progress_cb=_make_stage_progress_cb(30, 72, "對齊已驗證歌詞中..."),
                device_cb=_set_device_used,
            )
            if not v_lines:
                # Even-distribute fallback if stable-ts skipped; Stage-2 20ms CTC still refines every word!
                v_dur = len(audio_16k_v) / 16000.0
                v_span = max(2.0, v_dur - onset_v)
                v_lines = [
                    {
                        "start": round(onset_v + (i / len(custom_lines)) * v_span, 2),
                        "end": round(onset_v + ((i + 1) / len(custom_lines)) * v_span, 2),
                        "text": txt,
                        "words": [],
                    }
                    for i, txt in enumerate(custom_lines)
                ]
            update("running", 75, "精修逐字時間軸...")
            v_lines, v_s2 = _refine_stage2_words(
                v_lines, audio_16k_v, db_prof_v, step_v, args.device_mode, onset_v,
                sub_lang=yt_lang, meta_lang=yt_video_lang, detected_lang=lang_out_v.get("lang", ""),
                title_hint=full_title_hint,
            )
            return _emit_lyrics_result(
                "verified_ctc_align" if v_s2 == "ctc" else "verified_align",
                "已驗證歌詞",
                v_lines,
                audio_ref=audio_16k_v,
                db_ref=db_prof_v,
                step_ref=step_v,
                quality_override="verified",
            )

        # Pillar 2 (Idle Background Lyrics Refinement): Upgrade 'draft' lyrics -> 'refined' via
        # optional Free-Tier Gemini 2.5 Flash OR local orthogonal FireRed2 x koelony ensemble + cross-chorus self-voting,
        # strictly gated by Pareto acoustic monotonicity (NEVER degrades, NEVER overwrites 'verified'!).
        if refine_mode:
            from lyrics_refiner import compute_lyrics_quality_score, should_accept_refinement

            old_data: dict = {}
            if out_file.exists():
                try:
                    old_data = json.loads(out_file.read_text(encoding="utf-8"))
                except Exception:
                    old_data = {}
            if old_data.get("quality") in ("verified", "official"):
                update("finalizing", 99, "官方或已驗證歌詞無需自由轉錄精修")
                return 0
            # Provenance guard even for legacy files lacking 'quality': NEVER overwrite official/human sources with free ASR!
            old_src_r = str(old_data.get("source") or "").strip().lower()
            if old_src_r and not any(old_src_r.startswith(p) for p in ("firered2_", "qwen3_cantonese_hk_", "qwen3_asr_", "whisper_")):
                update("finalizing", 99, "官方歌詞無需自由轉錄精修")
                return 0
            if not vocals_path.exists():
                raise RuntimeError("找不到人聲檔，無法背景精修")

            audio_16k_r, db_prof_r, step_r, onset_r = detect_vocal_energy_profile(vocals_path)
            if len(audio_16k_r) < 16000 * 5:
                return 0
            old_lines = old_data.get("lines") or []
            old_metrics = compute_lyrics_quality_score(old_lines, db_profile=db_prof_r, step_sec=step_r)
            if old_data.get("ctc_median") and old_metrics["ctc_median"] == 0.0:
                old_metrics["ctc_median"] = float(old_data["ctc_median"])
                if old_data.get("ctc_p25"):
                    old_metrics["ctc_p25"] = float(old_data["ctc_p25"])
                old_metrics["score"] = float(old_data.get("quality_score") or old_metrics["score"])

            # Path A: Optional zero-cost Free-Tier Gemini 2.5 Flash (if billing-disabled key configured & circuit OK)
            if os.environ.get("GEMINI_API_KEY", "").strip():
                try:
                    from gemini_lyrics import transcribe_vocals_with_gemini_free_tier
                    rt_dir = Path(os.environ.get("KARAOKE_RUNTIME_DIR") or str(Path(__file__).resolve().parent))
                    quota_path = rt_dir / "tmp" / "gemini_quota.json"
                    thr_r = _adaptive_vocal_threshold_db(db_prof_r) if len(db_prof_r) > 0 else -45.0
                    act_r = float(np.sum(db_prof_r > thr_r)) * step_r if len(db_prof_r) > 0 else 0.0
                    gem_raw = transcribe_vocals_with_gemini_free_tier(
                        vocals_path, quota_path, active_vocal_sec=act_r, title_hint=full_title_hint
                    )
                    if gem_raw and len(gem_raw) >= 4:
                        gem_s1, _, _ = align_official_lyrics_with_stable_ts(
                            vocals_path, audio_16k_r, db_prof_r, step_r, gem_raw,
                            args.device_mode, onset_r, prefer_live=False,
                            shazam_already_tried=True, title_hint=full_title_hint,
                            verified_ground_truth=True,
                        )
                        if gem_s1:
                            gem_s2, g_eng = _refine_stage2_words(
                                gem_s1, audio_16k_r, db_prof_r, step_r, args.device_mode, onset_r,
                                sub_lang=yt_lang, meta_lang=yt_video_lang, title_hint=full_title_hint,
                            )
                            new_m = compute_lyrics_quality_score(gem_s2, db_profile=db_prof_r, step_sec=step_r)
                            ok_p, reason_p = should_accept_refinement(old_metrics, new_m, refinement_kind="gemini")
                            print(f"[LyricsRefine] Gemini Pareto check: ok={ok_p} ({reason_p})", file=sys.stderr, flush=True)
                            if ok_p:
                                return _emit_lyrics_result(
                                    "gemini_flash_ctc_ai" if g_eng == "ctc" else "gemini_flash_ai",
                                    "精修歌詞",
                                    gem_s2,
                                    audio_ref=audio_16k_r,
                                    db_ref=db_prof_r,
                                    step_ref=step_r,
                                    quality_override="refined",
                                )
                except Exception as exc:
                    print(f"[LyricsRefine] Gemini path skipped ({exc}); running local dual ensemble.", file=sys.stderr, flush=True)

            # Path B: 100% Free Local Dual-Architecture Ensemble (FireRedASR2-AED x koelony) + Cross-Chorus Self-Voting
            # Strictly fail-closed on acoustic audio language ID (never trust contaminated old_lines alone!)
            det_l_r = detect_lyrics_language([str(ln.get("text") or "") for ln in old_lines], sub_lang=yt_lang) if old_lines else ""
            ens_lines, ens_src = _run_dual_local_ensemble_refinement(
                audio_16k_r, args.device_mode, db_prof_r, step_r, onset_r,
                detected_lang=det_l_r, title_hint=full_title_hint,
                sub_lang=yt_lang, meta_lang=yt_video_lang, desc_hint=yt_desc,
            )
            if ens_lines:
                new_m = compute_lyrics_quality_score(ens_lines, db_profile=db_prof_r, step_sec=step_r)
                ok_p, reason_p = should_accept_refinement(old_metrics, new_m, refinement_kind="ensemble")
                print(f"[LyricsRefine] Local Ensemble Pareto check: ok={ok_p} ({reason_p})", file=sys.stderr, flush=True)
                if ok_p:
                    return _emit_lyrics_result(
                        ens_src,
                        "精修歌詞",
                        ens_lines,
                        audio_ref=audio_16k_r,
                        db_ref=db_prof_r,
                        step_ref=step_r,
                        quality_override="refined",
                    )

            # Existing draft was already Pareto-optimal (or non-Chinese track): stamp refined_at so idle queue doesn't spin!
            if old_data and old_lines:
                old_data["quality"] = "refined"
                old_data["refined_at"] = time.time()
                old_data["quality_score"] = old_metrics["score"]
                write_json_atomic(out_file, old_data, stamp_updated_at=False)
            update("finalizing", 99, "精修檢查完成")
            return 0

        # Layer 1: Human YouTube subtitles — NEVER ship 0-word linear-sweep lines when vocals.mp3 exists,
        # NEVER accept translated YouTube CC whose script contradicts the actual sung audio language,
        # AND NEVER let untagged YouTube CC bypass richer speaker-tagged official duet lyrics!
        yt_human_official_lines: list[str] = []
        yt_force_ai_fallback_lines: list[str] = []
        prefetched_official: Optional[tuple[Optional[list[dict]], list[str], str]] = None
        prefetched_official_meta: dict = {}
        if yt_lines and not force_ai:
            if not vocals_path.exists():
                return _emit_lyrics_result("youtube_sub", "同步字幕", yt_lines, audio_ref=None)

            cached_vocal_profile = detect_vocal_energy_profile(vocals_path)
            audio_16k_yt, db_prof_yt, step_yt, onset_yt = cached_vocal_profile
            cc_covers_vocals = True

            # P0-1 Unconditional Audio-Grounded Subtitle Language Contract (ZERO title-text heuristics!):
            # ALWAYS verify YouTube CC script against the actual sung vocals (~0.15s GPU, 2-window confirmation on
            # disagreement so bilingual songs never false-reject). Catches Kanji-titled Japanese songs ('紅蓮華'),
            # English-titled CJK/JP/KR MVs, and 【中字】 uploads alike — and switches cleanly to the audio-matched track!
            if len(audio_16k_yt) >= 16000 * 10:
                cc_script_l = detect_lyrics_language([str(ln.get("text") or "") for ln in yt_lines], sub_lang=yt_lang)
                det_cc_lang, det_cc_prob = _detect_sung_audio_language(
                    audio_16k_yt, db_prof_yt, step_yt, onset_yt, args.device_mode, expected_lang=cc_script_l
                )
                if det_cc_lang and det_cc_prob >= 0.70 and not _sub_lang_matches_audio_lang(yt_lang, yt_lines, det_cc_lang):
                    # Attempt recovery from another human CC track matching det_cc_lang before rejecting Layer 1!
                    switched_cc = False
                    if not yt_subs_urls:
                        # Older meta.json without subtitles_urls: fetch available human CC tracks on demand
                        _live_subs_out: dict = {}
                        fetch_youtube_human_subtitles(args.video_id, subs_out=_live_subs_out)
                        for _lk, _lfmts in (_live_subs_out.get("subtitles") or {}).items():
                            if isinstance(_lk, str) and _lk.lower() != "live_chat" and isinstance(_lfmts, list):
                                _u = next((f.get("url") for f in _lfmts if isinstance(f, dict) and f.get("ext") == "json3" and f.get("url")), "")
                                if _u:
                                    yt_subs_urls[_lk] = _u
                    if yt_subs_urls:
                        alt_lang_key = _pick_youtube_subtitle_lang(
                            {k: [] for k in yt_subs_urls}, title="", video_lang=det_cc_lang, description=""
                        )
                        if alt_lang_key and alt_lang_key != yt_lang:
                            alt_url = yt_subs_urls.get(alt_lang_key, "")
                            alt_lines = _download_json3_subtitles(alt_url, alt_lang_key) if alt_url else None
                            # Signed YouTube subtitle URLs expire after ~6h; refresh once on HTTP 403/410!
                            if not alt_lines:
                                _ref_subs_out: dict = {}
                                fetch_youtube_human_subtitles(args.video_id, subs_out=_ref_subs_out)
                                for _rk, _rfmts in (_ref_subs_out.get("subtitles") or {}).items():
                                    if isinstance(_rk, str) and _rk.lower() != "live_chat" and isinstance(_rfmts, list):
                                        _ru = next((f.get("url") for f in _rfmts if isinstance(f, dict) and f.get("ext") == "json3" and f.get("url")), "")
                                        if _ru:
                                            yt_subs_urls[_rk] = _ru
                                alt_lang_key = _pick_youtube_subtitle_lang(
                                    {k: [] for k in yt_subs_urls}, title="", video_lang=det_cc_lang, description=""
                                ) or alt_lang_key
                                alt_url = yt_subs_urls.get(alt_lang_key, "")
                                alt_lines = _download_json3_subtitles(alt_url, alt_lang_key) if alt_url else None
                            if alt_lines:
                                alt_lines = _sanitize_subtitle_lines(alt_lines)
                                if alt_lines and _sub_lang_matches_audio_lang(alt_lang_key, alt_lines, det_cc_lang):
                                    print(
                                        f"[Lyrics] Switched translated YouTube CC ({yt_lang}) -> audio-matched track ({alt_lang_key}, audio={det_cc_lang}).",
                                        file=sys.stderr,
                                        flush=True,
                                    )
                                    yt_lines = alt_lines
                                    yt_lang = alt_lang_key
                                    switched_cc = True
                    if not switched_cc:
                        cc_covers_vocals = False
                        print(
                            f"[Lyrics] Rejected translated YouTube CC (sub={yt_lang}/{cc_script_l} vs sung audio={det_cc_lang}, p={det_cc_prob:.2f}).",
                            file=sys.stderr,
                            flush=True,
                        )

            uncov_head_cc = 0.0
            uncov_tail_cc = 0.0
            if cc_covers_vocals and len(db_prof_yt) > 0 and step_yt > 0:
                cov_thr = _adaptive_vocal_threshold_db(db_prof_yt, margin_db=2.0)
                active_mask = db_prof_yt > cov_thr
                total_active_frames = int(np.sum(active_mask))
                if total_active_frames >= int(15.0 / step_yt):
                    covered_mask = np.zeros(len(db_prof_yt), dtype=bool)
                    for ln in yt_lines:
                        i0 = max(0, int((float(ln["start"]) - 1.0) / step_yt))
                        i1 = min(len(db_prof_yt), int((float(ln["end"]) + 1.0) / step_yt) + 1)
                        covered_mask[i0:i1] = True
                    cov_ratio = float(np.sum(active_mask & covered_mask)) / max(1, total_active_frames)
                    if cov_ratio < 0.55:
                        cc_covers_vocals = False
                        print(f"[Lyrics] Skipping partial YouTube CC (vocal coverage={cov_ratio:.2f} < 0.55)", file=sys.stderr, flush=True)
                    else:
                        h_idx = max(0, int((float(yt_lines[0]["start"]) - 2.5) / step_yt))
                        t_idx = min(len(db_prof_yt), int((float(yt_lines[-1]["end"]) + 3.5) / step_yt))
                        uncov_head_cc = float(np.sum(active_mask[:h_idx])) * step_yt if h_idx > 0 else 0.0
                        uncov_tail_cc = float(np.sum(active_mask[t_idx:])) * step_yt if t_idx < len(db_prof_yt) else 0.0

            def _get_prefetched_official() -> tuple[Optional[list[dict]], list[str], str]:
                nonlocal prefetched_official
                if prefetched_official is None:
                    prefetched_official = fetch_official_lyrics(
                        title, duration, yt_desc,
                        yt_track=yt_track, yt_artist=yt_artist, yt_channel=yt_channel,
                        meta_out=prefetched_official_meta,
                    )
                return prefetched_official

            # 1) Unified Duet Source Fusion: if CC has <2 speaker tags on a collaboration video or a video whose
            # description has duet tags, check official sources first so untagged CC never strips duet roles!
            cc_upgraded_to_duet = False
            if cc_covers_vocals and _pool_duet_tag_count([ln.get("text", "") for ln in yt_lines]) < 2:
                desc_has_duet = bool(yt_desc and _has_verified_duet_tags(extract_lyrics_from_description(yt_desc)))
                if _is_collab_duet_title(full_title_hint, yt_artist, yt_channel) or desc_has_duet:
                    cand_sync, cand_off, cand_src = _get_prefetched_official()
                    cc_plain = [ln.get("text", "") for ln in yt_lines]
                    if cand_off and _has_verified_duet_tags(cand_off) and _sources_represent_same_song(cc_plain, cand_off, min_completeness=0.75):
                        cc_upgraded_to_duet = True
                        print(
                            f"[Lyrics] Upgraded untagged YouTube CC -> speaker-tagged official lyrics ({cand_src}).",
                            file=sys.stderr,
                            flush=True,
                        )

            # 2) Story-MV Unsubtitled Encore Reprise Recovery (runs BEFORE Truncated-CC replacement so an Official Story MV
            # whose human CC covers 100% of the studio song 0..T1 and then has a 50s spoken drama break + unsubtitled 4th
            # chorus reprise keeps human CC AND appends the reprise, instead of throwing away CC for a 3-chorus studio sheet!).
            enc_recovered = False
            if cc_covers_vocals and not cc_upgraded_to_duet and uncov_tail_cc >= 12.0 and len(audio_16k_yt) >= 16000 * 30:
                _, cand_off_enc, _ = _get_prefetched_official()
                cc_clean_enc = clean_lyric_lines([ln.get("text", "") for ln in yt_lines])
                enc_pool = (
                    cand_off_enc
                    if (cand_off_enc and cc_clean_enc and _pools_are_same_song(cc_clean_enc, cand_off_enc))
                    else cc_clean_enc
                )
                enc_lines = _recover_unsubtitled_mv_encore_tail(
                    yt_lines, enc_pool, audio_16k_yt, db_prof_yt, step_yt, args.device_mode
                )
                if enc_lines:
                    print(
                        f"[Lyrics] Recovered {len(enc_lines)} unsubtitled MV encore chorus line(s) after {yt_lines[-1]['end']:.1f}s.",
                        file=sys.stderr,
                        flush=True,
                    )
                    yt_lines = list(yt_lines) + enc_lines
                    enc_recovered = True
                    if len(db_prof_yt) > 0 and step_yt > 0:
                        cov_thr_e = _adaptive_vocal_threshold_db(db_prof_yt, margin_db=2.0)
                        t_idx_e = min(len(db_prof_yt), int((float(yt_lines[-1]["end"]) + 3.5) / step_yt))
                        uncov_tail_cc = float(np.sum((db_prof_yt > cov_thr_e)[t_idx_e:])) * step_yt if t_idx_e < len(db_prof_yt) else 0.0

            # 3) Truncated YouTube CC Completeness Upgrade: when CC still leaves >=9.0s active singing uncovered (or skipped
            # mid-song verses proved by _cand_truncates_same_song even after tail encore check) AND official lyrics are more complete:
            if cc_covers_vocals and not cc_upgraded_to_duet and (uncov_tail_cc >= 9.0 or uncov_head_cc >= 9.0 or enc_recovered):
                _, cand_off_cmp, cand_src_cmp = _get_prefetched_official()
                cc_clean_cmp = clean_lyric_lines([ln.get("text", "") for ln in yt_lines])
                if cand_off_cmp and cc_clean_cmp and _pools_are_same_song(cc_clean_cmp, cand_off_cmp):
                    cc_chars = sum(len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) for x in cc_clean_cmp)
                    off_chars = sum(len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) for x in cand_off_cmp)
                    tail_missing = False
                    if uncov_tail_cc >= 9.0:
                        # Also detect missing repeated final choruses (where CC's last line matches official's last line
                        # ONLY because Chorus 2 and Chorus 3 end on the same phrase, while official has >=12% & >=16 more chars!)
                        if off_chars >= max(cc_chars + 16, int(cc_chars * 1.12)):
                            tail_missing = True
                        elif not any(_lyric_similarity(cand_off_cmp[-1], x) >= 0.65 for x in cc_clean_cmp[-3:]):
                            match_tail_idxs = [
                                k_o for k_o, o_ln in enumerate(cand_off_cmp)
                                if _lyric_similarity(o_ln, cc_clean_cmp[-1]) >= 0.70
                            ]
                            if match_tail_idxs:
                                last_k = match_tail_idxs[-1]
                                rem_lines = cand_off_cmp[last_k + 1 :]
                                rem_chars = sum(len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) for x in rem_lines)
                                tail_missing = (len(rem_lines) >= 2 and rem_chars >= 6)
                            else:
                                tail_missing = (off_chars >= cc_chars + 10)
                    elif enc_recovered and _cand_truncates_same_song(cand_off_cmp, cc_clean_cmp):
                        tail_missing = True
                    head_missing = False
                    if uncov_head_cc >= 9.0 and not any(_lyric_similarity(cand_off_cmp[0], x) >= 0.65 for x in cc_clean_cmp[:3]):
                        match_head_idxs = [
                            k_o for k_o, o_ln in enumerate(cand_off_cmp)
                            if _lyric_similarity(o_ln, cc_clean_cmp[0]) >= 0.70
                        ]
                        if match_head_idxs:
                            first_k = match_head_idxs[0]
                            pre_lines = cand_off_cmp[:first_k]
                            pre_chars = sum(len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) for x in pre_lines)
                            head_missing = (len(pre_lines) >= 2 and pre_chars >= 6)
                        else:
                            head_missing = (off_chars >= cc_chars + 10)
                    if off_chars >= cc_chars + 6 and (tail_missing or head_missing):
                        cc_covers_vocals = False
                        print(
                            f"[Lyrics] Upgrading truncated YouTube CC (uncov_head={uncov_head_cc:.1f}s, "
                            f"uncov_tail={uncov_tail_cc:.1f}s) -> complete official lyrics ({cand_src_cmp}).",
                            file=sys.stderr,
                            flush=True,
                        )

            if cc_covers_vocals and not cc_upgraded_to_duet and len(audio_16k_yt) > 0:
                # Unified Scaffold Shift Calibration for Layer 1 YouTube Human CC (parity with Tier-0 YRC & Layer-2 LRC):
                # Theatrical/VEVO/broadcast CCs frequently carry a constant +/-1.5..4s master-cut offset relative to the
                # YouTube video audio. Calibrating that global offset BEFORE Stage-2 CTC ensures `low_conf_distorted`,
                # `exploded`, and dual-track duet alignment operate on true acoustic time (zero +2.5s mid-song drift!).
                yt_cal_lines = yt_lines
                if len(yt_lines) >= 10 and len(audio_16k_yt) >= 16000 * 20:
                    audio_dur_yt = len(audio_16k_yt) / 16000.0
                    db20_yt = _compute_db_profile_20ms(audio_16k_yt, 0.02)
                    thr20_yt = _adaptive_vocal_threshold_db(db20_yt, margin_db=0.0) if len(db20_yt) > 0 else -40.0
                    cand_shifts_yt = (
                        _estimate_fft_vocal_shift_candidates(
                            yt_lines, audio_dur_yt, db20_yt, (db20_yt > thr20_yt),
                            max_shift_sec=10.0, use_words=False, first_onset=onset_yt,
                        )
                        if len(db20_yt) >= 250
                        else [0.0]
                    )
                    if all(abs(c_s) >= 0.20 for c_s in cand_shifts_yt):
                        cand_shifts_yt.append(0.0)
                    best_shift_yt, yt_ph_ok, yt_ph_st = _select_and_verify_scaffold_shift(
                        yt_lines, cand_shifts_yt, audio_16k_yt, device_mode=args.device_mode,
                        max_drift_sec=1.60, min_mean_ctc=0.055, allow_fine_refine=True,
                    )
                    if yt_ph_ok and best_shift_yt is not None and abs(best_shift_yt) > 0.35:
                        print(
                            f"[Lyrics] Calibrated Layer 1 YouTube CC global shift {best_shift_yt:+.2f}s "
                            f"(cands={cand_shifts_yt}, stats={yt_ph_st}).",
                            file=sys.stderr,
                            flush=True,
                        )
                        shifted_yt: list[dict] = []
                        for ln_y in yt_lines:
                            ns_y = max(0.0, round(float(ln_y["start"]) + best_shift_yt, 2))
                            ne_y = min(audio_dur_yt, max(ns_y + 0.35, round(float(ln_y["end"]) + best_shift_yt, 2)))
                            new_ln_y = {**ln_y, "start": ns_y, "end": ne_y}
                            if ln_y.get("words"):
                                new_ln_y["words"] = [
                                    {
                                        **w_y,
                                        "start": round(max(ns_y, min(ne_y, float(w_y["start"]) + best_shift_yt)), 3),
                                        "end": round(max(ns_y, min(ne_y, float(w_y["end"]) + best_shift_yt)), 3),
                                    }
                                    for w_y in ln_y["words"]
                                ]
                            shifted_yt.append(new_ln_y)
                        yt_cal_lines = shifted_yt
                update("running", 65, "精修歌詞時間軸...")
                yt_ref, yt_eng = _refine_stage2_words(
                    yt_cal_lines, audio_16k_yt, db_prof_yt, step_yt, args.device_mode, onset_yt,
                    max_pad_sec=1.5, require_all_windows=True,
                    sub_lang=yt_lang, meta_lang=yt_video_lang,
                    progress_cb=lambda cur_w, tot_w: update("running", 65 + int(28 * cur_w / max(1, tot_w)), f"精修歌詞時間軸 ({cur_w}/{tot_w})..."),
                    title_hint=full_title_hint,
                )
                if yt_eng and len(yt_ref) >= 4:
                    # Two-factor Post-CTC Story MV / Studio Chatter Trim: uses true 20ms CTC vocal bounds
                    # to strip up to 4 contiguous pre/post-song spoken dialogue lines separated from the singing
                    # body by >=4.2s silence (or fast speech rate) AND verified absent from official lyrics!
                    if len(yt_ref) >= 6:
                        def _is_post_ctc_speech_edge(lines_cur: list[dict], is_head: bool) -> bool:
                            if len(lines_cur) < 6:
                                return False
                            ln_c = lines_cur[0] if is_head else lines_cur[-1]
                            dur_c = max(0.05, float(ln_c["end"]) - float(ln_c["start"]))
                            gap_c = (
                                (float(lines_cur[1]["start"]) - float(ln_c["end"]))
                                if is_head
                                else (float(ln_c["start"]) - float(lines_cur[-2]["end"]))
                            )
                            syl_c = max(1.0, estimate_syllable_units(ln_c.get("text", "")))
                            if gap_c >= 4.2 and dur_c <= 2.4 and (dur_c / syl_c) <= 0.24:
                                return True
                            return False

                        if _is_post_ctc_speech_edge(yt_ref, True) or _is_post_ctc_speech_edge(yt_ref, False):
                            _, cand_off_ch, _ = _get_prefetched_official()
                            cc_texts_ch = [ln.get("text", "") for ln in yt_ref]
                            if cand_off_ch and _sources_represent_same_song(cc_texts_ch, cand_off_ch, min_completeness=0.70):
                                for _ in range(4):
                                    if len(yt_ref) < 6:
                                        break
                                    if not _is_post_ctc_speech_edge(yt_ref, False):
                                        break
                                    t_norm = _norm_lyrics_cmp(yt_ref[-1].get("text", ""))
                                    in_off_t = any(
                                        (t_norm and t_norm in _norm_lyrics_cmp(x)) or _lyric_similarity(yt_ref[-1]["text"], x) >= 0.45
                                        for x in cand_off_ch[-4:]
                                    )
                                    if in_off_t:
                                        break
                                    yt_ref = yt_ref[:-1]
                                for _ in range(4):
                                    if len(yt_ref) < 6:
                                        break
                                    if not _is_post_ctc_speech_edge(yt_ref, True):
                                        break
                                    h_norm = _norm_lyrics_cmp(yt_ref[0].get("text", ""))
                                    in_off_h = any(
                                        (h_norm and h_norm in _norm_lyrics_cmp(x)) or _lyric_similarity(yt_ref[0]["text"], x) >= 0.45
                                        for x in cand_off_ch[:4]
                                    )
                                    if in_off_h:
                                        break
                                    yt_ref = yt_ref[1:]
                    # Unified Post-CTC Fast-Path Health Gate (blocks both phonetic collapse & severe geometric distortion!)
                    yt_health_ok, yt_health_st = _check_post_ctc_fast_path_health(
                        yt_ref, yt_cal_lines, min_median_ctc=0.06
                    )
                    if yt_health_ok:
                        return _emit_lyrics_result(
                            "youtube_sub_ctc" if yt_eng == "ctc" else "youtube_sub_qwen3",
                            "同步字幕",
                            yt_ref,
                            audio_ref=audio_16k_yt,
                            db_ref=db_prof_yt,
                            step_ref=step_yt,
                        )
                    print(
                        f"[Lyrics] Layer 1 youtube_sub_ctc rejected by unified health gate (stats={yt_health_st}); "
                        "falling through to full Stage-1 + Stage-2 alignment.",
                        file=sys.stderr,
                        flush=True,
                    )
            # Stage-2 skipped -> keep these exact human YouTube lines ONLY if they cover vocals and weren't upgraded!
            if cc_covers_vocals and not cc_upgraded_to_duet:
                yt_human_official_lines = clean_lyric_lines([ln["text"] for ln in yt_lines])
        elif yt_lines and force_ai:
            # P0-7: Under force_ai ("AI 對齊"), skip Layer 1 fast-path so full re-alignment runs, but keep human CC
            # as a verified fallback pool ONLY if Layer 2 DB lookup finds nothing (e.g. indie/unlisted tracks)!
            yt_force_ai_fallback_lines = clean_lyric_lines([ln["text"] for ln in yt_lines])

        # Layer 2: Generic parallel official lyrics lookup (Multi-Song Title Set -> LRCLIB + NetEase + YT Desc)
        update("running", 25, "搜尋歌詞中...")
        explicit_medley_kw = bool(re.search(r"(\bmashup\b|\bmedley\b|串燒|串烧|組曲|组曲|聯唱|联唱)", title or "", re.IGNORECASE))
        has_mashup_kw = explicit_medley_kw or (
            (duration == 0.0 or duration >= 330.0)
            and (bool(MASHUP_KEYWORDS_RE.search(title)) or bool(LONG_ONLY_MASHUP_KEYWORDS_RE.search(title)))
        )
        bracket_count_title = len(re.findall(r"《[^》]{1,48}》|「[^」]{1,48}」|『[^』]{1,48}』", title or ""))
        is_mashup_title = has_mashup_kw or (bracket_count_title >= 3) or (
            (duration == 0.0 or duration >= 330.0) and bool(re.search(r"》\s*《|」\s*「|』\s*『", title or ""))
        )
        multi_song_pools: list[list[str]] = []
        official_meta: dict = {}
        if yt_human_official_lines:
            lrc_synced, official_lines, lrc_src = None, yt_human_official_lines, "YouTube Human Subtitles"
            official_meta["artist_matched"] = True
        elif prefetched_official is not None:
            lrc_synced, official_lines, lrc_src = prefetched_official
            official_meta.update(prefetched_official_meta)
        else:
            multi_song_pools = fetch_multi_song_lyrics_from_title(title, duration, yt_artist=yt_artist)
            if multi_song_pools:
                lrc_synced = None
                official_lines = [ln for pool in multi_song_pools for ln in pool]
                lrc_src = f"Multi-Song Official ({len(multi_song_pools)} songs)"
                official_meta["artist_matched"] = True
            else:
                # Only skip single-song lookup when explicit mashup/medley keywords exist (not mere 3-bracket show titles!)
                lrc_synced, official_lines, lrc_src = (
                    (None, [], "")
                    if has_mashup_kw
                    else fetch_official_lyrics(
                        title, duration, yt_desc,
                        yt_track=yt_track, yt_artist=yt_artist, yt_channel=yt_channel,
                        meta_out=official_meta,
                    )
                )

        # Only return raw line-only LRC if vocals.mp3 is unavailable; otherwise ALWAYS acoustically align
        # against THIS video's actual vocals (eliminates MV-vs-Spotify intro offsets and fake 8s 0-word sweeps!).
        if lrc_synced and not force_ai and not vocals_path.exists():
            return _emit_lyrics_result("lrclib_exact", "同步歌詞", lrc_synced, audio_ref=None)

        if not vocals_path.exists():
            raise RuntimeError("請先開啟唱 K 伴奏")

        audio_16k, db_profile, step_sec, first_onset = (
            cached_vocal_profile if cached_vocal_profile is not None else detect_vocal_energy_profile(vocals_path)
        )

        # First-Principles Pure-Instrumental / No-Vocal Acoustic Gate:
        # Prevents guitar-backing / karaoke / off-vocal tracks (0% singing vocals, e.g. TSoyXHCvoVU) from
        # force-aligning 90+ official lines into 5s of guitar bleed as 96 overlapping 0.15s garbage lines!
        is_pure_inst, inst_stats = _is_pure_instrumental_audio(db_profile, step_sec)
        if is_pure_inst:
            audio_dur_inst = len(audio_16k) / 16000.0 if len(audio_16k) > 0 else duration
            print(
                f"[Lyrics] Pure-instrumental / no-vocal stem detected (stats={inst_stats}); bypassing forced alignment.",
                file=sys.stderr,
                flush=True,
            )
            if lrc_synced and len(lrc_synced) >= 6:
                lrc_end_i = float(lrc_synced[-1]["end"])
                if audio_dur_inst <= 0.0 or (lrc_end_i <= audio_dur_inst + 20.0 and abs(lrc_end_i - audio_dur_inst) <= max(45.0, audio_dur_inst * 0.25)):
                    clean_inst_lrc = []
                    for ln in lrc_synced:
                        ns = round(max(0.0, float(ln["start"])), 2)
                        ne = round(min(audio_dur_inst if audio_dur_inst > 0 else lrc_end_i, max(ns + 0.35, float(ln["end"]))), 2)
                        if ne <= ns:
                            continue
                        ws_i = ln.get("words") or _even_words_for_line(ln.get("text", ""), ns, ne)
                        clean_inst_lrc.append({"start": ns, "end": ne, "text": ln["text"], "words": ws_i})
                    if len(clean_inst_lrc) >= 6:
                        return _emit_lyrics_result(
                            "instrumental_lrc_sync", "純伴奏同步歌詞", clean_inst_lrc,
                            audio_ref=None, db_ref=db_profile, step_ref=step_sec, quality_override="official",
                        )
            notice_end = round(min(12.0, max(4.0, audio_dur_inst * 0.15)), 2) if audio_dur_inst > 0 else 8.0
            notice_txt = "純音樂／純伴奏影片（未偵測到原唱人聲）"
            return _emit_lyrics_result(
                "instrumental_no_vocals",
                "純伴奏",
                [{"start": 0.5, "end": notice_end, "text": notice_txt, "words": _even_words_for_line(notice_txt, 0.5, notice_end)}],
                audio_ref=None,
                db_ref=db_profile,
                step_ref=step_sec,
                quality_override="official",
            )

        # First-Principles Semantic Identity & Divergent-Sibling Disambiguation Gate:
        # Fires whenever:
        #   (a) official DB lyrics matched without full artist certainty (`artist_matched=False`), OR
        #   (b) divergent same-artist/same-title sibling pools exist (`alt_pools`, e.g. Cantonese vs Mandarin K歌之王!), OR
        #   (c) title explicitly signals a parody/rewrite/alternate-language version (`PARODY_OR_ALT_LANG_RE`)!
        # Runs ONE cached 2-window unbiased vocal probe (reused cleanly in Layer 3B if rejected!).
        cached_semantic_probe: Optional[list[dict]] = None
        cached_probe_lang_info: dict = {}
        alt_pools = official_meta.get("alt_pools") or []
        is_parody_or_alt_title = bool(PARODY_OR_ALT_LANG_RE.search(title or ""))
        need_semantic_check = bool(
            official_lines
            and len(audio_16k) >= 16000 * 10
            and (
                (not official_meta.get("artist_matched"))
                or bool(alt_pools)
                or is_parody_or_alt_title
            )
        )
        if need_semantic_check:
            update("running", 32, "驗證歌詞人聲中...")
            cached_semantic_probe = fast_probe_transcribe_for_rescue(
                audio_16k, first_onset, args.device_mode,
                title_hint=full_title_hint,
                db_profile=db_profile, step_sec=step_sec,
                lang_out=cached_probe_lang_info,
            )
            if alt_pools:
                # Score primary pool + every divergent sibling pool against actual sung vocals and pick the true match!
                all_cands = [
                    {"lines": official_lines, "synced": lrc_synced, "source": lrc_src, "is_primary": True}
                ] + [
                    {"lines": ap["lines"], "synced": ap.get("synced"), "source": ap.get("source", ""), "is_primary": False}
                    for ap in alt_pools
                    if ap.get("lines")
                ]
                scored_cands: list[tuple[bool, float, dict, dict]] = []
                for c_item in all_cands:
                    cand_req_all = bool(is_parody_or_alt_title and not PARODY_OR_ALT_LANG_RE.search(c_item.get("source") or ""))
                    c_ok, c_st = _probe_matches_official_lyrics(
                        cached_semantic_probe, c_item["lines"], require_all_windows=cand_req_all
                    )
                    scored_cands.append((c_ok, float(c_st.get("score") or 0.0), c_item, c_st))
                passing = [x for x in scored_cands if x[0]]
                if passing:
                    # Prefer passing candidate with highest semantic match score (primary keeps small tie bonus 0.02);
                    # when top-2 sibling candidates are close (<0.08 apart), break ties with fast 2-slice MMS_FA CTC!
                    passing.sort(key=lambda x: (x[1] + (0.02 if x[2]["is_primary"] else 0.0)), reverse=True)
                    best_ok, best_sc_p, best_c, best_st = passing[0]
                    if len(passing) >= 2 and abs(passing[0][1] - passing[1][1]) < 0.08 and len(audio_16k) >= 16000 * 25:
                        audio_dur_sib = len(audio_16k) / 16000.0
                        w_s1 = max(first_onset, audio_dur_sib * 0.15)
                        w_e1 = min(audio_dur_sib, w_s1 + 22.0)
                        w_s2 = max(w_e1 + 2.0, audio_dur_sib * 0.55)
                        w_e2 = min(audio_dur_sib, w_s2 + 22.0)
                        ctc_tie_scores: list[tuple[float, tuple]] = []
                        for p_item in passing[:2]:
                            p_lns = p_item[2]["lines"]
                            p_lang = detect_lyrics_language(p_lns)
                            if p_lang == "zh" and cached_probe_lang_info.get("lang") == "yue":
                                p_lang = "yue"
                            n_pl = len(p_lns)
                            s1_txt = " ".join(p_lns[max(0, int(n_pl * 0.10)) : max(4, int(n_pl * 0.30))])
                            s2_txt = " ".join(p_lns[max(0, int(n_pl * 0.50)) : max(6, int(n_pl * 0.72))])
                            specs_t = [(w_s1, w_e1, s1_txt)] + ([(w_s2, w_e2, s2_txt)] if w_e2 - w_s2 >= 8.0 else [])
                            c_val = _score_text_with_mms_ctc(audio_16k, specs_t, device_mode=args.device_mode, lang_hint=p_lang)
                            ctc_tie_scores.append((float(c_val or 0.0), p_item))
                        if ctc_tie_scores[1][0] >= ctc_tie_scores[0][0] + 0.05:
                            best_ok, best_sc_p, best_c, best_st = ctc_tie_scores[1][1]
                            print(
                                f"[Lyrics] Sibling MMS_FA CTC tiebreaker selected {best_c['source']} "
                                f"(ctc={ctc_tie_scores[1][0]:.3f} vs {ctc_tie_scores[0][0]:.3f}).",
                                file=sys.stderr,
                                flush=True,
                            )
                    if not best_c["is_primary"]:
                        print(
                            f"[Lyrics] Sibling disambiguation switched ({lrc_src}) -> ({best_c['source']}, score={best_sc_p:.3f}, stats={best_st}).",
                            file=sys.stderr,
                            flush=True,
                        )
                        official_lines = best_c["lines"]
                        lrc_synced = best_c["synced"]
                        lrc_src = best_c["source"]
                elif (not official_meta.get("artist_matched")) or is_parody_or_alt_title:
                    print(
                        f"[Lyrics] Semantic Identity Gate rejected all sibling candidates ({lrc_src}); routing to Shazam / Phrase Rescue.",
                        file=sys.stderr,
                        flush=True,
                    )
                    lrc_synced = None
                    official_lines = []
                    lrc_src = ""
            else:
                req_all_single = bool(is_parody_or_alt_title and not PARODY_OR_ALT_LANG_RE.search(lrc_src or ""))
                sem_ok, sem_stats = _probe_matches_official_lyrics(
                    cached_semantic_probe, official_lines, require_all_windows=req_all_single
                )
                if not sem_ok:
                    print(
                        f"[Lyrics] Semantic Identity Gate rejected lyrics ({lrc_src}, stats={sem_stats}); "
                        "routing to Shazam / Phrase Rescue / real-voice alignment.",
                        file=sys.stderr,
                        flush=True,
                    )
                    lrc_synced = None
                    official_lines = []
                    lrc_src = ""

        # P0-7 Ground-Truth Video Text Authority under force_ai ("AI 對齊"):
        # Always run full acoustic Stage-1 + Stage-2 alignment under force_ai, while NEVER throwing away
        # audio-verified, full-coverage human YouTube subtitles in favor of censored/abridged Mainland NetEase DB!
        if yt_force_ai_fallback_lines and yt_lines:
            det_fb_lang = (cached_probe_lang_info.get("lang") or "")
            if not det_fb_lang and len(audio_16k) >= 16000 * 10:
                cc_script_fb = detect_lyrics_language(yt_force_ai_fallback_lines, sub_lang=yt_lang)
                det_fb_lang, _ = _detect_sung_audio_language(
                    audio_16k, db_profile, step_sec, first_onset, args.device_mode, expected_lang=cc_script_fb
                )
            cc_lang_ok_fb = (not det_fb_lang) or _sub_lang_matches_audio_lang(yt_lang, yt_lines, det_fb_lang)
            cc_cov_ok_fb = True
            if cc_lang_ok_fb and len(db_profile) > 0 and step_sec > 0:
                cov_thr_fb = _adaptive_vocal_threshold_db(db_profile, margin_db=2.0)
                act_m_fb = db_profile > cov_thr_fb
                tot_act_fb = int(np.sum(act_m_fb))
                if tot_act_fb >= int(15.0 / step_sec):
                    cov_m_fb = np.zeros(len(db_profile), dtype=bool)
                    for ln in yt_lines:
                        i0_fb = max(0, int((float(ln["start"]) - 1.0) / step_sec))
                        i1_fb = min(len(db_profile), int((float(ln["end"]) + 1.0) / step_sec) + 1)
                        cov_m_fb[i0_fb:i1_fb] = True
                    cov_r_fb = float(np.sum(act_m_fb & cov_m_fb)) / max(1, tot_act_fb)
                    h_fb = max(0, int((float(yt_lines[0]["start"]) - 2.5) / step_sec))
                    t_fb = min(len(db_profile), int((float(yt_lines[-1]["end"]) + 3.5) / step_sec))
                    uncov_h_fb = float(np.sum(act_m_fb[:h_fb])) * step_sec if h_fb > 0 else 0.0
                    uncov_t_fb = float(np.sum(act_m_fb[t_fb:])) * step_sec if t_fb < len(db_profile) else 0.0
                    if cov_r_fb < 0.70 or uncov_h_fb >= 9.0 or uncov_t_fb >= 9.0:
                        cc_cov_ok_fb = False
            if cc_lang_ok_fb and not official_lines:
                official_lines = yt_force_ai_fallback_lines
                lrc_src = "YouTube Human Subtitles (force_ai fallback)"
            elif (
                cc_lang_ok_fb
                and cc_cov_ok_fb
                and official_lines
                and not lrc_src.startswith("YouTube Description")
                and not lrc_src.startswith("Multi-Song")
                and _sources_represent_same_song(official_lines, yt_force_ai_fallback_lines, min_completeness=0.90)
                and not _cand_truncates_same_song(official_lines, yt_force_ai_fallback_lines)
                and not (_has_verified_duet_tags(official_lines) and _pool_duet_tag_count(yt_force_ai_fallback_lines) < 2)
                and len(yt_force_ai_fallback_lines) <= int(len(official_lines) * 1.25)
            ):
                cc_ch_fb = sum(len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) for x in yt_force_ai_fallback_lines)
                off_ch_fb = sum(len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) for x in official_lines)
                if cc_ch_fb >= int(off_ch_fb * 0.94) and (
                    lrc_src.startswith("NetEase") or _cand_truncates_same_song(yt_force_ai_fallback_lines, official_lines)
                ):
                    print(
                        f"[Lyrics] force_ai kept uncensored human YouTube CC ({len(yt_force_ai_fallback_lines)}L) "
                        f"over DB ({lrc_src}, {len(official_lines)}L) for full acoustic alignment.",
                        file=sys.stderr,
                        flush=True,
                    )
                    official_lines = yt_force_ai_fallback_lines
                    lrc_src = "YouTube Human Subtitles (Official)"

        # Tier 0 (Studio Commercial Word-Level NetEase YRC): instant millisecond KTV timing when verified
        # against THIS video's actual vocals by all 6 strict acoustic + phonetic gates (blocks Story MVs & live edits!).
        if lrc_synced and not force_ai and len(lrc_synced) >= 6 and len(audio_16k) > 0:
            is_word_timed_yrc = sum(1 for ln in lrc_synced if ln.get("words")) >= max(6, int(0.85 * len(lrc_synced)))
            if is_word_timed_yrc:
                verified_yrc = _verify_and_shift_yrc_against_vocals(
                    lrc_synced, audio_16k, db_profile, step_sec, first_onset, device_mode=args.device_mode
                )
                if verified_yrc and len(verified_yrc) >= 6:
                    return _emit_lyrics_result(
                        "netease_yrc_verified", "同步歌詞", verified_yrc,
                        audio_ref=audio_16k, db_ref=db_profile, step_ref=step_sec,
                    )

        # Fast-path acoustic alignment when we have studio/live LRC scaffold (~2.0s total with 20ms CTC!):
        # Uses the SAME Unified Scaffold Verification Contract as Tier-0 YRC:
        #   1) Multi-peak signed FFT shift candidates (+ 0.0s & onset)
        #   2) 2-slice MMS_FA phonetic + tempo-drift shift selection & fine refinement
        #   3) Symmetric vocal coverage check (spoken-intro safe!)
        #   4) Post-CTC phonetic + geometric health gate (blocks crushed/stretched/ripped collapse!)
        if lrc_synced and not force_ai and len(lrc_synced) >= 4 and len(audio_16k) > 0:
            audio_dur = len(audio_16k) / 16000.0
            db20_lrc = _compute_db_profile_20ms(audio_16k, 0.02)
            thr20_lrc = _adaptive_vocal_threshold_db(db20_lrc, margin_db=0.0) if len(db20_lrc) > 0 else -40.0
            cand_shifts_lrc = (
                _estimate_fft_vocal_shift_candidates(
                    lrc_synced, audio_dur, db20_lrc, (db20_lrc > thr20_lrc),
                    max_shift_sec=12.0, use_words=False, first_onset=first_onset,
                )
                if len(db20_lrc) >= 250
                else [round(first_onset - float(lrc_synced[0]["start"]), 3), 0.0]
            )
            best_shift_lrc, lrc_ph_ok, lrc_ph_st = _select_and_verify_scaffold_shift(
                lrc_synced, cand_shifts_lrc, audio_16k, device_mode=args.device_mode,
                max_drift_sec=1.60, min_mean_ctc=0.055, allow_fine_refine=True,
            )
            if not lrc_ph_ok or best_shift_lrc is None:
                print(
                    f"[Lyrics] Layer 2 LRC rejected by unified phonetic/drift gate (cands={cand_shifts_lrc}, stats={lrc_ph_st}); "
                    "falling through to full Stage-1 + Stage-2 alignment.",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                eff_shift = best_shift_lrc if abs(best_shift_lrc) > 0.25 else 0.0
                lrc_covers_audio, _ = _check_synced_scaffold_vocal_coverage(
                    lrc_synced, eff_shift, audio_dur, db_profile, step_sec, min_active_sec=15.0
                )
                if abs(best_shift_lrc) <= 12.0 and lrc_covers_audio:
                    shifted_lrc = []
                    for ln in lrc_synced:
                        ns = max(0.0, round(float(ln["start"]) + eff_shift, 2))
                        ne = min(audio_dur, max(ns + 0.5, round(float(ln["end"]) + eff_shift, 2)))
                        shifted_lrc.append({"start": ns, "end": ne, "text": ln["text"], "words": []})
                    update("running", 65, "精修歌詞時間軸...")
                    s2_lines, s2_eng = _refine_stage2_words(
                        shifted_lrc, audio_16k, db_profile, step_sec, args.device_mode, first_onset,
                        max_pad_sec=2.5, require_all_windows=True,
                        sub_lang=yt_lang, meta_lang=yt_video_lang,
                        progress_cb=lambda cur_w, tot_w: update("running", 65 + int(28 * cur_w / max(1, tot_w)), f"精修歌詞時間軸 ({cur_w}/{tot_w})..."),
                        title_hint=full_title_hint,
                    )
                    if s2_eng and len(s2_lines) >= 4:
                        lrc_health_ok, lrc_health_st = _check_post_ctc_fast_path_health(
                            s2_lines, shifted_lrc, min_median_ctc=0.07
                        )
                        if lrc_health_ok:
                            return _emit_lyrics_result(
                                "lrclib_ctc_align" if s2_eng == "ctc" else "lrclib_qwen3_align",
                                "同步歌詞",
                                s2_lines,
                                audio_ref=audio_16k,
                                db_ref=db_profile,
                                step_ref=step_sec,
                            )
                        print(
                            f"[Lyrics] Layer 2 lrclib_ctc_align rejected by unified health gate (stats={lrc_health_st}); "
                            "falling through to full Stage-1 + Stage-2 alignment.",
                            file=sys.stderr,
                            flush=True,
                        )

        # Layer 2B: Automatic Shazam audio fingerprinting when title did NOT resolve >=2 multi-song pools or found nothing.
        # Merges deduplicated Shazam pools with any existing title pool instead of wiping out already-found lyrics!
        shazam_tried = False
        shazam_tracks: list[dict] = []
        if (is_mashup_title and len(multi_song_pools) < 2) or not official_lines:
            update("running", 35, "辨識歌曲中...")
            shazam_tried = True
            shz_lines, shazam_tracks = shazam_scan_and_fetch_lyrics(
                audio_16k, db_profile, step_sec, inst_path=inst_path, scan_mashup=is_mashup_title
            )
            if shz_lines:
                shz_pools = [tr["official_lines"] for tr in shazam_tracks if tr.get("official_lines")]
                # Post-Shazam Semantic Identity Gate: Shazam fingerprints the INSTRUMENTAL backing track, so any
                # parody, rewritten-lyrics cover, or cross-language translyric cover (e.g. '中国語歌ってみた', '粵語改詞')
                # matches the original backing track! Verify single-song Shazam lyrics against sung vocals before adopting.
                shz_sem_accepted = True
                if not is_mashup_title and len(shz_pools) <= 1 and len(audio_16k) >= 16000 * 10:
                    if cached_semantic_probe is None:
                        cached_semantic_probe = fast_probe_transcribe_for_rescue(
                            audio_16k, first_onset, args.device_mode,
                            title_hint=full_title_hint,
                            db_profile=db_profile, step_sec=step_sec,
                            lang_out=cached_probe_lang_info,
                        )
                    shz_sem_ok, shz_sem_st = _probe_matches_official_lyrics(
                        cached_semantic_probe, shz_lines, require_all_windows=is_parody_or_alt_title
                    )
                    if not shz_sem_ok:
                        shz_sem_accepted = False
                        print(
                            f"[Lyrics] Semantic Identity Gate rejected Shazam backing-track lyrics (stats={shz_sem_st}); "
                            "routing rewritten/translyric cover to Phrase Rescue / real-voice alignment.",
                            file=sys.stderr,
                            flush=True,
                        )
                if shz_sem_accepted:
                    if shz_pools:
                        merged_pools = list(multi_song_pools)
                        seen_sigs = {"|".join(p[:3]) for p in merged_pools if p}
                        for sp in shz_pools:
                            sig = "|".join(sp[:3])
                            if sig and sig not in seen_sigs:
                                seen_sigs.add(sig)
                                merged_pools.append(sp)
                        multi_song_pools = merged_pools
                        official_lines = [ln for p in multi_song_pools for ln in p]
                    elif not multi_song_pools:
                        official_lines = shz_lines

        # Layer 3A (BEST): 2-Stage Forced Alignment of 100% REAL official lyrics!
        # Stage 1: stable-ts global scaffold (handles repeated choruses, live skipped verses, mashups).
        # Stage 2: 20ms Multilingual CTC Forced Aligner (MMS_FA, ~2s GPU / ~5s CPU; Qwen3 fallback only if unavailable).
        if official_lines:
            update("running", 50, "對齊歌詞中...")
            is_multi_song_mashup = is_mashup_title or len(shazam_tracks) >= 2 or len(multi_song_pools) >= 2
            lang_out: dict = {}
            ai_lines, used_dev, used_live = align_official_lyrics_with_stable_ts(
                vocals_path, audio_16k, db_profile, step_sec, official_lines,
                args.device_mode, first_onset, prefer_live=is_multi_song_mashup,
                inst_path=inst_path, shazam_already_tried=(shazam_tried or len(multi_song_pools) >= 2),
                initial_song_pools=(multi_song_pools if multi_song_pools else None),
                sub_lang=yt_lang, meta_lang=yt_video_lang, lang_out=lang_out,
                title_hint=f"{title} {yt_artist}".strip(),
                same_song_editions=(official_meta.get("same_song_editions") or None),
                progress_cb=_make_stage_progress_cb(50, 79, "對齊歌詞中..."),
                device_cb=_set_device_used,
            )
            s2_eng = ""
            if not ai_lines and lang_out.get("official_rejected"):
                update("running", 70, "偵測到改詞版本，改用 AI 實聽轉錄...")
                fb_lines, fb_dev = fallback_free_transcribe(
                    vocals_path, args.device_mode, db_profile, step_sec, first_onset,
                    title_hint=full_title_hint, audio_16k=audio_16k,
                    detected_lang=(lang_out.get("lang") or cached_probe_lang_info.get("lang") or ""),
                    desc_hint=yt_desc, sub_lang=yt_lang, meta_lang=yt_video_lang,
                    device_cb=_set_device_used,
                )
                if fb_lines:
                    fb_lines, fb_s2 = _refine_stage2_words(
                        fb_lines, audio_16k, db_profile, step_sec, args.device_mode, first_onset,
                        sub_lang=yt_lang, meta_lang=yt_video_lang,
                        detected_lang=(lang_out.get("lang") or cached_probe_lang_info.get("lang") or ""),
                        title_hint=full_title_hint,
                    )
                    src = _format_free_asr_source(fb_dev, fb_s2)
                    return _emit_lyrics_result(src, "同步歌詞", fb_lines, audio_ref=audio_16k, db_ref=db_profile, step_ref=step_sec)
            if ai_lines:
                update("running", 82, "精修歌詞時間軸...")
                ai_lines, s2_eng = _refine_stage2_words(
                    ai_lines, audio_16k, db_profile, step_sec, args.device_mode, first_onset,
                    sub_lang=yt_lang, meta_lang=yt_video_lang, detected_lang=lang_out.get("lang", ""),
                    progress_cb=lambda cur_w, tot_w: update("running", 82 + int(14 * cur_w / max(1, tot_w)), f"精修歌詞時間軸 ({cur_w}/{tot_w})..."),
                    title_hint=full_title_hint,
                )
                if s2_eng == "ctc":
                    # Native video-authored lyrics (uploader's own YouTube Description / Human Subtitles) already match
                    # THIS exact video: keep global collapse check (med_sc < 0.10), skip local Case-B Qwen3-ASR rewrite
                    # so heavy-vocoder/auto-tune choruses never waste 5.5GB VRAM or risk corrupting official text!
                    allow_local_arb = not (
                        (lrc_src or "").startswith("YouTube Description")
                        or (lrc_src or "").startswith("YouTube Human Subtitles")
                    )
                    ai_lines, arb_rejected, arb_patched = _arbitrate_low_confidence_spans_with_qwen3_asr(
                        ai_lines, audio_16k, db_profile, step_sec, args.device_mode, first_onset,
                        title_hint=full_title_hint,
                        allow_local_patch=allow_local_arb,
                    )
                    if arb_rejected:
                        update("running", 86, "偵測到改詞版本，改用 AI 實聽轉錄...")
                        fb_lines, fb_dev = fallback_free_transcribe(
                            vocals_path, args.device_mode, db_profile, step_sec, first_onset,
                            title_hint=full_title_hint, audio_16k=audio_16k,
                            detected_lang=(lang_out.get("lang") or cached_probe_lang_info.get("lang") or ""),
                            desc_hint=yt_desc, sub_lang=yt_lang, meta_lang=yt_video_lang,
                        )
                        if fb_lines:
                            fb_lines, fb_s2 = _refine_stage2_words(
                                fb_lines, audio_16k, db_profile, step_sec, args.device_mode, first_onset,
                                sub_lang=yt_lang, meta_lang=yt_video_lang, title_hint=full_title_hint,
                            )
                            ai_lines = fb_lines
                            s2_eng = fb_s2
                            used_dev = fb_dev
                            src = _format_free_asr_source(fb_dev, fb_s2)
                            return _emit_lyrics_result(src, "同步歌詞", ai_lines, audio_ref=audio_16k, db_ref=db_profile, step_ref=step_sec)
            if len(shazam_tracks) >= 2:
                src = "mashup_ctc_align" if s2_eng == "ctc" else ("mashup_qwen3_align" if s2_eng == "qwen3" else "mashup_shazam_align")
            elif used_live:
                src = "live_ctc_align" if s2_eng == "ctc" else ("live_qwen3_align" if s2_eng == "qwen3" else "live_anchored_align")
            else:
                src = "ctc_forced_align" if s2_eng == "ctc" else ("qwen3_forced_align" if s2_eng == "qwen3" else "forced_align")
            label = "同步歌詞"
        else:
            # Layer 3B: Fast 48s vocal probe -> Phrase Rescue BEFORE ever paying for full-song CPU free transcription!
            update("running", 45, "辨識歌曲中...")
            probe_segs = (
                cached_semantic_probe
                if cached_semantic_probe is not None
                else fast_probe_transcribe_for_rescue(
                    audio_16k, first_onset, args.device_mode,
                    title_hint=full_title_hint,
                    db_profile=db_profile, step_sec=step_sec,
                    lang_out=cached_probe_lang_info,
                )
            )
            rescued_pools = (
                search_official_lyrics_pools_by_sung_phrases(probe_segs, artist_hint=f"{title} {yt_artist}".strip())
                if len(probe_segs) >= 2
                else []
            )
            fallback_ai_lines: list[dict] = []
            if not rescued_pools:
                update("running", 55, "辨識歌詞中...")
                fallback_ai_lines, used_dev = fallback_free_transcribe(
                    vocals_path, args.device_mode, db_profile, step_sec, first_onset,
                    title_hint=full_title_hint, audio_16k=audio_16k,
                    detected_lang=(cached_probe_lang_info.get("lang") or ""),
                    desc_hint=yt_desc, sub_lang=yt_lang, meta_lang=yt_video_lang,
                )
                rescued_pools = (
                    search_official_lyrics_pools_by_sung_phrases(fallback_ai_lines, artist_hint=f"{title} {yt_artist}".strip())
                    if len(fallback_ai_lines) >= 4
                    else []
                )
            rescued_lines = [ln for p in rescued_pools for ln in p]
            ai_lines = []
            if rescued_lines:
                update("running", 75, "對齊歌詞中...")
                lang_out_r: dict = {}
                rescued_aligned, used_dev, _ = align_official_lyrics_with_stable_ts(
                    vocals_path, audio_16k, db_profile, step_sec, rescued_lines,
                    args.device_mode, first_onset, prefer_live=(len(rescued_pools) >= 2),
                    inst_path=inst_path, shazam_already_tried=True,
                    initial_song_pools=(rescued_pools if len(rescued_pools) >= 2 else None),
                    sub_lang=yt_lang, meta_lang=yt_video_lang, lang_out=lang_out_r,
                    title_hint=full_title_hint,
                    progress_cb=_make_stage_progress_cb(75, 86, "對齊歌詞中..."),
                    device_cb=_set_device_used,
                )
                if rescued_aligned and not lang_out_r.get("official_rejected"):
                    ai_lines = rescued_aligned
                    update("running", 88, "精修歌詞時間軸...")
                    ai_lines, s2_eng_r = _refine_stage2_words(
                        ai_lines, audio_16k, db_profile, step_sec, args.device_mode, first_onset,
                        sub_lang=yt_lang, meta_lang=yt_video_lang, detected_lang=lang_out_r.get("lang", ""),
                        title_hint=full_title_hint,
                    )
                    if s2_eng_r == "ctc":
                        ai_lines, arb_rej_r, _ = _arbitrate_low_confidence_spans_with_qwen3_asr(
                            ai_lines, audio_16k, db_profile, step_sec, args.device_mode, first_onset,
                            title_hint=full_title_hint,
                        )
                        if arb_rej_r:
                            if not fallback_ai_lines:
                                update("running", 90, "偵測到改詞版本，改用 AI 實聽轉錄...")
                                fallback_ai_lines, used_dev = fallback_free_transcribe(
                                    vocals_path, args.device_mode, db_profile, step_sec, first_onset,
                                    title_hint=full_title_hint, audio_16k=audio_16k,
                                    detected_lang=(lang_out_r.get("lang") or cached_probe_lang_info.get("lang") or ""),
                                    desc_hint=yt_desc, sub_lang=yt_lang, meta_lang=yt_video_lang,
                                )
                            if fallback_ai_lines:
                                ai_lines = fallback_ai_lines
                    if ai_lines is not fallback_ai_lines:
                        src = "ctc_phrase_rescue_align" if s2_eng_r == "ctc" else ("qwen3_phrase_rescue_align" if s2_eng_r == "qwen3" else "phrase_rescue_align")
                else:
                    if not fallback_ai_lines:
                        update("running", 78, "辨識歌詞中...")
                        fallback_ai_lines, used_dev = fallback_free_transcribe(
                            vocals_path, args.device_mode, db_profile, step_sec, first_onset,
                            title_hint=full_title_hint, audio_16k=audio_16k,
                            detected_lang=(lang_out_r.get("lang") or cached_probe_lang_info.get("lang") or ""),
                            desc_hint=yt_desc, sub_lang=yt_lang, meta_lang=yt_video_lang,
                        )
                    ai_lines = fallback_ai_lines
            if not ai_lines and fallback_ai_lines:
                ai_lines = fallback_ai_lines
            if not rescued_lines or (ai_lines is fallback_ai_lines):
                s2_eng_w = ""
                if ai_lines:
                    ai_lines, s2_eng_w = _refine_stage2_words(
                        ai_lines, audio_16k, db_profile, step_sec, args.device_mode, first_onset,
                        sub_lang=yt_lang, meta_lang=yt_video_lang,
                        detected_lang=(cached_probe_lang_info.get("lang") or ""),
                        title_hint=full_title_hint,
                    )
                src = _format_free_asr_source(used_dev, s2_eng_w)
            label = "同步歌詞"

        if not ai_lines:
            raise RuntimeError("暫未能對齊歌詞")

        return _emit_lyrics_result(src, label, ai_lines, audio_ref=audio_16k, db_ref=db_profile, step_ref=step_sec)
    except Exception as exc:
        update("error", 0, "暫未能載入歌詞", error=str(exc))
        print(f"[LyricsWorker Error] {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        hb_stop.set()


if __name__ == "__main__":
    raise SystemExit(main())
