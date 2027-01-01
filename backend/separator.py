import atexit
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Optional

from atomic_io import acquire_lock_with_heartbeat as _acquire_lock_with_heartbeat
from atomic_io import write_json_atomic as _write_json_atomic
from logger import CloudSyncedLogger
from storage import GoogleDriveStorage, find_rclone_exe
from worker import classify_worker_error, summarize_worker_stderr

MODELS: Dict[str, Dict[str, str]] = {
    "pure": {
        "label": "純伴奏 (MelBand RoFormer Inst FVX)",
        "filename": "mel_band_roformer_instrumental_fvx_gabox.ckpt",
        "description": "伴奏優先旗艦模型，完整保留原曲厚度並乾淨去人聲",
    },
}

BASE_DIR = Path(__file__).resolve().parent
_IS_TEST_MODE = os.environ.get("KARAOKE_TEST_MODE", "").strip() == "1"
if _IS_TEST_MODE:
    _TEST_RUNTIME_DIR = Path(tempfile.mkdtemp(prefix="ytk_test_"))
    atexit.register(lambda: shutil.rmtree(_TEST_RUNTIME_DIR, ignore_errors=True))
    RUNTIME_DIR = _TEST_RUNTIME_DIR
else:
    RUNTIME_DIR = BASE_DIR

CONFIG_FILE = RUNTIME_DIR / "config.json"
GDRIVE_INDEX_FILE = RUNTIME_DIR / "gdrive_index.json"
DEFAULT_CACHE_DIR = RUNTIME_DIR / "cache"
MODEL_DIR = BASE_DIR / "models"
TEMP_DIR = RUNTIME_DIR / "tmp"
JOBS_DIR = TEMP_DIR / "jobs"
WORKER_SCRIPT = BASE_DIR / "worker.py"
LYRICS_WORKER_SCRIPT = BASE_DIR / "lyrics_worker.py"

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000

for d in (DEFAULT_CACHE_DIR, MODEL_DIR, TEMP_DIR, JOBS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def _is_pid_alive(pid: int) -> bool:
    """Return True if an OS process with the given PID is currently running."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == 259  # STILL_ACTIVE
                return False
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False


def _is_active_worker_dir(work_dir: Path) -> bool:
    """Protect live worker & staging temp directories from startup cleanup via .worker.pid liveness."""
    pid_file = work_dir / ".worker.pid"
    if not pid_file.exists():
        return False
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        return _is_pid_alive(pid)
    except Exception:
        return False


_LIVE_PID_FILE_RE = re.compile(r"_pid(\d+)_")
_STAGING_DIR_PREFIXES = ("refine_", "lyrics_", "override_", "hq_upgrade_", "hq_stems_", "sep_stems_")


def _create_pid_staging_dir(prefix: str, video_id: str) -> Path:
    """Create a per-operation temp directory stamped with .worker.pid so concurrent startups never delete live files."""
    d = TEMP_DIR / f"{prefix}_{video_id}_{os.getpid()}_{time.monotonic_ns()}"
    d.mkdir(parents=True, exist_ok=True)
    (d / ".worker.pid").write_text(str(os.getpid()), encoding="utf-8")
    return d


def _is_live_pid_temp_file(path: Path) -> bool:
    """Return True if a top-level temp file carries a live creator _pid<PID>_ marker."""
    m = _LIVE_PID_FILE_RE.search(path.name)
    if not m:
        return False
    try:
        return _is_pid_alive(int(m.group(1)))
    except Exception:
        return False


def _cleanup_staging_hints(*paths: Optional[Path]) -> None:
    """Remove transient hint files and their PID-protected staging dir once consumed."""
    parents: set[Path] = set()
    for p in paths:
        if not p:
            continue
        try:
            if p.parent != TEMP_DIR and p.parent.name.startswith(_STAGING_DIR_PREFIXES):
                parents.add(p.parent)
            if p.exists():
                p.unlink(missing_ok=True)
        except Exception:
            pass
    for parent in parents:
        try:
            remaining = [c for c in parent.iterdir() if c.name != ".worker.pid"]
            if not remaining:
                shutil.rmtree(parent, ignore_errors=True)
        except Exception:
            pass


def _cleanup_stale_temp_entries(temp_dir: Path, jobs_dir: Path, log=None) -> None:
    """Remove orphaned temp dirs/files from dead sessions while preserving any live PID-owned staging dirs/files."""
    if not temp_dir.exists():
        return
    active_job_stems: set[str] = set()
    for p in temp_dir.iterdir():
        if p.name != "jobs" and p.is_dir():
            if _is_active_worker_dir(p):
                parts = p.name.rsplit("_", 2)
                if len(parts) == 3 and parts[1] in MODELS:
                    active_job_stems.add(f"{parts[0]}__{parts[1]}.json")
                if log is not None:
                    log.warning("Startup", f"Preserved live worker temp dir: {p.name}")
                continue
            shutil.rmtree(p, ignore_errors=True)
        elif p.is_file() and p.name.startswith((
            "voc_", "inst_", "pre_voc_", "pre_inst_", "hq_voc_", "hq_inst_",
            "meta_", "hq_upgrade_", "ul_lyrics_",
            "refine_voc_", "refine_inst_", "refine_meta_", "refine_out_", "refine_st_",
            "custom_lyrics_", "ov_voc_", "ov_inst_", "ov_meta_",
        )):
            if _is_live_pid_temp_file(p):
                continue
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
    if jobs_dir.exists():
        for p in jobs_dir.glob("*.json"):
            if p.name in active_job_stems:
                continue
            try:
                p.unlink()
            except Exception:
                pass


def find_ffmpeg_dir() -> Optional[str]:
    found = shutil.which("ffmpeg")
    if found:
        return str(Path(found).parent)
    candidates = [
        Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages",
        Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links",
        Path("C:/ffmpeg/bin"),
        Path("C:/Program Files/ffmpeg/bin"),
    ]
    for root in candidates:
        if not root.exists():
            continue
        if (root / "ffmpeg.exe").exists():
            return str(root)
        for match in root.rglob("ffmpeg.exe"):
            return str(match.parent)
    return None


def query_nvidia_gpu() -> tuple[bool, str, float, float]:
    """Query GPU name and live free/total VRAM via nvidia-smi without importing PyTorch (0 MB VRAM!)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
            creationflags=CREATE_NO_WINDOW,
        ).strip()
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 3:
            return (True, parts[0], float(parts[1]), float(parts[2]))
    except Exception:
        pass
    return (False, "CPU Only", 0.0, 0.0)


class KaraokeSeparatorManager:
    """Zero-VRAM manager with multi-user anti-overload queue, rate limits, and Google Drive cloud cache."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._worker_lock = threading.Lock()
        self._lyrics_lock = threading.Lock()
        self._gpu_compute_lock = threading.Lock()
        self._bg_refine_lock = threading.Lock()
        self._active_procs: Dict[str, subprocess.Popen] = {}
        self._queued_keys: set[str] = set()
        self._bg_uploading_keys: set[str] = set()
        self._rate_history: "OrderedDict[str, list[float]]" = OrderedDict()
        self._lyrics_rate_history: "OrderedDict[str, list[float]]" = OrderedDict()
        self._lyrics_mem_cache: "OrderedDict[str, dict]" = OrderedDict()
        self._lyrics_mem_max = 500
        self._lyrics_gdrive_missing: "OrderedDict[str, float]" = OrderedDict()
        self._lyrics_missing_max = 2000
        self._lyrics_in_progress: set[str] = set()
        self._lyrics_upload_gen: "OrderedDict[str, int]" = OrderedDict()
        self._lyrics_upload_gen_max = 2000
        self._lyrics_upload_epoch: int = 0
        self._lyrics_updated_map: "OrderedDict[str, float]" = OrderedDict()
        self._lyrics_updated_max = 64
        self._hq_upgrade_backoff: Dict[str, float] = {}
        self._hq_upgrade_min_vram_mb = int(os.environ.get("KARAOKE_HQ_UPGRADE_VRAM_MB", "3500"))
        self._pending_lyrics_refinements: "OrderedDict[str, str]" = OrderedDict()
        self._lyrics_refine_max = 200
        self._lyrics_refine_backoff: Dict[str, float] = {}
        self._lyrics_refine_min_vram_mb = int(os.environ.get("KARAOKE_LYRICS_REFINE_VRAM_MB", "4000"))

        self.cuda_available, self.gpu_name, _, _ = query_nvidia_gpu()
        env_mode = os.environ.get("KARAOKE_DEVICE", "auto").strip().lower()
        if env_mode not in ("auto", "gpu", "cpu"):
            env_mode = "auto"
        self.device_mode = env_mode if self.cuda_available else "cpu"
        self.min_free_vram_mb = max(2200, int(os.environ.get("KARAOKE_MIN_FREE_VRAM_MB", "2200")))
        self.ffmpeg_dir = find_ffmpeg_dir()

        # Storage & Overload Protection defaults (persisted in config.json)
        self.cache_dir = DEFAULT_CACHE_DIR
        self.max_cache_mb = 1000
        self.storage_mode = "local"  # "local" | "gdrive"
        self.pause_new_jobs = False
        self.max_queue_size = 3
        self.rate_limit_per_10min = 5
        self.max_clients = 100
        self.max_video_duration_min = 15
        # Optional Zero-Cost Free-Tier Gemini 2.5 Flash lyrics fallback (strictly opt-in; never committed!)
        self.gemini_api_key = ""
        self.gemini_max_daily_calls = 40

        self.gdrive = GoogleDriveStorage(GDRIVE_INDEX_FILE, enable_remote=not _IS_TEST_MODE)
        self.log = CloudSyncedLogger(
            TEMP_DIR,
            find_rclone_exe,
            self.gdrive.is_configured,
            enable_cloud_sync=not _IS_TEST_MODE,
        )
        self._migration_state = {
            "running": False,
            "done": 0,
            "total": 0,
            "freed_mb": 0.0,
            "message": "",
            "error": None,
        }
        self._storage_mode_explicit = False
        self._load_config()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Default to Google Drive cloud mode once connected unless user explicitly saved "local"
        if self.gdrive.is_configured():
            if not self._storage_mode_explicit:
                self.storage_mode = "gdrive"
                self.save_config()
            # Only scan remote on boot if local index is empty; otherwise use instant gdrive_index.json!
            if not self.gdrive.list_items():
                threading.Thread(target=self.gdrive.sync_index_from_remote, daemon=True, name="gdrive-boot-sync").start()
        elif self.storage_mode == "gdrive":
            self.storage_mode = "local"
        self.log.info(
            "Startup",
            f"Backend ready | gpu={self.gpu_name} device_mode={self.device_mode} storage={self.storage_mode} gdrive={self.gdrive.is_configured()}",
        )

        # Clean stale temp jobs & orphaned stem/meta files from prior session (never touch karaoke_live.log* or active workers)
        if not _IS_TEST_MODE:
            _cleanup_stale_temp_entries(TEMP_DIR, JOBS_DIR, log=self.log)

            # Background zero-local-disk reaper: automatically retries & migrates any song stranded on local disk
            # (e.g. after a transient Google Drive 403 rate-limit spike) so local disk ALWAYS returns to 0.0 MB!
            threading.Thread(target=self._bg_gdrive_reaper_loop, daemon=True, name="gdrive-auto-reaper").start()

            # Background idle HQ upgrader: when GPU has ample free VRAM (>= 3.5 GB) and no user jobs are active,
            # silently re-separates older/CPU songs with MelBand RoFormer Inst FVX and replaces them in cache!
            threading.Thread(target=self._bg_gpu_hq_upgrader_loop, daemon=True, name="hq-idle-upgrader").start()

            # Pillar-2 Background Idle Lyrics Refiner: when GPU is idle (>=4 GB free VRAM or Free-Tier Gemini key set),
            # silently upgrades 'draft' ASR lyrics -> 'refined' via dual-model ensemble + cross-chorus self-voting + Pareto gate!
            threading.Thread(target=self._bg_lyrics_refiner_loop, daemon=True, name="lyrics-idle-refiner").start()

    def _put_lyrics_mem(self, video_id: str, data: dict) -> None:
        should_enqueue = False
        with self._lock:
            stamped = dict(data)
            stamped["_mem_cached_at"] = time.time()
            self._lyrics_mem_cache[video_id] = stamped
            self._lyrics_mem_cache.move_to_end(video_id)
            while len(self._lyrics_mem_cache) > self._lyrics_mem_max:
                self._lyrics_mem_cache.popitem(last=False)
            self._lyrics_gdrive_missing.pop(video_id, None)
            qual = str(data.get("quality") or "").strip().lower()
            src = str(data.get("source") or "").strip().lower()
            is_free_asr_src = any(
                src.startswith(p) for p in ("firered2_", "qwen3_cantonese_hk_", "qwen3_asr_", "whisper_")
            )
            is_legacy_free_asr = (not qual) and is_free_asr_src
            if is_legacy_free_asr and not os.environ.get("GEMINI_API_KEY", "").strip():
                # Only auto-enqueue legacy free-ASR tracks for Chinese/Cantonese dual ensemble if their text is Hanzi-dominant
                # (never enqueue pure English/Japanese/Korean legacy tracks into the Chinese-only local refiner).
                sample_txt = "".join(str(x.get("text") or "") for x in (data.get("lines") or [])[:20])
                hanzi_n = len(re.findall(r"[\u4e00-\u9fff]", sample_txt))
                non_zh_n = len(re.findall(r"[\u3040-\u30ff\uac00-\ud7af]", sample_txt))
                alpha_n = len(re.findall(r"[A-Za-z]", sample_txt))
                tot_n = max(1, hanzi_n + non_zh_n + alpha_n)
                if hanzi_n < 4 or non_zh_n >= 4 or (hanzi_n / float(tot_n)) < 0.35:
                    is_legacy_free_asr = False
            # Strict Provenance Invariant (P0-1): NEVER enqueue official/human sources into free-ASR Pillar-2 refiner!
            if (qual == "draft" and (not src or is_free_asr_src)) or is_legacy_free_asr:
                should_enqueue = True
            elif qual in ("refined", "official", "verified") or (src and not is_free_asr_src):
                self._pending_lyrics_refinements.pop(video_id, None)
        if should_enqueue:
            self.enqueue_lyrics_refinement(video_id, "pure")

    def _mark_lyrics_missing(self, video_id: str) -> None:
        with self._lock:
            self._lyrics_gdrive_missing[video_id] = time.time()
            self._lyrics_gdrive_missing.move_to_end(video_id)
            while len(self._lyrics_gdrive_missing) > self._lyrics_missing_max:
                self._lyrics_gdrive_missing.popitem(last=False)

    def _needs_hq_upgrade(self, item: dict) -> bool:
        if item.get("quality_tier") == "cpu_fast":
            return True
        target_model = MODELS.get(item.get("mode", "pure"), {}).get("filename", "")
        return bool(target_model and item.get("model") != target_model)

    def count_pending_hq_upgrades(self) -> int:
        return sum(1 for item in self.list_cache() if self._needs_hq_upgrade(item))

    def _bg_gpu_hq_upgrader_loop(self) -> None:
        time.sleep(30)
        while True:
            upgraded = False
            try:
                upgraded = bool(self._maybe_upgrade_one_cpu_song())
            except Exception as exc:
                self.log.warning("HQUpgrade", f"Idle upgrader loop warning: {str(exc)[:240]}")
            # Process batch promptly (15s pause) when GPU is free; sleep 90s when idle/busy
            time.sleep(15 if upgraded else 90)

    def _maybe_upgrade_one_cpu_song(self) -> bool:
        if self.pause_new_jobs or self.device_mode == "cpu":
            return False
        with self._lock:
            if self._queued_keys or self._lyrics_in_progress or self._migration_state.get("running"):
                return False
        has_gpu, _, free_mb, _ = query_nvidia_gpu()
        if (not has_gpu) or (free_mb < self._hq_upgrade_min_vram_mb):
            return False

        now = time.time()
        with self._lock:
            expired_bo = [k for k, ts in self._hq_upgrade_backoff.items() if ts <= now]
            for k in expired_bo:
                self._hq_upgrade_backoff.pop(k, None)
            backoff_snap = dict(self._hq_upgrade_backoff)
        candidate = None
        for item in self.list_cache():
            if not self._needs_hq_upgrade(item):
                continue
            key = self._job_key(item["video_id"], item["mode"])
            if backoff_snap.get(key, 0.0) > now:
                continue
            candidate = item
            break
        if not candidate:
            return False

        if not self._worker_lock.acquire(blocking=False):
            return False

        vid = candidate["video_id"]
        mode = candidate["mode"]
        key = self._job_key(vid, mode)
        staging_root = _create_pid_staging_dir("hq_upgrade", vid)
        staging_status = staging_root / "status.json"
        pre_voc_hint: Optional[Path] = None
        pre_inst_hint: Optional[Path] = None
        upgraded_ok = False
        try:
            # Re-verify idle state & VRAM right after acquiring lock
            with self._lock:
                if self.pause_new_jobs or self._queued_keys or self._lyrics_in_progress:
                    return False
            has_gpu, _, free_mb, _ = query_nvidia_gpu()
            if (not has_gpu) or (free_mb < self._hq_upgrade_min_vram_mb):
                return False

            self.log.info(
                "HQUpgrade",
                f"Start idle MelBand Inst FVX upgrade for {vid} ({mode}) | free_vram={free_mb:.0f}MB",
            )
            target_url = f"https://www.youtube.com/watch?v={vid}"
            cmd = [
                sys.executable,
                "-u",
                str(WORKER_SCRIPT),
                f"--video-id={vid}",
                f"--mode={mode}",
                f"--url={target_url}",
                "--device-mode=auto",
                "--force-hq",
                f"--max-duration-min={getattr(self, 'max_video_duration_min', 15)}",
                f"--cache-dir={staging_root}",
                f"--status-file={staging_status}",
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR),
                env=os.environ.copy(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS,
            )
            hq_proc_key = f"hq__{key}"
            with self._lock:
                self._active_procs[hq_proc_key] = proc
            try:
                _, stderr_text = proc.communicate(timeout=360)
            except subprocess.TimeoutExpired:
                proc.kill()
                _, stderr_text = proc.communicate()
                with self._lock:
                    self._hq_upgrade_backoff[key] = time.time() + 21600
                self.log.warning("HQUpgrade", f"Timed out upgrading {vid} ({mode}); will retry in 6h")
                return False
            finally:
                with self._lock:
                    self._active_procs.pop(hq_proc_key, None)

            if proc.returncode == 2:
                # VRAM dipped before model load — skip cleanly without backoff
                return False
            if proc.returncode != 0:
                with self._lock:
                    self._hq_upgrade_backoff[key] = time.time() + 21600
                self.log.warning(
                    "HQUpgrade",
                    f"Upgrade skipped for {vid} ({mode}, rc={proc.returncode}), retry in 6h: {summarize_worker_stderr(stderr_text or '', max_chars=400)}",
                )
                return False

            staged_song_dir = staging_root / vid / mode
            if not (staged_song_dir / "instrumental.mp3").exists() or not (staged_song_dir / "vocals.mp3").exists():
                with self._lock:
                    self._hq_upgrade_backoff[key] = time.time() + 21600
                return False

            # Preserve original created_at so library ordering stays intact
            meta_file = staged_song_dir / "meta.json"
            upgraded_meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
            if candidate.get("created_at"):
                upgraded_meta["created_at"] = candidate["created_at"]
            upgraded_meta["quality_tier"] = "gpu_hq"
            upgraded_meta["upgraded_at"] = time.time()
            _write_json_atomic(meta_file, upgraded_meta, stamp_updated_at=False)

            # Prepare hot stem copies inside PID-protected staging dir before uploading/deleting staging
            try:
                hq_stems_dir = _create_pid_staging_dir("hq_stems", vid)
                pre_voc_hint = hq_stems_dir / "vocals.mp3"
                shutil.copy2(staged_song_dir / "vocals.mp3", pre_voc_hint)
                pre_inst_hint = hq_stems_dir / "instrumental.mp3"
                shutil.copy2(staged_song_dir / "instrumental.mp3", pre_inst_hint)
            except Exception:
                _cleanup_staging_hints(pre_voc_hint, pre_inst_hint)
                pre_voc_hint = None
                pre_inst_hint = None

            if self.storage_mode == "gdrive" and self.gdrive.is_configured():
                self.gdrive.upload_song(vid, mode, staged_song_dir, upgraded_meta)
                # Remove any stale local copy if present
                local_dir = self.get_cache_dir(vid, mode)
                if local_dir.exists():
                    shutil.rmtree(local_dir, ignore_errors=True)
            else:
                local_dir = self.get_cache_dir(vid, mode)
                local_dir.mkdir(parents=True, exist_ok=True)
                for fname in ("instrumental.mp3", "vocals.mp3", "meta.json"):
                    src = staged_song_dir / fname
                    if src.exists():
                        os.replace(src, local_dir / fname)

            with self._lock:
                self._hq_upgrade_backoff.pop(key, None)
            self.log.info(
                "HQUpgrade",
                f"Upgraded {vid} ({mode}) -> gpu_hq (MelBand Inst FVX) in {upgraded_meta.get('elapsed_sec', '?')}s",
            )
            self.log.trigger_sync_async()
            upgraded_ok = True
        except Exception as exc:
            with self._lock:
                self._hq_upgrade_backoff[key] = time.time() + 21600
            self.log.warning("HQUpgrade", f"Failed upgrading {vid} ({mode}), retry in 6h: {str(exc)[:240]}")
            return False
        finally:
            self._worker_lock.release()
            shutil.rmtree(staging_root, ignore_errors=True)
            if not upgraded_ok:
                _cleanup_staging_hints(pre_voc_hint, pre_inst_hint)

        # Run optional 20ms CTC lyrics upgrade AFTER releasing _worker_lock so user separation jobs are NEVER blocked!
        # Re-check idle state AND live free VRAM (>= 2200MB required for idle background upgrade): never contend with user GPU load!
        try:
            with self._lock:
                idle_for_lyrics = (
                    not self.pause_new_jobs
                    and not self._queued_keys
                    and not self._lyrics_in_progress
                )
            has_gpu_ly, _, free_mb_ly, _ = query_nvidia_gpu()
            if idle_for_lyrics and self.device_mode != "cpu" and has_gpu_ly and free_mb_ly >= 2200:
                cur_ly = self.get_lyrics(vid, mode)
                cur_src = str(cur_ly.get("source") or "")
                cur_qual = str(cur_ly.get("quality") or "")
                keep_sources = {
                    "netease_yrc_verified",
                    "youtube_sub_ctc", "lrclib_ctc_align",
                    "ctc_forced_align", "live_ctc_align", "mashup_ctc_align",
                    "ctc_phrase_rescue_align", "whisper_ctc_ai",
                    "firered2_ctc_ai", "firered2_ai",
                    "qwen3_cantonese_hk_ctc_ai", "qwen3_cantonese_hk_ai",
                    "qwen3_asr_ctc_ai", "qwen3_asr_ai",
                    "ensemble_firered_koelony_ctc_ai", "ensemble_firered_koelony_ai",
                    "gemini_flash_ctc_ai", "gemini_flash_ai",
                    "verified_ctc_align", "verified_align",
                }
                if cur_qual not in ("verified", "refined") and cur_src not in keep_sources:
                    # Only pass force_ai=True when upgrading an existing legacy source; songs with NO lyrics yet
                    # should still benefit from Tier-0 NetEase YRC & Layer-1 Human CC!
                    self.start_lyrics_generation(
                        vid, mode, force_ai=bool(cur_src),
                        local_vocals_hint=pre_voc_hint, local_inst_hint=pre_inst_hint,
                        meta_hint=upgraded_meta,
                    )
                    pre_voc_hint = None
                    pre_inst_hint = None
        except Exception:
            pass
        finally:
            _cleanup_staging_hints(pre_voc_hint, pre_inst_hint)
        return True

    def _bg_gdrive_reaper_loop(self) -> None:
        time.sleep(20)
        while True:
            try:
                if self.storage_mode == "gdrive" and self.gdrive.is_configured():
                    with self._lock:
                        busy_mig = bool(self._migration_state.get("running"))
                        queued = set(self._queued_keys) | set(self._bg_uploading_keys)
                        busy_lyrics = set(self._lyrics_in_progress)
                    if not busy_mig:
                        local_items = self._list_local_cache()
                        for it in local_items:
                            vid, mode = it["video_id"], it["mode"]
                            jkey = self._job_key(vid, mode)
                            if jkey in queued or vid in busy_lyrics:
                                continue
                            with self._lock:
                                if jkey in self._queued_keys or jkey in self._bg_uploading_keys or vid in self._lyrics_in_progress:
                                    continue
                                self._bg_uploading_keys.add(jkey)
                            local_dir = self.get_cache_dir(vid, mode)
                            if not local_dir.exists():
                                with self._lock:
                                    self._bg_uploading_keys.discard(jkey)
                                continue
                            meta = self.get_meta(vid, mode)
                            try:
                                self.gdrive.upload_song(vid, mode, local_dir, meta)
                                ly = self._lyrics_file(vid)
                                if ly.exists():
                                    if self.gdrive.upload_single_file(vid, mode, ly):
                                        try:
                                            ly.unlink()
                                        except Exception:
                                            pass
                                shutil.rmtree(local_dir, ignore_errors=True)
                                parent = self.cache_dir / vid
                                if parent.exists() and not any(parent.iterdir()):
                                    try:
                                        parent.rmdir()
                                    except Exception:
                                        pass
                                self.log.info("GDrive", f"Auto-reaper uploaded {vid} ({mode}) & freed local disk")
                                self.log.trigger_sync_async()
                            except Exception as exc:
                                self.log.warning("GDrive", f"Auto-reaper will retry {vid} later: {str(exc)[:180]}")
                                time.sleep(15)
                            finally:
                                with self._lock:
                                    self._bg_uploading_keys.discard(jkey)
                        # Orphaned local lyrics.json reaper (P0-9): if stems were already uploaded & deleted,
                        # a failed _bg_upload_lyrics left `cache/{vid}/lyrics.json` stranded outside `_list_local_cache()`.
                        # Retry uploading any orphaned lyrics.json whose song already exists on Google Drive!
                        if self.cache_dir.exists():
                            for vid_dir in list(self.cache_dir.iterdir()):
                                if not vid_dir.is_dir():
                                    continue
                                vid_o = vid_dir.name
                                ly_o = vid_dir / "lyrics.json"
                                if not ly_o.exists():
                                    continue
                                with self._lock:
                                    if vid_o in self._lyrics_in_progress or self._job_key(vid_o, "pure") in self._queued_keys:
                                        continue
                                if self.gdrive.has_song(vid_o, "pure"):
                                    try:
                                        if self.gdrive.upload_single_file(vid_o, "pure", ly_o, remote_name="lyrics.json"):
                                            ly_o.unlink(missing_ok=True)
                                            if vid_dir.exists() and not any(vid_dir.iterdir()):
                                                vid_dir.rmdir()
                                            self.log.info("GDrive", f"Auto-reaper uploaded orphaned lyrics.json for {vid_o}")
                                    except Exception as exc:
                                        self.log.warning("GDrive", f"Orphan lyrics reaper retry later ({vid_o}): {str(exc)[:140]}")
            except Exception:
                pass
            time.sleep(90)

    def _load_config(self) -> None:
        if CONFIG_FILE.exists():
            try:
                cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
                if cfg.get("cache_dir"):
                    p = Path(cfg["cache_dir"])
                    if p.exists() or p.parent.exists():
                        self.cache_dir = p
                if cfg.get("max_cache_mb"):
                    self.max_cache_mb = max(100, int(cfg["max_cache_mb"]))
                if cfg.get("storage_mode") in ("local", "gdrive"):
                    self.storage_mode = cfg["storage_mode"]
                    self._storage_mode_explicit = True
                if "pause_new_jobs" in cfg:
                    self.pause_new_jobs = bool(cfg["pause_new_jobs"])
                if cfg.get("max_queue_size"):
                    self.max_queue_size = max(1, min(20, int(cfg["max_queue_size"])))
                if cfg.get("rate_limit_per_10min"):
                    self.rate_limit_per_10min = max(1, min(50, int(cfg["rate_limit_per_10min"])))
                if cfg.get("max_clients"):
                    self.max_clients = max(5, min(500, int(cfg["max_clients"])))
                if cfg.get("max_video_duration_min"):
                    self.max_video_duration_min = max(1, min(180, int(cfg["max_video_duration_min"])))
                if isinstance(cfg.get("gemini_api_key"), str):
                    self.gemini_api_key = cfg["gemini_api_key"].strip()
                if cfg.get("gemini_max_daily_calls") is not None:
                    self.gemini_max_daily_calls = max(0, min(500, int(cfg["gemini_max_daily_calls"])))
            except Exception:
                pass

    def save_config(self) -> None:
        try:
            payload = {
                "cache_dir": str(self.cache_dir),
                "max_cache_mb": self.max_cache_mb,
                "storage_mode": self.storage_mode,
                "pause_new_jobs": self.pause_new_jobs,
                "max_queue_size": self.max_queue_size,
                "rate_limit_per_10min": self.rate_limit_per_10min,
                "max_clients": self.max_clients,
                "max_video_duration_min": self.max_video_duration_min,
                "gemini_max_daily_calls": self.gemini_max_daily_calls,
            }
            if self.gemini_api_key:
                payload["gemini_api_key"] = self.gemini_api_key
            _write_json_atomic(CONFIG_FILE, payload, stamp_updated_at=False)
        except Exception:
            pass

    def set_cache_dir(self, new_dir: Path) -> None:
        new_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = new_dir
        self.save_config()

    def enforce_cache_limit(self) -> None:
        items = self._list_local_cache()
        total_mb = sum(i["size_mb"] for i in items)
        if total_mb <= self.max_cache_mb:
            return
        for old in reversed(items):
            if total_mb <= self.max_cache_mb * 0.85:
                break
            target = self.get_cache_dir(old["video_id"], old["mode"])
            shutil.rmtree(target, ignore_errors=True)
            total_mb -= old["size_mb"]
            parent = self.cache_dir / old["video_id"]
            if parent.exists() and not any(parent.iterdir()):
                try:
                    parent.rmdir()
                except Exception:
                    pass

    def _job_key(self, video_id: str, mode: str) -> str:
        return f"{video_id}__{mode}"

    def _status_file(self, video_id: str, mode: str) -> Path:
        return JOBS_DIR / f"{video_id}__{mode}.json"

    def get_cache_dir(self, video_id: str, mode: str) -> Path:
        return self.cache_dir / video_id / mode

    def is_local_cached(self, video_id: str, mode: str) -> bool:
        cdir = self.get_cache_dir(video_id, mode)
        return (cdir / "instrumental.mp3").exists() and (cdir / "vocals.mp3").exists()

    def is_cached(self, video_id: str, mode: str) -> bool:
        return self.is_local_cached(video_id, mode) or self.gdrive.has_song(video_id, mode)

    def get_cached_modes(self, video_id: str) -> list[str]:
        return [m for m in MODELS if self.is_cached(video_id, m)]

    def get_meta(self, video_id: str, mode: str) -> dict:
        meta_path = self.get_cache_dir(video_id, mode) / "meta.json"
        if meta_path.exists():
            try:
                return json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return self.gdrive.get_meta(video_id, mode)

    def _read_job_status(self, video_id: str, mode: str) -> Optional[dict]:
        sf = self._status_file(video_id, mode)
        if not sf.exists():
            return None
        try:
            return json.loads(sf.read_text(encoding="utf-8"))
        except Exception:
            return None

    def get_queue_count(self) -> int:
        with self._lock:
            return len(self._queued_keys)

    def list_active_jobs(self) -> list[dict]:
        """Return live separation and lyrics alignment jobs for admin monitoring."""
        with self._lock:
            sep_keys = sorted(self._queued_keys)
            ly_vids = sorted(self._lyrics_in_progress)
        jobs: list[dict] = []
        for key in sep_keys:
            parts = key.split("__", 1)
            vid = parts[0]
            mode = parts[1] if len(parts) > 1 else "pure"
            st = self._read_job_status(vid, mode) or {}
            title = str(st.get("title") or "").strip()
            if not title:
                meta = self.get_meta(vid, mode) or {}
                title = str(meta.get("title") or vid)
            jobs.append({
                "kind": "separate",
                "video_id": vid,
                "mode": mode,
                "title": title[:120],
                "status": str(st.get("status") or "queued"),
                "progress": max(0, min(100, int(st.get("progress") or 0))),
                "stage_text": str(st.get("stage_text") or "排隊處理中...")[:80],
            })
        for vid in ly_vids:
            st = {}
            sf = self._lyrics_status_file(vid)
            if sf.exists():
                try:
                    st = json.loads(sf.read_text(encoding="utf-8"))
                except Exception:
                    st = {}
            meta = self.get_meta(vid, "pure") or {}
            title = str(meta.get("title") or st.get("title") or vid)
            jobs.append({
                "kind": "lyrics",
                "video_id": vid,
                "mode": "pure",
                "title": title[:120],
                "status": str(st.get("status") or "running"),
                "progress": max(0, min(100, int(st.get("progress") or 30))),
                "stage_text": str(st.get("stage_text") or "AI 歌詞對齊中...")[:80],
            })
        return jobs

    def terminate_active_workers(self) -> None:
        """Gracefully terminate all active separation/lyrics worker subprocesses on shutdown."""
        with self._lock:
            procs = list(self._active_procs.values())
            self._active_procs.clear()
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        for p in procs:
            try:
                p.wait(timeout=2)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

    def check_rate_limit(self, client_ip: str) -> bool:
        """Returns True if allowed, False if IP exceeded rate_limit_per_10min (O(1) bounded LRU)."""
        now = time.time()
        window = 600.0
        k = (client_ip or "unknown")[:96]
        with self._lock:
            hist = self._rate_history.get(k)
            if hist is not None:
                self._rate_history.move_to_end(k)
                hist = [t for t in hist if now - t < window]
                if len(hist) >= self.rate_limit_per_10min:
                    self._rate_history[k] = hist
                    return False
                hist.append(now)
                self._rate_history[k] = hist
                return True
            if len(self._rate_history) >= 4096:
                self._rate_history.popitem(last=False)
            self._rate_history[k] = [now]
            return True

    def check_lyrics_rate_limit(self, client_ip: str) -> bool:
        """Dedicated lyrics rate-limit bucket (O(1) bounded LRU, separate from /api/separate)."""
        now = time.time()
        window = 600.0
        cap = max(15, self.rate_limit_per_10min * 3)
        k = (client_ip or "unknown")[:96]
        with self._lock:
            hist = self._lyrics_rate_history.get(k)
            if hist is not None:
                self._lyrics_rate_history.move_to_end(k)
                hist = [t for t in hist if now - t < window]
                if len(hist) >= cap:
                    self._lyrics_rate_history[k] = hist
                    return False
                hist.append(now)
                self._lyrics_rate_history[k] = hist
                return True
            if len(self._lyrics_rate_history) >= 4096:
                self._lyrics_rate_history.popitem(last=False)
            self._lyrics_rate_history[k] = [now]
            return True

    def get_status(self, video_id: str, mode: str) -> dict:
        cached_modes = self.get_cached_modes(video_id)
        if self.is_cached(video_id, mode):
            meta = self.get_meta(video_id, mode)
            q_tier = meta.get("quality_tier") or "gpu_hq"
            m_tag = re.sub(r"[^a-zA-Z0-9]+", "", str(meta.get("model") or ""))[:14]
            c_ts = int(float(meta.get("created_at") or 0))
            ver_parts = [p for p in (q_tier, m_tag, str(c_ts) if c_ts > 0 else "") if p]
            audio_ver = "_".join(ver_parts) or q_tier
            return {
                "video_id": video_id,
                "mode": mode,
                "status": "ready",
                "progress": 100,
                "stage_text": "已就緒，隨時可以開唱",
                "error": None,
                "title": meta.get("title", ""),
                "duration": meta.get("duration", 0),
                "device_used": meta.get("device_used", ""),
                "quality_tier": q_tier,
                "audio_ver": audio_ver,
                "cached": True,
                "cached_modes": cached_modes,
            }

        job_data = self._read_job_status(video_id, mode)
        if job_data:
            job_data["cached"] = False
            job_data["cached_modes"] = cached_modes
            return job_data

        return {
            "video_id": video_id,
            "mode": mode,
            "status": "idle",
            "progress": 0,
            "stage_text": "未處理",
            "error": None,
            "title": "",
            "duration": 0,
            "cached": False,
            "cached_modes": cached_modes,
        }

    def start_separation(self, video_id: str, mode: str, client_ip: str = "127.0.0.1") -> dict:
        if mode not in MODELS:
            raise ValueError(f"Unsupported mode: {mode}")

        if self.is_cached(video_id, mode):
            return self.get_status(video_id, mode)

        key = self._job_key(video_id, mode)
        with self._lock:
            if key in self._queued_keys:
                return self.get_status(video_id, mode)

            if self.pause_new_jobs:
                raise PermissionError("管理員已暫停新歌拆軌（僅供播放現有快取歌曲），請稍後再試。")

            if len(self._queued_keys) >= self.max_queue_size:
                raise OverflowError(f"目前已有 {len(self._queued_keys)} 首歌曲排隊處理中，請等幾十秒再試。")

        if not self.check_rate_limit(client_ip):
            raise OverflowError(f"請求過於頻繁（每 10 分鐘上限 {self.rate_limit_per_10min} 首新歌），請稍後再試。")

        sf = self._status_file(video_id, mode)
        with self._lock:
            # Re-verify inside lock (prevents TOCTOU duplicate workers & queue overflow under concurrent requests!)
            if key in self._queued_keys:
                return self.get_status(video_id, mode)
            if len(self._queued_keys) >= self.max_queue_size:
                raise OverflowError(f"目前已有 {len(self._queued_keys)} 首歌曲排隊處理中，請等幾十秒再試。")
            self._queued_keys.add(key)
            q_pos = len(self._queued_keys)
            init_payload = {
                "video_id": video_id,
                "mode": mode,
                "status": "queued",
                "progress": 4,
                "stage_text": f"排隊處理中（第 {q_pos} 位）..." if q_pos > 1 else "準備處理中...",
                "error": None,
                "title": "",
                "duration": 0,
                "updated_at": time.time(),
            }
            _write_json_atomic(sf, init_payload)

        target_url = f"https://www.youtube.com/watch?v={video_id}"
        t = threading.Thread(
            target=self._run_worker_subprocess,
            args=(video_id, mode, target_url, sf),
            daemon=True,
            name=f"worker-mgr-{video_id}-{mode}",
        )
        t.start()
        return self.get_status(video_id, mode)

    def _acquire_compute_lock(self, status_file: Path, queued_stage_text: str) -> Optional[threading.Lock]:
        """Serialize heavy GPU/CPU worker subprocesses so separation and lyrics never contend on the same GPU."""
        gpu_lock = getattr(self, "_gpu_compute_lock", None)
        if gpu_lock is not None:
            _acquire_lock_with_heartbeat(gpu_lock, status_file, queued_stage_text=queued_stage_text)
        return gpu_lock

    def _read_lyrics_status(self, video_id: str) -> Optional[dict]:
        sf = self._lyrics_status_file(video_id)
        if not sf.exists():
            return None
        try:
            return json.loads(sf.read_text(encoding="utf-8"))
        except Exception:
            return None

    @staticmethod
    def _compute_worker_timeouts(cur_status: dict, effective_mode: str) -> tuple[float, float]:
        """Compute (hard_timeout_sec, stall_timeout_sec) scaled by song duration and CPU-vs-GPU execution."""
        dur = float(cur_status.get("duration") or 0.0)
        dev_used = str(cur_status.get("device_used") or "")
        is_cpu = (effective_mode == "cpu") or ("CPU Fast AI" in dev_used) or ("Dynamic CPU" in dev_used)
        if dur > 0:
            if is_cpu:
                hard_timeout = max(960.0, min(7200.0, dur * 2.2 + 300.0))
            else:
                hard_timeout = max(720.0, min(5400.0, dur * 2.0 + 300.0))
        else:
            hard_timeout = 720.0
        return (hard_timeout, 300.0)

    @staticmethod
    def _compute_lyrics_timeouts(
        dur_sec: float,
        eff_mode: str,
        initial_free_mb: float,
        cur_status: Optional[dict] = None,
    ) -> tuple[float, float]:
        """Compute (hard_timeout_sec, stall_timeout_sec) scaled by duration and CPU-vs-GPU execution."""
        cur_dev = str((cur_status or {}).get("device_used") or "").strip().lower()
        st_txt = str((cur_status or {}).get("stage_text") or "")
        is_cpu_lyrics = (eff_mode == "cpu") or (cur_dev == "cpu") or (initial_free_mb < 4200) or ("cpu" in st_txt.lower())
        if is_cpu_lyrics:
            hard_timeout = float(max(720, min(5400, int(dur_sec * 3.5) + 240))) if dur_sec > 0 else 960.0
        elif initial_free_mb < 6500:
            hard_timeout = float(max(600, min(2100, int(dur_sec * 2.8) + 240))) if dur_sec > 0 else 780.0
        else:
            hard_timeout = float(max(480, min(1800, int(dur_sec * 2.4) + 240))) if dur_sec > 0 else 660.0
        return (hard_timeout, 300.0)

    def _wait_subprocess_with_watchdog(
        self,
        proc: subprocess.Popen,
        *,
        stream,
        read_status_fn,
        compute_limits_fn,
        log_category: str,
        label: str,
        thread_name: str,
        fallback_timeout: float,
        stall_exc_fn,
        timeout_exc_fn,
        active_grace_pct: Optional[int] = None,
    ) -> str:
        """Wait for a worker subprocess while draining its log stream and enforcing heartbeat + progress limits."""
        if not hasattr(proc, "wait") or stream is None:
            try:
                out_a, out_b = proc.communicate(timeout=fallback_timeout)
                return (out_b if stream is getattr(proc, "stderr", None) else out_a) or ""
            except subprocess.TimeoutExpired:
                proc.kill()
                out_a, out_b = proc.communicate()
                stderr_text = (out_b if stream is getattr(proc, "stderr", None) else out_a) or ""
                self.log.error(
                    log_category,
                    f"Worker timeout ({label}) after {int(fallback_timeout)}s | stderr: {summarize_worker_stderr(stderr_text, max_chars=1200)}",
                )
                raise timeout_exc_fn({}, fallback_timeout, fallback_timeout)

        chunks: list[str] = []

        def _drain() -> None:
            try:
                for line in stream:
                    chunks.append(line)
            except Exception:
                pass

        t_drain = threading.Thread(target=_drain, daemon=True, name=thread_name)
        t_drain.start()

        start_mono = time.monotonic()
        last_progress_mono = start_mono
        last_heartbeat_mono = start_mono
        last_progress_sig = None
        last_hb_ts = None
        last_nonempty_cur: dict = {}

        while True:
            try:
                proc.wait(timeout=5.0)
                t_drain.join(timeout=5.0)
                return "".join(chunks)
            except subprocess.TimeoutExpired:
                pass

            cur = read_status_fn() or {}
            if cur:
                last_nonempty_cur = cur
            now_mono = time.monotonic()
            progress_sig = (
                cur.get("status"),
                cur.get("progress"),
                cur.get("stage_text"),
                cur.get("device_used"),
            )
            hb_ts = cur.get("updated_at")
            if progress_sig != last_progress_sig:
                last_progress_sig = progress_sig
                last_progress_mono = now_mono
                last_heartbeat_mono = now_mono
                last_hb_ts = hb_ts
            elif hb_ts is not None and hb_ts != last_hb_ts:
                last_hb_ts = hb_ts
                last_heartbeat_mono = now_mono

            hard_timeout, stall_timeout, progress_stall_limit = compute_limits_fn(
                cur, now_mono - last_heartbeat_mono
            )
            hb_stalled_for = now_mono - last_heartbeat_mono
            progress_stalled_for = now_mono - last_progress_mono
            elapsed_total = now_mono - start_mono
            cur_pct = int(cur.get("progress") or 0)

            if hb_stalled_for > stall_timeout or progress_stalled_for > progress_stall_limit:
                proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
                t_drain.join(timeout=5.0)
                stderr_text = "".join(chunks)
                eff_cur = cur if cur else last_nonempty_cur
                cur_pct = int(eff_cur.get("progress") or cur_pct)
                cur_stage = str(eff_cur.get("stage_text") or "")
                stage_tag = f" stage={cur_pct}%({cur_stage})" if cur_stage else ""
                self.log.error(
                    log_category,
                    f"Worker stalled ({label}){stage_tag} hb_idle={int(hb_stalled_for)}s progress_idle={int(progress_stalled_for)}s | stderr: {summarize_worker_stderr(stderr_text, max_chars=1200)}",
                )
                raise stall_exc_fn(eff_cur, hb_stalled_for, progress_stalled_for)

            active_advancing = (
                active_grace_pct is not None
                and cur_pct >= active_grace_pct
                and hb_stalled_for <= stall_timeout
                and progress_stalled_for <= min(stall_timeout * 0.5, 120.0)
            )
            effective_hard_timeout = (
                min(5400.0, hard_timeout + min(360.0, hard_timeout * 0.5))
                if active_advancing
                else hard_timeout
            )
            if elapsed_total > effective_hard_timeout:
                proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
                t_drain.join(timeout=5.0)
                stderr_text = "".join(chunks)
                eff_cur = cur if cur else last_nonempty_cur
                cur_pct = int(eff_cur.get("progress") or cur_pct)
                cur_stage = str(eff_cur.get("stage_text") or "")
                stage_tag = f" stage={cur_pct}%({cur_stage})" if cur_stage else ""
                self.log.error(
                    log_category,
                    f"Worker timeout ({label}) after {int(elapsed_total)}s{stage_tag} | stderr: {summarize_worker_stderr(stderr_text, max_chars=1200)}",
                )
                raise timeout_exc_fn(eff_cur, effective_hard_timeout, elapsed_total)

    def _wait_worker_with_watchdog(
        self,
        proc: subprocess.Popen,
        video_id: str,
        mode: str,
        effective_mode: str,
    ) -> str:
        """Wait for separation worker while draining stderr and enforcing progress-aware stall + duration limits."""
        def _limits(cur: dict, hb_stalled_for: float) -> tuple[float, float, float]:
            hard_timeout, stall_timeout = self._compute_worker_timeouts(cur, effective_mode)
            dev_used = str(cur.get("device_used") or "")
            cur_stage = str(cur.get("stage_text") or "")
            is_cpu = (effective_mode == "cpu") or ("CPU Fast AI" in dev_used) or ("Dynamic CPU" in dev_used)
            cur_pct = int(cur.get("progress") or 0)
            # Startup/model-load (<42%), initial prepare_mix + chunk 0 (42% / 0%), CPU execution, and parallel
            # VBR FFmpeg encoding (>=90%) can legitimately take >300s under host contention while heartbeat stays alive.
            in_heavy_phase = (cur_pct < 42) or (cur_pct == 42 and "0%" in cur_stage) or (cur_pct >= 90) or is_cpu
            heartbeat_alive = hb_stalled_for <= stall_timeout
            if heartbeat_alive and in_heavy_phase:
                cap_sec = 420.0 if (cur_pct < 42 and not is_cpu) else 540.0
                progress_stall_limit = min(hard_timeout, max(stall_timeout, cap_sec))
            else:
                progress_stall_limit = stall_timeout
            return (hard_timeout, stall_timeout, progress_stall_limit)

        return self._wait_subprocess_with_watchdog(
            proc,
            stream=getattr(proc, "stderr", None),
            read_status_fn=lambda: self._read_job_status(video_id, mode),
            compute_limits_fn=_limits,
            log_category="Separate",
            label=f"{video_id}, {mode}",
            thread_name=f"worker-err-{video_id}",
            fallback_timeout=720.0,
            active_grace_pct=42,
            stall_exc_fn=lambda cur, hb_i, pr_i: RuntimeError("處理程序長時間無回應，已自動中止保護系統資源。"),
            timeout_exc_fn=lambda cur, hard_t, el: RuntimeError(
                f"處理逾時（超過 {max(1, int(round(hard_t / 60.0)))} 分鐘），已自動中止保護系統資源。"
            ),
        )

    def _wait_lyrics_with_watchdog(
        self,
        proc: subprocess.Popen,
        video_id: str,
        dur_sec: float,
        eff_mode: str,
        initial_free_mb: float,
    ) -> str:
        """Wait for lyrics worker while draining output and enforcing heartbeat + stage-progress limits."""
        init_hard, _ = self._compute_lyrics_timeouts(dur_sec, eff_mode, initial_free_mb)

        def _limits(cur: dict, hb_stalled_for: float) -> tuple[float, float, float]:
            hard_timeout, stall_timeout = self._compute_lyrics_timeouts(dur_sec, eff_mode, initial_free_mb, cur)
            cur_pct = int(cur.get("progress") or 0)
            cur_dev = str(cur.get("device_used") or "").strip().lower()
            st_txt = str(cur.get("stage_text") or "").lower()
            is_cpu_phase = (eff_mode == "cpu") or (cur_dev == "cpu") or (initial_free_mb < 4200) or ("cpu" in st_txt)
            heartbeat_alive = hb_stalled_for <= stall_timeout
            # CPU transcription/alignment can take longer between ticks; CUDA Stage-1/2 deadlocks are caught at 240s so CPU retry kicks in promptly.
            in_heavy_phase = cur_pct >= 25
            if heartbeat_alive and in_heavy_phase:
                cap_sec = 600.0 if is_cpu_phase else 240.0
                progress_stall_limit = min(hard_timeout, max(stall_timeout, cap_sec))
            else:
                progress_stall_limit = stall_timeout
            return (hard_timeout, stall_timeout, progress_stall_limit)

        return self._wait_subprocess_with_watchdog(
            proc,
            stream=getattr(proc, "stdout", None),
            read_status_fn=lambda: self._read_lyrics_status(video_id),
            compute_limits_fn=_limits,
            log_category="Lyrics",
            label=video_id,
            thread_name=f"lyrics-out-{video_id}",
            fallback_timeout=init_hard,
            active_grace_pct=25,
            stall_exc_fn=lambda cur, hb_i, pr_i: RuntimeError("歌詞生成逾時"),
            timeout_exc_fn=lambda cur, hard_t, el: RuntimeError("歌詞生成逾時"),
        )

    def _run_worker_subprocess(self, video_id: str, mode: str, target_url: str, status_file: Path) -> None:
        key = self._job_key(video_id, mode)
        try:
            _acquire_lock_with_heartbeat(self._worker_lock, status_file)
            try:
                gpu_lock = self._acquire_compute_lock(status_file, "等候 GPU 資源中...")
                try:
                    has_gpu, gpu_name, free_mb, _ = query_nvidia_gpu()
                    effective_mode = self.device_mode if has_gpu else "cpu"
                    self.log.info(
                        "Separate",
                        f"Start {video_id} ({mode}) mode={effective_mode} free_vram={free_mb:.0f}MB",
                    )

                    # Use --flag=value syntax so YouTube video IDs starting with '-' (e.g. -8HPO9tXnZU) never break argparse!
                    stderr_text = ""
                    proc = None
                    run_mode = effective_mode
                    for sep_try in range(2):
                        cmd = [
                            sys.executable,
                            "-u",
                            str(WORKER_SCRIPT),
                            f"--video-id={video_id}",
                            f"--mode={mode}",
                            f"--url={target_url}",
                            f"--device-mode={run_mode}",
                            f"--max-duration-min={getattr(self, 'max_video_duration_min', 15)}",
                            f"--cache-dir={self.cache_dir}",
                            f"--status-file={status_file}",
                        ]

                        env = os.environ.copy()
                        if run_mode == "cpu":
                            env["CUDA_VISIBLE_DEVICES"] = "-1"

                        # BELOW_NORMAL_PRIORITY_CLASS guarantees zero lag for games/desktop even on CPU!
                        proc = subprocess.Popen(
                            cmd,
                            cwd=str(BASE_DIR),
                            env=env,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            creationflags=CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS,
                        )
                        with self._lock:
                            self._active_procs[key] = proc

                        try:
                            stderr_text = self._wait_worker_with_watchdog(proc, video_id, mode, run_mode)
                            break
                        except RuntimeError as wd_err:
                            if sep_try == 0 and effective_mode == "auto" and not self.pause_new_jobs:
                                cur_snap = self._read_job_status(video_id, mode) or {}
                                cur_dev_used = str(cur_snap.get("device_used") or "")
                                retry_mode = (
                                    "cpu"
                                    if (
                                        int(cur_snap.get("progress") or 0) < 42
                                        or free_mb < 4500
                                        or "Dynamic" in cur_dev_used
                                    )
                                    else "auto"
                                )
                                self.log.warning(
                                    "Separate",
                                    f"Retrying {video_id} ({mode}) in mode={retry_mode} after worker stall: {wd_err}",
                                )
                                run_mode = retry_mode
                                _write_json_atomic(
                                    status_file,
                                    {
                                        "video_id": video_id,
                                        "mode": mode,
                                        "status": "separating",
                                        "progress": 8,
                                        "stage_text": "偵測到系統忙碌，自動切換穩定模式重試中...",
                                        "error": None,
                                        "title": cur_snap.get("title", ""),
                                        "duration": cur_snap.get("duration", 0),
                                        "device_used": retry_mode.upper(),
                                    },
                                )
                                continue
                            raise
                        finally:
                            with self._lock:
                                self._active_procs.pop(key, None)

                    if proc.returncode != 0:
                        cur = self._read_job_status(video_id, mode) or {}
                        stderr_summary = summarize_worker_stderr(stderr_text or "", max_chars=1200)
                        cls_cat, cls_msg, cls_expected = classify_worker_error(stderr_text or "")
                        err_cat = str(cur.get("error_category") or cls_cat)
                        is_expected = bool(cur["expected_rejection"]) if "expected_rejection" in cur else cls_expected
                        user_msg = str(cur.get("error") or cls_msg)
                        if cur.get("status") != "error":
                            cur.update(
                                {
                                    "video_id": video_id,
                                    "mode": mode,
                                    "status": "error",
                                    "error": user_msg,
                                    "error_category": err_cat,
                                    "expected_rejection": is_expected,
                                    "stage_text": f"處理失敗：{user_msg}",
                                    "updated_at": time.time(),
                                }
                            )
                            _write_json_atomic(status_file, cur)
                        if is_expected:
                            safe_detail = stderr_summary.replace("[Worker Error]", "[Worker]")
                            self.log.warning(
                                "Separate",
                                f"Rejected ({video_id}, {mode}, reason={err_cat}): {user_msg} | {safe_detail}",
                            )
                        else:
                            self.log.error(
                                "Separate",
                                f"Worker failed ({video_id}, {mode}, rc={proc.returncode}): {stderr_summary}",
                            )
                        return
                finally:
                    if gpu_lock is not None:
                        gpu_lock.release()

                # Zero-wait instant play: mark 'ready' immediately (serving straight from fast local NVMe SSD!)
                # while uploading compact VBR stems to Google Drive & aligning lyrics IN PARALLEL in background!
                pre_voc_hint: Optional[Path] = None
                pre_inst_hint: Optional[Path] = None
                pre_meta_hint: Optional[dict] = None
                lyrics_started_early = False
                if self.storage_mode == "gdrive" and self.gdrive.is_configured():
                    local_song_dir = self.get_cache_dir(video_id, mode)
                    meta = self.get_meta(video_id, mode)
                    pre_meta_hint = meta
                    upload_done_event = threading.Event()
                    with self._lock:
                        upload_epoch = self._lyrics_upload_epoch
                        upload_vid_gen = self._lyrics_upload_gen.get(video_id, 0)

                    # Snapshot vocals & instrumental into PID-protected temp files so lyrics & Shazam start immediately!
                    local_voc = local_song_dir / "vocals.mp3"
                    local_inst = local_song_dir / "instrumental.mp3"
                    sep_stems_dir: Optional[Path] = None
                    if local_voc.exists() or local_inst.exists():
                        sep_stems_dir = _create_pid_staging_dir("sep_stems", video_id)
                    if local_voc.exists() and sep_stems_dir is not None:
                        try:
                            pre_voc_hint = sep_stems_dir / "vocals.mp3"
                            shutil.copy2(local_voc, pre_voc_hint)
                        except Exception:
                            pre_voc_hint = None
                    if local_inst.exists() and sep_stems_dir is not None:
                        try:
                            pre_inst_hint = sep_stems_dir / "instrumental.mp3"
                            shutil.copy2(local_inst, pre_inst_hint)
                        except Exception:
                            pre_inst_hint = None
                    if sep_stems_dir is not None and not pre_voc_hint and not pre_inst_hint:
                        shutil.rmtree(sep_stems_dir, ignore_errors=True)

                    # Flip to 'ready' IMMEDIATELY so browser plays from local NVMe with ZERO Drive-upload wait!
                    cur = self._read_job_status(video_id, mode) or {}
                    cur.update({"status": "ready", "progress": 100, "stage_text": "伴奏已就緒"})
                    _write_json_atomic(status_file, cur)

                    # Start lyrics alignment in parallel (waits on upload_done_event only before pushing lyrics.json)
                    if pre_voc_hint and pre_voc_hint.exists():
                        try:
                            self.start_lyrics_generation(
                                video_id, mode, force_ai=False,
                                local_vocals_hint=pre_voc_hint, local_inst_hint=pre_inst_hint,
                                meta_hint=pre_meta_hint, upload_done_event=upload_done_event,
                            )
                            lyrics_started_early = True
                            pre_voc_hint = None
                            pre_inst_hint = None
                        except Exception:
                            lyrics_started_early = False

                    with self._lock:
                        self._bg_uploading_keys.add(key)

                    def _bg_upload_and_cleanup(
                        vid: str = video_id,
                        m: str = mode,
                        ldir: Path = local_song_dir,
                        mdata: dict = meta,
                        ev: threading.Event = upload_done_event,
                        ep: int = upload_epoch,
                        vgen: int = upload_vid_gen,
                        jkey: str = key,
                    ) -> None:
                        try:
                            with self._lock:
                                if ep != self._lyrics_upload_epoch or self._lyrics_upload_gen.get(vid, 0) != vgen:
                                    return
                            if not ldir.exists():
                                return
                            self.gdrive.upload_song(vid, m, ldir, mdata)
                            ev.set()
                            # Clean local disk once safely indexed in Google Drive (retry briefly if Windows FileResponse is mid-stream)
                            for _attempt in range(6):
                                if not ldir.exists():
                                    break
                                shutil.rmtree(ldir, ignore_errors=True)
                                if not ldir.exists():
                                    break
                                time.sleep(3.0)
                            parent = self.cache_dir / vid
                            if parent.exists() and not any(parent.iterdir()):
                                try:
                                    parent.rmdir()
                                except Exception:
                                    pass
                            self.log.info("GDrive", f"Uploaded {vid} ({m}) in background & freed local disk")
                            self.log.trigger_sync_async()
                        except Exception as gerr:
                            self.log.error("GDrive", f"Background upload fallback to local ({vid}): {gerr}")
                            self.enforce_cache_limit()
                        finally:
                            ev.set()
                            with self._lock:
                                self._bg_uploading_keys.discard(jkey)

                    threading.Thread(
                        target=_bg_upload_and_cleanup,
                        daemon=True,
                        name=f"gdrive-up-{video_id}",
                    ).start()
                else:
                    pre_meta_hint = self.get_meta(video_id, mode)
                    self.enforce_cache_limit()
                    cur = self._read_job_status(video_id, mode) or {}
                    cur.update({"status": "ready", "progress": 100, "stage_text": "伴奏已就緒"})
                    _write_json_atomic(status_file, cur)
                    self.log.info("Separate", f"Done {video_id} ({mode}) — 100% VRAM reclaimed")
                    self.log.trigger_sync_async()

                # Auto pre-generate lyrics in background if not already overlapped with GDrive upload
                if not lyrics_started_early:
                    try:
                        self.start_lyrics_generation(
                            video_id, mode, force_ai=False,
                            local_vocals_hint=pre_voc_hint, local_inst_hint=pre_inst_hint,
                            meta_hint=pre_meta_hint,
                        )
                    except Exception:
                        _cleanup_staging_hints(pre_voc_hint, pre_inst_hint)
            finally:
                self._worker_lock.release()
        except Exception as exc:
            self.log.error("Separate", f"Exception ({video_id}, {mode}): {exc}")
            cur = self._read_job_status(video_id, mode) or {}
            cur.update(
                {
                    "video_id": video_id,
                    "mode": mode,
                    "status": "error",
                    "error": str(exc),
                    "stage_text": f"處理失敗：{exc}",
                    "updated_at": time.time(),
                }
            )
            try:
                _write_json_atomic(status_file, cur)
            except Exception:
                pass
        finally:
            with self._lock:
                self._queued_keys.discard(key)

    def get_migration_state(self) -> dict:
        with self._lock:
            return dict(self._migration_state)

    def start_migrate_local_to_gdrive(self) -> dict:
        """Start non-blocking background migration of all local cached songs to Google Drive."""
        if not self.gdrive.is_configured():
            raise RuntimeError("尚未連接 Google Drive，請先喺控制台登入 Google Drive。")

        with self._lock:
            if self._migration_state["running"]:
                return dict(self._migration_state)
            local_items = self._list_local_cache()
            # Switch to gdrive mode immediately so any new songs go straight to Google Drive too!
            self.storage_mode = "gdrive"
            self.save_config()

            if not local_items:
                self._migration_state = {
                    "running": False,
                    "done": 0,
                    "total": 0,
                    "freed_mb": 0.0,
                    "message": "已切換至 Google Drive 雲端模式（無本地檔需遷移）",
                    "error": None,
                }
                return dict(self._migration_state)

            self._migration_state = {
                "running": True,
                "done": 0,
                "total": len(local_items),
                "freed_mb": 0.0,
                "message": f"遷移中 0/{len(local_items)} 首...",
                "error": None,
            }

        self.log.info("Migrate", f"Starting background Google Drive migration for {len(local_items)} local songs")
        t = threading.Thread(target=self._run_migration, args=(local_items,), daemon=True, name="gdrive-migrate")
        t.start()
        return self.get_migration_state()

    def _run_migration(self, local_items: list[dict]) -> None:
        done = 0
        freed_mb = 0.0
        errors = []
        total = len(local_items)

        for item in local_items:
            vid = item["video_id"]
            mode = item["mode"]
            title = item.get("title", vid)
            local_dir = self.get_cache_dir(vid, mode)
            if not local_dir.exists():
                done += 1
                continue

            with self._lock:
                self._migration_state["message"] = f"上傳中 ({done + 1}/{total})：{title[:16]}"
            try:
                meta = self.get_meta(vid, mode)
                self.gdrive.upload_song(vid, mode, local_dir, meta)
                # Also upload lyrics.json if present for this video (only unlink on verified success!)
                lf = self._lyrics_file(vid)
                if lf.exists():
                    if self.gdrive.upload_single_file(vid, mode, lf):
                        try:
                            lf.unlink()
                        except Exception:
                            pass
                shutil.rmtree(local_dir, ignore_errors=True)
                parent = self.cache_dir / vid
                if parent.exists() and not any(parent.iterdir()):
                    try:
                        parent.rmdir()
                    except Exception:
                        pass
                done += 1
                freed_mb += float(item.get("size_mb", 0))
                self.log.info("Migrate", f"Uploaded ({done}/{total}) {vid} ({mode}) {item.get('size_mb', 0)}MB")
                with self._lock:
                    self._migration_state["done"] = done
                    self._migration_state["freed_mb"] = round(freed_mb, 2)
                    self._migration_state["message"] = f"已完成 {done}/{total} 首（釋放 {freed_mb:.1f} MB）"
            except Exception as exc:
                err_txt = f"{vid}: {exc}"
                errors.append(err_txt)
                self.log.error("Migrate", f"Failed migrating {err_txt}")

        with self._lock:
            self._migration_state["running"] = False
            self._migration_state["done"] = done
            self._migration_state["freed_mb"] = round(freed_mb, 2)
            if errors:
                self._migration_state["error"] = "; ".join(errors[:2])
                self._migration_state["message"] = f"遷移部分完成 ({done}/{total})，有 {len(errors)} 個錯誤"
            else:
                self._migration_state["error"] = None
                self._migration_state["message"] = f"全部 {done} 首已上 Google Drive（釋放 {freed_mb:.1f} MB）"

        self.log.info("Migrate", self._migration_state["message"])
        self.log.trigger_sync_async()

    def get_vram_mb(self) -> float:
        return 0.0

    def get_vram_free_total_mb(self) -> tuple[float, float]:
        has_gpu, gpu_name, free_mb, total_mb = query_nvidia_gpu()
        if has_gpu:
            self.cuda_available = True
            self.gpu_name = gpu_name
            return (round(free_mb, 1), round(total_mb, 1))
        return (0.0, 0.0)

    def _list_local_cache(self) -> list[dict]:
        items = []
        if not self.cache_dir.exists():
            return items
        for vid_dir in sorted(self.cache_dir.iterdir()):
            if not vid_dir.is_dir():
                continue
            for mode_dir in sorted(vid_dir.iterdir()):
                if not mode_dir.is_dir():
                    continue
                inst = mode_dir / "instrumental.mp3"
                voc = mode_dir / "vocals.mp3"
                if inst.exists() and voc.exists():
                    meta = self.get_meta(vid_dir.name, mode_dir.name)
                    size_bytes = sum(f.stat().st_size for f in mode_dir.glob("*") if f.is_file())
                    model_name = meta.get("model", "")
                    quality_tier = meta.get("quality_tier") or (
                        "cpu_fast" if model_name == "UVR-MDX-NET-Inst_HQ_3.onnx" else "gpu_hq"
                    )
                    items.append(
                        {
                            "video_id": vid_dir.name,
                            "mode": mode_dir.name,
                            "title": meta.get("title", vid_dir.name),
                            "duration": meta.get("duration", 0),
                            "size_mb": round(size_bytes / (1024 * 1024), 2),
                            "created_at": meta.get("created_at", 0),
                            "quality_tier": quality_tier,
                            "model": model_name,
                            "storage": "local",
                            "url": f"https://www.youtube.com/watch?v={vid_dir.name}",
                        }
                    )
        items.sort(key=lambda x: x["created_at"], reverse=True)
        return items

    def list_cache(self) -> list[dict]:
        by_key: Dict[str, dict] = {}
        for item in self.gdrive.list_items():
            by_key[self._job_key(item["video_id"], item["mode"])] = item
        for item in self._list_local_cache():
            by_key[self._job_key(item["video_id"], item["mode"])] = item
        items = list(by_key.values())
        items.sort(key=lambda x: x.get("created_at", 0), reverse=True)
        return items

    def delete_cache(self, video_id: Optional[str] = None, mode: Optional[str] = None) -> int:
        removed = 0
        if video_id:
            target = (self.cache_dir / video_id / mode) if mode else (self.cache_dir / video_id)
            if target.exists() and target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
                removed += 1
            if self.gdrive.is_configured():
                removed += self.gdrive.delete_song(video_id, mode)
            with self._lock:
                self._lyrics_mem_cache.pop(video_id, None)
                self._lyrics_gdrive_missing.pop(video_id, None)
                self._pending_lyrics_refinements.pop(video_id, None)
                self._lyrics_refine_backoff.pop(video_id, None)
                self._bump_lyrics_upload_gen(video_id)
                for m in ([mode] if mode else list(MODELS.keys())):
                    self._hq_upgrade_backoff.pop(self._job_key(video_id, m), None)
            for jf in (self._lyrics_status_file(video_id), self._status_file(video_id, mode or "pure")):
                try:
                    jf.unlink(missing_ok=True)
                except Exception:
                    pass
        else:
            if self.cache_dir.exists():
                for child in self.cache_dir.iterdir():
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                        removed += 1
            if self.gdrive.is_configured():
                removed += self.gdrive.purge_all()
            with self._lock:
                self._lyrics_mem_cache.clear()
                self._lyrics_gdrive_missing.clear()
                self._pending_lyrics_refinements.clear()
                self._lyrics_refine_backoff.clear()
                self._lyrics_upload_gen.clear()
                self._lyrics_upload_epoch += 1
                self._hq_upgrade_backoff.clear()
            for jf in JOBS_DIR.glob("*.json"):
                try:
                    jf.unlink(missing_ok=True)
                except Exception:
                    pass
        return removed

    # -------------------- 3-Layer Hybrid Lyrics (On-Demand) --------------------
    def _bump_lyrics_upload_gen(self, video_id: str) -> int:
        """Increment & LRU-bound per-video lyrics upload generation token (must be called under self._lock)."""
        nxt = self._lyrics_upload_gen.get(video_id, 0) + 1
        self._lyrics_upload_gen[video_id] = nxt
        self._lyrics_upload_gen.move_to_end(video_id)
        while len(self._lyrics_upload_gen) > self._lyrics_upload_gen_max:
            self._lyrics_upload_gen.popitem(last=False)
        self._lyrics_updated_map[video_id] = time.time()
        self._lyrics_updated_map.move_to_end(video_id)
        while len(self._lyrics_updated_map) > self._lyrics_updated_max:
            self._lyrics_updated_map.popitem(last=False)
        return nxt

    def _mark_lyrics_published(self, video_id: str) -> None:
        """Record post-upload publication timestamp so NAS Gateway evicts stale _lyrics_ram AFTER GDrive converges."""
        with self._lock:
            self._lyrics_updated_map[video_id] = time.time()
            self._lyrics_updated_map.move_to_end(video_id)
            while len(self._lyrics_updated_map) > self._lyrics_updated_max:
                self._lyrics_updated_map.popitem(last=False)

    def recent_lyrics_updates(self, window_sec: float = 900.0) -> dict[str, float]:
        """Return recently updated lyrics timestamps (for <=8s automatic NAS Gateway RAM cache eviction)."""
        cutoff = time.time() - window_sec
        with self._lock:
            return {k: round(v, 3) for k, v in self._lyrics_updated_map.items() if v >= cutoff}

    def _lyrics_file(self, video_id: str) -> Path:
        return self.cache_dir / video_id / "lyrics.json"

    def _lyrics_status_file(self, video_id: str) -> Path:
        return JOBS_DIR / f"lyrics__{video_id}.json"

    def clear_lyrics_mem_cache(self, video_id: Optional[str] = None) -> int:
        """Evict cached in-memory lyrics (all or single video_id) so refreshed Google Drive lyrics load immediately."""
        with self._lock:
            if video_id:
                had = int(video_id in self._lyrics_mem_cache)
                self._lyrics_mem_cache.pop(video_id, None)
                self._lyrics_gdrive_missing.pop(video_id, None)
                return had
            cnt = len(self._lyrics_mem_cache)
            self._lyrics_mem_cache.clear()
            self._lyrics_gdrive_missing.clear()
            return cnt

    def get_lyrics(self, video_id: str, mode: str = "pure") -> dict:
        # 1) Ultra-fast bounded LRU in-memory cache (~4KB/song, 0 MB local disk, <1ms response!)
        with self._lock:
            is_running = video_id in self._lyrics_in_progress
            miss_ts = self._lyrics_gdrive_missing.get(video_id)
            is_known_missing = (miss_ts is not None) and ((time.time() - miss_ts) < 300.0)
            if miss_ts is not None and not is_known_missing:
                self._lyrics_gdrive_missing.pop(video_id, None)
            if not is_running:
                mem = self._lyrics_mem_cache.get(video_id)
                if mem and mem.get("lines"):
                    cached_at = float(mem.get("_mem_cached_at") or 0.0)
                    # Soft 600s TTL in Drive mode so externally refreshed Drive lyrics propagate without restart!
                    if self.storage_mode == "gdrive" and cached_at > 0.0 and (time.time() - cached_at) > 600.0:
                        self._lyrics_mem_cache.pop(video_id, None)
                    else:
                        self._lyrics_mem_cache.move_to_end(video_id)
                        clean_mem = {k: v for k, v in mem.items() if k != "_mem_cached_at"}
                        return {"status": "ready", "progress": 100, "stage_text": clean_mem.get("source_label", "歌詞已就緒"), **clean_mem}

        # 2) If worker is currently running, return status immediately without hitting Google Drive!
        sf = self._lyrics_status_file(video_id)
        if is_running and sf.exists():
            try:
                return json.loads(sf.read_text(encoding="utf-8"))
            except Exception:
                pass
        if is_running:
            return {"video_id": video_id, "status": "running", "progress": 10, "stage_text": "對齊歌詞中...", "lines": []}

        # 3) Check local temp lyrics file if present (ONLY when not running so force_ai never serves stale disk lyrics!)
        lf = self._lyrics_file(video_id)
        if not is_running and lf.exists():
            try:
                data = json.loads(lf.read_text(encoding="utf-8"))
                if data.get("lines"):
                    self._put_lyrics_mem(video_id, data)
                    return {"status": "ready", "progress": 100, "stage_text": data.get("source_label", "歌詞已就緒"), **data}
            except Exception:
                pass

        # 4) Fetch once from Google Drive (skip if already known absent this session)
        if (
            not is_running
            and not is_known_missing
            and self.gdrive.is_configured()
            and self.gdrive.has_song(video_id, mode)
        ):
            remote_data = self.gdrive.read_json(video_id, mode, "lyrics.json")
            if remote_data and remote_data.get("lines"):
                self._put_lyrics_mem(video_id, remote_data)
                return {"status": "ready", "progress": 100, "stage_text": remote_data.get("source_label", "歌詞已就緒"), **remote_data}
            else:
                self._mark_lyrics_missing(video_id)

        if sf.exists():
            try:
                return json.loads(sf.read_text(encoding="utf-8"))
            except Exception:
                pass

        return {"video_id": video_id, "status": "idle", "progress": 0, "stage_text": "未生成歌詞", "lines": []}

    def start_lyrics_generation(
        self,
        video_id: str,
        mode: str = "pure",
        force_ai: bool = False,
        local_vocals_hint: Optional[Path] = None,
        local_inst_hint: Optional[Path] = None,
        meta_hint: Optional[dict] = None,
        upload_done_event: Optional[threading.Event] = None,
    ) -> dict:
        def _cleanup_hints():
            for _p in (local_vocals_hint, local_inst_hint):
                if _p and _p.exists():
                    try:
                        _p.unlink()
                    except Exception:
                        pass

        existing = self.get_lyrics(video_id, mode)
        if existing.get("status") == "ready":
            if (not force_ai) or (existing.get("quality") == "verified"):
                _cleanup_hints()
                return existing

        if self.pause_new_jobs:
            _cleanup_hints()
            return {
                "video_id": video_id,
                "status": "error",
                "progress": 0,
                "stage_text": "AI 伺服器休息中，現有歌庫仍可免費唱",
                "error": "AI 伺服器休息中，現有歌庫仍可免費唱",
            }

        with self._lock:
            # Check in-progress BEFORE evicting RAM cache / unlinking disk lyrics (prevents double-click race!)
            if video_id in self._lyrics_in_progress:
                _cleanup_hints()
                return self.get_lyrics(video_id, mode)
            if force_ai:
                self._lyrics_mem_cache.pop(video_id, None)
                self._lyrics_gdrive_missing.pop(video_id, None)
                self._pending_lyrics_refinements.pop(video_id, None)
                self._lyrics_refine_backoff.pop(video_id, None)
                self._bump_lyrics_upload_gen(video_id)
                try:
                    self._lyrics_file(video_id).unlink(missing_ok=True)
                except Exception:
                    pass
            self._lyrics_in_progress.add(video_id)

            sf = self._lyrics_status_file(video_id)
            init = {
                "video_id": video_id,
                "status": "running",
                "progress": 8,
                "stage_text": "對齊歌詞中..." if force_ai else "載入歌詞中...",
                "error": None,
                "updated_at": time.time(),
            }
            _write_json_atomic(sf, init)

        t = threading.Thread(
            target=self._run_lyrics_worker,
            args=(video_id, mode, force_ai, sf, local_vocals_hint, local_inst_hint, meta_hint, upload_done_event),
            daemon=True,
            name=f"lyrics-{video_id}",
        )
        t.start()
        return init

    def _materialize_stem_copy(self, video_id: str, mode: str, filename: str, dest: Path) -> bool:
        """Copy stem from local cache or download from Google Drive into `dest`, verifying non-empty bytes."""
        local_src = self.get_cache_dir(video_id, mode) / filename
        if local_src.exists():
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(local_src, dest)
                if dest.exists() and dest.stat().st_size > 0:
                    return True
            except OSError:
                pass
            try:
                dest.unlink(missing_ok=True)
            except OSError:
                pass
        if self.gdrive.is_configured() and self.gdrive.has_song(video_id, mode):
            if self.gdrive.download_file(video_id, mode, filename, dest):
                return True
        return False

    def _run_lyrics_worker(
        self,
        video_id: str,
        mode: str,
        force_ai: bool,
        status_file: Path,
        local_vocals_hint: Optional[Path] = None,
        local_inst_hint: Optional[Path] = None,
        meta_hint: Optional[dict] = None,
        upload_done_event: Optional[threading.Event] = None,
    ) -> None:
        key = f"lyrics__{video_id}"
        staging_dir: Optional[Path] = None
        try:
            _acquire_lock_with_heartbeat(
                self._lyrics_lock,
                status_file,
                queued_stage_text="排隊對齊歌詞中...",
            )
            try:
                staging_dir = _create_pid_staging_dir("lyrics", video_id)
                local_voc = self.get_cache_dir(video_id, mode) / "vocals.mp3"
                if local_vocals_hint and local_vocals_hint.exists():
                    vocals_path = local_vocals_hint
                else:
                    staged_voc = staging_dir / "vocals.mp3"
                    vocals_path = staged_voc if self._materialize_stem_copy(video_id, mode, "vocals.mp3", staged_voc) else local_voc

                local_inst = self.get_cache_dir(video_id, mode) / "instrumental.mp3"
                if local_inst_hint and local_inst_hint.exists():
                    inst_path = local_inst_hint
                else:
                    staged_inst = staging_dir / "instrumental.mp3"
                    inst_path = staged_inst if self._materialize_stem_copy(video_id, mode, "instrumental.mp3", staged_inst) else local_inst
                out_file = self._lyrics_file(video_id)
                meta = meta_hint if (meta_hint and meta_hint.get("yt_meta_present")) else self.get_meta(video_id, mode)
                # For Drive-cached songs (e.g. Force AI re-align), restore full YouTube track/artist/desc/subs from Drive meta.json!
                if (
                    not (meta and meta.get("yt_meta_present"))
                    and self.gdrive.is_configured()
                    and self.gdrive.has_song(video_id, mode)
                ):
                    remote_meta = self.gdrive.read_json(video_id, mode, "meta.json")
                    if isinstance(remote_meta, dict) and remote_meta:
                        meta = {**(meta or {}), **remote_meta}
                temp_meta_file: Optional[Path] = None
                if meta:
                    try:
                        temp_meta_file = staging_dir / "meta.json"
                        temp_meta_file.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
                    except Exception:
                        temp_meta_file = None

                gpu_lock = self._acquire_compute_lock(status_file, "等候 GPU 資源中...")
                try:
                    has_gpu, _, free_mb, _ = query_nvidia_gpu()
                    if self.device_mode == "cpu" or not has_gpu:
                        eff_mode = "cpu"
                    elif self.device_mode == "gpu":
                        eff_mode = "gpu"
                    else:
                        # Allow MMS_FA 20ms CTC (>=1200MB) on GPU while lyrics_worker keeps Whisper CPU-safe below 4200MB!
                        eff_mode = "auto" if free_mb >= 1200 else "cpu"

                    # Use --flag=value syntax so video IDs or song titles starting with '-' (e.g. -8HPO9tXnZU) never break argparse!
                    dur_sec = float(meta.get("duration") or 0.0)
                    stderr_text = ""
                    proc = None
                    run_mode = eff_mode
                    for ly_try in range(2):
                        cmd = [
                            sys.executable,
                            "-u",
                            str(LYRICS_WORKER_SCRIPT),
                            f"--video-id={video_id}",
                            f"--vocals-path={vocals_path}",
                            f"--out-file={out_file}",
                            f"--status-file={status_file}",
                            f"--device-mode={run_mode}",
                            f"--force-ai={'1' if force_ai else '0'}",
                            f"--title={meta.get('title') or ''}",
                            f"--duration={dur_sec}",
                        ]
                        if inst_path and inst_path.exists():
                            cmd.append(f"--inst-path={inst_path}")
                        if temp_meta_file and temp_meta_file.exists():
                            cmd.append(f"--meta-file={temp_meta_file}")
                        ly_env = os.environ.copy()
                        if run_mode == "cpu":
                            ly_env["CUDA_VISIBLE_DEVICES"] = "-1"
                        if self.gemini_api_key and not ly_env.get("GEMINI_API_KEY"):
                            ly_env["GEMINI_API_KEY"] = self.gemini_api_key
                        ly_env.setdefault("GEMINI_MAX_DAILY_CALLS", str(self.gemini_max_daily_calls))
                        ly_env["KARAOKE_RUNTIME_DIR"] = str(RUNTIME_DIR)
                        ly_env["KARAOKE_QWEN3_SUBPROC"] = "1"
                        proc = subprocess.Popen(
                            cmd,
                            cwd=str(BASE_DIR),
                            env=ly_env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            creationflags=CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS,
                        )
                        with self._lock:
                            self._active_procs[key] = proc

                        try:
                            stderr_text = self._wait_lyrics_with_watchdog(proc, video_id, dur_sec, run_mode, free_mb)
                        except RuntimeError as ly_wd_err:
                            if ly_try == 0 and eff_mode == "auto" and run_mode != "cpu" and not self.pause_new_jobs:
                                self.log.warning(
                                    "Lyrics",
                                    f"Retrying {video_id} in mode=cpu after CUDA/auto worker stall: {ly_wd_err}",
                                )
                                try:
                                    out_file.unlink(missing_ok=True)
                                except Exception:
                                    pass
                                run_mode = "cpu"
                                _write_json_atomic(
                                    status_file,
                                    {
                                        "video_id": video_id,
                                        "status": "running",
                                        "progress": 12,
                                        "stage_text": "偵測到 GPU 忙碌，自動切換穩定 CPU 模式重試中...",
                                        "device_used": "cpu",
                                        "error": None,
                                    },
                                )
                                continue
                            raise
                        finally:
                            with self._lock:
                                self._active_procs.pop(key, None)

                        if proc.returncode != 0 and ly_try == 0 and eff_mode == "auto" and run_mode != "cpu" and not self.pause_new_jobs:
                            cur_err_snap = self._read_lyrics_status(video_id) or {}
                            cur_err_msg = str(cur_err_snap.get("error") or "")
                            is_missing_input = any(tok in cur_err_msg for tok in ("找不到", "搵唔到", "請先", "過短"))
                            if not is_missing_input:
                                self.log.warning(
                                    "Lyrics",
                                    f"Retrying {video_id} in mode=cpu after worker exit rc={proc.returncode}",
                                )
                                try:
                                    out_file.unlink(missing_ok=True)
                                except Exception:
                                    pass
                                run_mode = "cpu"
                                _write_json_atomic(
                                    status_file,
                                    {
                                        "video_id": video_id,
                                        "status": "running",
                                        "progress": 12,
                                        "stage_text": "偵測到 GPU 異常，自動切換穩定 CPU 模式重試中...",
                                        "device_used": "cpu",
                                        "error": None,
                                    },
                                )
                                continue
                        break
                finally:
                    if gpu_lock is not None:
                        gpu_lock.release()

                if proc.returncode == 0 and out_file.exists():
                    # Load into RAM cache immediately so Extension gets lyrics in <1ms!
                    data = None
                    try:
                        data = json.loads(out_file.read_text(encoding="utf-8"))
                    except Exception as parse_exc:
                        self.log.error("Lyrics", f"Invalid lyrics JSON ({video_id}): {parse_exc}")
                    if not isinstance(data, dict) or not data.get("lines"):
                        self.log.error("Lyrics", f"Worker produced empty lyrics ({video_id})")
                        raise RuntimeError("暫未能對齊歌詞")

                    self._put_lyrics_mem(video_id, data)
                    if str(data.get("quality") or "") == "draft":
                        self.enqueue_lyrics_refinement(video_id, mode)
                    else:
                        with self._lock:
                            self._pending_lyrics_refinements.pop(video_id, None)
                    _write_json_atomic(
                        status_file,
                        {"video_id": video_id, "status": "ready", "progress": 100, "stage_text": "歌詞已就緒", "error": None},
                    )

                    # Sync tiny lyrics.json (~4KB) to Google Drive in background using an immutable snapshot +
                    # monotonic generation token (prevents race with parallel stem upload or immediate Force AI!)
                    if (
                        self.storage_mode == "gdrive"
                        and self.gdrive.is_configured()
                        and (upload_done_event is not None or self.gdrive.has_song(video_id, mode))
                    ):
                        snap_file = TEMP_DIR / f"ul_lyrics_{video_id}_pid{os.getpid()}_{time.monotonic_ns()}.json"
                        try:
                            shutil.copy2(out_file, snap_file)
                            orig_mtime_ns = out_file.stat().st_mtime_ns
                        except Exception:
                            snap_file = None
                            orig_mtime_ns = 0
                        if snap_file is not None:
                            with self._lock:
                                my_gen = self._bump_lyrics_upload_gen(video_id)
                                my_epoch = self._lyrics_upload_epoch

                            def _bg_upload_lyrics(
                                vid=video_id,
                                m=mode,
                                path=out_file,
                                snap=snap_file,
                                mtime_ns=orig_mtime_ns,
                                gen=my_gen,
                                epoch=my_epoch,
                                ev=upload_done_event,
                            ):
                                try:
                                    if ev is not None:
                                        ev.wait(timeout=320.0)
                                    with self._lock:
                                        if self._lyrics_upload_epoch != epoch or self._lyrics_upload_gen.get(vid) != gen:
                                            return
                                    if not self.gdrive.has_song(vid, m):
                                        return
                                    uploaded_ok = False
                                    for _attempt in range(3):
                                        with self._lock:
                                            if self._lyrics_upload_epoch != epoch or self._lyrics_upload_gen.get(vid) != gen:
                                                return
                                        if self.gdrive.upload_single_file(vid, m, snap, remote_name="lyrics.json"):
                                            uploaded_ok = True
                                            break
                                        if _attempt < 2:
                                            time.sleep(3.0 * (2 ** _attempt))
                                    if uploaded_ok:
                                        self._mark_lyrics_published(vid)
                                        try:
                                            if path.exists() and path.stat().st_mtime_ns == mtime_ns:
                                                path.unlink()
                                                parent = self.cache_dir / vid
                                                if parent.exists() and not any(parent.iterdir()):
                                                    parent.rmdir()
                                        except Exception:
                                            pass
                                    else:
                                        self.log.warning("Lyrics", f"Drive lyrics upload failed after 3 attempts ({vid}); local fallback preserved")
                                finally:
                                    try:
                                        snap.unlink(missing_ok=True)
                                    except Exception:
                                        pass

                            threading.Thread(target=_bg_upload_lyrics, daemon=True, name=f"ul-lyrics-{video_id}").start()
                    self.log.info("Lyrics", f"Ready for {video_id} (force_ai={force_ai})")
                    self.log.trigger_sync_async()
                else:
                    if proc.returncode != 0:
                        self.log.error(
                            "Lyrics",
                            f"Worker failed ({video_id}, rc={proc.returncode}): {summarize_worker_stderr(stderr_text or '', max_chars=1200)}",
                        )
                    else:
                        self.log.error("Lyrics", f"Worker exited 0 without output ({video_id})")
                    # Never leave status_file stuck in "running" if worker crashed/exited unexpectedly
                    cur_status = ""
                    if status_file.exists():
                        try:
                            cur_status = str(json.loads(status_file.read_text(encoding="utf-8")).get("status") or "")
                        except Exception:
                            cur_status = ""
                    if cur_status != "error":
                        raise RuntimeError("暫未能對齊歌詞")
            finally:
                self._lyrics_lock.release()
        except Exception as exc:
            self.log.error("Lyrics", f"Exception ({video_id}): {exc}")
            try:
                _write_json_atomic(
                    status_file,
                    {
                        "video_id": video_id,
                        "status": "error",
                        "progress": 0,
                        "stage_text": f"歌詞生成失敗：{exc}",
                        "error": str(exc),
                    },
                )
            except Exception:
                pass
        finally:
            with self._lock:
                self._lyrics_in_progress.discard(video_id)
            if staging_dir and staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            _cleanup_staging_hints(local_vocals_hint, local_inst_hint)

    # -------------------- Pillar 2: Idle Background Lyrics Refinement --------------------
    def enqueue_lyrics_refinement(self, video_id: str, mode: str = "pure") -> bool:
        """Queue a 'draft' lyrics track for silent idle-GPU dual-model/Gemini refinement (bounded LRU)."""
        if not video_id:
            return False
        with self._lock:
            self._pending_lyrics_refinements[video_id] = mode
            self._pending_lyrics_refinements.move_to_end(video_id)
            while len(self._pending_lyrics_refinements) > self._lyrics_refine_max:
                self._pending_lyrics_refinements.popitem(last=False)
        return True

    def count_pending_lyrics_refinements(self) -> int:
        with self._lock:
            return len(self._pending_lyrics_refinements)

    def _bg_lyrics_refiner_loop(self) -> None:
        time.sleep(15)
        while True:
            refined = False
            try:
                refined = bool(self._maybe_refine_one_draft_lyrics())
            except Exception as exc:
                self.log.warning("LyricsRefine", f"Idle refiner loop warning: {str(exc)[:240]}")
            time.sleep(10 if refined else 90)

    def _maybe_refine_one_draft_lyrics(self) -> bool:
        """Silently upgrade one 'draft' song -> 'refined' when GPU is idle (NEVER disrupts live singers or 'verified' lyrics!)."""
        if self.pause_new_jobs:
            return False
        with self._lock:
            if self._queued_keys or self._lyrics_in_progress or self._migration_state.get("running"):
                return False
            if not self._pending_lyrics_refinements:
                return False

        has_gemini = bool((self.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip())
        has_gpu, _, free_mb, _ = query_nvidia_gpu()
        can_local_gpu = (self.device_mode != "cpu") and has_gpu and (free_mb >= self._lyrics_refine_min_vram_mb)
        if not has_gemini and not can_local_gpu:
            return False

        now = time.time()
        candidate: Optional[tuple[str, str]] = None
        with self._lock:
            expired = [k for k, ts in self._lyrics_refine_backoff.items() if ts <= now]
            for k in expired:
                self._lyrics_refine_backoff.pop(k, None)
            for vid, m in list(self._pending_lyrics_refinements.items()):
                if self._lyrics_refine_backoff.get(vid, 0.0) <= now:
                    candidate = (vid, m)
                    break
        if not candidate:
            return False

        if not self._bg_refine_lock.acquire(blocking=False):
            return False
        gpu_lk = getattr(self, "_gpu_compute_lock", None)
        if self._lyrics_lock.locked() or (gpu_lk is not None and gpu_lk.locked()):
            self._bg_refine_lock.release()
            return False

        vid, mode = candidate
        staging_dir: Optional[Path] = None
        try:
            with self._lock:
                if self.pause_new_jobs or self._queued_keys or self._lyrics_in_progress:
                    return False
                start_epoch = self._lyrics_upload_epoch
                start_gen = self._lyrics_upload_gen.get(vid, 0)

            cur = self.get_lyrics(vid, mode)
            cur_qual = str(cur.get("quality") or "")
            cur_src = str(cur.get("source") or "").strip().lower()
            is_free_asr_cur = (not cur_src) or any(
                cur_src.startswith(p) for p in ("firered2_", "qwen3_cantonese_hk_", "qwen3_asr_", "whisper_")
            )
            if cur.get("status") != "ready" or cur_qual in ("verified", "refined", "official") or not is_free_asr_cur:
                with self._lock:
                    self._pending_lyrics_refinements.pop(vid, None)
                return False

            # Isolate all transient refinement artifacts inside a PID-protected staging dir so concurrent
            # manager startups or Drive cleanups can NEVER delete vocals.mp3 mid-flight!
            staging_dir = _create_pid_staging_dir("refine", vid)
            temp_voc = staging_dir / "vocals.mp3"
            if not self._materialize_stem_copy(vid, mode, "vocals.mp3", temp_voc):
                with self._lock:
                    self._lyrics_refine_backoff[vid] = time.time() + 21600
                return False

            meta = self.get_meta(vid, mode) or {}
            if (
                not meta.get("yt_meta_present")
                and self.gdrive.is_configured()
                and self.gdrive.has_song(vid, mode)
            ):
                remote_meta = self.gdrive.read_json(vid, mode, "meta.json")
                if isinstance(remote_meta, dict) and remote_meta:
                    meta = {**meta, **remote_meta}
            temp_meta: Optional[Path] = None
            if meta:
                temp_meta = staging_dir / "meta.json"
                temp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

            # Seed private copy of current draft lyrics so live requests remain 100% uninterrupted while refining
            refine_out = staging_dir / "refine_out.json"
            refine_st = staging_dir / "refine_st.json"
            seed_payload = {k: v for k, v in cur.items() if k not in ("status", "progress", "stage_text", "_mem_cached_at")}
            _write_json_atomic(refine_out, seed_payload, stamp_updated_at=False)

            # Re-verify vocals existence right before spawning worker (fail-closed guard)
            if not temp_voc.exists() or temp_voc.stat().st_size <= 0:
                with self._lock:
                    self._lyrics_refine_backoff[vid] = time.time() + 21600
                return False

            eff_mode = "auto" if can_local_gpu else "cpu"
            cmd = [
                sys.executable,
                "-u",
                str(LYRICS_WORKER_SCRIPT),
                f"--video-id={vid}",
                f"--vocals-path={temp_voc}",
                f"--out-file={refine_out}",
                f"--status-file={refine_st}",
                f"--device-mode={eff_mode}",
                "--force-ai=0",
                "--refine-mode=1",
                f"--title={meta.get('title') or ''}",
                f"--duration={float(meta.get('duration') or 0.0)}",
            ]
            if temp_meta and temp_meta.exists():
                cmd.append(f"--meta-file={temp_meta}")

            ly_env = os.environ.copy()
            if eff_mode == "cpu":
                ly_env["CUDA_VISIBLE_DEVICES"] = "-1"
            if self.gemini_api_key and not ly_env.get("GEMINI_API_KEY"):
                ly_env["GEMINI_API_KEY"] = self.gemini_api_key
            ly_env.setdefault("GEMINI_MAX_DAILY_CALLS", str(self.gemini_max_daily_calls))
            ly_env["KARAOKE_RUNTIME_DIR"] = str(RUNTIME_DIR)
            ly_env["KARAOKE_QWEN3_SUBPROC"] = "1"

            self.log.info("LyricsRefine", f"Start idle refinement for {vid} ({mode}) | vram={free_mb:.0f}MB gemini={has_gemini}")
            proc = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR),
                env=ly_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS,
            )
            proc_key = f"refine__{vid}"
            with self._lock:
                self._active_procs[proc_key] = proc
            preempted = False
            out_chunks: list[str] = []

            def _drain_refine_stdout():
                try:
                    if proc.stdout:
                        for line in proc.stdout:
                            out_chunks.append(line)
                except Exception:
                    pass

            drain_t = threading.Thread(target=_drain_refine_stdout, daemon=True)
            drain_t.start()
            t_start_r = time.time()
            try:
                # Non-blocking preemption loop (P1-6): NEVER hold _lyrics_lock or block live singers!
                # Immediately yields with zero backoff penalty whenever a real user starts a separation or lyrics job!
                while proc.poll() is None:
                    with self._lock:
                        user_arrived = bool(
                            self.pause_new_jobs
                            or self._queued_keys
                            or self._lyrics_in_progress
                            or self._migration_state.get("running")
                        )
                    if user_arrived or self._lyrics_lock.locked() or (gpu_lk is not None and gpu_lk.locked()):
                        preempted = True
                        proc.terminate()
                        try:
                            proc.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=3)
                        break
                    if (time.time() - t_start_r) > 420.0:
                        proc.kill()
                        proc.wait(timeout=5)
                        drain_t.join(timeout=2)
                        with self._lock:
                            self._lyrics_refine_backoff[vid] = time.time() + 21600
                        self.log.warning("LyricsRefine", f"Refinement timeout ({vid}); retry in 6h")
                        return False
                    time.sleep(0.75)
                drain_t.join(timeout=3)
                out_log = "".join(out_chunks)
            finally:
                with self._lock:
                    self._active_procs.pop(proc_key, None)

            if preempted:
                self.log.info("LyricsRefine", f"Preempted idle refinement ({vid}) immediately for live user job")
                return False

            if proc.returncode != 0 or not refine_out.exists():
                with self._lock:
                    self._lyrics_refine_backoff[vid] = time.time() + 21600
                self.log.warning(
                    "LyricsRefine",
                    f"Refinement skipped ({vid}, rc={proc.returncode}): {summarize_worker_stderr(out_log or '', max_chars=400)}",
                )
                return False

            new_data = json.loads(refine_out.read_text(encoding="utf-8"))
            if not isinstance(new_data, dict) or not new_data.get("lines"):
                with self._lock:
                    self._pending_lyrics_refinements.pop(vid, None)
                return False

            # Guard against concurrent cache deletion or Pillar-3 verified override while refining!
            with self._lock:
                if self._lyrics_upload_epoch != start_epoch or self._lyrics_upload_gen.get(vid, 0) != start_gen:
                    self._pending_lyrics_refinements.pop(vid, None)
                    return False
                cur_mem = self._lyrics_mem_cache.get(vid)
                if cur_mem and cur_mem.get("quality") == "verified":
                    self._pending_lyrics_refinements.pop(vid, None)
                    return False
                self._bump_lyrics_upload_gen(vid)

            self._put_lyrics_mem(vid, new_data)
            live_file = self._lyrics_file(vid)
            live_file.parent.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(live_file, new_data, stamp_updated_at=False)

            if self.storage_mode == "gdrive" and self.gdrive.is_configured() and self.gdrive.has_song(vid, mode):
                uploaded_ok = False
                for _attempt in range(3):
                    if self.gdrive.upload_single_file(vid, mode, live_file, remote_name="lyrics.json"):
                        uploaded_ok = True
                        break
                    if _attempt < 2:
                        time.sleep(2.0 * (2 ** _attempt))
                if uploaded_ok:
                    self._mark_lyrics_published(vid)
                    try:
                        live_file.unlink(missing_ok=True)
                        parent = self.cache_dir / vid
                        if parent.exists() and not any(parent.iterdir()):
                            parent.rmdir()
                    except Exception:
                        pass

            with self._lock:
                self._pending_lyrics_refinements.pop(vid, None)
                self._lyrics_refine_backoff.pop(vid, None)
            self.log.info(
                "LyricsRefine",
                f"Upgraded {vid} -> quality={new_data.get('quality')} source={new_data.get('source')} score={new_data.get('quality_score')}",
            )
            self.log.trigger_sync_async()
            return True
        except Exception as exc:
            with self._lock:
                self._lyrics_refine_backoff[vid] = time.time() + 21600
            self.log.warning("LyricsRefine", f"Refinement error ({vid}): {str(exc)[:240]}")
            return False
        finally:
            self._bg_refine_lock.release()
            if staging_dir and staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

    # -------------------- Pillar 3: Physical 100.0% Ground-Truth Verified Override --------------------
    def override_lyrics_text(self, video_id: str, mode: str, text: str) -> dict:
        """Align owner-supplied verified plain-text lyrics with 20ms CTC and lock `quality='verified'` permanently."""
        raw_lines = [
            re.sub(r"[\x00-\x1f\x7f]+", " ", ln).strip()
            for ln in (text or "").splitlines()
            if ln and ln.strip()
        ]
        if len(raw_lines) < 2:
            raise ValueError("歌詞最少需要 2 行")
        if len(raw_lines) > 300:
            raise ValueError("歌詞行數上限為 300 行")
        clean_text = "\n".join(raw_lines)
        if len(clean_text.encode("utf-8")) > 32768:
            raise ValueError("歌詞文字長度超過上限 (32 KB)")

        staging_dir = _create_pid_staging_dir("override", video_id)
        temp_custom = staging_dir / "custom_lyrics.txt"
        sf = self._lyrics_status_file(video_id)
        key = f"lyrics_override__{video_id}"
        try:
            temp_custom.write_text(clean_text, encoding="utf-8")
            with self._lock:
                self._lyrics_in_progress.add(video_id)
                self._pending_lyrics_refinements.pop(video_id, None)
                self._lyrics_refine_backoff.pop(video_id, None)
                self._bump_lyrics_upload_gen(video_id)

            _acquire_lock_with_heartbeat(self._lyrics_lock, sf, queued_stage_text="對齊已驗證歌詞中...")
            try:
                temp_voc = staging_dir / "vocals.mp3"
                if not self._materialize_stem_copy(video_id, mode, "vocals.mp3", temp_voc):
                    raise FileNotFoundError("找不到此曲人聲檔，請先完成伴奏分軌再修詞。")

                temp_inst_cand = staging_dir / "instrumental.mp3"
                temp_inst: Optional[Path] = temp_inst_cand if self._materialize_stem_copy(video_id, mode, "instrumental.mp3", temp_inst_cand) else None

                meta = self.get_meta(video_id, mode) or {}
                if (
                    not meta.get("yt_meta_present")
                    and self.gdrive.is_configured()
                    and self.gdrive.has_song(video_id, mode)
                ):
                    remote_meta = self.gdrive.read_json(video_id, mode, "meta.json")
                    if isinstance(remote_meta, dict) and remote_meta:
                        meta = {**meta, **remote_meta}
                temp_meta: Optional[Path] = None
                if meta:
                    temp_meta = staging_dir / "meta.json"
                    temp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

                out_file = self._lyrics_file(video_id)
                gpu_lock = self._acquire_compute_lock(sf, "等候 GPU 資源中...")
                try:
                    has_gpu, _, free_mb, _ = query_nvidia_gpu()
                    if self.device_mode == "cpu" or not has_gpu:
                        eff_mode = "cpu"
                    elif self.device_mode == "gpu":
                        eff_mode = "gpu"
                    else:
                        eff_mode = "auto" if free_mb >= 1200 else "cpu"

                    cmd = [
                        sys.executable,
                        "-u",
                        str(LYRICS_WORKER_SCRIPT),
                        f"--video-id={video_id}",
                        f"--vocals-path={temp_voc}",
                        f"--out-file={out_file}",
                        f"--status-file={sf}",
                        f"--device-mode={eff_mode}",
                        "--force-ai=0",
                        f"--custom-lyrics-file={temp_custom}",
                        f"--title={meta.get('title') or ''}",
                        f"--duration={float(meta.get('duration') or 0.0)}",
                    ]
                    if temp_inst and temp_inst.exists():
                        cmd.append(f"--inst-path={temp_inst}")
                    if temp_meta and temp_meta.exists():
                        cmd.append(f"--meta-file={temp_meta}")

                    ly_env = os.environ.copy()
                    if eff_mode == "cpu":
                        ly_env["CUDA_VISIBLE_DEVICES"] = "-1"
                    ly_env["KARAOKE_RUNTIME_DIR"] = str(RUNTIME_DIR)
                    ly_env["KARAOKE_QWEN3_SUBPROC"] = "1"

                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(BASE_DIR),
                        env=ly_env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        creationflags=CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS,
                    )
                    with self._lock:
                        self._active_procs[key] = proc
                    try:
                        out_log, _ = proc.communicate(timeout=300)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.communicate()
                        raise RuntimeError("已驗證歌詞對齊逾時")
                    finally:
                        with self._lock:
                            self._active_procs.pop(key, None)
                finally:
                    if gpu_lock is not None:
                        gpu_lock.release()

                if proc.returncode != 0 or not out_file.exists():
                    raise RuntimeError(
                        f"已驗證歌詞對齊失敗：{summarize_worker_stderr(out_log or '', max_chars=300)}"
                    )

                data = json.loads(out_file.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or not data.get("lines"):
                    raise RuntimeError("對齊結果為空")
                data["quality"] = "verified"
                data.setdefault("verified_at", time.time())
                _write_json_atomic(out_file, data, stamp_updated_at=False)

                self._put_lyrics_mem(video_id, data)
                _write_json_atomic(
                    sf,
                    {"video_id": video_id, "status": "ready", "progress": 100, "stage_text": "已驗證歌詞", "error": None},
                )

                # Synchronously persist verified lyrics to Google Drive BEFORE returning so live state converges!
                if self.storage_mode == "gdrive" and self.gdrive.is_configured() and self.gdrive.has_song(video_id, mode):
                    uploaded_ok = False
                    for _attempt in range(3):
                        if self.gdrive.upload_single_file(video_id, mode, out_file, remote_name="lyrics.json"):
                            uploaded_ok = True
                            break
                        if _attempt < 2:
                            time.sleep(2.0 * (2 ** _attempt))
                    if uploaded_ok:
                        self._mark_lyrics_published(video_id)
                        try:
                            out_file.unlink(missing_ok=True)
                            parent = self.cache_dir / video_id
                            if parent.exists() and not any(parent.iterdir()):
                                parent.rmdir()
                        except Exception:
                            pass
                    else:
                        self.log.warning("Lyrics", f"Drive upload failed for verified lyrics ({video_id}); kept local copy")

                self.log.info("Lyrics", f"Verified custom lyrics locked for {video_id} ({len(data['lines'])} lines)")
                self.log.trigger_sync_async()
                return {"status": "ready", "progress": 100, "stage_text": data.get("source_label", "已驗證歌詞"), **data}
            finally:
                self._lyrics_lock.release()
        finally:
            with self._lock:
                self._lyrics_in_progress.discard(video_id)
            if staging_dir and staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)


manager = KaraokeSeparatorManager()
