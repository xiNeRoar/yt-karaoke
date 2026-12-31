"""24/7 Lightweight NAS Gateway for YouTube AI Karaoke.

Runs on NAS (Docker, ~140MB RAM, 0% GPU):
- Streams all cached MP3 stems + lyrics.json directly from Google Drive 24/7 — even when GPU PC is powered OFF!
- Probes the GPU PC node every 8s. When GPU PC is offline:
  - Cached songs still play seamlessly 24/7.
  - Uncached songs return HTTP 503 with: "AI 伺服器休息中，現有歌庫仍可免費唱".
- Never exposes any /api/admin/* or DELETE endpoints to the public internet.
"""

import base64
import hashlib
import json
import os
import re
import secrets
import subprocess
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Iterator, Literal, Optional
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, Header, HTTPException, Request, Response, WebSocket
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.gzip import GZipMiddleware

_APP_DIR = Path(__file__).resolve().parent
_RAW_BASE = os.environ.get(
    "GATEWAY_RAW_BASE",
    "https://raw.githubusercontent.com/xiNeRoar/yt-karaoke/main/gateway",
).rstrip("/")


def _bootstrap_gateway_assets() -> None:
    """Optional opt-in asset bootstrap for legacy single-file containers (disabled by default for supply-chain safety)."""
    if os.environ.get("GATEWAY_ALLOW_BOOTSTRAP", "").strip() != "1":
        return
    needed = [
        "ktv_rooms.py",
        "play_stats.py",
        "static/index.html",
        "static/app.css",
        "static/app.js",
        "static/manifest.webmanifest",
        "static/icon.svg",
        "static/pitch-worklet.js",
    ]
    missing = [rel for rel in needed if not (_APP_DIR / rel).exists()]
    if missing:
        for rel in missing:
            dst = _APP_DIR / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                r = httpx.get(f"{_RAW_BASE}/{rel}", timeout=15.0, follow_redirects=False)
                if r.status_code == 200 and r.content:
                    dst.write_bytes(r.content)
            except Exception as exc:
                print(f"[Gateway] Bootstrap fetch failed for {rel}: {exc}")


_bootstrap_gateway_assets()

from ktv_rooms import (
    BoundedRateLimiter,
    PartyRoomManager,
    ROOM_CODE_RE,
    build_safe_room_base_url,
    extract_client_ip,
    extract_youtube_video_id,
    format_audio_ver,
    is_allowed_origin,
    is_private_or_loopback_ip,
    search_songs_unified,
)
try:
    from play_stats import PlayStatsStore, infer_surface
    _PLAY_STATS_AVAILABLE = True
except Exception as _ps_imp_exc:
    print(f"[Gateway] play_stats module unavailable ({_ps_imp_exc}); starting in degraded no-stats mode.", flush=True)
    PlayStatsStore = None  # type: ignore[assignment]
    _PLAY_STATS_AVAILABLE = False

    def infer_surface(client_id: str = "", origin: str = "", user_agent: str = "") -> str:
        cid = (client_id or "").strip().lower()
        orig = (origin or "").strip().lower()
        ua = (user_agent or "").strip().lower()
        if orig == "https://www.youtube.com" or cid.startswith("ext_") or cid.startswith("yt_"):
            return "extension"
        if any(tok in ua for tok in ("iphone", "ipad", "android", "mobile")):
            return "pwa_mobile"
        if cid.startswith("pwa_") or orig.startswith("http"):
            return "pwa_desktop"
        return "unknown"


class _NullPlayStatsStore:
    """Fail-open no-op analytics fallback so missing play_stats.py or SQLite I/O errors can never 502 the gateway."""

    degraded = True

    def is_empty(self) -> bool:
        return True

    def record_heartbeat(self, *args, **kwargs) -> None:
        return None

    def record_action(self, *args, **kwargs) -> None:
        return None

    def record_search(self, *args, **kwargs) -> None:
        return None

    def record_room_event(self, *args, **kwargs) -> None:
        return None

    def flush_stale_sessions(self, *args, **kwargs) -> int:
        return 0

    def export_unsynced(self, limit: int = 200) -> dict:
        return {"exported_at": time.time(), "play_sessions": [], "song_actions": [], "search_events": []}

    def mark_synced(self, *args, **kwargs) -> None:
        return None

    def merge_remote_batch(self, *args, **kwargs) -> dict:
        return {"play_sessions": 0, "song_actions": 0, "search_events": 0}

    def export_snapshot(self, max_rows_per_table: int = 25000) -> dict:
        return {"exported_at": time.time(), "play_sessions": [], "song_actions": [], "search_events": []}

    def get_summary(self, days: int = 30) -> dict:
        return {"days": days, "degraded": True, "totals": {}, "daily": [], "hourly": [], "surfaces": []}

    def get_chart(self, kind: str = "hot", window: str = "7d", limit: int = 50, min_plays: int = 2) -> dict:
        return {"kind": kind, "window": window, "degraded": True, "count": 0, "items": []}

    def get_related_songs(self, video_id: str, limit: int = 10, window_days: int = 90) -> list:
        return []

    def get_song_stats(self, video_id: str) -> dict:
        return {"video_id": video_id, "degraded": True, "plays": 0, "qualified_plays": 0, "completed_plays": 0}

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")

GPU_NODE_URL = os.environ.get("GPU_NODE_URL", "").rstrip("/")
WORKER_SECRET = os.environ.get("WORKER_SECRET", "").strip()
RCLONE_REMOTE = os.environ.get("RCLONE_REMOTE", "ytkaraoke_gdrive").strip()
RCLONE_FOLDER = os.environ.get("RCLONE_FOLDER", "YT-Karaoke-Cache").strip()
RATE_LIMIT_PER_10MIN = int(os.environ.get("RATE_LIMIT_PER_10MIN", "5"))
MAX_CLIENTS = int(os.environ.get("MAX_CLIENTS", "200"))
REQUIRE_AUTH_MODE = os.environ.get("REQUIRE_AUTH", "auto").strip().lower()
ALLOWED_EXT_IDS = {
    x.strip() for x in os.environ.get("ALLOWED_EXTENSION_IDS", "").split(",") if x.strip()
}

DATA_DIR = Path(os.environ.get("DATA_DIR", "/app/data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "").strip().rstrip("/")
INDEX_FILE = DATA_DIR / "gdrive_index.json"
ACCESS_KEYS_FILE = DATA_DIR / "access_keys.json"
DEVICE_BINDINGS_FILE = DATA_DIR / "device_bindings.json"
AUDIO_CACHE_DIR = DATA_DIR / "audio_cache"
AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
MAX_NAS_CACHE_MB = int(os.environ.get("MAX_NAS_CACHE_MB", "2048"))

# Optional Portainer 1-paste convenience: decode base64 rclone.conf from env var
_rclone_b64 = os.environ.get("RCLONE_CONF_B64", "").strip()
_rclone_cfg_path = Path.home() / ".config" / "rclone" / "rclone.conf"
if _rclone_b64:
    try:
        _rclone_cfg_path.parent.mkdir(parents=True, exist_ok=True)
        _rclone_cfg_path.write_bytes(base64.b64decode(_rclone_b64))
        os.chmod(_rclone_cfg_path, 0o600)
    except Exception as _exc:
        print(f"[Gateway] Failed to decode RCLONE_CONF_B64: {_exc}", flush=True)

OFFLINE_MSG = "AI 伺服器休息中，現有歌庫仍可免費唱"


def _mask_ip(ip: str) -> str:
    s = (ip or "").strip()
    if not s:
        return ""
    if "." in s:
        parts = s.split(".")
        if len(parts) == 4:
            return f"{parts[0]}.{parts[1]}.*.*"
    if ":" in s:
        parts = s.split(":")
        return ":".join(parts[:2]) + ":*"
    return s[:12]


def _is_allowed_origin(origin: Optional[str], request_host: str = "") -> bool:
    if not origin:
        return True
    return is_allowed_origin(
        origin,
        request_host=request_host,
        public_base_url=PUBLIC_BASE_URL,
        allowed_ext_ids=ALLOWED_EXT_IDS,
    )


class GatewayState:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._index: dict[str, dict] = {}
        self._lyrics_ram: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()
        self._lyrics_ram_max = 500
        self._lyrics_ram_ttl = 600.0  # 10 min soft TTL so updated Drive lyrics propagate automatically
        self._lyrics_missing: "OrderedDict[str, float]" = OrderedDict()
        self._lyrics_missing_max = 2000
        self._lyrics_missing_ttl = 60.0
        self._lyrics_refreshing: "OrderedDict[str, float]" = OrderedDict()
        self._lyrics_refreshing_max = 200
        self._lyrics_refresh_ttl = 1200.0
        self._lyrics_force_cooldown_sec = 300.0
        self._seen_lyrics_updates: dict[str, float] = {}
        self._clients: dict[str, dict] = {}
        self._max_clients_per_ip = 10
        self._sep_limiter = BoundedRateLimiter(max_keys=4096)
        self._lyrics_limiter = BoundedRateLimiter(max_keys=4096)
        self._activate_limiter = BoundedRateLimiter(max_keys=4096)
        self._rooms_limiter = BoundedRateLimiter(max_keys=4096)
        self._join_limiter = BoundedRateLimiter(max_keys=4096)
        self._search_limiter = BoundedRateLimiter(max_keys=4096)
        self._internal_limiter = BoundedRateLimiter(max_keys=256)
        self._rclone_sem = threading.BoundedSemaphore(8)
        self._keys_sync_lock = threading.Lock()
        self._bindings_boot_synced = False
        self._access_codes: dict[str, dict] = {}
        self._device_bindings: dict[str, dict] = {}
        self._last_keys_sync: float = 0.0
        self._bindings_push_lock = threading.Lock()
        self._bindings_push_pending = False
        self._bindings_push_running = False
        self._http = httpx.Client(
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            follow_redirects=False,
        )
        self._stream_http = httpx.Client(
            timeout=httpx.Timeout(120.0, connect=8.0),
            limits=httpx.Limits(max_connections=24, max_keepalive_connections=8),
            follow_redirects=False,
        )

        self.gpu_online: bool = False
        self.gpu_queue_count: int = 0
        self.gpu_pause_new: bool = False
        self.last_gpu_check: float = 0.0
        self.last_index_sync: float = 0.0

        self._load_index()
        self._load_auth_files()
        # Cold-start fail-closed safeguard: if running in Docker with rclone configured and no local auth cache yet,
        # pull _access_keys.json & _device_bindings.json synchronously before serving requests so auth never fails open.
        if _rclone_cfg_path.exists() and not ACCESS_KEYS_FILE.exists():
            self.sync_access_keys_from_gdrive()
            self.pull_bindings_from_gdrive_if_empty()
        threading.Thread(target=self._bg_gpu_probe_loop, daemon=True, name="gpu-probe").start()
        threading.Thread(target=self._bg_index_sync_loop, daemon=True, name="gdrive-sync").start()
        threading.Thread(target=self._bg_auth_sync_loop, daemon=True, name="auth-sync").start()

    def _put_lyrics_ram(self, video_id: str, data: dict) -> None:
        with self._lock:
            self._lyrics_ram[video_id] = (time.time(), data)
            self._lyrics_ram.move_to_end(video_id)
            while len(self._lyrics_ram) > self._lyrics_ram_max:
                self._lyrics_ram.popitem(last=False)
            self._lyrics_missing.pop(video_id, None)

    def _mark_lyrics_missing(self, video_id: str) -> None:
        with self._lock:
            self._lyrics_missing[video_id] = time.time()
            self._lyrics_missing.move_to_end(video_id)
            while len(self._lyrics_missing) > self._lyrics_missing_max:
                self._lyrics_missing.popitem(last=False)

    def _mark_lyrics_refreshing(self, video_id: str) -> None:
        with self._lock:
            self._lyrics_refreshing[video_id] = time.time()
            self._lyrics_refreshing.move_to_end(video_id)
            while len(self._lyrics_refreshing) > self._lyrics_refreshing_max:
                self._lyrics_refreshing.popitem(last=False)

    def _is_lyrics_refreshing(self, video_id: str) -> bool:
        now = time.time()
        with self._lock:
            ts = self._lyrics_refreshing.get(video_id)
            if ts is None:
                return False
            if now - ts > self._lyrics_refresh_ttl:
                self._lyrics_refreshing.pop(video_id, None)
                return False
            return True

    def _can_force_ai_lyrics(self, video_id: str) -> bool:
        now = time.time()
        with self._lock:
            ts = self._lyrics_refreshing.get(video_id)
            return ts is None or (now - ts) >= self._lyrics_force_cooldown_sec

    def _load_index(self) -> None:
        if INDEX_FILE.exists():
            try:
                self._index = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
            except Exception:
                self._index = {}

    def _save_index(self) -> None:
        try:
            tmp = INDEX_FILE.with_name(f".{INDEX_FILE.name}.{os.getpid()}.{threading.get_ident()}.{time.monotonic_ns()}.tmp")
            tmp.write_text(json.dumps(self._index, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, INDEX_FILE)
        except Exception:
            pass

    # -------------------- Invite Codes & Device-Binding Auth (24/7) --------------------
    @staticmethod
    def _hash_token(raw_token: str) -> str:
        return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()

    @staticmethod
    def _normalize_code(raw: str) -> str:
        return "".join(ch for ch in (raw or "").upper().strip() if ch.isalnum() or ch == "-")

    def _load_auth_files(self) -> None:
        if ACCESS_KEYS_FILE.exists():
            try:
                doc = json.loads(ACCESS_KEYS_FILE.read_text(encoding="utf-8"))
                codes = doc.get("codes") if isinstance(doc, dict) else None
                if isinstance(codes, dict):
                    self._access_codes = codes
            except Exception:
                self._access_codes = {}
        if DEVICE_BINDINGS_FILE.exists():
            try:
                doc = json.loads(DEVICE_BINDINGS_FILE.read_text(encoding="utf-8"))
                toks = doc.get("tokens") if isinstance(doc, dict) else None
                if isinstance(toks, dict):
                    self._device_bindings = toks
            except Exception:
                self._device_bindings = {}

    def _save_access_keys_local(self) -> None:
        try:
            tmp = ACCESS_KEYS_FILE.with_name(f".{ACCESS_KEYS_FILE.name}.{os.getpid()}.{threading.get_ident()}.{time.monotonic_ns()}.tmp")
            tmp.write_text(
                json.dumps({"version": 1, "updated_at": time.time(), "codes": self._access_codes}, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            os.replace(tmp, ACCESS_KEYS_FILE)
        except Exception:
            pass

    def _save_bindings_local(self) -> None:
        try:
            tmp = DEVICE_BINDINGS_FILE.with_name(f".{DEVICE_BINDINGS_FILE.name}.{os.getpid()}.{threading.get_ident()}.{time.monotonic_ns()}.tmp")
            tmp.write_text(
                json.dumps({"version": 1, "updated_at": time.time(), "tokens": self._device_bindings}, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            os.replace(tmp, DEVICE_BINDINGS_FILE)
        except Exception:
            pass

    def is_auth_required(self) -> bool:
        if REQUIRE_AUTH_MODE in ("1", "true", "yes"):
            return True
        if REQUIRE_AUTH_MODE in ("0", "false", "no"):
            return False
        # "auto": automatically enforce as soon as at least 1 invite code exists
        with self._lock:
            return len(self._access_codes) > 0

    def _bg_auth_sync_loop(self) -> None:
        if self._last_keys_sync <= 0.0:
            self.sync_access_keys_from_gdrive()
            self.pull_bindings_from_gdrive_if_empty()
        while True:
            time.sleep(60)
            self.sync_access_keys_from_gdrive()

    def pull_bindings_from_gdrive_if_empty(self) -> bool:
        """Disaster-recovery pull on fresh container boot so device_bindings.json is NEVER wiped on redeploy!"""
        with self._lock:
            if self._bindings_boot_synced or self._device_bindings:
                self._bindings_boot_synced = True
                return True
        try:
            res = subprocess.run(
                ["rclone", "cat", f"{RCLONE_REMOTE}:{RCLONE_FOLDER}/_device_bindings.json", "--drive-pacer-min-sleep", "200ms"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
            )
            if res.returncode == 0 and res.stdout.strip():
                doc = json.loads(res.stdout)
                toks = doc.get("tokens") if isinstance(doc, dict) else None
                if isinstance(toks, dict):
                    with self._lock:
                        if not self._device_bindings:
                            self._device_bindings = toks
                            self._save_bindings_local()
                        self._bindings_boot_synced = True
                    return True
        except Exception:
            pass
        with self._lock:
            self._bindings_boot_synced = True
        return False

    def sync_access_keys_from_gdrive(self) -> int:
        # Single-flight lock prevents thundering-herd rclone spawns on concurrent requests
        if not self._keys_sync_lock.acquire(blocking=False):
            with self._lock:
                return len(self._access_codes)
        try:
            with self._lock:
                self._last_keys_sync = time.time()
            res = subprocess.run(
                ["rclone", "cat", f"{RCLONE_REMOTE}:{RCLONE_FOLDER}/_access_keys.json", "--drive-pacer-min-sleep", "200ms"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=20,
            )
            if res.returncode == 0 and res.stdout.strip():
                doc = json.loads(res.stdout)
                codes = doc.get("codes") if isinstance(doc, dict) else None
                if isinstance(codes, dict):
                    with self._lock:
                        self._access_codes = codes
                        self._last_keys_sync = time.time()
                        self._save_access_keys_local()
                    return len(codes)
        except Exception:
            pass
        finally:
            self._keys_sync_lock.release()
        with self._lock:
            return len(self._access_codes)

    def push_bindings_to_gdrive(self) -> bool:
        with self._lock:
            payload = {"version": 1, "updated_at": time.time(), "tokens": dict(self._device_bindings)}
        tmp = DATA_DIR / f"._device_bindings.{os.getpid()}.{threading.get_ident()}.{time.monotonic_ns()}.tmp"
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            res = subprocess.run(
                [
                    "rclone", "copyto", str(tmp), f"{RCLONE_REMOTE}:{RCLONE_FOLDER}/_device_bindings.json",
                    "--retries", "4", "--retries-sleep", "4s", "--drive-pacer-min-sleep", "200ms", "--quiet",
                ],
                capture_output=True,
                text=True,
                timeout=35,
            )
            return res.returncode == 0
        except Exception:
            return False
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass

    def push_bindings_async(self) -> None:
        with self._bindings_push_lock:
            self._bindings_push_pending = True
            if self._bindings_push_running:
                return
            self._bindings_push_running = True

        def _worker() -> None:
            try:
                while True:
                    time.sleep(1.5)
                    with self._bindings_push_lock:
                        if not self._bindings_push_pending:
                            self._bindings_push_running = False
                            return
                        self._bindings_push_pending = False
                    self.push_bindings_to_gdrive()
            except Exception:
                with self._bindings_push_lock:
                    self._bindings_push_running = False

        threading.Thread(target=_worker, daemon=True, name="bindings-push").start()

    def _check_activate_rate_limit(self, ip: str) -> bool:
        return self._activate_limiter.allow(ip, limit=8, window_sec=600.0)

    def activate_invite_code(self, raw_code: str, device_id: str, ip: str) -> dict:
        if not self._check_activate_rate_limit(ip):
            raise HTTPException(status_code=429, detail="嘗試次數過多，請 10 分鐘後再試。")
        code = self._normalize_code(raw_code)
        if len(code) < 6 or len(code) > 32:
            raise HTTPException(status_code=400, detail="邀請碼格式不正確")
        clean_dev = device_id.strip() if (device_id and DEVICE_ID_RE.match(device_id.strip())) else f"dev_{secrets.token_hex(8)}"

        # Single-flight bounded refresh (at most once per 30s) so invalid codes NEVER trigger rclone floods
        with self._lock:
            need_sync = (code not in self._access_codes) and (time.time() - self._last_keys_sync > 30.0)
        if need_sync:
            self.sync_access_keys_from_gdrive()

        now = time.time()
        ip_prefix = ".".join(ip.split(".")[:2]) + ".*.*" if "." in ip else ip[:12]
        with self._lock:
            entry = self._access_codes.get(code)
            if not entry:
                raise HTTPException(status_code=403, detail="邀請碼無效，請檢查有無輸入錯誤")
            if not entry.get("enabled", True):
                raise HTTPException(status_code=403, detail="此邀請碼已被停用，請聯絡分享者")

            max_dev = max(1, int(entry.get("max_devices") or 2))
            # Check if this device_id already activated this exact code (replace old token cleanly without burning a slot)
            existing_hash = None
            bound_hashes = []
            for thash, binfo in self._device_bindings.items():
                if binfo.get("code") == code:
                    bound_hashes.append(thash)
                    if binfo.get("device_id") == clean_dev:
                        existing_hash = thash

            if existing_hash is None and len(bound_hashes) >= max_dev:
                raise HTTPException(
                    status_code=403,
                    detail=f"此邀請碼已達裝置上限（{len(bound_hashes)}/{max_dev}），請聯絡分享者",
                )

            if existing_hash is not None:
                self._device_bindings.pop(existing_hash, None)

            raw_token = f"ktv_{secrets.token_urlsafe(32)}"
            token_hash = self._hash_token(raw_token)
            self._device_bindings[token_hash] = {
                "code": code,
                "device_id": clean_dev,
                "activated_at": now,
                "last_seen": now,
                "ip_prefix": ip_prefix,
            }
            used_now = sum(1 for b in self._device_bindings.values() if b.get("code") == code)
            self._save_bindings_local()

        self.push_bindings_async()
        return {
            "status": "ok",
            "token": raw_token,
            "device_id": clean_dev,
            "label": entry.get("label") or "",
            "used_devices": used_now,
            "max_devices": max_dev,
        }

    def verify_device_token(self, raw_token: Optional[str]) -> tuple[bool, Optional[dict], str]:
        if not raw_token or not raw_token.startswith("ktv_"):
            return (False, None, "請先輸入邀請碼以啟用唱K 服務")
        thash = self._hash_token(raw_token.strip())
        with self._lock:
            binfo = self._device_bindings.get(thash)
            if not binfo:
                return (False, None, "登入憑證已失效，請重新輸入邀請碼")
            code = binfo.get("code", "")
            entry = self._access_codes.get(code)
            if not entry:
                return (False, None, "此邀請碼已被移除，請聯絡分享者")
            if not entry.get("enabled", True):
                return (False, None, "此邀請碼已被停用，請聯絡分享者")
            binfo["last_seen"] = time.time()
            return (True, {"code": code, "label": entry.get("label") or "", "max_devices": int(entry.get("max_devices") or 2)}, "")

    def _worker_headers(self) -> dict:
        h = {}
        if WORKER_SECRET:
            h["X-Worker-Secret"] = WORKER_SECRET
        return h

    def _bg_gpu_probe_loop(self) -> None:
        while True:
            self.probe_gpu_once()
            time.sleep(8)

    def probe_gpu_once(self) -> bool:
        if not GPU_NODE_URL:
            self.gpu_online = False
            return False
        try:
            hdrs = dict(self._worker_headers())
            cs = self.client_counts()
            hdrs["X-Gateway-Active-Clients"] = str(cs["active_clients"])
            hdrs["X-Gateway-Active-Singing"] = str(cs["active_singing"])
            r = self._http.get(f"{GPU_NODE_URL}/api/health", headers=hdrs, timeout=2.5)
            if r.status_code == 200:
                d = r.json()
                self.gpu_online = d.get("status") == "ok"
                self.gpu_queue_count = int(d.get("queue_count") or 0)
                self.gpu_pause_new = bool(d.get("pause_new_jobs"))
                self.last_gpu_check = time.time()
                recent_ly = d.get("recent_lyrics_updates")
                if isinstance(recent_ly, dict) and recent_ly:
                    evicted_now: list[str] = []
                    with self._lock:
                        for lvid, lts in recent_ly.items():
                            if not isinstance(lvid, str) or not VIDEO_ID_RE.match(lvid):
                                continue
                            try:
                                lts_f = float(lts)
                            except (TypeError, ValueError):
                                continue
                            if lts_f > self._seen_lyrics_updates.get(lvid, 0.0):
                                self._seen_lyrics_updates[lvid] = lts_f
                                if self._lyrics_ram.pop(lvid, None) is not None:
                                    evicted_now.append(lvid)
                                self._lyrics_missing.pop(lvid, None)
                        if len(self._seen_lyrics_updates) > 256:
                            oldest = sorted(self._seen_lyrics_updates.items(), key=lambda kv: kv[1])[:128]
                            for ok_k, _ in oldest:
                                self._seen_lyrics_updates.pop(ok_k, None)
                    if evicted_now:
                        print(f"[Gateway] Auto-evicted stale lyrics RAM cache via GPU health sync: {evicted_now}", flush=True)
                if self.gpu_online:
                    try:
                        snap = self.client_activity_snapshot(globals().get("rooms"))
                        self._http.post(
                            f"{GPU_NODE_URL}/api/internal/gateway-telemetry",
                            json=snap,
                            headers=self._worker_headers(),
                            timeout=2.0,
                        )
                    except Exception:
                        pass
                return self.gpu_online
        except Exception:
            pass
        self.gpu_online = False
        self.last_gpu_check = time.time()
        return False

    def _bg_index_sync_loop(self) -> None:
        # Initial sync right after boot, then refresh every 3 minutes (never die on transient rclone/JSON errors!)
        while True:
            try:
                self.sync_gdrive_index()
            except Exception as exc:
                print(f"[Gateway] Background index sync error (retrying in 180s): {exc}", flush=True)
            time.sleep(180)

    def sync_gdrive_index(self, force_full_scan: bool = False) -> int:
        # Fast O(1) path: read consolidated _catalog.json (1 single Drive API call -> ~0.5s even for 10,000+ songs!)
        if not force_full_scan:
            try:
                cat_res = subprocess.run(
                    ["rclone", "cat", f"{RCLONE_REMOTE}:{RCLONE_FOLDER}/_catalog.json", "--drive-pacer-min-sleep", "200ms"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=35,
                )
                if cat_res.returncode == 0 and cat_res.stdout.strip():
                    cat_doc = json.loads(cat_res.stdout)
                    songs = cat_doc.get("songs") if isinstance(cat_doc, dict) else None
                    valid_empty = isinstance(songs, dict) and len(songs) == 0 and cat_doc.get("version") == 1 and "updated_at" in cat_doc
                    if isinstance(songs, dict) and (len(songs) > 0 or valid_empty):
                        cleaned: dict[str, dict] = {}
                        for key, entry in songs.items():
                            if not isinstance(entry, dict) or entry.get("mode", "pure") != "pure":
                                continue
                            vid = entry.get("video_id", "")
                            if not VIDEO_ID_RE.match(vid):
                                continue
                            cleaned[f"{vid}__pure"] = {
                                "video_id": vid,
                                "mode": "pure",
                                "title": entry.get("title") or vid,
                                "artist": entry.get("artist") or entry.get("channel") or "",
                                "duration": entry.get("duration") or 0,
                                "size_mb": entry.get("size_mb") or 0,
                                "created_at": entry.get("created_at") or time.time(),
                                "lyrics_updated_at": float(entry.get("lyrics_updated_at") or 0.0),
                                "quality_tier": entry.get("quality_tier") or "gpu_hq",
                                "model": entry.get("model") or "",
                                "storage": "gdrive",
                                "url": f"https://www.youtube.com/watch?v={vid}",
                            }
                        if cleaned or valid_empty:
                            evict_vids: list[str] = []
                            evict_lyrics_only: list[str] = []
                            with self._lock:
                                for k, new_ent in cleaned.items():
                                    old_ent = self._index.get(k)
                                    if not old_ent:
                                        continue
                                    tier_upgraded = old_ent.get("quality_tier") == "cpu_fast" and new_ent.get("quality_tier") == "gpu_hq"
                                    model_changed = bool(new_ent.get("model")) and old_ent.get("model") != new_ent.get("model")
                                    lyrics_bumped = float(new_ent.get("lyrics_updated_at") or 0.0) > float(old_ent.get("lyrics_updated_at") or 0.0)
                                    if tier_upgraded or model_changed:
                                        evict_vids.append(new_ent["video_id"])
                                    elif lyrics_bumped:
                                        evict_lyrics_only.append(new_ent["video_id"])
                                self._index = cleaned
                                self._lyrics_missing.clear()
                                for lvid in evict_lyrics_only:
                                    self._lyrics_ram.pop(lvid, None)
                                self._save_index()
                                self.last_index_sync = time.time()
                            if evict_lyrics_only:
                                print(f"[Gateway] Evicted stale lyrics RAM cache for {len(evict_lyrics_only)} updated song(s)", flush=True)
                            for evid in evict_vids:
                                for stem in ("instrumental", "vocals"):
                                    try:
                                        (AUDIO_CACHE_DIR / f"{evid}_pure_{stem}.mp3").unlink(missing_ok=True)
                                    except Exception:
                                        pass
                                with self._lock:
                                    self._lyrics_ram.pop(evid, None)
                                    self._lyrics_missing.pop(evid, None)
                                print(f"[Gateway] Evicted stale NAS audio + lyrics cache for upgraded HQ song {evid}", flush=True)
                            print(f"[Gateway] Synced {len(cleaned)} songs via _catalog.json (fast path)", flush=True)
                            return len(cleaned)
            except Exception as exc:
                print(f"[Gateway] _catalog.json fast sync skipped: {exc}", flush=True)

        # Fallback full scan with --fast-list (~100x fewer Drive API calls than plain recursive lsjson)
        try:
            res = subprocess.run(
                ["rclone", "lsjson", f"{RCLONE_REMOTE}:{RCLONE_FOLDER}", "-R", "--files-only", "--fast-list"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if res.returncode != 0:
                print(f"[Gateway] rclone lsjson failed (rc={res.returncode}): {res.stderr.strip()[:300]}", flush=True)
                with self._lock:
                    return len(self._index)
            files = json.loads(res.stdout)
        except Exception as exc:
            print(f"[Gateway] rclone sync exception: {exc}", flush=True)
            with self._lock:
                return len(self._index)

        grouped: dict[tuple[str, str], dict] = {}
        for f in files:
            parts = f.get("Path", "").replace("\\", "/").split("/")
            if len(parts) != 3 or parts[0].startswith("_"):
                continue
            vid, mode, fname = parts
            if mode != "pure":
                continue
            g = grouped.setdefault((vid, mode), {"files": set(), "bytes": 0})
            g["files"].add(fname)
            g["bytes"] += int(f.get("Size", 0))

        with self._lock:
            snap = dict(self._index)

        # Publish song IDs immediately so streaming works within ~2s of boot, then enrich titles
        new_idx: dict[str, dict] = {}
        need_meta: list[tuple[str, str, str]] = []
        for (vid, mode), info in grouped.items():
            if "instrumental.mp3" in info["files"] and "vocals.mp3" in info["files"]:
                key = f"{vid}__{mode}"
                ex = snap.get(key, {})
                title = ex.get("title") or vid
                duration = ex.get("duration") or 0
                created_at = ex.get("created_at") or time.time()
                has_lyrics = "lyrics.json" in info["files"]
                new_idx[key] = {
                    "video_id": vid,
                    "mode": mode,
                    "title": title,
                    "duration": duration,
                    "size_mb": round(info["bytes"] / (1024 * 1024), 2),
                    "created_at": created_at,
                    "has_lyrics": has_lyrics,
                    "storage": "gdrive",
                    "url": f"https://www.youtube.com/watch?v={vid}",
                }
                if title == vid and "meta.json" in info["files"]:
                    need_meta.append((key, vid, mode))

        with self._lock:
            self._index = new_idx
            self._lyrics_missing.clear()
            self._save_index()
            self.last_index_sync = time.time()

        print(f"[Gateway] Synced {len(new_idx)} songs from Google Drive", flush=True)

        # Cap per-cycle meta.json enrichment so cold startup with thousands of songs never stalls
        for key, vid, mode in need_meta[:30]:
            try:
                mraw = subprocess.check_output(
                    ["rclone", "cat", f"{RCLONE_REMOTE}:{RCLONE_FOLDER}/{vid}/{mode}/meta.json"],
                    text=True,
                    encoding="utf-8",
                    timeout=15,
                )
                m = json.loads(mraw)
                with self._lock:
                    if key in self._index:
                        self._index[key]["title"] = m.get("title", vid)
                        self._index[key]["duration"] = m.get("duration", 0)
                        self._index[key]["created_at"] = m.get("created_at", self._index[key]["created_at"])
                        self._save_index()
            except Exception:
                pass

        with self._lock:
            return len(self._index)

    def has_song(self, video_id: str, mode: str = "pure") -> bool:
        with self._lock:
            return f"{video_id}__{mode}" in self._index

    def get_song_meta(self, video_id: str, mode: str = "pure") -> dict:
        with self._lock:
            return dict(self._index.get(f"{video_id}__{mode}", {}))

    def list_songs(self) -> list[dict]:
        with self._lock:
            items = list(self._index.values())
        items.sort(key=lambda x: x.get("created_at", 0), reverse=True)
        return items

    def get_nas_cached_audio(self, video_id: str, mode: str, stem: str) -> Optional[Path]:
        p = AUDIO_CACHE_DIR / f"{video_id}_{mode}_{stem}.mp3"
        if p.exists() and p.stat().st_size > 16384:
            try:
                os.utime(p, None)  # Refresh LRU mtime
            except Exception:
                pass
            return p
        return None

    def _enforce_nas_cache_limit(self) -> None:
        if MAX_NAS_CACHE_MB <= 0:
            return
        try:
            now = time.time()
            # Sweep abandoned .tmp files (>10 min old) so parallel aborts never bypass disk quota
            for tf in AUDIO_CACHE_DIR.glob(".*.tmp"):
                try:
                    if tf.is_file() and (now - tf.stat().st_mtime) > 600.0:
                        tf.unlink(missing_ok=True)
                except Exception:
                    pass
            files = [f for f in AUDIO_CACHE_DIR.glob("*.mp3") if f.is_file()]
            total = sum(f.stat().st_size for f in files)
            limit = MAX_NAS_CACHE_MB * 1024 * 1024
            if total <= limit:
                return
            files.sort(key=lambda f: f.stat().st_mtime)
            for f in files:
                if total <= limit * 0.85:
                    break
                sz = f.stat().st_size
                try:
                    f.unlink()
                    total -= sz
                except Exception:
                    pass
        except Exception:
            pass

    def open_gdrive_audio_stream(self, video_id: str, mode: str, stem: str) -> Iterator[bytes]:
        """Pre-reads the first chunk under bounded rclone concurrency so Drive errors never poison cache or exhaust threads."""
        if not self._rclone_sem.acquire(timeout=10.0):
            raise RuntimeError("Cloud audio stream busy")
        remote_file = f"{RCLONE_REMOTE}:{RCLONE_FOLDER}/{video_id}/{mode}/{stem}.mp3"
        dest = AUDIO_CACHE_DIR / f"{video_id}_{mode}_{stem}.mp3"
        tmp = AUDIO_CACHE_DIR / f".{video_id}_{mode}_{stem}.{os.getpid()}.{threading.get_ident()}.{time.monotonic_ns()}.tmp"
        try:
            proc = subprocess.Popen(["rclone", "cat", remote_file], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            assert proc.stdout is not None
            timed_out = threading.Event()
            def _kill_stalled():
                timed_out.set()
                try:
                    proc.kill()
                except Exception:
                    pass
            watchdog = threading.Timer(25.0, _kill_stalled)
            watchdog.daemon = True
            watchdog.start()
            try:
                first_chunk = proc.stdout.read(65536)
            finally:
                watchdog.cancel()
        except Exception:
            self._rclone_sem.release()
            raise
        if not first_chunk or timed_out.is_set():
            try:
                proc.stdout.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            self._rclone_sem.release()
            if timed_out.is_set():
                raise TimeoutError(f"Drive audio stream timed out: {video_id}/{mode}/{stem}.mp3")
            raise FileNotFoundError(f"Empty or missing Drive audio stream: {video_id}/{mode}/{stem}.mp3")

        def _gen() -> Iterator[bytes]:
            fh = None
            written = 0
            completed = False
            try:
                if MAX_NAS_CACHE_MB > 0:
                    try:
                        fh = open(tmp, "wb")
                        fh.write(first_chunk)
                    except Exception:
                        fh = None
                written += len(first_chunk)
                yield first_chunk
                while True:
                    chunk = proc.stdout.read(65536)
                    if not chunk:
                        break
                    if fh is not None:
                        try:
                            fh.write(chunk)
                        except Exception:
                            pass
                    written += len(chunk)
                    yield chunk
                proc.wait(timeout=5)
                completed = (proc.returncode == 0 and written > 16384)
            finally:
                if fh is not None:
                    try:
                        fh.close()
                    except Exception:
                        pass
                if completed and tmp.exists():
                    try:
                        os.replace(tmp, dest)
                        threading.Thread(target=self._enforce_nas_cache_limit, daemon=True).start()
                    except Exception:
                        tmp.unlink(missing_ok=True)
                elif tmp.exists():
                    tmp.unlink(missing_ok=True)
                try:
                    if proc.stdout:
                        proc.stdout.close()
                except Exception:
                    pass
                try:
                    proc.terminate()
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                self._rclone_sem.release()

        return _gen()

    def get_cached_lyrics(self, video_id: str, mode: str = "pure") -> Optional[dict]:
        now = time.time()
        with self._lock:
            entry = self._lyrics_ram.get(video_id)
            if entry is not None:
                cached_at, data = entry
                if now - cached_at < self._lyrics_ram_ttl:
                    self._lyrics_ram.move_to_end(video_id)
                    return data
                self._lyrics_ram.pop(video_id, None)
            miss_ts = self._lyrics_missing.get(video_id)
            if miss_ts is not None:
                if now - miss_ts < self._lyrics_missing_ttl:
                    return None
                self._lyrics_missing.pop(video_id, None)

        remote_file = f"{RCLONE_REMOTE}:{RCLONE_FOLDER}/{video_id}/{mode}/lyrics.json"
        acquired = self._rclone_sem.acquire(timeout=8.0)
        if not acquired:
            return None
        try:
            raw = subprocess.check_output(["rclone", "cat", remote_file], text=True, encoding="utf-8", timeout=25)
            data = json.loads(raw)
            if data and data.get("lines"):
                self._put_lyrics_ram(video_id, data)
                return data
        except Exception:
            pass
        finally:
            self._rclone_sem.release()

        self._mark_lyrics_missing(video_id)
        return None

    def touch_client(self, client_id: Optional[str], ip: str, video_id: Optional[str] = None, singing: Optional[bool] = None) -> bool:
        if not client_id or not CLIENT_ID_RE.match(client_id):
            return True
        now = time.time()
        with self._lock:
            expired = [k for k, v in self._clients.items() if now - v.get("last_seen", 0) > 40.0]
            for k in expired:
                self._clients.pop(k, None)
            if client_id not in self._clients:
                if len(self._clients) >= MAX_CLIENTS:
                    return False
                same_ip_count = sum(1 for v in self._clients.values() if v.get("ip") == ip)
                if same_ip_count >= self._max_clients_per_ip:
                    # Evict oldest tab from same IP rather than rejecting or starving other users
                    oldest_same = min(
                        ((k, v) for k, v in self._clients.items() if v.get("ip") == ip),
                        key=lambda kv: kv[1].get("last_seen", 0),
                    )[0]
                    self._clients.pop(oldest_same, None)
            e = self._clients.get(client_id, {"ip": ip, "video_id": "", "singing": False})
            e["ip"] = ip
            e["last_seen"] = now
            if video_id is not None:
                e["video_id"] = video_id
            if singing is not None:
                e["singing"] = bool(singing)
            self._clients[client_id] = e
            return True

    def remove_client(self, client_id: Optional[str]) -> None:
        if not client_id:
            return
        with self._lock:
            self._clients.pop(client_id, None)

    def client_counts(self) -> dict:
        now = time.time()
        with self._lock:
            expired = [k for k, v in self._clients.items() if now - v.get("last_seen", 0) > 40.0]
            for k in expired:
                self._clients.pop(k, None)
            unique_ips = {str(v.get("ip") or k) for k, v in self._clients.items()}
            return {
                "active_clients": len(self._clients),
                "active_singing": sum(1 for v in self._clients.values() if v.get("singing")),
                "unique_users": len(unique_ips),
            }

    def client_activity_snapshot(self, rooms_mgr: Optional[PartyRoomManager] = None) -> dict:
        now = time.time()
        with self._lock:
            expired = [k for k, v in self._clients.items() if now - v.get("last_seen", 0) > 40.0]
            for k in expired:
                self._clients.pop(k, None)
            unique_ips = {str(v.get("ip") or k) for k, v in self._clients.items()}
            raw_items = list(self._clients.values())
            raw_items.sort(key=lambda v: (not bool(v.get("singing")), -float(v.get("last_seen") or 0.0)))
            sessions = []
            for v in raw_items[:60]:
                vid = str(v.get("video_id") or "")
                meta = self._index.get(f"{vid}__pure") if vid else None
                title = str((meta or {}).get("title") or "")[:120]
                sessions.append({
                    "source": "公網",
                    "video_id": vid,
                    "title": title,
                    "singing": bool(v.get("singing")),
                    "ip_masked": _mask_ip(str(v.get("ip") or "")),
                    "idle_sec": max(0, int(round(now - float(v.get("last_seen") or now)))),
                })
            total = len(self._clients)
            singing = sum(1 for v in self._clients.values() if v.get("singing"))
        rooms_list = []
        if rooms_mgr is not None:
            try:
                for rm in rooms_mgr.list_rooms_summary():
                    rooms_list.append({**rm, "source": "公網"})
            except Exception:
                pass
        return {
            "active_clients": total,
            "active_singing": singing,
            "unique_users": len(unique_ips),
            "sessions": sessions,
            "rooms": rooms_list,
        }

    def check_rate_limit(self, ip: str) -> bool:
        return self._sep_limiter.allow(ip, limit=RATE_LIMIT_PER_10MIN, window_sec=600.0)

    def check_lyrics_rate_limit(self, ip: str) -> bool:
        """Dedicated lyrics rate-limit bucket (separate from /api/separate)."""
        cap = max(15, RATE_LIMIT_PER_10MIN * 3)
        return self._lyrics_limiter.allow(ip, limit=cap, window_sec=600.0)

    def check_room_create_rate_limit(self, ip: str) -> bool:
        return self._rooms_limiter.allow(ip, limit=6, window_sec=600.0)

    def check_room_join_rate_limit(self, ip: str) -> bool:
        return self._join_limiter.allow(ip, limit=8, window_sec=600.0)

    def check_search_rate_limit(self, ip: str, live_yt: bool) -> bool:
        return self._search_limiter.allow(ip, limit=(25 if live_yt else 90), window_sec=60.0)

    def check_internal_rate_limit(self, ip: str) -> bool:
        return self._internal_limiter.allow(ip, limit=10, window_sec=600.0)


gw = GatewayState()
if _PLAY_STATS_AVAILABLE and PlayStatsStore is not None:
    try:
        stats = PlayStatsStore(
            DATA_DIR / "stats.db",
            node_id="gateway",
            source_origin="public",
            meta_lookup_fn=lambda vid: gw.get_song_meta(vid, "pure"),
        )
    except Exception as _ps_init_exc:
        print(f"[Gateway] PlayStatsStore init failed ({_ps_init_exc}); falling back to no-op stats.", flush=True)
        stats = _NullPlayStatsStore()
else:
    stats = _NullPlayStatsStore()


def _sync_stats_to_gpu_once() -> bool:
    if getattr(stats, "degraded", False) or not gw.gpu_online or not GPU_NODE_URL:
        return False
    batch = stats.export_unsynced(limit=200)
    ps_ids = [r["session_id"] for r in batch["play_sessions"]]
    sa_ids = [r["event_id"] for r in batch["song_actions"]]
    se_ids = [r["event_id"] for r in batch["search_events"]]
    if not ps_ids and not sa_ids and not se_ids:
        return False
    try:
        r = gw._http.post(
            f"{GPU_NODE_URL}/api/internal/stats-sync",
            json=batch,
            headers=gw._worker_headers(),
            timeout=6.0,
        )
        if r.status_code == 200:
            stats.mark_synced(ps_ids, sa_ids, se_ids, sync_ts=float(batch["exported_at"]))
            return True
    except Exception:
        pass
    return False


def _pull_stats_snapshot_if_empty() -> bool:
    if getattr(stats, "degraded", False) or not stats.is_empty() or not _rclone_cfg_path.exists():
        return False
    try:
        res = subprocess.run(
            ["rclone", "cat", f"{RCLONE_REMOTE}:{RCLONE_FOLDER}/_stats_snapshot.json", "--drive-pacer-min-sleep", "200ms"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=25,
        )
        if res.returncode == 0 and res.stdout.strip():
            doc = json.loads(res.stdout)
            if isinstance(doc, dict):
                merged = stats.merge_remote_batch(doc)
                print(f"[Gateway] Restored stats snapshot from Google Drive: {merged}", flush=True)
                return True
    except Exception:
        pass
    return False


def _push_stats_snapshot_to_gdrive() -> bool:
    if getattr(stats, "degraded", False) or stats.is_empty() or not _rclone_cfg_path.exists():
        return False
    tmp = DATA_DIR / f"._stats_snapshot.{os.getpid()}.{threading.get_ident()}.{time.monotonic_ns()}.tmp"
    try:
        snap = stats.export_snapshot(max_rows_per_table=25000)
        tmp.write_text(json.dumps(snap, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        res = subprocess.run(
            [
                "rclone", "copyto", str(tmp), f"{RCLONE_REMOTE}:{RCLONE_FOLDER}/_stats_snapshot.json",
                "--retries", "3", "--retries-sleep", "5s", "--drive-pacer-min-sleep", "200ms", "--quiet",
            ],
            capture_output=True,
            text=True,
            timeout=45,
        )
        return res.returncode == 0
    except Exception:
        return False
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


if os.environ.get("KARAOKE_TEST_MODE") != "1":
    def _bg_stats_sync_loop() -> None:
        _pull_stats_snapshot_if_empty()
        last_cloud_push = 0.0
        while True:
            time.sleep(60)
            try:
                stats.flush_stale_sessions(idle_sec=90.0)
                _sync_stats_to_gpu_once()
                now = time.time()
                if (now - last_cloud_push) >= 900.0:
                    if _push_stats_snapshot_to_gdrive():
                        last_cloud_push = now
            except Exception:
                pass

    threading.Thread(target=_bg_stats_sync_loop, daemon=True, name="gw-stats-sync").start()


def _gw_room_get_status(vid: str) -> dict:
    if gw.has_song(vid, "pure"):
        return {"video_id": vid, "status": "ready", "progress": 100}
    if gw.gpu_online and GPU_NODE_URL:
        try:
            r = gw._http.get(
                f"{GPU_NODE_URL}/api/status/{vid}",
                params={"mode": "pure"},
                headers=gw._worker_headers(),
                timeout=5.0,
            )
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
    return {"video_id": vid, "status": "idle", "progress": 0}


def _gw_room_trigger_separate(vid: str, client_ip: str = "") -> dict:
    if gw.has_song(vid, "pure"):
        return {"video_id": vid, "status": "ready", "progress": 100}
    eff_ip = client_ip or "room_unknown"
    if not gw.check_rate_limit(eff_ip):
        return {"video_id": vid, "status": "idle", "progress": 0}
    if gw.gpu_online and not gw.gpu_pause_new and GPU_NODE_URL:
        try:
            r = gw._http.post(
                f"{GPU_NODE_URL}/api/separate",
                json={"video_id": vid, "mode": "pure"},
                headers={**gw._worker_headers(), "X-Forwarded-For": eff_ip},
                timeout=8.0,
            )
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
    return {"video_id": vid, "status": "idle", "progress": 0}


def _gw_room_trigger_lyrics(vid: str) -> dict:
    if gw.gpu_online and not gw.gpu_pause_new and GPU_NODE_URL:
        try:
            r = gw._http.post(
                f"{GPU_NODE_URL}/api/lyrics",
                json={"video_id": vid, "mode": "pure", "force_ai": False},
                headers=gw._worker_headers(),
                timeout=8.0,
            )
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
    return {"video_id": vid, "status": "idle", "progress": 0}


rooms = PartyRoomManager(
    get_status_fn=_gw_room_get_status,
    trigger_separate_fn=_gw_room_trigger_separate,
    trigger_lyrics_fn=_gw_room_trigger_lyrics,
    is_cached_fn=lambda vid: gw.has_song(vid, "pure"),
    get_song_meta_fn=lambda vid: gw.get_song_meta(vid, "pure"),
    is_gpu_available_fn=lambda: bool(gw.gpu_online and not gw.gpu_pause_new and GPU_NODE_URL),
    on_stat_event=stats.record_room_event,
)

class SelectiveGZipMiddleware:
    """Compress JSON/HTML/JS/CSS/SVG payloads while zero-copy bypassing binary /api/audio/ & WebSockets."""

    def __init__(self, app, minimum_size: int = 500, compresslevel: int = 6) -> None:
        self.app = app
        self._gzip = GZipMiddleware(app, minimum_size=minimum_size, compresslevel=compresslevel)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path", "").startswith("/api/audio/"):
            await self.app(scope, receive, send)
            return
        await self._gzip(scope, receive, send)


app = FastAPI(title="YouTube AI Karaoke 24/7 Gateway", version="1.3.0", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(SelectiveGZipMiddleware, minimum_size=500, compresslevel=6)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def cors_and_security(request: Request, call_next):
    origin = request.headers.get("origin")
    req_host = (request.headers.get("host") or "").strip()
    if origin and not _is_allowed_origin(origin, req_host):
        return Response(content='{"detail":"Origin not allowed"}', status_code=403, media_type="application/json")

    def _apply_headers(resp: Response) -> Response:
        if origin and _is_allowed_origin(origin, req_host):
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Vary"] = "Origin"
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Karaoke-Client, X-Karaoke-Token, X-Room-Code, X-Room-Key"
            resp.headers["Access-Control-Allow-Private-Network"] = "true"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' https://i.ytimg.com; frame-src https://www.youtube.com; "
            "connect-src 'self' wss: ws:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        )
        if request.url.path.startswith("/api/auth/") or request.url.path.startswith("/api/rooms"):
            resp.headers["Cache-Control"] = "no-store"
        elif request.url.path.startswith("/static/") and "v=" in str(request.url.query):
            resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return resp

    if request.method == "OPTIONS":
        return _apply_headers(Response(status_code=204))

    # Enforce invite code + device-binding auth on protected API paths.
    # Sofa guests holding a valid ephemeral TV QR room key (X-Room-Code + X-Room-Key) are scoped strictly
    # to GET /api/search & GET /api/rooms/{exact_code} (zero audio download bypass, zero cross-room prefix bypass).
    path = request.url.path
    request.state.auth_info = None
    if gw.is_auth_required() and path.startswith("/api/"):
        token = request.headers.get("x-karaoke-token") or ""
        ok, auth_info, err_msg = gw.verify_device_token(token)
        if ok:
            request.state.auth_info = auth_info
        elif (
            WORKER_SECRET
            and (request.headers.get("x-worker-secret") or "")
            and secrets.compare_digest(request.headers.get("x-worker-secret") or "", WORKER_SECRET)
            and (
                path == "/api/rooms"
                or (path.startswith("/api/rooms/") and path.endswith("/close"))
                or path.startswith("/api/stats/")
            )
        ):
            request.state.auth_info = {"label": "gpu_host"}
        elif path not in ("/api/health", "/api/auth/activate", "/api/auth/verify", "/api/internal/sync-auth", "/api/rooms/join"):
            rc = (request.headers.get("x-room-code") or "").strip()
            rk = (request.headers.get("x-room-key") or "").strip()
            lyr_vid = path[len("/api/lyrics/"):] if path.startswith("/api/lyrics/") else ""
            guest_allowed = (
                request.method == "GET"
                and bool(rc and rk and ROOM_CODE_RE.match(rc))
                and rooms.verify_guest_key(rc, rk)
                and (
                    path in ("/api/search", f"/api/rooms/{rc}")
                    or (bool(lyr_vid) and VIDEO_ID_RE.match(lyr_vid) is not None and rooms.is_video_in_room(rc, lyr_vid))
                )
            )
            if not guest_allowed:
                payload = json.dumps({"detail": err_msg, "auth_required": True}, ensure_ascii=False)
                return _apply_headers(Response(content=payload, status_code=401, media_type="application/json"))

    resp = await call_next(request)
    return _apply_headers(resp)


class SeparateRequest(BaseModel):
    video_id: str
    mode: Literal["pure"] = "pure"


class LyricsRequest(BaseModel):
    video_id: str
    mode: Literal["pure"] = "pure"
    force_ai: bool = False


class HeartbeatRequest(BaseModel):
    client_id: str
    video_id: Optional[str] = None
    singing: bool = False
    leaving: bool = False


class ActivateInviteRequest(BaseModel):
    code: str
    device_id: str = ""


def _validate_vid(video_id: str) -> str:
    if not VIDEO_ID_RE.match(video_id):
        raise HTTPException(status_code=400, detail="Invalid video_id")
    return video_id


def _client_ip(request: Request) -> str:
    peer = request.client.host if request.client else "127.0.0.1"
    return extract_client_ip(request.headers, peer, trust_proxy_headers=True)


@app.post("/api/auth/activate")
def activate_invite(req: ActivateInviteRequest, request: Request):
    return gw.activate_invite_code(req.code, req.device_id, _client_ip(request))


@app.get("/api/auth/verify")
def verify_auth(request: Request):
    req_auth = gw.is_auth_required()
    if not req_auth:
        return {"status": "ok", "auth_required": False, "authenticated": True}
    info = getattr(request.state, "auth_info", None)
    if info:
        return {"status": "ok", "auth_required": True, "authenticated": True, "label": info.get("label", "")}
    return {"status": "ok", "auth_required": True, "authenticated": False}


@app.post("/api/internal/sync-auth")
def internal_sync_auth(request: Request, x_worker_secret: Optional[str] = Header(default=None)):
    peer = request.client.host if request.client else ""
    if not is_private_or_loopback_ip(peer):
        raise HTTPException(status_code=403, detail="Internal endpoint restricted to LAN")
    if not gw.check_internal_rate_limit(peer):
        raise HTTPException(status_code=429, detail="Too many sync requests")
    if not WORKER_SECRET or not x_worker_secret or not secrets.compare_digest(x_worker_secret, WORKER_SECRET):
        raise HTTPException(status_code=403, detail="Unauthorized")
    codes_n = gw.sync_access_keys_from_gdrive()
    gw.push_bindings_async()
    return {"status": "ok", "codes_count": codes_n, "auth_required": gw.is_auth_required()}


@app.post("/api/internal/evict-lyrics/{video_id}")
def internal_evict_lyrics(video_id: str, request: Request, x_worker_secret: Optional[str] = Header(default=None)):
    """Instant LAN-authenticated RAM cache invalidation after Pillar-2 refinement or Pillar-3 verified override."""
    _validate_vid(video_id)
    peer = request.client.host if request.client else ""
    if not is_private_or_loopback_ip(peer):
        raise HTTPException(status_code=403, detail="Internal endpoint restricted to LAN")
    if not gw.check_internal_rate_limit(peer):
        raise HTTPException(status_code=429, detail="Too many requests")
    if not WORKER_SECRET or not x_worker_secret or not secrets.compare_digest(x_worker_secret, WORKER_SECRET):
        raise HTTPException(status_code=403, detail="Unauthorized")
    with gw._lock:
        evicted = gw._lyrics_ram.pop(video_id, None) is not None
        gw._lyrics_missing.pop(video_id, None)
        gw._lyrics_refreshing.pop(video_id, None)
    return {"status": "ok", "video_id": video_id, "evicted": evicted}


@app.get("/api/health")
def health(request: Request, x_karaoke_client: Optional[str] = Header(default=None)):
    auth_req = gw.is_auth_required()
    auth_info = getattr(request.state, "auth_info", None)
    if auth_req and not auth_info:
        # Leak zero song catalog or active client info to unauthenticated visitors (keeps Docker healthcheck green!)
        return {
            "status": "ok",
            "gateway_mode": True,
            "auth_required": True,
            "authenticated": False,
        }
    if x_karaoke_client:
        gw.touch_client(x_karaoke_client, _client_ip(request))
    songs = gw.list_songs()
    ai_available = gw.gpu_online and not gw.gpu_pause_new
    total_mb = round(sum(float(s.get("size_mb") or 0) for s in songs), 2)
    latest_ts = max((float(s.get("created_at") or 0) for s in songs), default=0.0)
    return {
        "status": "ok",
        "gateway_mode": True,
        "auth_required": auth_req,
        "authenticated": True,
        "invite_label": auth_info.get("label", "") if auth_info else "",
        "gpu_online": ai_available,
        "gpu_offline_message": "" if ai_available else OFFLINE_MSG,
        "cache_count": len(songs),
        "catalog_version": f"{len(songs)}:{total_mb:.2f}:{latest_ts:.2f}" if songs else "0:0:0",
        "cache_size_mb": total_mb,
        "queue_count": gw.gpu_queue_count if gw.gpu_online else 0,
        "room_count": len(rooms.list_rooms_summary()),
        **gw.client_counts(),
    }


@app.post("/api/heartbeat")
def heartbeat(req: HeartbeatRequest, request: Request):
    ip = _client_ip(request)
    surf = infer_surface(
        client_id=req.client_id,
        origin=request.headers.get("origin") or "",
        user_agent=request.headers.get("user-agent") or "",
    )
    auth_info = getattr(request.state, "auth_info", None) or {}
    inv_label = str(auth_info.get("label") or "")
    if req.leaving:
        gw.remove_client(req.client_id)
        stats.record_heartbeat(req.client_id or ip, None, singing=False, leaving=True, surface=surf, invite_label=inv_label)
    else:
        vid = req.video_id if (req.video_id and VIDEO_ID_RE.match(req.video_id)) else None
        if not gw.touch_client(req.client_id, ip, video_id=vid, singing=req.singing):
            raise HTTPException(status_code=503, detail="目前已達最大在線人數上限，請稍後再試。")
        rm_code, rm_peers = rooms.find_host_room_for_video(ip, vid or "") if (vid and req.singing) else ("", 1)
        stats.record_heartbeat(
            req.client_id or ip,
            vid,
            singing=bool(req.singing),
            leaving=False,
            surface=surf,
            invite_label=inv_label,
            room_code=rm_code,
            party_size=rm_peers,
        )
    ai_available = gw.gpu_online and not gw.gpu_pause_new
    return {"status": "ok", "gpu_online": ai_available, **gw.client_counts()}


@app.get("/api/stats/summary")
def get_stats_summary(days: int = 30):
    return {"status": "ok", **stats.get_summary(days=days)}


@app.get("/api/stats/charts")
def get_stats_charts(kind: str = "hot", window: str = "7d", limit: int = 50, min_plays: int = 2):
    return {"status": "ok", **stats.get_chart(kind=kind, window=window, limit=limit, min_plays=min_plays)}


@app.get("/api/stats/related/{video_id}")
def get_stats_related(video_id: str, limit: int = 10, days: int = 90):
    _validate_vid(video_id)
    items = stats.get_related_songs(video_id, limit=limit, window_days=days)
    return {"status": "ok", "video_id": video_id, "count": len(items), "items": items}


@app.get("/api/stats/song/{video_id}")
def get_stats_song(video_id: str):
    _validate_vid(video_id)
    return {"status": "ok", **stats.get_song_stats(video_id)}


@app.get("/api/cache")
def list_cache(limit: int = 60, offset: int = 0, q: str = ""):
    all_items = gw.list_songs()
    total_size_mb = round(sum(i["size_mb"] for i in all_items), 2)

    needle = q.strip().lower()
    if needle:
        filtered = [
            i for i in all_items
            if needle in (i.get("title") or "").lower() or needle in (i.get("video_id") or "").lower()
        ]
    else:
        filtered = all_items

    safe_offset = max(0, offset)
    if limit <= 0:
        page = filtered[safe_offset : safe_offset + 2000]
    else:
        safe_limit = max(1, min(500, limit))
        page = filtered[safe_offset : safe_offset + safe_limit]

    return {
        "count": len(filtered),
        "total_songs": len(all_items),
        "returned": len(page),
        "has_more": (safe_offset + len(page)) < len(filtered),
        "total_size_mb": total_size_mb,
        "storage_mode": "gdrive",
        "items": page,
    }


@app.get("/api/status/{video_id}")
def get_status(video_id: str, mode: Literal["pure"] = "pure"):
    _validate_vid(video_id)
    if gw.has_song(video_id, mode):
        meta = gw.get_song_meta(video_id, mode)
        q_tier = meta.get("quality_tier") or "gpu_hq"
        audio_ver = format_audio_ver(meta)
        return {
            "video_id": video_id,
            "mode": mode,
            "status": "ready",
            "progress": 100,
            "stage_text": "已就緒，隨時可以開唱",
            "title": meta.get("title", ""),
            "duration": meta.get("duration", 0),
            "quality_tier": q_tier,
            "audio_ver": audio_ver,
            "cached": True,
            "cached_modes": [mode],
        }

    # Proxy live progress from GPU node when online
    if gw.gpu_online and GPU_NODE_URL:
        try:
            r = gw._http.get(
                f"{GPU_NODE_URL}/api/status/{video_id}",
                params={"mode": mode},
                headers=gw._worker_headers(),
                timeout=4.0,
            )
            if r.status_code == 200:
                data = r.json()
                if data.get("status") == "ready":
                    # Refresh gateway index immediately so this song is now playable 24/7!
                    threading.Thread(target=gw.sync_gdrive_index, daemon=True).start()
                return data
        except Exception:
            gw.gpu_online = False

    return {
        "video_id": video_id,
        "mode": mode,
        "status": "idle",
        "progress": 0,
        "stage_text": OFFLINE_MSG if not gw.gpu_online else "未處理",
        "cached": False,
        "cached_modes": [],
    }


@app.post("/api/separate")
def separate(req: SeparateRequest, request: Request):
    _validate_vid(req.video_id)
    # 1) Already in Google Drive -> serve 24/7 even when GPU PC is off!
    if gw.has_song(req.video_id, req.mode):
        return get_status(req.video_id, req.mode)

    # 2) Need GPU PC to separate a new song
    if not gw.gpu_online or gw.gpu_pause_new or not GPU_NODE_URL:
        raise HTTPException(status_code=503, detail=OFFLINE_MSG)

    client_ip = _client_ip(request)
    if not gw.check_rate_limit(client_ip):
        raise HTTPException(status_code=429, detail=f"請求過於頻繁（每 10 分鐘上限 {RATE_LIMIT_PER_10MIN} 首新歌），請稍後再試。")

    try:
        r = gw._http.post(
            f"{GPU_NODE_URL}/api/separate",
            json={"video_id": req.video_id, "mode": req.mode},
            headers={**gw._worker_headers(), "X-Forwarded-For": client_ip},
            timeout=8.0,
        )
        if r.status_code >= 400:
            detail = None
            if r.status_code < 500 and r.headers.get("content-type", "").startswith("application/json"):
                try:
                    detail = r.json().get("detail")
                except Exception:
                    detail = None
            raise HTTPException(status_code=r.status_code, detail=detail or OFFLINE_MSG)
        surf = infer_surface(
            client_id=request.headers.get("x-karaoke-client") or "",
            origin=request.headers.get("origin") or "",
            user_agent=request.headers.get("user-agent") or "",
        )
        stats.record_action("separate_new", video_id=req.video_id, actor_key=request.headers.get("x-karaoke-client") or client_ip, surface=surf)
        return r.json()
    except HTTPException:
        raise
    except httpx.TransportError:
        gw.gpu_online = False
        raise HTTPException(status_code=503, detail=OFFLINE_MSG)
    except Exception:
        raise HTTPException(status_code=503, detail=OFFLINE_MSG)


@app.get("/api/audio/{video_id}/{mode}/{stem}")
def get_audio(video_id: str, mode: Literal["pure"], stem: Literal["instrumental", "vocals"]):
    _validate_vid(video_id)
    cache_hdr = "private, max-age=86400" if gw.is_auth_required() else "public, max-age=86400"
    # 1) Hot NAS LRU Cache -> instant ~40ms playback (350x faster than Google Drive rclone!)
    cached_file = gw.get_nas_cached_audio(video_id, mode, stem)
    if cached_file:
        return FileResponse(
            path=str(cached_file),
            media_type="audio/mpeg",
            headers={"Cache-Control": cache_hdr},
        )
    # 2) Cache miss -> stream from Google Drive while populating NAS LRU cache automatically!
    if gw.has_song(video_id, mode):
        try:
            stream = gw.open_gdrive_audio_stream(video_id, mode, stem)
        except FileNotFoundError:
            raise HTTPException(status_code=502, detail="Cloud audio temporarily unavailable")
        except Exception:
            raise HTTPException(status_code=502, detail="Cloud audio stream error")
        return StreamingResponse(
            stream,
            media_type="audio/mpeg",
            headers={"Cache-Control": cache_hdr},
        )
    # Fallback proxy to GPU PC if just finished separating before index synced.
    # Verify upstream HTTP 200 BEFORE starting StreamingResponse so errors NEVER return a 200 OK 0-byte MP3!
    if gw.gpu_online and GPU_NODE_URL:
        try:
            req = gw._stream_http.build_request("GET", f"{GPU_NODE_URL}/api/audio/{video_id}/{mode}/{stem}", headers=gw._worker_headers())
            upstream = gw._stream_http.send(req, stream=True)
            if upstream.status_code != 200:
                upstream.close()
                raise HTTPException(status_code=upstream.status_code if upstream.status_code in (404, 503) else 502, detail="Audio stem not ready")
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(status_code=502, detail="Upstream audio unavailable")

        dest = AUDIO_CACHE_DIR / f"{video_id}_{mode}_{stem}.mp3"
        tmp = AUDIO_CACHE_DIR / f".proxy_{video_id}_{mode}_{stem}.{os.getpid()}.{threading.get_ident()}.{time.monotonic_ns()}.tmp"

        def _proxy_stream():
            fh = None
            written = 0
            completed = False
            try:
                if MAX_NAS_CACHE_MB > 0:
                    try:
                        fh = open(tmp, "wb")
                    except Exception:
                        fh = None
                for chunk in upstream.iter_bytes(65536):
                    if fh is not None:
                        try:
                            fh.write(chunk)
                        except Exception:
                            pass
                    written += len(chunk)
                    yield chunk
                completed = written > 16384
            finally:
                if fh is not None:
                    try:
                        fh.close()
                    except Exception:
                        pass
                if completed and tmp.exists():
                    try:
                        os.replace(tmp, dest)
                        threading.Thread(target=gw._enforce_nas_cache_limit, daemon=True).start()
                    except Exception:
                        tmp.unlink(missing_ok=True)
                elif tmp.exists():
                    tmp.unlink(missing_ok=True)
                upstream.close()

        return StreamingResponse(_proxy_stream(), media_type="audio/mpeg", headers={"Cache-Control": "no-store"})
    raise HTTPException(status_code=404, detail="Audio stem not found")


@app.get("/api/lyrics/{video_id}")
def get_lyrics(video_id: str, mode: Literal["pure"] = "pure"):
    _validate_vid(video_id)
    is_refreshing = gw._is_lyrics_refreshing(video_id)

    if not is_refreshing:
        cached = gw.get_cached_lyrics(video_id, mode)
        if cached:
            return {"status": "ready", "progress": 100, "stage_text": cached.get("source_label", "歌詞已就緒"), **cached}

    if gw.gpu_online and GPU_NODE_URL:
        try:
            r = gw._http.get(
                f"{GPU_NODE_URL}/api/lyrics/{video_id}",
                params={"mode": mode},
                headers=gw._worker_headers(),
                timeout=8.0,
            )
            if r.status_code == 200:
                d = r.json()
                if d.get("status") == "ready" and d.get("lines"):
                    gw._put_lyrics_ram(video_id, d)
                    with gw._lock:
                        gw._lyrics_refreshing.pop(video_id, None)
                elif d.get("status") in ("error", "idle"):
                    with gw._lock:
                        gw._lyrics_refreshing.pop(video_id, None)
                return d
        except Exception:
            # Keep _lyrics_refreshing intact across transient network blips (TTL auto-expires if GPU truly died!)
            if is_refreshing:
                return {"video_id": video_id, "status": "running", "progress": 50, "stage_text": "對齊歌詞中...", "lines": []}

    if is_refreshing:
        return {"video_id": video_id, "status": "running", "progress": 50, "stage_text": "對齊歌詞中...", "lines": []}

    return {"video_id": video_id, "status": "idle", "progress": 0, "stage_text": OFFLINE_MSG if not gw.gpu_online else "未生成歌詞", "lines": []}


@app.post("/api/lyrics")
def generate_lyrics(req: LyricsRequest, request: Request):
    _validate_vid(req.video_id)
    if not req.force_ai and not gw._is_lyrics_refreshing(req.video_id):
        cached = gw.get_cached_lyrics(req.video_id, req.mode)
        if cached:
            return {"status": "ready", "progress": 100, "stage_text": cached.get("source_label", "歌詞已就緒"), **cached}

    if not gw.gpu_online or gw.gpu_pause_new or not GPU_NODE_URL:
        raise HTTPException(status_code=503, detail=OFFLINE_MSG)

    client_ip = _client_ip(request)
    if not gw.check_lyrics_rate_limit(client_ip):
        raise HTTPException(status_code=429, detail="歌詞請求過於頻繁，請稍後再試。")

    if req.force_ai:
        existing_verified = gw.get_cached_lyrics(req.video_id, req.mode)
        if existing_verified and existing_verified.get("quality") == "verified":
            return {"status": "ready", "progress": 100, "stage_text": existing_verified.get("source_label", "已驗證歌詞"), **existing_verified}
        # Do NOT reject freshly separated songs before Gateway's 3-minute _catalog.json sync completes!
        # When GPU_NODE_URL is online, let the authoritative GPU node enforce song existence.
        if not gw.has_song(req.video_id, req.mode) and not gw.gpu_online:
            raise HTTPException(status_code=404, detail="請先完成伴奏分軌再對齊歌詞")
        if not gw._can_force_ai_lyrics(req.video_id):
            raise HTTPException(status_code=429, detail="此曲啱啱先對齊完歌詞，請稍等幾分鐘再試。")
        with gw._lock:
            gw._lyrics_ram.pop(req.video_id, None)
            gw._lyrics_missing.pop(req.video_id, None)
        gw._mark_lyrics_refreshing(req.video_id)
        surf = infer_surface(
            client_id=request.headers.get("x-karaoke-client") or "",
            origin=request.headers.get("origin") or "",
            user_agent=request.headers.get("user-agent") or "",
        )
        stats.record_action("lyrics_force_ai", video_id=req.video_id, actor_key=request.headers.get("x-karaoke-client") or client_ip, surface=surf)

    try:
        r = gw._http.post(
            f"{GPU_NODE_URL}/api/lyrics",
            json={"video_id": req.video_id, "mode": req.mode, "force_ai": req.force_ai},
            headers={**gw._worker_headers(), "X-Forwarded-For": client_ip},
            timeout=10.0,
        )
        if r.status_code >= 400:
            if req.force_ai:
                with gw._lock:
                    gw._lyrics_refreshing.pop(req.video_id, None)
            detail = None
            if r.status_code < 500 and r.headers.get("content-type", "").startswith("application/json"):
                try:
                    detail = r.json().get("detail")
                except Exception:
                    detail = None
            raise HTTPException(status_code=r.status_code, detail=detail or OFFLINE_MSG)
        return r.json()
    except HTTPException:
        raise
    except Exception:
        if req.force_ai:
            with gw._lock:
                gw._lyrics_refreshing.pop(req.video_id, None)
        raise HTTPException(status_code=503, detail=OFFLINE_MSG)


# -------------------- Mobile PWA & Party Room (Living Room KTV) Endpoints --------------------
class CreateRoomRequest(BaseModel):
    video_id: str = ""
    title: str = ""
    artist: str = ""
    duration: float = 0.0


class CloseRoomRequest(BaseModel):
    host_secret: str


class JoinRoomRequest(BaseModel):
    code: str


@app.get("/")
@app.get("/m")
@app.get("/tv")
def serve_mobile_pwa():
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="Web app not installed")
    return FileResponse(str(idx), media_type="text/html", headers={"Cache-Control": "no-cache"})


@app.get("/r/{room_code}")
def serve_room_remote(room_code: str):
    if not ROOM_CODE_RE.match(room_code):
        raise HTTPException(status_code=400, detail="Invalid room code")
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="Web app not installed")
    return FileResponse(str(idx), media_type="text/html", headers={"Cache-Control": "no-cache"})


@app.get("/manifest.webmanifest")
def serve_pwa_manifest():
    mf = STATIC_DIR / "manifest.webmanifest"
    if not mf.exists():
        raise HTTPException(status_code=404, detail="Manifest not found")
    return FileResponse(str(mf), media_type="application/manifest+json", headers={"Cache-Control": "public, max-age=3600"})


@app.get("/api/search")
def search_songs(request: Request, q: str = "", youtube: int = 1, limit: int = 16):
    q_clean = (q or "").strip()[:120]
    live_yt = bool(youtube) and bool(q_clean)
    if not gw.check_search_rate_limit(_client_ip(request), live_yt=live_yt):
        raise HTTPException(status_code=429, detail="搜尋過於頻繁，請稍後再試。")
    max_lim = 500 if (not q_clean or not youtube) else 30
    safe_limit = max(1, min(max_lim, int(limit or 16)))
    songs = gw.list_songs()
    items = search_songs_unified(
        q_clean,
        songs,
        include_youtube=bool(youtube),
        limit=safe_limit,
        max_duration_min=20,
    )
    # Layer 3 fallback: if NAS IP itself got YouTube-throttled (0 non-cached YT hits) and PC GPU worker is online,
    # relay YouTube search cleanly through GPU_NODE_URL and merge with cached catalog!
    if live_yt and GPU_NODE_URL and len(items) < safe_limit and not any(not it.get("cached") for it in items):
        try:
            r = gw._http.get(
                f"{GPU_NODE_URL}/api/search",
                params={"q": q_clean, "youtube": 1, "limit": safe_limit},
                headers=gw._worker_headers(),
                timeout=8.0,
            )
            if r.status_code == 200:
                w_items = (r.json() or {}).get("items") or []
                seen = {it.get("video_id") for it in items if it.get("video_id")}
                catalog_ids = {str(s.get("video_id") or "") for s in songs}
                for wi in w_items:
                    vid = str(wi.get("video_id") or "")
                    if not VIDEO_ID_RE.match(vid) or vid in seen:
                        continue
                    seen.add(vid)
                    wi_copy = dict(wi)
                    wi_copy["cached"] = vid in catalog_ids
                    items.append(wi_copy)
                    if len(items) >= safe_limit:
                        break
        except Exception:
            pass
    if q_clean:
        surf = infer_surface(
            client_id=request.headers.get("x-karaoke-client") or "",
            origin=request.headers.get("origin") or "",
            user_agent=request.headers.get("user-agent") or "",
        )
        stats.record_search(
            q_clean,
            result_count=len(items),
            cached_hits=sum(1 for it in items if it.get("cached")),
            is_youtube_url=bool(extract_youtube_video_id(q_clean)),
            actor_key=request.headers.get("x-karaoke-client") or _client_ip(request),
            surface=surf,
        )
    return {"query": q_clean, "count": len(items), "items": items}


@app.post("/api/rooms")
def create_party_room(req: CreateRoomRequest, request: Request):
    ip = _client_ip(request)
    if not gw.check_room_create_rate_limit(ip):
        raise HTTPException(status_code=429, detail="開房次數過於頻繁，請稍後再試。")
    try:
        created = rooms.create_room(
            initial_video_id=req.video_id,
            initial_title=req.title,
            initial_artist=req.artist,
            initial_duration=req.duration,
            creator_ip=ip,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    pub_base = build_safe_room_base_url(PUBLIC_BASE_URL, request.headers, url_scheme=request.url.scheme or "https")
    created["room_url"] = f"{pub_base}/r/{created['code']}?k={created['guest_key']}"
    return {"status": "ok", **created}


@app.post("/api/rooms/join")
def join_party_room(req: JoinRoomRequest, request: Request):
    ip = _client_ip(request)
    if not gw.check_room_join_rate_limit(ip):
        raise HTTPException(status_code=429, detail="嘗試次數過多，請稍後再試")
    joined = rooms.join_by_code(req.code)
    if not joined:
        raise HTTPException(status_code=404, detail="找不到此房號")
    return {"status": "ok", **joined}


@app.get("/api/rooms/{room_code}")
def get_party_room(room_code: str, request: Request, k: str = ""):
    if not ROOM_CODE_RE.match(room_code):
        raise HTTPException(status_code=400, detail="Invalid room code")
    if not rooms.get_room(room_code):
        raise HTTPException(status_code=404, detail="K 房不存在或已關閉")
    eff_key = (k or request.headers.get("x-room-key") or "").strip()
    if not eff_key or not rooms.verify_guest_key(room_code, eff_key):
        raise HTTPException(status_code=403, detail="K 房金鑰無效或缺少驗證")
    return {"status": "ok", "state": rooms.get_room_public_state(room_code)}


@app.post("/api/rooms/{room_code}/close")
async def close_party_room(room_code: str, req: CloseRoomRequest):
    if not ROOM_CODE_RE.match(room_code):
        raise HTTPException(status_code=400, detail="Invalid room code")
    if not rooms.close_room(room_code, req.host_secret):
        raise HTTPException(status_code=403, detail="無法關閉 K 房")
    return {"status": "ok"}


_ws_conn_rate: "OrderedDict[str, list[float]]" = OrderedDict()
_ws_conn_lock = threading.Lock()


def _check_ws_connect_rate(ip: str) -> bool:
    now = time.time()
    k = (ip or "unknown")[:96]
    with _ws_conn_lock:
        hist = _ws_conn_rate.get(k)
        if hist is not None:
            _ws_conn_rate.move_to_end(k)
            hist = [t for t in hist if now - t < 60.0]
            if len(hist) >= 25:
                _ws_conn_rate[k] = hist
                return False
            hist.append(now)
            _ws_conn_rate[k] = hist
            return True
        if len(_ws_conn_rate) >= 2048:
            _ws_conn_rate.popitem(last=False)
        _ws_conn_rate[k] = [now]
        return True


@app.websocket("/ws/room/{room_code}")
async def party_room_ws(
    ws: WebSocket,
    room_code: str,
    role: str = "guest",
    key: str = "",
    name: str = "",
):
    origin = ws.headers.get("origin")
    req_host = (ws.headers.get("host") or "").strip()
    if origin and not _is_allowed_origin(origin, req_host):
        await ws.close(code=4403, reason="Origin not allowed")
        return
    peer = ws.client.host if ws.client else "127.0.0.1"
    cip = extract_client_ip(ws.headers, peer, trust_proxy_headers=True)
    if not _check_ws_connect_rate(cip):
        await ws.close(code=4429, reason="Too many WebSocket connections")
        return
    await rooms.handle_ws(ws, room_code, role=role, secret_or_key=key, name=name, client_ip=cip)
