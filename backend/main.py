import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Literal, Optional

from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, Header, HTTPException, Request, Response, WebSocket
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.gzip import GZipMiddleware

from invites import InviteManager
from ktv_rooms import (
    BoundedRateLimiter,
    PartyRoomManager,
    ROOM_CODE_RE,
    _fetch_youtube_oembed,
    build_safe_room_base_url,
    extract_client_ip,
    extract_youtube_video_id,
    is_allowed_origin,
    search_songs_unified,
)
from play_stats import PlayStatsStore, infer_surface
from separator import BASE_DIR, MODELS, RUNTIME_DIR, manager

LISTEN_PORT = int(os.environ.get("KARAOKE_PORT", "18765"))
ALLOW_LAN_PWA = os.environ.get("ALLOW_LAN_PWA", "").strip() == "1"
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "").strip().rstrip("/")
GATEWAY_URL = os.environ.get("KARAOKE_GATEWAY_URL", "").strip().rstrip("/")
_RELAYED_ROOMS: "OrderedDict[str, str]" = OrderedDict()
_RELAYED_ROOMS_LOCK = threading.Lock()

# Strict canonical YouTube 11-char video ID (prevents SSRF, injection, and path traversal)
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

# Per-session local admin token used ONLY by the Desktop Tray Controller EXE
TOKEN_FILE = RUNTIME_DIR / ".admin_token"
ADMIN_TOKEN = secrets.token_hex(32)
if os.environ.get("KARAOKE_TEST_MODE") != "1":
    TOKEN_FILE.write_text(ADMIN_TOKEN, encoding="utf-8")

# Optional shared secret between NAS Gateway and PC GPU Node when bound to LAN/Tailscale
WORKER_SECRET_FILE = BASE_DIR / ".worker_secret"
WORKER_SECRET = os.environ.get("KARAOKE_WORKER_SECRET", "").strip()
if not WORKER_SECRET and WORKER_SECRET_FILE.exists():
    WORKER_SECRET = WORKER_SECRET_FILE.read_text(encoding="utf-8").strip()

ALLOWED_ORIGINS = {"https://www.youtube.com"}
EXTENSION_DIR = BASE_DIR.parent / "extension"
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
EXTENSION_RELOAD_NONCE = 1


def _get_extension_reload_nonce() -> int:
    """Monotonic dev hot-reload nonce derived from latest extension/ file mtime (ms) + manual bumps.

    Never resets to 1 across backend restarts, so local unpacked Chrome extensions reliably detect
    any edited content.js / styles.css / background.js and hot-reload automatically.
    """
    latest_ms = 0
    try:
        if EXTENSION_DIR.exists():
            for p in EXTENSION_DIR.iterdir():
                if p.is_file():
                    mt = int(p.stat().st_mtime * 1000)
                    if mt > latest_ms:
                        latest_ms = mt
    except Exception:
        latest_ms = 0
    return max(EXTENSION_RELOAD_NONCE, latest_ms)


def _is_allowed_origin(origin: Optional[str], request_host: str = "") -> bool:
    if not origin:
        return True
    return is_allowed_origin(
        origin,
        request_host=request_host,
        public_base_url=PUBLIC_BASE_URL,
        allow_local_port=LISTEN_PORT,
    )


def _mask_ip(ip: str) -> str:
    s = (ip or "").strip()
    if not s:
        return ""
    if s in ("127.0.0.1", "::1"):
        return "本機"
    if "." in s:
        parts = s.split(".")
        if len(parts) == 4:
            return f"{parts[0]}.{parts[1]}.*.*"
    if ":" in s:
        parts = s.split(":")
        return ":".join(parts[:2]) + ":*"
    return s[:12]


class ClientTracker:
    def __init__(self, ttl_sec: float = 40.0) -> None:
        self._lock = threading.Lock()
        self._ttl = ttl_sec
        self._clients: dict[str, dict] = {}

    def touch(self, client_id: Optional[str], ip: str, video_id: Optional[str] = None, singing: Optional[bool] = None) -> bool:
        if not client_id or not CLIENT_ID_RE.match(client_id):
            return True
        now = time.time()
        with self._lock:
            expired = [cid for cid, info in self._clients.items() if now - info.get("last_seen", 0) > self._ttl]
            for cid in expired:
                self._clients.pop(cid, None)
            if client_id not in self._clients and len(self._clients) >= manager.max_clients:
                return False
            entry = self._clients.get(client_id, {"ip": ip, "video_id": "", "singing": False})
            entry["ip"] = ip
            entry["last_seen"] = now
            if video_id is not None:
                entry["video_id"] = video_id
            if singing is not None:
                entry["singing"] = bool(singing)
            self._clients[client_id] = entry
            return True

    def remove(self, client_id: Optional[str]) -> None:
        if not client_id:
            return
        with self._lock:
            self._clients.pop(client_id, None)

    def snapshot(self) -> dict:
        now = time.time()
        with self._lock:
            expired = [cid for cid, info in self._clients.items() if now - info.get("last_seen", 0) > self._ttl]
            for cid in expired:
                self._clients.pop(cid, None)
            total = len(self._clients)
            singing = sum(1 for info in self._clients.values() if info.get("singing"))
            unique_ips = {str(info.get("ip") or cid) for cid, info in self._clients.items()}
            return {"active_clients": total, "active_singing": singing, "unique_users": len(unique_ips)}

    def activity_snapshot(self, meta_lookup_fn) -> dict:
        now = time.time()
        with self._lock:
            expired = [cid for cid, info in self._clients.items() if now - info.get("last_seen", 0) > self._ttl]
            for cid in expired:
                self._clients.pop(cid, None)
            unique_ips = {str(info.get("ip") or cid) for cid, info in self._clients.items()}
            raw_items = list(self._clients.values())
            total = len(self._clients)
            singing = sum(1 for info in self._clients.values() if info.get("singing"))
        raw_items.sort(key=lambda v: (not bool(v.get("singing")), -float(v.get("last_seen") or 0.0)))
        sessions = []
        for info in raw_items[:60]:
            vid = str(info.get("video_id") or "")
            title = ""
            if vid:
                try:
                    m = meta_lookup_fn(vid) or {}
                    title = str(m.get("title") or "")[:120]
                except Exception:
                    title = ""
            sessions.append({
                "source": "本機",
                "video_id": vid,
                "title": title,
                "singing": bool(info.get("singing")),
                "ip_masked": _mask_ip(str(info.get("ip") or "")),
                "idle_sec": max(0, int(round(now - float(info.get("last_seen") or now)))),
            })
        return {
            "active_clients": total,
            "active_singing": singing,
            "unique_users": len(unique_ips),
            "sessions": sessions,
        }


clients = ClientTracker()
invites = InviteManager(RUNTIME_DIR, manager.gdrive, manager.log, worker_secret=WORKER_SECRET)
stats = PlayStatsStore(
    RUNTIME_DIR / "stats.db",
    node_id="local",
    source_origin="local",
    meta_lookup_fn=lambda vid: manager.get_meta(vid, "pure") or {},
)
if os.environ.get("KARAOKE_TEST_MODE") != "1":
    def _bg_stats_maintenance() -> None:
        while True:
            time.sleep(60)
            try:
                stats.flush_stale_sessions(idle_sec=90.0)
            except Exception:
                pass
    threading.Thread(target=_bg_stats_maintenance, daemon=True, name="stats-flush").start()

_rooms_limiter = BoundedRateLimiter(max_keys=4096)
_join_limiter = BoundedRateLimiter(max_keys=4096)
_search_limiter = BoundedRateLimiter(max_keys=4096)
rooms = PartyRoomManager(
    get_status_fn=lambda vid: manager.get_status(vid, "pure"),
    trigger_separate_fn=lambda vid, cip="": manager.start_separation(vid, "pure", client_ip=cip or "room_local"),
    trigger_lyrics_fn=lambda vid: manager.start_lyrics_generation(vid, "pure", force_ai=False),
    is_cached_fn=lambda vid: manager.get_status(vid, "pure").get("status") == "ready",
    get_song_meta_fn=lambda vid: manager.get_meta(vid, "pure") or {},
    is_gpu_available_fn=lambda: not manager.pause_new_jobs,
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


app = FastAPI(title="YouTube Karaoke AI Backend", version="2.7.0", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(SelectiveGZipMiddleware, minimum_size=500, compresslevel=6)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def security_and_cors_middleware(request: Request, call_next):
    origin = request.headers.get("origin")
    req_host = (request.headers.get("host") or "").strip()
    if origin and not _is_allowed_origin(origin, req_host):
        manager.log.warning("Security", f"Blocked untrusted Origin={origin} on {request.method} {request.url.path}")
        return Response(content='{"detail":"Origin not allowed"}', status_code=403, media_type="application/json")

    # Fail-closed when KARAOKE_WORKER_SECRET is configured: ALL non-localhost requests (i.e. from NAS Gateway)
    # must present matching X-Worker-Secret unless ALLOW_LAN_PWA=1 is explicitly enabled by the host operator.
    client_host = request.client.host if request.client else ""
    req_path = request.url.path
    is_public_pwa_path = ALLOW_LAN_PWA and (
        req_path in ("/", "/m", "/tv", "/manifest.webmanifest", "/api/auth/verify", "/api/search", "/api/separate", "/api/heartbeat")
        or req_path.startswith("/r/")
        or req_path.startswith("/static/")
        or req_path.startswith("/api/rooms")
        or req_path.startswith("/api/status/")
        or req_path.startswith("/api/audio/")
        or req_path == "/api/lyrics"
        or (
            req_path.startswith("/api/lyrics/")
            and not req_path.startswith("/api/lyrics/override")
            and not req_path.startswith("/api/lyrics/raw/")
        )
    )
    if WORKER_SECRET and client_host not in ("127.0.0.1", "::1") and request.method != "OPTIONS" and not is_public_pwa_path:
        provided = request.headers.get("x-worker-secret") or ""
        if not secrets.compare_digest(provided, WORKER_SECRET):
            manager.log.warning("Security", f"Rejected unauthorized remote worker call from {client_host}")
            return Response(content='{"detail":"Unauthorized worker request"}', status_code=403, media_type="application/json")

    if request.method == "OPTIONS":
        resp = Response(status_code=204)
    else:
        resp = await call_next(request)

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
    if req_path.startswith("/api/rooms"):
        resp.headers["Cache-Control"] = "no-store"
    elif req_path.startswith("/static/") and "v=" in str(request.url.query):
        resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    return resp


class SeparateRequest(BaseModel):
    video_id: str
    mode: Literal["pure"] = "pure"


class LyricsRequest(BaseModel):
    video_id: str
    mode: Literal["pure"] = "pure"
    force_ai: bool = False


class LyricsOverrideRequest(BaseModel):
    video_id: str
    mode: Literal["pure"] = "pure"
    text: str


class HeartbeatRequest(BaseModel):
    client_id: str
    video_id: Optional[str] = None
    singing: bool = False
    leaving: bool = False


class SettingsRequest(BaseModel):
    device_mode: Optional[Literal["auto", "gpu", "cpu"]] = None
    storage_mode: Optional[Literal["local", "gdrive"]] = None
    cache_dir: Optional[str] = None
    max_cache_mb: Optional[int] = None
    pause_new_jobs: Optional[bool] = None
    max_queue_size: Optional[int] = None
    rate_limit_per_10min: Optional[int] = None
    max_clients: Optional[int] = None
    max_video_duration_min: Optional[int] = None


class CreateInvitesRequest(BaseModel):
    count: int = 1
    label: str = ""
    max_devices: int = 2


class ToggleInviteRequest(BaseModel):
    code: str
    enabled: bool


def _validate_video_id(video_id: str) -> str:
    if not VIDEO_ID_RE.match(video_id):
        raise HTTPException(status_code=400, detail="Invalid YouTube video_id")
    return video_id


def _require_admin(x_admin_token: Optional[str]) -> None:
    if not x_admin_token or not secrets.compare_digest(x_admin_token, ADMIN_TOKEN):
        raise HTTPException(status_code=403, detail="Admin token required")


def _require_local_or_admin(request: Request, x_admin_token: Optional[str]) -> None:
    """Allow either valid X-Admin-Token OR direct non-proxied localhost browser (NEVER public NAS Gateway or LAN!)."""
    if x_admin_token and secrets.compare_digest(x_admin_token, ADMIN_TOKEN):
        return
    peer = request.client.host if request.client else ""
    is_proxied = bool(
        (request.headers.get("x-worker-secret") or "").strip()
        or (request.headers.get("x-forwarded-for") or "").strip()
    )
    if peer in ("127.0.0.1", "::1") and not is_proxied:
        return
    raise HTTPException(status_code=403, detail="僅限本機管理員修改歌詞")


def _effective_client_ip(request: Request) -> str:
    """Trust X-Forwarded-For ONLY when the request is authenticated by our NAS Gateway via X-Worker-Secret."""
    host = request.client.host if request.client else "127.0.0.1"
    if WORKER_SECRET:
        provided = request.headers.get("x-worker-secret") or ""
        if provided and secrets.compare_digest(provided, WORKER_SECRET):
            xff = (request.headers.get("x-forwarded-for") or "").strip()
            if xff:
                return xff.split(",")[0].strip() or host
    return host


def _catalog_version(items: list[dict]) -> str:
    if not items:
        return "0:0:0"
    total_mb = round(sum(float(i.get("size_mb") or 0) for i in items), 2)
    latest_ts = max(float(i.get("created_at") or 0) for i in items)
    return f"{len(items)}:{total_mb:.2f}:{latest_ts:.2f}"


_gw_telemetry_lock = threading.Lock()
_gw_telemetry: dict = {
    "clients": 0,
    "singing": 0,
    "unique_users": 0,
    "sessions": [],
    "rooms": [],
    "updated_at": 0.0,
}
_GW_TELEMETRY_TTL_SEC = 30.0


def _update_gateway_telemetry_if_authorized(request: Request) -> None:
    if not WORKER_SECRET:
        return
    provided = request.headers.get("x-worker-secret") or ""
    if not provided or not secrets.compare_digest(provided, WORKER_SECRET):
        return
    raw_c = request.headers.get("x-gateway-active-clients")
    raw_s = request.headers.get("x-gateway-active-singing")
    if raw_c is None and raw_s is None:
        return
    try:
        gc = max(0, min(10000, int(raw_c or 0)))
        gs = max(0, min(10000, int(raw_s or 0)))
    except ValueError:
        return
    with _gw_telemetry_lock:
        _gw_telemetry["clients"] = gc
        _gw_telemetry["singing"] = gs
        if not _gw_telemetry.get("sessions"):
            _gw_telemetry["unique_users"] = gc
        _gw_telemetry["updated_at"] = time.time()


def _get_gateway_telemetry() -> tuple[int, int]:
    now = time.time()
    with _gw_telemetry_lock:
        if now - _gw_telemetry["updated_at"] <= _GW_TELEMETRY_TTL_SEC:
            return int(_gw_telemetry["clients"]), int(_gw_telemetry["singing"])
    return 0, 0


def _get_gateway_telemetry_full() -> dict:
    now = time.time()
    with _gw_telemetry_lock:
        if now - _gw_telemetry["updated_at"] <= _GW_TELEMETRY_TTL_SEC:
            return {
                "online": True,
                "clients": int(_gw_telemetry["clients"]),
                "singing": int(_gw_telemetry["singing"]),
                "unique_users": int(_gw_telemetry.get("unique_users") or 0),
                "sessions": [dict(s) for s in _gw_telemetry.get("sessions") or []],
                "rooms": [dict(r) for r in _gw_telemetry.get("rooms") or []],
                "age_sec": max(0, int(round(now - _gw_telemetry["updated_at"]))),
            }
    return {
        "online": False,
        "clients": 0,
        "singing": 0,
        "unique_users": 0,
        "sessions": [],
        "rooms": [],
        "age_sec": -1,
    }


class GatewayTelemetryRequest(BaseModel):
    active_clients: int = 0
    active_singing: int = 0
    unique_users: int = 0
    sessions: list[dict] = []
    rooms: list[dict] = []


@app.post("/api/internal/gateway-telemetry")
def receive_gateway_telemetry(req: GatewayTelemetryRequest, request: Request):
    peer = request.client.host if request.client else ""
    if WORKER_SECRET:
        provided = request.headers.get("x-worker-secret") or ""
        if not provided or not secrets.compare_digest(provided, WORKER_SECRET):
            raise HTTPException(status_code=403, detail="Unauthorized gateway telemetry")
    elif peer not in ("127.0.0.1", "::1", "testclient"):
        raise HTTPException(status_code=403, detail="Localhost only when WORKER_SECRET is unset")

    clean_sessions = []
    for s in (req.sessions or [])[:60]:
        if not isinstance(s, dict):
            continue
        vid = str(s.get("video_id") or "")
        if vid and not VIDEO_ID_RE.match(vid):
            vid = ""
        clean_sessions.append({
            "source": "公網",
            "video_id": vid,
            "title": str(s.get("title") or "")[:120],
            "singing": bool(s.get("singing")),
            "ip_masked": str(s.get("ip_masked") or "")[:32],
            "idle_sec": max(0, min(3600, int(s.get("idle_sec") or 0))),
        })

    clean_rooms = []
    for r in (req.rooms or [])[:32]:
        if not isinstance(r, dict):
            continue
        code = str(r.get("code") or "")
        if not ROOM_CODE_RE.match(code):
            continue
        cvid = str(r.get("current_video_id") or "")
        if cvid and not VIDEO_ID_RE.match(cvid):
            cvid = ""
        clean_rooms.append({
            "source": "公網",
            "code": code,
            "host_online": bool(r.get("host_online")),
            "guest_count": max(0, min(100, int(r.get("guest_count") or 0))),
            "peer_count": max(0, min(100, int(r.get("peer_count") or 0))),
            "current_video_id": cvid,
            "current_title": str(r.get("current_title") or "")[:120],
            "queue_len": max(0, min(200, int(r.get("queue_len") or 0))),
            "idle_sec": max(0, min(86400, int(r.get("idle_sec") or 0))),
        })

    with _gw_telemetry_lock:
        _gw_telemetry["clients"] = max(0, min(10000, int(req.active_clients)))
        _gw_telemetry["singing"] = max(0, min(10000, int(req.active_singing)))
        _gw_telemetry["unique_users"] = max(0, min(10000, int(req.unique_users or req.active_clients)))
        _gw_telemetry["sessions"] = clean_sessions
        _gw_telemetry["rooms"] = clean_rooms
        _gw_telemetry["updated_at"] = time.time()
    return {"status": "ok"}


@app.post("/api/internal/stats-sync")
def receive_gateway_stats_sync(payload: dict, request: Request):
    """Idempotently merge anonymized play/search/action analytics pushed from the 24/7 NAS Gateway."""
    peer = request.client.host if request.client else ""
    if WORKER_SECRET:
        provided = request.headers.get("x-worker-secret") or ""
        if not provided or not secrets.compare_digest(provided, WORKER_SECRET):
            raise HTTPException(status_code=403, detail="Unauthorized stats sync")
    elif peer not in ("127.0.0.1", "::1", "testclient"):
        raise HTTPException(status_code=403, detail="Localhost only when WORKER_SECRET is unset")
    merged = stats.merge_remote_batch(payload if isinstance(payload, dict) else {})
    return {"status": "ok", "merged": merged}


@app.get("/api/stats/summary")
def get_stats_summary(
    request: Request,
    days: int = 30,
    x_admin_token: Optional[str] = Header(default=None),
):
    _require_local_or_admin(request, x_admin_token)
    return {"status": "ok", **stats.get_summary(days=days)}


@app.get("/api/stats/charts")
def get_stats_charts(
    request: Request,
    kind: str = "hot",
    window: str = "7d",
    limit: int = 50,
    min_plays: int = 2,
    x_admin_token: Optional[str] = Header(default=None),
):
    _require_local_or_admin(request, x_admin_token)
    return {"status": "ok", **stats.get_chart(kind=kind, window=window, limit=limit, min_plays=min_plays)}


@app.get("/api/stats/related/{video_id}")
def get_stats_related(
    video_id: str,
    request: Request,
    limit: int = 10,
    days: int = 90,
    x_admin_token: Optional[str] = Header(default=None),
):
    _require_local_or_admin(request, x_admin_token)
    _validate_video_id(video_id)
    items = stats.get_related_songs(video_id, limit=limit, window_days=days)
    return {"status": "ok", "video_id": video_id, "count": len(items), "items": items}


@app.get("/api/stats/song/{video_id}")
def get_stats_song(
    video_id: str,
    request: Request,
    x_admin_token: Optional[str] = Header(default=None),
):
    _require_local_or_admin(request, x_admin_token)
    _validate_video_id(video_id)
    return {"status": "ok", **stats.get_song_stats(video_id)}


@app.get("/api/auth/verify")
def verify_auth_local():
    return {"status": "ok", "auth_required": False, "authenticated": True}


@app.get("/api/health")
def health(request: Request, x_karaoke_client: Optional[str] = Header(default=None)):
    _update_gateway_telemetry_if_authorized(request)
    if x_karaoke_client:
        ip = request.client.host if request.client else "127.0.0.1"
        clients.touch(x_karaoke_client, ip)

    cached = manager.list_cache()
    local_mb = round(sum(item["size_mb"] for item in cached if item.get("storage") == "local"), 2)
    gdrive_mb = round(sum(item["size_mb"] for item in cached if item.get("storage") == "gdrive"), 2)
    free_vram_mb, total_vram_mb = manager.get_vram_free_total_mb()
    csnap = clients.snapshot()
    gw_full = _get_gateway_telemetry_full()
    gw_clients, gw_singing = gw_full["clients"], gw_full["singing"]
    local_rooms_cnt = len(rooms.list_rooms_summary())
    gw_rooms_cnt = len(gw_full["rooms"])

    is_admin = bool(
        request.headers.get("x-admin-token")
        and secrets.compare_digest(request.headers.get("x-admin-token") or "", ADMIN_TOKEN)
    )
    mig = manager.get_migration_state()
    out = {
        "status": "ok",
        "gpu_online": not manager.pause_new_jobs,
        "gpu_offline_message": "AI 伺服器休息中，現有歌庫仍可免費唱" if manager.pause_new_jobs else "",
        "cuda_available": manager.cuda_available,
        "gpu_name": manager.gpu_name,
        "device_mode": manager.device_mode,
        "vram_allocated_mb": manager.get_vram_mb(),
        "vram_free_mb": free_vram_mb,
        "vram_total_mb": total_vram_mb,
        "ffmpeg_found": bool(manager.ffmpeg_dir),
        "storage_mode": manager.storage_mode,
        "gdrive_connected": manager.gdrive.is_configured(),
        "rclone_found": bool(manager.gdrive.refresh_binary()),
        "cache_count": len(cached),
        "catalog_version": _catalog_version(cached),
        "cache_size_mb": round(local_mb + gdrive_mb, 2),
        "local_cache_mb": local_mb,
        "gdrive_cache_mb": gdrive_mb,
        "max_cache_mb": manager.max_cache_mb,
        "active_clients": csnap["active_clients"] + gw_clients,
        "active_singing": csnap["active_singing"] + gw_singing,
        "unique_users": csnap["unique_users"] + gw_full["unique_users"],
        "room_count": local_rooms_cnt + gw_rooms_cnt,
        "gateway_online": gw_full["online"],
        "local_clients": csnap["active_clients"],
        "local_singing": csnap["active_singing"],
        "gateway_clients": gw_clients,
        "gateway_singing": gw_singing,
        "queue_count": manager.get_queue_count(),
        "pending_hq_upgrades": manager.count_pending_hq_upgrades(),
        "pending_lyrics_refinements": manager.count_pending_lyrics_refinements(),
        "pause_new_jobs": manager.pause_new_jobs,
        "max_queue_size": manager.max_queue_size,
        "rate_limit_per_10min": manager.rate_limit_per_10min,
        "max_clients": manager.max_clients,
        "max_video_duration_min": manager.max_video_duration_min,
        "extension_reload_nonce": _get_extension_reload_nonce(),
        "migration_running": mig["running"],
        "migration_done": mig["done"],
        "migration_total": mig["total"],
        "migration_message": mig["message"],
        "migration_error": mig["error"],
    }
    if is_admin:
        out["cache_dir"] = str(manager.cache_dir)
    if WORKER_SECRET and secrets.compare_digest(request.headers.get("x-worker-secret") or "", WORKER_SECRET):
        out["recent_lyrics_updates"] = manager.recent_lyrics_updates()
    return out


@app.post("/api/heartbeat")
def heartbeat(req: HeartbeatRequest, request: Request):
    ip = request.client.host if request.client else "127.0.0.1"
    surf = infer_surface(
        client_id=req.client_id,
        origin=request.headers.get("origin") or "",
        user_agent=request.headers.get("user-agent") or "",
    )
    if req.leaving:
        clients.remove(req.client_id)
        stats.record_heartbeat(req.client_id or ip, None, singing=False, leaving=True, surface=surf)
    else:
        vid = req.video_id if (req.video_id and VIDEO_ID_RE.match(req.video_id)) else None
        allowed = clients.touch(req.client_id, ip, video_id=vid, singing=req.singing)
        if not allowed:
            raise HTTPException(status_code=503, detail="目前已達最大連線人數上限，請稍後再試。")
        rm_code, rm_peers = rooms.find_host_room_for_video(ip, vid or "") if (vid and req.singing) else ("", 1)
        stats.record_heartbeat(
            req.client_id or ip,
            vid,
            singing=bool(req.singing),
            leaving=False,
            surface=surf,
            room_code=rm_code,
            party_size=rm_peers,
        )
    return {"status": "ok", **clients.snapshot(), "extension_reload_nonce": _get_extension_reload_nonce()}


@app.post("/api/settings")
def update_settings(req: SettingsRequest, x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    if req.device_mode is not None:
        if req.device_mode in ("gpu", "auto") and not manager.cuda_available:
            raise HTTPException(status_code=400, detail="CUDA GPU is not available on this machine")
        manager.device_mode = req.device_mode
    if req.storage_mode is not None:
        if req.storage_mode == "gdrive" and not manager.gdrive.is_configured():
            raise HTTPException(status_code=400, detail="請先登入連接 Google Drive")
        manager.storage_mode = req.storage_mode
    if req.max_cache_mb is not None:
        manager.max_cache_mb = max(100, min(50000, int(req.max_cache_mb)))
        manager.enforce_cache_limit()
    if req.cache_dir is not None and req.cache_dir.strip():
        target = Path(req.cache_dir.strip()).resolve()
        target.mkdir(parents=True, exist_ok=True)
        manager.set_cache_dir(target)
    if req.pause_new_jobs is not None:
        manager.pause_new_jobs = bool(req.pause_new_jobs)
    if req.max_queue_size is not None:
        manager.max_queue_size = max(1, min(20, int(req.max_queue_size)))
    if req.rate_limit_per_10min is not None:
        manager.rate_limit_per_10min = max(1, min(50, int(req.rate_limit_per_10min)))
    if req.max_clients is not None:
        manager.max_clients = max(5, min(500, int(req.max_clients)))
    if req.max_video_duration_min is not None:
        manager.max_video_duration_min = max(1, min(180, int(req.max_video_duration_min)))
    manager.save_config()
    return {"status": "ok", "device_mode": manager.device_mode, "storage_mode": manager.storage_mode}


@app.post("/api/admin/reload-extension")
def trigger_extension_reload(x_admin_token: Optional[str] = Header(default=None)):
    global EXTENSION_RELOAD_NONCE
    _require_admin(x_admin_token)
    EXTENSION_RELOAD_NONCE = _get_extension_reload_nonce() + 1
    return {"status": "ok", "extension_reload_nonce": EXTENSION_RELOAD_NONCE}


@app.post("/api/admin/shutdown")
def admin_shutdown(x_admin_token: Optional[str] = Header(default=None)):
    """Cleanly stop the backend (and any active worker subprocesses) even if launched externally."""
    _require_admin(x_admin_token)

    def _delayed_exit() -> None:
        time.sleep(0.15)
        try:
            manager.terminate_active_workers()
        except Exception:
            pass
        os._exit(0)

    threading.Thread(target=_delayed_exit, daemon=True, name="admin-shutdown").start()
    return {"status": "stopping"}


@app.post("/api/admin/gdrive/migrate")
def gdrive_migrate(x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    try:
        res = manager.start_migrate_local_to_gdrive()
        return {"status": "ok", **res}
    except Exception as exc:
        manager.log.error("Migrate", f"Failed to start migration: {exc}")
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/admin/logs/sync")
def sync_logs_now(x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    ok = manager.log.sync_to_gdrive()
    return {"status": "ok", "synced": ok}


@app.get("/api/admin/logs")
def get_recent_logs(lines: int = 120, x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    return {"status": "ok", "log": manager.log.tail(max(10, min(500, lines)))}


_title_cache_lock = threading.Lock()
_title_cache: dict[str, tuple[float, str]] = {}
_title_inflight: set[str] = set()


def _resolve_video_title_nonblocking(video_id: str) -> str:
    """Resolve song title from local/GDrive catalog first, else bounded non-blocking YouTube oEmbed cache."""
    if not video_id or not VIDEO_ID_RE.match(video_id):
        return ""
    try:
        m = manager.get_meta(video_id, "pure") or {}
        t = str(m.get("title") or "").strip()
        if t and t != video_id:
            return t[:120]
    except Exception:
        pass
    now = time.time()
    with _title_cache_lock:
        hit = _title_cache.get(video_id)
        if hit and (now - hit[0]) < 3600.0:
            return hit[1]
        if video_id in _title_inflight:
            return ""
        _title_inflight.add(video_id)

    def _bg_fetch(vid: str = video_id) -> None:
        title = ""
        try:
            oe = _fetch_youtube_oembed(vid)
            if oe and oe.get("title"):
                title = str(oe["title"])[:120]
        except Exception:
            title = ""
        finally:
            with _title_cache_lock:
                if len(_title_cache) >= 256:
                    _title_cache.pop(next(iter(_title_cache)))
                _title_cache[vid] = (time.time(), title)
                _title_inflight.discard(vid)

    threading.Thread(target=_bg_fetch, daemon=True, name=f"oembed-{video_id}").start()
    return ""


@app.get("/api/admin/activity")
def get_live_activity(x_admin_token: Optional[str] = Header(default=None)):
    """Admin-only real-time activity feed: who is singing what, active AI jobs, and live Party Rooms."""
    _require_admin(x_admin_token)
    local_act = clients.activity_snapshot(lambda vid: {"title": _resolve_video_title_nonblocking(vid)})
    gw_full = _get_gateway_telemetry_full()

    sessions = list(local_act["sessions"])
    for gs in gw_full["sessions"]:
        item = dict(gs)
        vid = item.get("video_id") or ""
        if vid and (not item.get("title") or item.get("title") == vid):
            resolved = _resolve_video_title_nonblocking(vid)
            if resolved:
                item["title"] = resolved
        sessions.append(item)
    sessions.sort(key=lambda s: (not bool(s.get("singing")), s.get("source") != "公網", int(s.get("idle_sec") or 0)))

    active_rooms = [{**r, "source": "本機"} for r in rooms.list_rooms_summary()]
    active_rooms.extend(gw_full["rooms"])
    active_jobs = manager.list_active_jobs()

    return {
        "status": "ok",
        "gateway_online": gw_full["online"],
        "active_clients": local_act["active_clients"] + gw_full["clients"],
        "active_singing": local_act["active_singing"] + gw_full["singing"],
        "unique_users": local_act["unique_users"] + gw_full["unique_users"],
        "room_count": len(active_rooms),
        "job_count": len(active_jobs),
        "sessions": sessions[:80],
        "rooms": active_rooms[:32],
        "jobs": active_jobs[:24],
    }


@app.post("/api/admin/gdrive/sync")
def gdrive_sync(x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    count = manager.gdrive.sync_index_from_remote(force_full_scan=True)
    evicted = manager.clear_lyrics_mem_cache()
    if manager.gdrive.is_configured():
        manager.storage_mode = "gdrive"
        manager.save_config()
    return {"status": "ok", "gdrive_count": count, "lyrics_mem_evicted": evicted, "storage_mode": manager.storage_mode}


# -------------------- Invite Codes & Device-Binding Admin API (Tray App Only) --------------------
@app.get("/api/admin/invites")
def list_invites(refresh: int = 0, x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    return {"status": "ok", **invites.list_codes(refresh_bindings=bool(refresh))}


@app.post("/api/admin/invites/create")
def create_invites(req: CreateInvitesRequest, x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    created = invites.create_codes(count=req.count, label=req.label, max_devices=req.max_devices)
    return {"status": "ok", "created": created, **invites.list_codes(refresh_bindings=False)}


@app.post("/api/admin/invites/toggle")
def toggle_invite(req: ToggleInviteRequest, x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    updated = invites.set_enabled(req.code, req.enabled)
    if not updated:
        raise HTTPException(status_code=404, detail="邀請碼不存在")
    return {"status": "ok", "item": updated}


@app.delete("/api/admin/invites/{code}")
def delete_invite(code: str, x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    if not invites.delete_code(code):
        raise HTTPException(status_code=404, detail="邀請碼不存在")
    return {"status": "ok"}


@app.post("/api/admin/invites/sync")
def sync_invites(x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    return {"status": "ok", **invites.sync_now()}


@app.get("/api/status/{video_id}")
def get_status(
    video_id: str,
    request: Request,
    mode: Literal["pure"] = "pure",
    x_karaoke_client: Optional[str] = Header(default=None),
):
    _validate_video_id(video_id)
    if x_karaoke_client:
        ip = request.client.host if request.client else "127.0.0.1"
        clients.touch(x_karaoke_client, ip, video_id=video_id)
    return manager.get_status(video_id, mode)


@app.post("/api/separate")
def separate(
    req: SeparateRequest,
    request: Request,
    x_karaoke_client: Optional[str] = Header(default=None),
):
    _validate_video_id(req.video_id)
    ip = _effective_client_ip(request)
    if x_karaoke_client:
        clients.touch(x_karaoke_client, ip, video_id=req.video_id)
    was_ready = manager.get_status(req.video_id, req.mode).get("status") == "ready"
    try:
        res = manager.start_separation(req.video_id, req.mode, client_ip=ip)
        if not was_ready and not (request.headers.get("x-worker-secret") or ""):
            surf = infer_surface(
                client_id=x_karaoke_client or "",
                origin=request.headers.get("origin") or "",
                user_agent=request.headers.get("user-agent") or "",
            )
            stats.record_action("separate_new", video_id=req.video_id, actor_key=x_karaoke_client or ip, surface=surf)
        return res
    except PermissionError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except OverflowError as exc:
        raise HTTPException(status_code=429, detail=str(exc))


@app.get("/api/audio/{video_id}/{mode}/{stem}")
def get_audio(
    video_id: str,
    mode: Literal["pure"],
    stem: Literal["instrumental", "vocals"],
):
    _validate_video_id(video_id)
    # 1) Serve from local cache if present (strict Path.is_relative_to containment check!)
    audio_path = (manager.get_cache_dir(video_id, mode) / f"{stem}.mp3").resolve()
    if audio_path.is_relative_to(manager.cache_dir.resolve()) and audio_path.exists():
        return FileResponse(
            path=str(audio_path),
            media_type="audio/mpeg",
            filename=f"{video_id}_{mode}_{stem}.mp3",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    # 2) Stream directly from Google Drive cloud cache (0 MB local disk!)
    if manager.gdrive.has_song(video_id, mode):
        try:
            stream = manager.gdrive.open_audio_stream(video_id, mode, stem)
        except FileNotFoundError:
            raise HTTPException(status_code=502, detail="Cloud audio temporarily unavailable")
        except Exception:
            raise HTTPException(status_code=502, detail="Cloud audio stream error")
        return StreamingResponse(
            stream,
            media_type="audio/mpeg",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    raise HTTPException(status_code=404, detail="Audio stem not found in cache")


@app.get("/api/lyrics/raw/{video_id}")
def get_lyrics_raw(
    video_id: str,
    request: Request,
    mode: Literal["pure"] = "pure",
    x_admin_token: Optional[str] = Header(default=None),
):
    _require_local_or_admin(request, x_admin_token)
    _validate_video_id(video_id)
    cur = manager.get_lyrics(video_id, mode)
    lines = cur.get("lines") or []
    plain = "\n".join(str(ln.get("text") or "").strip() for ln in lines if str(ln.get("text") or "").strip())
    return {
        "video_id": video_id,
        "quality": str(cur.get("quality") or ""),
        "source": str(cur.get("source") or ""),
        "quality_score": cur.get("quality_score"),
        "text": plain,
    }


@app.post("/api/lyrics/override")
def override_lyrics(
    req: LyricsOverrideRequest,
    request: Request,
    x_admin_token: Optional[str] = Header(default=None),
):
    _require_local_or_admin(request, x_admin_token)
    _validate_video_id(req.video_id)
    try:
        res = manager.override_lyrics_text(req.video_id, req.mode, req.text)
        stats.record_action("lyrics_override", video_id=req.video_id, actor_key="admin", surface="admin")
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/lyrics/{video_id}")
def get_lyrics(video_id: str, mode: Literal["pure"] = "pure"):
    _validate_video_id(video_id)
    return manager.get_lyrics(video_id, mode)


@app.post("/api/lyrics")
def generate_lyrics(req: LyricsRequest, request: Request):
    _validate_video_id(req.video_id)
    if not req.force_ai:
        existing = manager.get_lyrics(req.video_id, req.mode)
        if existing.get("status") == "ready":
            return existing
    if manager.pause_new_jobs:
        raise HTTPException(status_code=503, detail="AI 伺服器休息中，現有歌庫仍可免費唱")
    peer_host = request.client.host if request.client else "127.0.0.1"
    is_direct_local = peer_host in ("127.0.0.1", "::1") and not (request.headers.get("x-worker-secret") or "")
    ip = _effective_client_ip(request)
    if not is_direct_local and not manager.check_lyrics_rate_limit(ip):
        raise HTTPException(
            status_code=429,
            detail="歌詞請求過於頻繁，請稍後再試。",
        )
    if req.force_ai and not (request.headers.get("x-worker-secret") or ""):
        surf = infer_surface(
            origin=request.headers.get("origin") or "",
            user_agent=request.headers.get("user-agent") or "",
        )
        stats.record_action("lyrics_force_ai", video_id=req.video_id, actor_key=ip, surface=surf)
    return manager.start_lyrics_generation(req.video_id, req.mode, force_ai=req.force_ai)


@app.get("/api/cache")
def get_cache(limit: int = 200, offset: int = 0, q: str = ""):
    all_items = manager.list_cache()
    total_size_mb = round(sum(i["size_mb"] for i in all_items), 2)
    cat_ver = _catalog_version(all_items)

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
        page = filtered[safe_offset : safe_offset + 5000]
    else:
        safe_limit = max(1, min(1000, limit))
        page = filtered[safe_offset : safe_offset + safe_limit]

    return {
        "count": len(filtered),
        "total_songs": len(all_items),
        "returned": len(page),
        "has_more": (safe_offset + len(page)) < len(filtered),
        "catalog_version": cat_ver,
        "total_size_mb": total_size_mb,
        "max_cache_mb": manager.max_cache_mb,
        "storage_mode": manager.storage_mode,
        "items": page,
    }


@app.delete("/api/cache")
def clear_all_cache(x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    removed = manager.delete_cache()
    return {"status": "ok", "removed": removed}


@app.delete("/api/cache/{video_id}")
def clear_video_cache(
    video_id: str,
    mode: Optional[Literal["pure"]] = None,
    x_admin_token: Optional[str] = Header(default=None),
):
    _require_admin(x_admin_token)
    _validate_video_id(video_id)
    removed = manager.delete_cache(video_id, mode)
    return {"status": "ok", "removed": removed}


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
    ip = _effective_client_ip(request)
    live_yt = bool(youtube) and bool(q_clean)
    if not _search_limiter.allow(ip, limit=(25 if live_yt else 90), window_sec=60.0):
        raise HTTPException(status_code=429, detail="搜尋過於頻繁，請稍後再試。")
    max_lim = 500 if (not q_clean or not youtube) else 30
    safe_limit = max(1, min(max_lim, int(limit or 16)))
    items = search_songs_unified(
        q_clean,
        manager.list_cache(),
        include_youtube=bool(youtube),
        limit=safe_limit,
        max_duration_min=getattr(manager, "max_video_duration_min", 20),
    )
    if q_clean and not (request.headers.get("x-worker-secret") or ""):
        surf = infer_surface(
            origin=request.headers.get("origin") or "",
            user_agent=request.headers.get("user-agent") or "",
        )
        stats.record_search(
            q_clean,
            result_count=len(items),
            cached_hits=sum(1 for it in items if it.get("cached")),
            is_youtube_url=bool(extract_youtube_video_id(q_clean)),
            actor_key=ip,
            surface=surf,
        )
    return {"query": q_clean, "count": len(items), "items": items}


@app.post("/api/rooms")
def create_party_room(req: CreateRoomRequest, request: Request):
    ip = _effective_client_ip(request)
    if not _rooms_limiter.allow(ip, limit=6, window_sec=600.0):
        raise HTTPException(status_code=429, detail="開房次數過於頻繁，請稍後再試。")

    # First-Principles Reachable-QR Invariant:
    # A phone camera scanning a PC screen can NEVER reach `127.0.0.1` (nor a NAS-only firewalled port)!
    # When a public Gateway (`KARAOKE_GATEWAY_URL`, e.g. https://karaoke.xinehub.com) is configured and reachable,
    # create the Party Room directly on the Gateway so phones on Wi-Fi, 5G, or VPN scan & connect 100% reliably!
    peer = request.client.host if request.client else ""
    if (
        GATEWAY_URL
        and GATEWAY_URL.startswith(("https://", "http://"))
        and not PUBLIC_BASE_URL
        and peer in ("127.0.0.1", "::1")
        and os.environ.get("KARAOKE_TEST_MODE") != "1"
    ):
        try:
            hdrs = {"User-Agent": "YouTube-AI-Karaoke-Host/1.0"}
            if WORKER_SECRET:
                hdrs["X-Worker-Secret"] = WORKER_SECRET
            r = httpx.post(
                f"{GATEWAY_URL}/api/rooms",
                json={
                    "video_id": req.video_id,
                    "title": req.title,
                    "artist": req.artist,
                    "duration": req.duration,
                },
                headers=hdrs,
                timeout=6.0,
                follow_redirects=False,
            )
            if r.status_code == 200:
                gw_data = r.json()
                gw_code = str(gw_data.get("code") or "")
                if gw_code and ROOM_CODE_RE.match(gw_code):
                    with _RELAYED_ROOMS_LOCK:
                        _RELAYED_ROOMS[gw_code] = GATEWAY_URL
                        _RELAYED_ROOMS.move_to_end(gw_code)
                        while len(_RELAYED_ROOMS) > 256:
                            _RELAYED_ROOMS.popitem(last=False)
                    gw_origin = urlparse(GATEWAY_URL)
                    gw_origin_str = f"{gw_origin.scheme}://{gw_origin.netloc}"
                    ws_scheme = "wss" if gw_origin.scheme == "https" else "ws"
                    gw_data["room_origin"] = gw_origin_str
                    gw_data["ws_base"] = f"{ws_scheme}://{gw_origin.netloc}"
                    if not gw_data.get("room_url") and gw_data.get("guest_key"):
                        gw_data["room_url"] = f"{gw_origin_str}/r/{gw_code}?k={gw_data['guest_key']}"
                    return gw_data
        except Exception as exc:
            manager.log.warning("Rooms", f"Gateway room relay unavailable ({str(exc)[:120]}); falling back to local room")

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
    pub_base = build_safe_room_base_url(
        PUBLIC_BASE_URL,
        request.headers,
        url_scheme=request.url.scheme or "http",
        allow_lan_rewrite=ALLOW_LAN_PWA,
    ) or f"http://127.0.0.1:{LISTEN_PORT}"
    created["room_url"] = f"{pub_base}/r/{created['code']}?k={created['guest_key']}"
    return {"status": "ok", **created}


@app.post("/api/rooms/join")
def join_party_room(req: JoinRoomRequest, request: Request):
    ip = _effective_client_ip(request)
    if not _join_limiter.allow(ip, limit=8, window_sec=600.0):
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
    with _RELAYED_ROOMS_LOCK:
        relayed_gw = _RELAYED_ROOMS.pop(room_code, None)
    if relayed_gw:
        try:
            hdrs = {"User-Agent": "YouTube-AI-Karaoke-Host/1.0"}
            if WORKER_SECRET:
                hdrs["X-Worker-Secret"] = WORKER_SECRET
            r = httpx.post(
                f"{relayed_gw}/api/rooms/{room_code}/close",
                json={"host_secret": req.host_secret},
                headers=hdrs,
                timeout=6.0,
                follow_redirects=False,
            )
            if r.status_code == 200:
                return {"status": "ok"}
        except Exception:
            pass
    if not rooms.close_room(room_code, req.host_secret):
        raise HTTPException(status_code=403, detail="無法關閉 K 房")
    return {"status": "ok"}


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
    peer = ws.client.host if ws.client else ""
    if WORKER_SECRET and peer not in ("127.0.0.1", "::1", "testclient") and not ALLOW_LAN_PWA:
        provided = ws.headers.get("x-worker-secret") or ""
        if not secrets.compare_digest(provided, WORKER_SECRET):
            await ws.close(code=4403, reason="Unauthorized worker websocket")
            return
    cip = extract_client_ip(ws.headers, peer or "127.0.0.1", trust_proxy_headers=False)
    await rooms.handle_ws(ws, room_code, role=role, secret_or_key=key, name=name, client_ip=cip)


if __name__ == "__main__":
    import os
    import uvicorn

    default_host = "0.0.0.0" if WORKER_SECRET else "127.0.0.1"
    bind_host = os.environ.get("KARAOKE_HOST", default_host)
    bind_port = int(os.environ.get("KARAOKE_PORT", "18765"))
    uvicorn.run("main:app", host=bind_host, port=bind_port, reload=False)
