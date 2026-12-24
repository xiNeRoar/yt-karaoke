"""Production-grade Party Room WebSocket Hub, Queue Pre-Separation Lookahead & Unified YouTube Search.

Shared byte-identically between `backend/` (local PC GPU node) and `gateway/` (24/7 NAS Docker gateway):
- Zero extra pip dependencies (stdlib + httpx + fastapi already installed in both runtimes).
- Strictly bounded memory (MAX_ROOMS, MAX_PEERS_PER_ROOM, MAX_QUEUE_LEN, LRU search cache, idle room GC).
- Zero-Trust per-room auth: `host_secret` for TV host actions, ephemeral `guest_key` in TV QR URL for sofa guests.
- Automatic background pre-separation lookahead: silently triggers `/api/separate` + `/api/lyrics` on the next 2
  queued uncached songs while the current song plays so friends experience 0-second transitions!
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import secrets
import socket
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from urllib.parse import quote_plus, urlparse, parse_qs

import httpx
from fastapi import WebSocket

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
ROOM_CODE_RE = re.compile(r"^[0-9]{4,6}$")

MAX_ROOMS = 64
MAX_PEERS_PER_ROOM = 24
MAX_QUEUE_LEN = 50
ROOM_IDLE_TTL_SEC = 10800.0  # 3 hours idle auto-GC
DANMAKU_MIN_INTERVAL_SEC = 1.2
SEARCH_CACHE_MAX = 200
SEARCH_CACHE_TTL_SEC = 300.0

_SEARCH_CACHE: "OrderedDict[str, tuple[float, list[dict]]]" = OrderedDict()
_SEARCH_LOCK = threading.Lock()


def extract_youtube_video_id(raw: str) -> Optional[str]:
    """Extract an 11-char YouTube video ID from a raw ID or any YouTube URL (watch, youtu.be, shorts, music)."""
    s = (raw or "").strip()
    if not s:
        return None
    if VIDEO_ID_RE.match(s):
        return s
    try:
        u = urlparse(s if "://" in s else f"https://{s}")
        host = (u.netloc or "").lower()
        if host.startswith("www."):
            host = host[4:]
        if host == "youtu.be":
            seg = u.path.strip("/").split("/")[0]
            return seg if VIDEO_ID_RE.match(seg) else None
        if host.endswith("youtube.com"):
            qs = parse_qs(u.query)
            v = (qs.get("v") or [""])[0]
            if VIDEO_ID_RE.match(v):
                return v
            parts = [p for p in u.path.strip("/").split("/") if p]
            if len(parts) >= 2 and parts[0] in ("shorts", "embed", "live", "v"):
                return parts[1] if VIDEO_ID_RE.match(parts[1]) else None
    except Exception:
        pass
    return None


def _parse_duration_text(text: str) -> int:
    """Convert YouTube duration label ('3:45', '1:02:10') into integer seconds."""
    if not text:
        return 0
    parts = [p.strip() for p in str(text).split(":") if p.strip().isdigit()]
    if not parts:
        return 0
    sec = 0
    for p in parts:
        sec = sec * 60 + int(p)
    return sec


def _format_duration_sec(sec: float) -> str:
    total = max(0, int(round(float(sec or 0))))
    if total <= 0:
        return ""
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _extract_yt_initial_data(html_text: str) -> Optional[dict]:
    """Extract YouTube's embedded `ytInitialData` JSON object using balanced-brace scanning."""
    markers = ("var ytInitialData = ", "window[\"ytInitialData\"] = ", "ytInitialData = ")
    idx = -1
    for m in markers:
        pos = html_text.find(m)
        if pos != -1:
            idx = pos + len(m)
            break
    if idx < 0:
        return None
    start = html_text.find("{", idx)
    if start < 0:
        return None
    # Use raw_decode so embedded braces inside strings never break parsing
    try:
        dec = json.JSONDecoder()
        obj, _ = dec.raw_decode(html_text, start)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _walk_video_renderers(node: Any, out: list[dict], limit: int) -> None:
    if len(out) >= limit:
        return
    if isinstance(node, dict):
        vr = node.get("videoRenderer")
        if isinstance(vr, dict):
            vid = str(vr.get("videoId") or "")
            if VIDEO_ID_RE.match(vid):
                title_runs = ((vr.get("title") or {}).get("runs") or [])
                title = "".join(str(r.get("text") or "") for r in title_runs).strip()
                owner_runs = (
                    ((vr.get("ownerText") or {}).get("runs") or [])
                    or ((vr.get("longBylineText") or {}).get("runs") or [])
                    or ((vr.get("shortBylineText") or {}).get("runs") or [])
                )
                channel = "".join(str(r.get("text") or "") for r in owner_runs).strip()
                dur_txt = str(((vr.get("lengthText") or {}).get("simpleText") or "")).strip()
                dur_sec = _parse_duration_text(dur_txt)
                # Skip live streams (no duration) & tiny teasers (< 30s)
                if title and dur_sec >= 30:
                    out.append({
                        "video_id": vid,
                        "title": title,
                        "artist": channel,
                        "duration": dur_sec,
                        "duration_text": dur_txt or _format_duration_sec(dur_sec),
                        "thumbnail": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
                        "cached": False,
                    })
                    if len(out) >= limit:
                        return
        for v in node.values():
            if isinstance(v, (dict, list)):
                _walk_video_renderers(v, out, limit)
                if len(out) >= limit:
                    return
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, (dict, list)):
                _walk_video_renderers(item, out, limit)
                if len(out) >= limit:
                    return


def _fetch_youtube_oembed(video_id: str) -> Optional[dict]:
    """Fast zero-key metadata resolution for a pasted YouTube link / raw video ID."""
    url = f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json"
    try:
        r = httpx.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6.0)
        if r.status_code == 200:
            d = r.json()
            title = str(d.get("title") or "").strip()
            author = str(d.get("author_name") or "").strip()
            if title:
                return {
                    "video_id": video_id,
                    "title": title,
                    "artist": author,
                    "duration": 0,
                    "duration_text": "",
                    "thumbnail": f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
                    "cached": False,
                }
    except Exception:
        pass
    return {
        "video_id": video_id,
        "title": f"YouTube 影片 ({video_id})",
        "artist": "",
        "duration": 0,
        "duration_text": "",
        "thumbnail": f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
        "cached": False,
    }


def _fetch_youtube_search_results(query: str, max_results: int = 12) -> list[dict]:
    """Pure-HTTP YouTube search via public watch results page with 5-minute bounded LRU cache."""
    q_norm = re.sub(r"\s+", " ", (query or "").strip())
    if not q_norm:
        return []
    cache_key = q_norm.lower()
    now = time.time()
    with _SEARCH_LOCK:
        hit = _SEARCH_CACHE.get(cache_key)
        if hit and (now - hit[0]) < SEARCH_CACHE_TTL_SEC:
            _SEARCH_CACHE.move_to_end(cache_key)
            return [dict(x) for x in hit[1][:max_results]]

    results: list[dict] = []
    try:
        search_url = f"https://www.youtube.com/results?search_query={quote_plus(q_norm)}&hl=zh-HK"
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "zh-HK,zh-TW;q=0.9,en;q=0.8",
        }
        r = httpx.get(search_url, headers=headers, timeout=8.0, follow_redirects=True)
        if r.status_code == 200 and r.text:
            data = _extract_yt_initial_data(r.text)
            if data:
                raw_vids: list[dict] = []
                _walk_video_renderers(data, raw_vids, max_results * 2)
                seen: set[str] = set()
                for item in raw_vids:
                    vid = item["video_id"]
                    if vid not in seen:
                        seen.add(vid)
                        results.append(item)
                        if len(results) >= max_results:
                            break
    except Exception:
        results = []

    if results:
        with _SEARCH_LOCK:
            _SEARCH_CACHE[cache_key] = (now, [dict(x) for x in results])
            _SEARCH_CACHE.move_to_end(cache_key)
            while len(_SEARCH_CACHE) > SEARCH_CACHE_MAX:
                _SEARCH_CACHE.popitem(last=False)
    return results


def search_songs_unified(
    query: str,
    catalog_items: list[dict],
    include_youtube: bool = True,
    limit: int = 16,
    max_duration_min: int = 20,
) -> list[dict]:
    """Unified search combining instant 0ms cached song library + YouTube live search + direct URL paste."""
    q_raw = (query or "").strip()
    catalog_by_id: dict[str, dict] = {}
    for it in catalog_items:
        vid = str(it.get("video_id") or "")
        if VIDEO_ID_RE.match(vid):
            catalog_by_id[vid] = it

    def _fmt_cached(it: dict) -> dict:
        vid = str(it["video_id"])
        dur = float(it.get("duration") or 0)
        return {
            "video_id": vid,
            "title": str(it.get("title") or vid),
            "artist": str(it.get("artist") or it.get("channel") or ""),
            "duration": int(round(dur)),
            "duration_text": _format_duration_sec(dur),
            "thumbnail": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
            "cached": True,
        }

    # Empty query: return all cached songs sorted newest-first for instant full-library browsing
    if not q_raw:
        ordered = sorted(catalog_items, key=lambda it: float(it.get("created_at") or 0), reverse=True)
        return [_fmt_cached(it) for it in ordered[:limit]]

    # Direct pasted YouTube URL or 11-char video ID
    direct_vid = extract_youtube_video_id(q_raw)
    if direct_vid:
        if direct_vid in catalog_by_id:
            return [_fmt_cached(catalog_by_id[direct_vid])]
        meta = _fetch_youtube_oembed(direct_vid)
        return [meta] if meta else []

    # 1) Match local/cloud cached catalog first (0ms instant songs!)
    tokens = [t for t in re.split(r"\s+", q_raw.lower()) if t]
    cached_hits: list[dict] = []
    seen_vids: set[str] = set()
    for it in catalog_items:
        hay = f"{it.get('title') or ''} {it.get('artist') or ''} {it.get('video_id') or ''}".lower()
        if all(tk in hay for tk in tokens):
            vid = str(it.get("video_id") or "")
            if VIDEO_ID_RE.match(vid) and vid not in seen_vids:
                seen_vids.add(vid)
                cached_hits.append(_fmt_cached(it))
                if len(cached_hits) >= limit:
                    break

    if not include_youtube or len(cached_hits) >= limit:
        return cached_hits[:limit]

    # 2) Append YouTube live search results (marking any cached hit as `cached: True` and deduplicating)
    max_sec = max(120, int(max_duration_min or 20) * 60)
    yt_hits = _fetch_youtube_search_results(q_raw, max_results=max(8, limit))
    combined = list(cached_hits)
    for yh in yt_hits:
        vid = yh["video_id"]
        if vid in seen_vids:
            continue
        if vid in catalog_by_id:
            seen_vids.add(vid)
            combined.append(_fmt_cached(catalog_by_id[vid]))
        else:
            if yh.get("duration", 0) > max_sec:
                continue
            seen_vids.add(vid)
            combined.append(yh)
        if len(combined) >= limit:
            break
    return combined


def guess_lan_ipv4() -> str:
    """Best-effort LAN IPv4 lookup so local dev TV QR codes are scannable by phones on the same Wi-Fi."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
        finally:
            s.close()
    except Exception:
        pass
    return "127.0.0.1"


def sanitize_short_text(raw: Any, max_len: int = 40, default: str = "") -> str:
    txt = re.sub(r"[\x00-\x1f\x7f]+", " ", str(raw or "")).strip()
    txt = re.sub(r"\s+", " ", txt)
    if not txt:
        return default
    return txt[:max_len]


@dataclass
class PeerConn:
    ws: WebSocket
    peer_id: str
    role: str  # "host" | "guest"
    name: str
    last_danmaku_at: float = 0.0


@dataclass
class RoomState:
    code: str
    host_secret: str
    guest_key: str
    created_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    current: Optional[dict] = None
    queue: list[dict] = field(default_factory=list)
    player: dict = field(default_factory=lambda: {
        "vocal_volume": 0,
        "semitones": 0,
        "paused": False,
        "lyrics_enabled": True,
        "lyrics_offset": 0.0,
        "current_time": 0.0,
        "duration": 0.0,
    })
    peers: dict[str, PeerConn] = field(default_factory=dict)

    def has_host_online(self) -> bool:
        return any(p.role == "host" for p in self.peers.values())

    def snapshot(self) -> dict:
        guests = [p.name for p in self.peers.values() if p.role == "guest"]
        return {
            "code": self.code,
            "host_online": self.has_host_online(),
            "peer_count": len(self.peers),
            "guest_count": len(guests),
            "guests": guests[:12],
            "current": dict(self.current) if self.current else None,
            "queue": [dict(q) for q in self.queue],
            "player": dict(self.player),
        }


class PartyRoomManager:
    """Async-safe production Party Room manager with automatic background pre-separation lookahead."""

    def __init__(
        self,
        get_status_fn: Callable[[str], dict],
        trigger_separate_fn: Callable[[str], dict],
        trigger_lyrics_fn: Callable[[str], dict],
        is_cached_fn: Callable[[str], bool],
        get_song_meta_fn: Callable[[str], dict],
        is_gpu_available_fn: Callable[[], bool],
    ) -> None:
        self._lock = threading.RLock()
        self._rooms: dict[str, RoomState] = {}
        self._get_status = get_status_fn
        self._trigger_separate = trigger_separate_fn
        self._trigger_lyrics = trigger_lyrics_fn
        self._is_cached = is_cached_fn
        self._get_song_meta = get_song_meta_fn
        self._is_gpu_available = is_gpu_available_fn
        self._presep_inflight: set[str] = set()

    def _gc_idle_rooms_locked(self) -> None:
        now = time.time()
        expired = [
            code for code, rm in self._rooms.items()
            if (now - rm.last_activity) > ROOM_IDLE_TTL_SEC and not rm.peers
        ]
        for code in expired:
            self._rooms.pop(code, None)
        # Hard cap safeguard: evict oldest idle room if at capacity
        while len(self._rooms) >= MAX_ROOMS:
            idle = [rm for rm in self._rooms.values() if not rm.peers]
            if not idle:
                break
            oldest = min(idle, key=lambda r: r.last_activity)
            self._rooms.pop(oldest.code, None)

    def create_room(
        self,
        initial_video_id: str = "",
        initial_title: str = "",
        initial_artist: str = "",
        initial_duration: float = 0.0,
    ) -> dict:
        with self._lock:
            self._gc_idle_rooms_locked()
            if len(self._rooms) >= MAX_ROOMS:
                raise RuntimeError("同時開啟嘅 K 房已達上限，請稍後再試")
            code = ""
            for _ in range(40):
                cand = f"{random.randint(1000, 9999)}"
                if cand not in self._rooms:
                    code = cand
                    break
            if not code:
                code = f"{random.randint(100000, 999999)}"
            host_secret = secrets.token_urlsafe(18)
            guest_key = secrets.token_urlsafe(9)
            rm = RoomState(code=code, host_secret=host_secret, guest_key=guest_key)
            if initial_video_id and VIDEO_ID_RE.match(initial_video_id):
                meta = self._get_song_meta(initial_video_id) or {}
                rm.current = {
                    "video_id": initial_video_id,
                    "title": sanitize_short_text(initial_title or meta.get("title") or initial_video_id, 120),
                    "artist": sanitize_short_text(initial_artist or meta.get("artist") or "", 60),
                    "duration": int(round(float(initial_duration or meta.get("duration") or 0))),
                    "thumbnail": f"https://i.ytimg.com/vi/{initial_video_id}/hqdefault.jpg",
                    "added_by": "房主",
                }
            self._rooms[code] = rm
            return {
                "code": rm.code,
                "host_secret": rm.host_secret,
                "guest_key": rm.guest_key,
                "state": rm.snapshot(),
            }

    def get_room(self, code: str) -> Optional[RoomState]:
        if not code or not ROOM_CODE_RE.match(code):
            return None
        with self._lock:
            self._gc_idle_rooms_locked()
            return self._rooms.get(code)

    def verify_guest_key(self, code: str, key: str) -> bool:
        rm = self.get_room(code)
        if not rm or not key:
            return False
        return secrets.compare_digest(key, rm.guest_key) or secrets.compare_digest(key, rm.host_secret)

    def verify_host_secret(self, code: str, secret: str) -> bool:
        rm = self.get_room(code)
        if not rm or not secret:
            return False
        return secrets.compare_digest(secret, rm.host_secret)

    def get_room_public_state(self, code: str) -> Optional[dict]:
        rm = self.get_room(code)
        if not rm:
            return None
        with self._lock:
            return rm.snapshot()

    def close_room(self, code: str, host_secret: str) -> bool:
        with self._lock:
            rm = self._rooms.get(code)
            if not rm or not secrets.compare_digest(host_secret or "", rm.host_secret):
                return False
            self._rooms.pop(code, None)
            return True

    def _build_queue_entry(
        self,
        video_id: str,
        title: str,
        artist: str,
        duration: int,
        added_by: str,
    ) -> dict:
        cached = self._is_cached(video_id)
        meta = self._get_song_meta(video_id) or {}
        eff_title = sanitize_short_text(title or meta.get("title") or video_id, 120)
        eff_artist = sanitize_short_text(artist or meta.get("artist") or "", 60)
        eff_dur = int(round(float(duration or meta.get("duration") or 0)))
        status_str = "ready" if cached else "idle"
        progress = 100 if cached else 0
        if not cached:
            try:
                st = self._get_status(video_id) or {}
                s_val = str(st.get("status") or "idle")
                if s_val == "ready":
                    cached = True
                    status_str = "ready"
                    progress = 100
                elif s_val in ("queued", "running"):
                    status_str = s_val
                    progress = int(st.get("progress") or 5)
            except Exception:
                pass
        return {
            "uid": secrets.token_hex(4),
            "video_id": video_id,
            "title": eff_title,
            "artist": eff_artist,
            "duration": eff_dur,
            "thumbnail": f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
            "added_by": sanitize_short_text(added_by, 24, default="朋友"),
            "added_at": time.time(),
            "cached": cached,
            "sep_status": status_str,
            "sep_progress": progress,
        }

    def refresh_queue_statuses(self, code: str) -> bool:
        """Poll current separation status for non-ready items and trigger lookahead on top 2 uncached items."""
        rm = self.get_room(code)
        if not rm:
            return False
        with self._lock:
            items_snap = [dict(q) for q in rm.queue]
        if not items_snap:
            return False

        changed = False
        gpu_ok = self._is_gpu_available()
        to_trigger_sep: list[str] = []
        to_trigger_lyrics: list[str] = []
        updates: dict[str, tuple[bool, str, int]] = {}

        for idx, it in enumerate(items_snap):
            vid = it["video_id"]
            if it.get("sep_status") == "ready" and it.get("cached"):
                continue
            try:
                if self._is_cached(vid):
                    updates[vid] = (True, "ready", 100)
                    to_trigger_lyrics.append(vid)
                    continue
                st = self._get_status(vid) or {}
                s_val = str(st.get("status") or "idle")
                prog = int(st.get("progress") or 0)
                if s_val == "ready":
                    updates[vid] = (True, "ready", 100)
                    to_trigger_lyrics.append(vid)
                elif s_val in ("queued", "running"):
                    updates[vid] = (False, s_val, max(2, min(99, prog)))
                elif s_val == "error":
                    updates[vid] = (False, "error", 0)
                else:
                    updates[vid] = (False, "idle", 0)
                    if idx < 2 and gpu_ok:
                        to_trigger_sep.append(vid)
            except Exception:
                pass

        for vid in to_trigger_sep[:2]:
            with self._lock:
                if vid in self._presep_inflight:
                    continue
                self._presep_inflight.add(vid)
            try:
                res = self._trigger_separate(vid) or {}
                s_val = str(res.get("status") or "queued")
                prog = int(res.get("progress") or 5)
                updates[vid] = (s_val == "ready", s_val, 100 if s_val == "ready" else max(2, prog))
            except Exception:
                pass
            finally:
                with self._lock:
                    self._presep_inflight.discard(vid)

        for vid in to_trigger_lyrics[:2]:
            try:
                self._trigger_lyrics(vid)
            except Exception:
                pass

        with self._lock:
            rm_cur = self._rooms.get(code)
            if not rm_cur:
                return False
            for q in rm_cur.queue:
                u = updates.get(q["video_id"])
                if u:
                    c_new, st_new, p_new = u
                    if q.get("cached") != c_new or q.get("sep_status") != st_new or q.get("sep_progress") != p_new:
                        q["cached"] = c_new
                        q["sep_status"] = st_new
                        q["sep_progress"] = p_new
                        changed = True
        return changed

    async def broadcast(self, code: str, payload: dict, exclude_peer: Optional[str] = None) -> None:
        rm = self.get_room(code)
        if not rm:
            return
        with self._lock:
            targets = [p for pid, p in rm.peers.items() if pid != exclude_peer]
        dead: list[str] = []
        raw = json.dumps(payload, ensure_ascii=False)
        for p in targets:
            try:
                await asyncio.wait_for(p.ws.send_text(raw), timeout=4.0)
            except Exception:
                dead.append(p.peer_id)
        if dead:
            with self._lock:
                rm_now = self._rooms.get(code)
                if rm_now:
                    for pid in dead:
                        rm_now.peers.pop(pid, None)

    async def send_to_hosts(self, code: str, payload: dict) -> None:
        rm = self.get_room(code)
        if not rm:
            return
        with self._lock:
            targets = [p for p in rm.peers.values() if p.role == "host"]
        raw = json.dumps(payload, ensure_ascii=False)
        for p in targets:
            try:
                await asyncio.wait_for(p.ws.send_text(raw), timeout=4.0)
            except Exception:
                pass

    async def broadcast_state(self, code: str, toast: str = "") -> None:
        snap = self.get_room_public_state(code)
        if not snap:
            return
        msg: dict[str, Any] = {"type": "state", "state": snap}
        if toast:
            msg["toast"] = toast
        await self.broadcast(code, msg)

    async def handle_ws(
        self,
        ws: WebSocket,
        code: str,
        role: str,
        secret_or_key: str,
        name: str,
    ) -> None:
        rm = self.get_room(code)
        if not rm:
            await ws.close(code=4404, reason="Room not found")
            return
        if role == "host":
            if not self.verify_host_secret(code, secret_or_key):
                await ws.close(code=4403, reason="Invalid host secret")
                return
        else:
            role = "guest"
            if not self.verify_guest_key(code, secret_or_key):
                await ws.close(code=4403, reason="Invalid room key")
                return

        with self._lock:
            if len(rm.peers) >= MAX_PEERS_PER_ROOM:
                await ws.close(code=4429, reason="Room full")
                return

        await ws.accept()
        peer_id = secrets.token_hex(6)
        clean_name = sanitize_short_text(name, 20, default=("電視主機" if role == "host" else "朋友"))
        peer = PeerConn(ws=ws, peer_id=peer_id, role=role, name=clean_name)

        with self._lock:
            rm.peers[peer_id] = peer
            rm.last_activity = time.time()

        await self.broadcast_state(code, toast=(f"📱 {clean_name} 加入咗 K 房" if role == "guest" else ""))

        # Periodic status watcher task (only runs while connected; updates queue pre-separation progress)
        stop_bg = asyncio.Event()

        async def _status_poller() -> None:
            while not stop_bg.is_set():
                try:
                    await asyncio.wait_for(stop_bg.wait(), timeout=4.0)
                    break
                except asyncio.TimeoutError:
                    pass
                # Only first peer in room drives background polling to avoid duplicate work
                rm_now = self.get_room(code)
                if not rm_now:
                    break
                with self._lock:
                    first_pid = next(iter(rm_now.peers), None)
                    has_pending = any(q.get("sep_status") != "ready" for q in rm_now.queue)
                if first_pid == peer_id and has_pending:
                    changed = await asyncio.to_thread(self.refresh_queue_statuses, code)
                    if changed:
                        await self.broadcast_state(code)

        poller_task = asyncio.create_task(_status_poller())
        try:
            while True:
                raw_msg = await ws.receive_text()
                if len(raw_msg) > 8192:
                    continue
                try:
                    data = json.loads(raw_msg)
                except Exception:
                    continue
                if not isinstance(data, dict):
                    continue
                await self._dispatch_message(code, peer, data)
        except Exception:
            pass
        finally:
            stop_bg.set()
            poller_task.cancel()
            with self._lock:
                rm_end = self._rooms.get(code)
                if rm_end:
                    rm_end.peers.pop(peer_id, None)
                    rm_end.last_activity = time.time()
            await self.broadcast_state(code)

    async def _dispatch_message(self, code: str, peer: PeerConn, msg: dict) -> None:
        mtype = str(msg.get("type") or "").strip()
        rm = self.get_room(code)
        if not rm:
            return
        with self._lock:
            rm.last_activity = time.time()

        if mtype == "ping":
            try:
                await peer.ws.send_text('{"type":"pong"}')
            except Exception:
                pass
            return

        if mtype == "set_name":
            new_n = sanitize_short_text(msg.get("name"), 20)
            if new_n:
                with self._lock:
                    peer.name = new_n
                await self.broadcast_state(code)
            return

        if mtype == "queue_add":
            vid = extract_youtube_video_id(str(msg.get("video_id") or ""))
            if not vid:
                return
            play_next = bool(msg.get("play_next"))
            entry = await asyncio.to_thread(
                self._build_queue_entry,
                vid,
                str(msg.get("title") or ""),
                str(msg.get("artist") or ""),
                int(msg.get("duration") or 0),
                peer.name,
            )
            with self._lock:
                if len(rm.queue) >= MAX_QUEUE_LEN:
                    return
                if play_next:
                    rm.queue.insert(0, entry)
                else:
                    rm.queue.append(entry)
            toast = (
                f"⬆️ {peer.name} 插播了《{entry['title']}》"
                if play_next
                else f"🎵 {peer.name} 點了《{entry['title']}》"
            )
            await self.broadcast_state(code, toast=toast)
            # Trigger background lookahead immediately off the event loop!
            changed = await asyncio.to_thread(self.refresh_queue_statuses, code)
            if changed:
                await self.broadcast_state(code)
            return

        if mtype == "queue_promote":
            uid = str(msg.get("uid") or "")
            promoted_title = ""
            with self._lock:
                idx = next((i for i, q in enumerate(rm.queue) if q.get("uid") == uid), -1)
                if idx > 0:
                    item = rm.queue.pop(idx)
                    rm.queue.insert(0, item)
                    promoted_title = item.get("title", "")
            if promoted_title:
                await self.broadcast_state(code, toast=f"⬆️ {peer.name} 插播了《{promoted_title}》")
                changed = await asyncio.to_thread(self.refresh_queue_statuses, code)
                if changed:
                    await self.broadcast_state(code)
            return

        if mtype == "queue_remove":
            uid = str(msg.get("uid") or "")
            removed_title = ""
            with self._lock:
                idx = next((i for i, q in enumerate(rm.queue) if q.get("uid") == uid), -1)
                if idx >= 0:
                    removed_title = rm.queue.pop(idx).get("title", "")
            if removed_title:
                await self.broadcast_state(code, toast=f"✕ {peer.name} 移除了《{removed_title}》")
            return

        if mtype == "set_vocal_volume":
            try:
                val = max(0, min(100, int(round(float(msg.get("value", 0))))))
            except Exception:
                return
            with self._lock:
                rm.player["vocal_volume"] = val
            lbl = "純伴奏 0%" if val == 0 else (f"導唱 {val}%" if val < 95 else "原唱 100%")
            await self.send_to_hosts(code, {"type": "cmd", "action": "set_vocal_volume", "value": val, "by": peer.name})
            await self.broadcast_state(code, toast=f"🎛️ {peer.name} 切換至：{lbl}")
            return

        if mtype == "set_semitones":
            try:
                val = max(-6, min(6, int(round(float(msg.get("value", 0))))))
            except Exception:
                return
            with self._lock:
                rm.player["semitones"] = val
            lbl = "原調" if val == 0 else (f"+{val} Key" if val > 0 else f"{val} Key")
            await self.send_to_hosts(code, {"type": "cmd", "action": "set_semitones", "value": val, "by": peer.name})
            await self.broadcast_state(code, toast=f"🎹 {peer.name} 升降 Key：{lbl}")
            return

        if mtype == "toggle_pause":
            with self._lock:
                nxt_p = bool(msg.get("paused")) if "paused" in msg else (not bool(rm.player.get("paused")))
                rm.player["paused"] = nxt_p
            await self.send_to_hosts(code, {"type": "cmd", "action": "set_paused", "paused": nxt_p, "by": peer.name})
            await self.broadcast_state(code, toast=f"{'⏸' if nxt_p else '▶'} {peer.name} {'暫停了播放' if nxt_p else '繼續播放'}")
            return

        if mtype == "replay":
            with self._lock:
                rm.player["paused"] = False
                rm.player["current_time"] = 0.0
            await self.send_to_hosts(code, {"type": "cmd", "action": "replay", "by": peer.name})
            await self.broadcast_state(code, toast=f"↺ {peer.name} 重新開始本曲")
            return

        if mtype == "set_lyrics_enabled":
            en = bool(msg.get("enabled", True))
            with self._lock:
                rm.player["lyrics_enabled"] = en
            await self.send_to_hosts(code, {"type": "cmd", "action": "set_lyrics_enabled", "enabled": en, "by": peer.name})
            await self.broadcast_state(code, toast=f"💬 {peer.name} {'開啟' if en else '關閉'}了 KTV 歌詞")
            return

        if mtype == "set_lyrics_offset":
            try:
                off = max(-5.0, min(5.0, round(float(msg.get("value", 0.0)), 1)))
            except Exception:
                return
            with self._lock:
                rm.player["lyrics_offset"] = off
            await self.send_to_hosts(code, {"type": "cmd", "action": "set_lyrics_offset", "value": off, "by": peer.name})
            await self.broadcast_state(code)
            return

        if mtype in ("skip_next", "host_song_ended"):
            if mtype == "host_song_ended" and peer.role != "host":
                return
            next_item = None
            with self._lock:
                if rm.queue:
                    # Prefer first ready song if head is still separating so the room never stalls!
                    r_idx = next((i for i, q in enumerate(rm.queue) if q.get("sep_status") == "ready"), 0)
                    next_item = rm.queue.pop(r_idx)
                    rm.current = {
                        "video_id": next_item["video_id"],
                        "title": next_item["title"],
                        "artist": next_item.get("artist", ""),
                        "duration": next_item.get("duration", 0),
                        "thumbnail": next_item.get("thumbnail", ""),
                        "added_by": next_item.get("added_by", "朋友"),
                    }
                    rm.player["paused"] = False
                    rm.player["current_time"] = 0.0
                    rm.player["semitones"] = 0
            if next_item:
                await self.send_to_hosts(
                    code,
                    {
                        "type": "cmd",
                        "action": "play_video",
                        "video_id": next_item["video_id"],
                        "title": next_item["title"],
                        "artist": next_item.get("artist", ""),
                        "by": peer.name,
                    },
                )
                toast = (
                    f"⏭ {peer.name} 切歌：《{next_item['title']}》"
                    if mtype == "skip_next"
                    else f"🎵 自動播放下一首：《{next_item['title']}》"
                )
                await self.broadcast_state(code, toast=toast)
                changed = await asyncio.to_thread(self.refresh_queue_statuses, code)
                if changed:
                    await self.broadcast_state(code)
            elif mtype == "skip_next":
                await self.broadcast_state(code, toast="歌單已經冇歌啦，快啲搜歌點歌！")
            return

        if mtype == "danmaku":
            now = time.time()
            if (now - peer.last_danmaku_at) < DANMAKU_MIN_INTERVAL_SEC:
                return
            txt = sanitize_short_text(msg.get("text"), 40)
            if not txt:
                return
            peer.last_danmaku_at = now
            await self.broadcast(
                code,
                {
                    "type": "danmaku",
                    "text": txt,
                    "by": peer.name,
                    "color": sanitize_short_text(msg.get("color"), 16, default="#ffffff"),
                },
            )
            return

        if mtype == "host_sync" and peer.role == "host":
            vid = str(msg.get("video_id") or "")
            with self._lock:
                if vid and VIDEO_ID_RE.match(vid):
                    cur_v = (rm.current or {}).get("video_id")
                    if cur_v != vid:
                        rm.current = {
                            "video_id": vid,
                            "title": sanitize_short_text(msg.get("title") or vid, 120),
                            "artist": sanitize_short_text(msg.get("artist") or "", 60),
                            "duration": int(round(float(msg.get("duration") or 0))),
                            "thumbnail": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
                            "added_by": (rm.current or {}).get("added_by", "房主"),
                        }
                    elif msg.get("title") and rm.current:
                        rm.current["title"] = sanitize_short_text(msg.get("title"), 120)
                if "vocal_volume" in msg:
                    rm.player["vocal_volume"] = max(0, min(100, int(round(float(msg.get("vocal_volume") or 0)))))
                if "semitones" in msg:
                    rm.player["semitones"] = max(-6, min(6, int(round(float(msg.get("semitones") or 0)))))
                if "paused" in msg:
                    rm.player["paused"] = bool(msg.get("paused"))
                if "lyrics_enabled" in msg:
                    rm.player["lyrics_enabled"] = bool(msg.get("lyrics_enabled"))
                if "lyrics_offset" in msg:
                    rm.player["lyrics_offset"] = round(float(msg.get("lyrics_offset") or 0.0), 1)
                if "current_time" in msg:
                    rm.player["current_time"] = max(0.0, round(float(msg.get("current_time") or 0.0), 1))
                if "duration" in msg:
                    rm.player["duration"] = max(0.0, round(float(msg.get("duration") or 0.0), 1))
            await self.broadcast_state(code)
            return

        if mtype == "close_room" and peer.role == "host":
            await self.broadcast(code, {"type": "room_closed", "reason": "房主已關閉客廳 K 房"})
            with self._lock:
                self._rooms.pop(code, None)
            return
