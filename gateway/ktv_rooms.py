"""Production-grade Party Room WebSocket Hub, Queue Pre-Separation Lookahead & Unified YouTube Search.

Shared byte-identically between `backend/` (local PC GPU node) and `gateway/` (24/7 NAS Docker gateway):
- Zero extra pip dependencies (stdlib + httpx + fastapi already installed in both runtimes).
- Strictly bounded memory: O(1) LRU `BoundedRateLimiter`, MAX_ROOMS, MAX_ROOMS_PER_IP, MAX_PEERS_PER_ROOM,
  MAX_QUEUE_LEN, LRU search cache, idle WS receive timeout (90s), and idle room GC even with zombie peers.
- Zero-Trust per-room auth: CSPRNG room codes, 144-bit `host_secret`, ephemeral `guest_key`, first-frame WS JSON
  auth (zero secrets in WS URLs), strict Origin validation, and server-side metadata/ownership invariants.
- Automatic background pre-separation lookahead: coalesced + rate-limited against creator IP on top 2 uncached songs.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import math
import os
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
SAFE_HOST_RE = re.compile(r"^[A-Za-z0-9._-]+(?::\d{1,5})?$")

MAX_ROOMS = 64
MAX_ROOMS_PER_IP = 3
MAX_PEERS_PER_ROOM = 24
MAX_QUEUE_LEN = 50
ROOM_IDLE_TTL_SEC = 10800.0  # 3 hours idle auto-GC for active rooms
EMPTY_ROOM_TTL_SEC = 300.0  # 5 minutes GC when 0 peers are connected
WS_RECV_IDLE_TIMEOUT_SEC = 90.0  # clients ping every 25s
WS_AUTH_TIMEOUT_SEC = 5.0
WS_SEND_TIMEOUT_SEC = 1.5
WS_MSG_WINDOW_SEC = 2.0
WS_MSG_MAX_PER_WINDOW = 16
DANMAKU_MIN_INTERVAL_SEC = 1.2
SEARCH_CACHE_MAX = 200
SEARCH_CACHE_TTL_SEC = 300.0
SEARCH_QUERY_MAX_LEN = 120
SEARCH_MAX_TOKENS = 12
SEARCH_MAX_BODY_BYTES = 3 * 1024 * 1024
REFRESH_COOLDOWN_SEC = 2.5

_RESERVED_HOST_NAMES = {"房主", "電視主機", "host", "admin", "系統", "system"}

_SEARCH_CACHE: "OrderedDict[str, tuple[float, list[dict]]]" = OrderedDict()
_SEARCH_LOCK = threading.Lock()
_YT_HTTP_SEM = threading.BoundedSemaphore(4)
_YT_HTTP_CLIENT = httpx.Client(
    timeout=httpx.Timeout(8.0, connect=4.0),
    limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
    follow_redirects=False,
)


class BoundedRateLimiter:
    """Thread-safe O(1) LRU sliding-window rate limiter (immune to O(N^2) spoofed-IP lock DoS)."""

    def __init__(self, max_keys: int = 4096) -> None:
        self._max_keys = max(64, int(max_keys))
        self._lock = threading.Lock()
        self._buckets: "OrderedDict[str, list[float]]" = OrderedDict()

    def allow(self, key: str, limit: int, window_sec: float = 600.0) -> bool:
        if limit <= 0:
            return False
        now = time.time()
        cutoff = now - window_sec
        k = (key or "unknown")[:96]
        with self._lock:
            hist = self._buckets.get(k)
            if hist is not None:
                hist = [t for t in hist if t > cutoff]
                if len(hist) >= limit:
                    self._buckets[k] = hist
                    self._buckets.move_to_end(k)
                    return False
                hist.append(now)
                self._buckets[k] = hist
                self._buckets.move_to_end(k)
                return True
            while len(self._buckets) >= self._max_keys:
                self._buckets.popitem(last=False)
            self._buckets[k] = [now]
            return True


def _parse_ip_str(raw: str) -> Optional[str]:
    s = (raw or "").strip()
    if not s or len(s) > 64:
        return None
    try:
        return str(ipaddress.ip_address(s))
    except ValueError:
        return None


def is_private_or_loopback_ip(raw: str) -> bool:
    s = (raw or "").strip()
    if not s:
        return False
    try:
        ip = ipaddress.ip_address(s)
        return bool(ip.is_private or ip.is_loopback or ip.is_link_local)
    except ValueError:
        return False


def _parse_trusted_proxy_nets() -> list:
    raw = os.environ.get("TRUSTED_PROXY_CIDRS", "").strip()
    nets = []
    if raw:
        for tok in raw.split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                nets.append(ipaddress.ip_network(tok, strict=False))
            except ValueError:
                pass
    return nets


_TRUSTED_PROXY_NETS = _parse_trusted_proxy_nets()


def _is_trusted_proxy_peer(peer_host: str) -> bool:
    if not peer_host:
        return False
    try:
        ip = ipaddress.ip_address(peer_host)
    except ValueError:
        return False
    if _TRUSTED_PROXY_NETS:
        return any(ip in net for net in _TRUSTED_PROXY_NETS)
    # Default: trust proxy headers ONLY when the direct TCP peer is a local/private reverse proxy
    # (Docker bridge, Nginx Proxy Manager, Synology proxy, loopback).
    return bool(ip.is_private or ip.is_loopback)


def extract_client_ip(headers: Any, peer_host: str, trust_proxy_headers: bool = True) -> str:
    """Safely extract and validate client IP; never trust spoofed proxy headers from untrusted peers."""
    clean_peer = _parse_ip_str(peer_host) or "127.0.0.1"
    if not trust_proxy_headers or not _is_trusted_proxy_peer(clean_peer):
        return clean_peer

    for hdr in ("cf-connecting-ip", "x-real-ip"):
        cand = _parse_ip_str(headers.get(hdr) or "")
        if cand:
            return cand

    xff = (headers.get("x-forwarded-for") or "").strip()
    if xff:
        # Pick rightmost untrusted hop (or first valid IP if all hops are private)
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        valid = [v for p in parts if (v := _parse_ip_str(p))]
        for ip_s in reversed(valid):
            if not _is_trusted_proxy_peer(ip_s):
                return ip_s
        if valid:
            return valid[0]
    return clean_peer


def is_allowed_origin(
    origin: Optional[str],
    request_host: str = "",
    public_base_url: str = "",
    allowed_ext_ids: Optional[set[str]] = None,
    allow_local_port: Optional[int] = None,
) -> bool:
    """Strict (scheme, netloc) Origin check shared by HTTP CORS middleware AND WebSocket handshakes."""
    if not origin:
        return False
    orig = origin.strip().rstrip("/")
    if orig == "https://www.youtube.com":
        return True
    if orig.startswith("chrome-extension://"):
        ext_id = orig[len("chrome-extension://"):].split("/", 1)[0]
        if allowed_ext_ids:
            return ext_id in allowed_ext_ids
        return bool(ext_id and re.match(r"^[a-p]{32}$", ext_id))
    try:
        u = urlparse(orig)
        if u.scheme not in ("http", "https") or not u.netloc:
            return False
        orig_netloc = u.netloc.lower()
        if public_base_url:
            pu = urlparse(public_base_url)
            if u.scheme == pu.scheme and orig_netloc == pu.netloc.lower():
                return True
            # When PUBLIC_BASE_URL is https, never allow http downgrade to the same host
            if pu.scheme == "https" and orig_netloc == pu.netloc.lower():
                return False
        if request_host:
            req_h = request_host.strip().lower()
            if orig_netloc == req_h:
                if public_base_url and urlparse(public_base_url).scheme == "https" and u.scheme != "https":
                    return False
                return True
        if allow_local_port is not None:
            if u.scheme == "http" and orig_netloc in (
                f"127.0.0.1:{allow_local_port}",
                f"localhost:{allow_local_port}",
            ):
                return True
    except Exception:
        return False
    return False


def build_safe_room_base_url(
    public_base_url: str,
    headers: Any,
    url_scheme: str = "https",
    allow_lan_rewrite: bool = False,
) -> str:
    """Construct validated base URL for QR links (immune to Host / X-Forwarded-Proto header injection)."""
    pub = (public_base_url or "").strip().rstrip("/")
    if pub:
        return pub
    raw_proto = (headers.get("x-forwarded-proto") or url_scheme or "http").split(",")[0].strip().lower()
    proto = raw_proto if raw_proto in ("http", "https") else "http"
    raw_host = (headers.get("host") or "").strip()
    if not raw_host or not SAFE_HOST_RE.match(raw_host):
        return ""
    if allow_lan_rewrite and (raw_host.startswith("127.0.0.1:") or raw_host.startswith("localhost:")):
        port_s = raw_host.split(":", 1)[1]
        raw_host = f"{guess_lan_ipv4()}:{port_s}"
    return f"{proto}://{raw_host}"


def extract_youtube_video_id(raw: str) -> Optional[str]:
    """Extract an 11-char YouTube video ID from a raw ID or any YouTube URL (watch, youtu.be, shorts, music)."""
    s = (raw or "").strip()
    if not s or len(s) > 300:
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
        if host == "youtube.com" or host.endswith(".youtube.com"):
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
    if not isinstance(sec, (int, float)) or not math.isfinite(sec):
        return ""
    total = max(0, int(round(float(sec or 0))))
    if total <= 0:
        return ""
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def format_audio_ver(meta: Optional[dict]) -> str:
    """Canonical cache-busting audio version tag shared across separator, gateway, search, and PWA Cache API."""
    if not isinstance(meta, dict):
        return "gpu_hq"
    q_tier = str(meta.get("quality_tier") or "gpu_hq")
    m_tag = re.sub(r"[^a-zA-Z0-9]+", "", str(meta.get("model") or ""))[:14]
    try:
        c_ts = int(float(meta.get("created_at") or 0))
    except Exception:
        c_ts = 0
    ver_parts = [p for p in (q_tier, m_tag, str(c_ts) if c_ts > 0 else "") if p]
    return "_".join(ver_parts) or q_tier


def _extract_yt_initial_data(html_text: str) -> Optional[dict]:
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
    try:
        dec = json.JSONDecoder()
        obj, _ = dec.raw_decode(html_text, start)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _yt_text(obj: Any) -> str:
    if not isinstance(obj, dict):
        return ""
    st = obj.get("simpleText")
    if isinstance(st, str) and st.strip():
        return st.strip()
    runs = obj.get("runs")
    if isinstance(runs, list):
        return "".join(str(r.get("text") or "") for r in runs if isinstance(r, dict)).strip()
    return ""


def _walk_video_renderers(node: Any, out: list[dict], limit: int) -> None:
    if len(out) >= limit:
        return
    if isinstance(node, dict):
        vr = (
            node.get("videoRenderer")
            or node.get("compactVideoRenderer")
            or node.get("gridVideoRenderer")
        )
        if isinstance(vr, dict):
            vid = str(vr.get("videoId") or "")
            if VIDEO_ID_RE.match(vid):
                title = _yt_text(vr.get("title"))
                channel = (
                    _yt_text(vr.get("ownerText"))
                    or _yt_text(vr.get("longBylineText"))
                    or _yt_text(vr.get("shortBylineText"))
                )
                dur_txt = _yt_text(vr.get("lengthText"))
                dur_sec = _parse_duration_text(dur_txt)
                if title and dur_sec >= 30:
                    out.append({
                        "video_id": vid,
                        "title": title[:160],
                        "artist": channel[:80],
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
    if not VIDEO_ID_RE.match(video_id):
        return None
    url = f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json"
    try:
        if not _YT_HTTP_SEM.acquire(timeout=2.5):
            return None
        try:
            r = _YT_HTTP_CLIENT.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=5.0)
        finally:
            _YT_HTTP_SEM.release()
        if r.status_code == 200 and len(r.content) < 65536:
            d = r.json()
            title = sanitize_short_text(d.get("title"), 120)
            author = sanitize_short_text(d.get("author_name"), 60)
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
    return None


_YT_CONSENT_COOKIE = "SOCS=CAESEwgDEgk0ODE3Nzk3MjQaAmVuIAEaBgiA_LyaBg"
_YT_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _dedup_video_items(raw_vids: list[dict], max_results: int) -> list[dict]:
    results: list[dict] = []
    seen: set[str] = set()
    for item in raw_vids:
        vid = item.get("video_id") or ""
        if vid and vid not in seen:
            seen.add(vid)
            results.append(item)
            if len(results) >= max_results:
                break
    return results


def _fetch_youtube_innertube_search(q_norm: str, max_results: int) -> list[dict]:
    """Layer 1: YouTube InnerTube JSON API — compact (~300KB), immune to EU/NAS HTML consent redirects."""
    payload = {
        "context": {
            "client": {
                "clientName": "WEB",
                "clientVersion": "2.20250101.00.00",
                "hl": "zh-HK",
                "gl": "HK",
            }
        },
        "query": q_norm,
    }
    headers = {
        "User-Agent": _YT_BROWSER_UA,
        "Accept-Language": "zh-HK,zh-TW;q=0.9,en;q=0.8",
        "Origin": "https://www.youtube.com",
        "Referer": "https://www.youtube.com/",
        "Cookie": _YT_CONSENT_COOKIE,
    }
    chunks: list[bytes] = []
    total_b = 0
    with _YT_HTTP_CLIENT.stream(
        "POST",
        "https://www.youtube.com/youtubei/v1/search?prettyPrint=false",
        json=payload,
        headers=headers,
    ) as r:
        if r.status_code != 200:
            return []
        for ch in r.iter_bytes(65536):
            total_b += len(ch)
            if total_b > SEARCH_MAX_BODY_BYTES:
                break
            chunks.append(ch)
    if not chunks:
        return []
    data = json.loads(b"".join(chunks).decode("utf-8", errors="ignore"))
    if not isinstance(data, dict):
        return []
    raw_vids: list[dict] = []
    _walk_video_renderers(data, raw_vids, max_results * 2)
    return _dedup_video_items(raw_vids, max_results)


def _fetch_youtube_html_search(q_norm: str, max_results: int) -> list[dict]:
    """Layer 2 fallback: public /results HTML with SOCS consent cookie and same-host redirect safety."""
    url = f"https://www.youtube.com/results?search_query={quote_plus(q_norm)}&hl=zh-HK&gl=HK"
    headers = {
        "User-Agent": _YT_BROWSER_UA,
        "Accept-Language": "zh-HK,zh-TW;q=0.9,en;q=0.8",
        "Cookie": _YT_CONSENT_COOKIE,
    }
    html_text = ""
    for _hop in range(3):
        chunks: list[bytes] = []
        total_b = 0
        next_url = ""
        with _YT_HTTP_CLIENT.stream("GET", url, headers=headers) as r:
            if r.status_code in (301, 302, 303, 307, 308):
                loc = (r.headers.get("location") or "").strip()
                if loc.startswith("/"):
                    loc = f"https://www.youtube.com{loc}"
                pu = urlparse(loc)
                if pu.scheme == "https" and pu.netloc.lower() in ("www.youtube.com", "youtube.com", "m.youtube.com"):
                    next_url = loc
            elif r.status_code == 200:
                for ch in r.iter_bytes(65536):
                    total_b += len(ch)
                    if total_b > SEARCH_MAX_BODY_BYTES:
                        break
                    chunks.append(ch)
        if next_url:
            url = next_url
            continue
        html_text = b"".join(chunks).decode("utf-8", errors="ignore")
        break
    if not html_text:
        return []
    data = _extract_yt_initial_data(html_text)
    if not data:
        return []
    raw_vids: list[dict] = []
    _walk_video_renderers(data, raw_vids, max_results * 2)
    return _dedup_video_items(raw_vids, max_results)


def _fetch_youtube_search_results(query: str, max_results: int = 12) -> list[dict]:
    """Multi-layer YouTube search (InnerTube JSON primary + consent-safe HTML fallback) with 5-min LRU cache."""
    q_norm = re.sub(r"\s+", " ", (query or "").strip())[:SEARCH_QUERY_MAX_LEN]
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
    if not _YT_HTTP_SEM.acquire(timeout=3.0):
        return []
    try:
        try:
            results = _fetch_youtube_innertube_search(q_norm, max_results)
        except Exception:
            results = []
        if not results:
            try:
                results = _fetch_youtube_html_search(q_norm, max_results)
            except Exception:
                results = []
    finally:
        _YT_HTTP_SEM.release()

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
    q_raw = (query or "").strip()[:SEARCH_QUERY_MAX_LEN]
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
            "audio_ver": format_audio_ver(it),
        }

    if not q_raw:
        ordered = sorted(catalog_items, key=lambda it: float(it.get("created_at") or 0), reverse=True)
        return [_fmt_cached(it) for it in ordered[:limit]]

    direct_vid = extract_youtube_video_id(q_raw)
    if direct_vid:
        if direct_vid in catalog_by_id:
            return [_fmt_cached(catalog_by_id[direct_vid])]
        meta = _fetch_youtube_oembed(direct_vid)
        if meta:
            return [meta]
        return [{
            "video_id": direct_vid,
            "title": f"YouTube 影片 ({direct_vid})",
            "artist": "",
            "duration": 0,
            "duration_text": "",
            "thumbnail": f"https://i.ytimg.com/vi/{direct_vid}/hqdefault.jpg",
            "cached": False,
        }]

    tokens = [t for t in re.split(r"\s+", q_raw.lower()) if t][:SEARCH_MAX_TOKENS]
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


def _finite_float(raw: Any, lo: float, hi: float, default: float = 0.0) -> float:
    try:
        v = float(raw)
        if not math.isfinite(v):
            return default
        return max(lo, min(hi, v))
    except Exception:
        return default


def _safe_json_dumps(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False)


@dataclass
class PeerConn:
    ws: WebSocket
    peer_id: str
    role: str  # "host" | "guest"
    name: str
    client_ip: str = ""
    last_danmaku_at: float = 0.0
    msg_times: list[float] = field(default_factory=list)

    def allow_ws_message(self) -> bool:
        now = time.time()
        cutoff = now - WS_MSG_WINDOW_SEC
        self.msg_times = [t for t in self.msg_times if t > cutoff]
        if len(self.msg_times) >= WS_MSG_MAX_PER_WINDOW:
            return False
        self.msg_times.append(now)
        return True


@dataclass
class RoomState:
    code: str
    host_secret: str
    guest_key: str
    creator_ip: str = "127.0.0.1"
    created_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    last_refresh_at: float = 0.0
    refresh_inflight: bool = False
    current: Optional[dict] = None
    queue: list[dict] = field(default_factory=list)
    player: dict = field(default_factory=lambda: {
        "vocal_volume": 0,
        "master_volume": 100,
        "muted": False,
        "semitones": 0,
        "paused": True,
        "lyrics_enabled": True,
        "lyrics_offset": 0.0,
        "mv_enabled": False,
        "current_time": 0.0,
        "duration": 0.0,
        "loading_text": "",
        "autoplay_blocked": False,
    })
    peers: dict[str, PeerConn] = field(default_factory=dict)

    def has_host_online(self) -> bool:
        return any(p.role == "host" for p in self.peers.values())

    def snapshot(self) -> dict:
        guests = [p.name for p in self.peers.values() if p.role == "guest"]
        pub_q = [
            {k: v for k, v in q.items() if k != "added_by_peer_id"}
            for q in self.queue
        ]
        return {
            "code": self.code,
            "host_online": self.has_host_online(),
            "peer_count": len(self.peers),
            "guest_count": len(guests),
            "guests": guests[:12],
            "current": dict(self.current) if self.current else None,
            "queue": pub_q,
            "player": dict(self.player),
        }


class PartyRoomManager:
    """Async-safe production Party Room manager with hardened auth, quotas, and coalesced lookahead."""

    def __init__(
        self,
        get_status_fn: Callable[[str], dict],
        trigger_separate_fn: Callable[..., dict],
        trigger_lyrics_fn: Callable[[str], dict],
        is_cached_fn: Callable[[str], bool],
        get_song_meta_fn: Callable[[str], dict],
        is_gpu_available_fn: Callable[[], bool],
        on_stat_event: Optional[Callable[..., None]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._rooms: dict[str, RoomState] = {}
        self._get_status = get_status_fn
        self._trigger_separate = trigger_separate_fn
        self._trigger_lyrics = trigger_lyrics_fn
        self._is_cached = is_cached_fn
        self._get_song_meta = get_song_meta_fn
        self._is_gpu_available = is_gpu_available_fn
        self._on_stat_event = on_stat_event
        self._presep_inflight: set[str] = set()

    def _emit_stat(self, event_type: str, room_code: str, **kwargs) -> None:
        cb = self._on_stat_event
        if cb is None:
            return
        try:
            cb(event_type, room_code, **kwargs)
        except Exception:
            pass

    def find_host_room_for_video(self, client_ip: str, video_id: str) -> tuple[str, int]:
        """Return `(room_code, peer_count)` if `client_ip` is currently hosting a room playing `video_id`."""
        if not video_id or not VIDEO_ID_RE.match(video_id):
            return "", 1
        clean_ip = _parse_ip_str(client_ip) or (client_ip or "").strip()
        with self._lock:
            for rm in self._rooms.values():
                cur = rm.current
                if not cur or cur.get("video_id") != video_id:
                    continue
                if any(p.role == "host" and (not clean_ip or p.client_ip == clean_ip) for p in rm.peers.values()):
                    return rm.code, max(1, len(rm.peers))
                if clean_ip and rm.creator_ip == clean_ip and rm.has_host_online():
                    return rm.code, max(1, len(rm.peers))
        return "", 1

    def _call_trigger_separate(self, vid: str, client_ip: str) -> dict:
        try:
            return self._trigger_separate(vid, client_ip) or {}
        except TypeError:
            return self._trigger_separate(vid) or {}

    def _gc_idle_rooms_locked(self) -> list[PeerConn]:
        """Evict expired rooms (even if zombie peers remain attached) and return sockets to close."""
        now = time.time()
        to_close: list[PeerConn] = []
        expired = [
            code for code, rm in self._rooms.items()
            if (now - rm.last_activity) > (EMPTY_ROOM_TTL_SEC if not rm.peers else ROOM_IDLE_TTL_SEC)
        ]
        for code in expired:
            rm = self._rooms.pop(code, None)
            if rm:
                to_close.extend(rm.peers.values())
                rm.peers.clear()
        while len(self._rooms) >= MAX_ROOMS:
            idle = [rm for rm in self._rooms.values() if not rm.peers]
            if not idle:
                break
            oldest = min(idle, key=lambda r: r.last_activity)
            self._rooms.pop(oldest.code, None)
        return to_close

    def _schedule_close_peers(self, peers: list[PeerConn]) -> None:
        """Best-effort close evicted/zombie WebSockets without blocking synchronous callers."""
        if not peers:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _close_all() -> None:
            for p in peers:
                try:
                    await p.ws.close(code=1001, reason="Room expired")
                except Exception:
                    pass

        loop.create_task(_close_all())

    def create_room(
        self,
        initial_video_id: str = "",
        initial_title: str = "",
        initial_artist: str = "",
        initial_duration: float = 0.0,
        creator_ip: str = "127.0.0.1",
    ) -> dict:
        clean_ip = _parse_ip_str(creator_ip) or "127.0.0.1"
        evicted_peers: list[PeerConn] = []
        with self._lock:
            evicted_peers = self._gc_idle_rooms_locked()
            ip_rooms = [rm for rm in self._rooms.values() if rm.creator_ip == clean_ip]
            if len(ip_rooms) >= MAX_ROOMS_PER_IP:
                # Reclaim oldest peerless room from same creator IP before rejecting
                empty_own = [rm for rm in ip_rooms if not rm.peers]
                if empty_own:
                    oldest_own = min(empty_own, key=lambda r: r.last_activity)
                    self._rooms.pop(oldest_own.code, None)
                else:
                    raise RuntimeError("你已開啟過多 K 房，請先關閉舊 K 房再試")
            if len(self._rooms) >= MAX_ROOMS:
                raise RuntimeError("同時開啟嘅 K 房已達上限，請稍後再試")
            code = ""
            for _ in range(40):
                cand = f"{100000 + secrets.randbelow(900000)}"
                if cand not in self._rooms:
                    code = cand
                    break
            if not code:
                raise RuntimeError("無法分配房號，請稍後再試")
            host_secret = secrets.token_urlsafe(18)
            guest_key = secrets.token_urlsafe(12)
            rm = RoomState(
                code=code,
                host_secret=host_secret,
                guest_key=guest_key,
                creator_ip=clean_ip,
            )
            if initial_video_id and VIDEO_ID_RE.match(initial_video_id):
                meta = self._get_song_meta(initial_video_id) or {}
                eff_dur = int(round(_finite_float(meta.get("duration") or initial_duration, 0.0, 86400.0, 0.0)))
                rm.current = {
                    "video_id": initial_video_id,
                    "title": sanitize_short_text(meta.get("title") or initial_title or initial_video_id, 120),
                    "artist": sanitize_short_text(meta.get("artist") or initial_artist or "", 60),
                    "duration": eff_dur,
                    "thumbnail": f"https://i.ytimg.com/vi/{initial_video_id}/hqdefault.jpg",
                    "added_by": "房主",
                    "audio_ver": format_audio_ver(meta) if self._is_cached(initial_video_id) else "",
                }
            self._rooms[code] = rm
            res = {
                "code": rm.code,
                "host_secret": rm.host_secret,
                "guest_key": rm.guest_key,
                "state": rm.snapshot(),
            }
        self._schedule_close_peers(evicted_peers)
        return res

    def get_room(self, code: str) -> Optional[RoomState]:
        if not code or not ROOM_CODE_RE.match(code):
            return None
        with self._lock:
            evicted = self._gc_idle_rooms_locked()
            rm = self._rooms.get(code)
        self._schedule_close_peers(evicted)
        return rm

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

    def join_by_code(self, code: str) -> Optional[dict]:
        """Exchange a valid 6-digit TV screen room code for its ephemeral guest_key (rate-limited at HTTP layer)."""
        clean = re.sub(r"\s+", "", str(code or ""))
        if not ROOM_CODE_RE.match(clean):
            return None
        rm = self.get_room(clean)
        if not rm:
            return None
        with self._lock:
            return {
                "code": rm.code,
                "guest_key": rm.guest_key,
                "state": rm.snapshot(),
            }

    def get_room_public_state(self, code: str) -> Optional[dict]:
        rm = self.get_room(code)
        if not rm:
            return None
        with self._lock:
            return rm.snapshot()

    def is_video_in_room(self, code: str, video_id: str) -> bool:
        """Check whether video_id is currently playing or queued in the given room (for Zero-Trust guest lyrics read)."""
        if not video_id or not VIDEO_ID_RE.match(video_id):
            return False
        rm = self.get_room(code)
        if not rm:
            return False
        with self._lock:
            if rm.current and rm.current.get("video_id") == video_id:
                return True
            return any(q.get("video_id") == video_id for q in rm.queue)

    def list_rooms_summary(self) -> list[dict]:
        """Return compact live summaries of active Party Rooms for admin telemetry."""
        now = time.time()
        with self._lock:
            evicted = self._gc_idle_rooms_locked()
            ordered = sorted(self._rooms.values(), key=lambda r: r.last_activity, reverse=True)
            out: list[dict] = []
            for rm in ordered[:32]:
                idle_sec = max(0, int(round(now - rm.last_activity)))
                # Hide abandoned 0-peer rooms from live activity once past initial 60s join grace window
                if len(rm.peers) == 0 and idle_sec > 60:
                    continue
                cur = rm.current or {}
                out.append({
                    "code": rm.code,
                    "host_online": rm.has_host_online(),
                    "guest_count": sum(1 for p in rm.peers.values() if p.role == "guest"),
                    "peer_count": len(rm.peers),
                    "current_video_id": str(cur.get("video_id") or ""),
                    "current_title": str(cur.get("title") or "")[:120],
                    "queue_len": len(rm.queue),
                    "idle_sec": idle_sec,
                })
        self._schedule_close_peers(evicted)
        return out

    def close_room(self, code: str, host_secret: str) -> bool:
        peers_to_close: list[PeerConn] = []
        with self._lock:
            rm = self._rooms.get(code)
            if not rm or not secrets.compare_digest(host_secret or "", rm.host_secret):
                return False
            self._rooms.pop(code, None)
            peers_to_close = list(rm.peers.values())
            rm.peers.clear()
        if peers_to_close:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                async def _notify_and_close() -> None:
                    payload = json.dumps({"type": "room_closed", "reason": "房主已關閉客廳 K 房"}, ensure_ascii=False)
                    for p in peers_to_close:
                        try:
                            await p.ws.send_text(payload)
                        except Exception:
                            pass
                        try:
                            await p.ws.close(code=1000, reason="Room closed")
                        except Exception:
                            pass
                loop.create_task(_notify_and_close())
        return True

    def _build_queue_entry(
        self,
        video_id: str,
        title: str,
        artist: str,
        duration: int,
        added_by: str,
        added_by_peer_id: str = "",
    ) -> dict:
        cached = self._is_cached(video_id)
        meta = self._get_song_meta(video_id) or {}
        if not meta.get("title"):
            oe = _fetch_youtube_oembed(video_id)
            if oe:
                meta = oe
        # Prefer server-verified metadata (catalog or YouTube oEmbed) over untrusted client title!
        eff_title = sanitize_short_text(meta.get("title") or title or video_id, 120)
        eff_artist = sanitize_short_text(meta.get("artist") or artist or "", 60)
        eff_dur = int(round(_finite_float(meta.get("duration") or duration, 0.0, 86400.0, 0.0)))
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
                    progress = int(_finite_float(st.get("progress"), 0.0, 99.0, 5.0))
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
            "added_by_peer_id": added_by_peer_id,
            "added_at": time.time(),
            "cached": cached,
            "audio_ver": format_audio_ver(meta) if cached else "",
            "sep_status": status_str,
            "sep_progress": progress,
        }

    def refresh_queue_statuses(self, code: str, force: bool = False) -> bool:
        """Coalesced lookahead poller: checks top 8 queued songs & triggers separation on top 2 uncached items."""
        now = time.time()
        with self._lock:
            rm = self._rooms.get(code)
            if not rm or not rm.queue:
                return False
            if rm.refresh_inflight:
                return False
            if not force and (now - rm.last_refresh_at) < REFRESH_COOLDOWN_SEC:
                return False
            rm.refresh_inflight = True
            rm.last_refresh_at = now
            creator_ip = rm.creator_ip
            items_snap = [dict(q) for q in rm.queue[:8]]

        try:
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
                        if gpu_ok:
                            to_trigger_lyrics.append(vid)
                        continue
                    st = self._get_status(vid) or {}
                    s_val = str(st.get("status") or "idle")
                    prog = int(_finite_float(st.get("progress"), 0.0, 100.0, 0.0))
                    if s_val == "ready":
                        updates[vid] = (True, "ready", 100)
                        if gpu_ok:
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
                    res = self._call_trigger_separate(vid, creator_ip)
                    s_val = str(res.get("status") or "idle")
                    prog = int(_finite_float(res.get("progress"), 0.0, 100.0, 5.0))
                    if s_val == "ready":
                        updates[vid] = (True, "ready", 100)
                    elif s_val in ("queued", "running"):
                        updates[vid] = (False, s_val, max(2, min(99, prog)))
                except Exception:
                    pass
                finally:
                    with self._lock:
                        self._presep_inflight.discard(vid)

            if gpu_ok:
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
                            if c_new and not q.get("audio_ver"):
                                q["audio_ver"] = format_audio_ver(self._get_song_meta(q["video_id"]) or {})
                            changed = True
            return changed
        finally:
            with self._lock:
                rm_fin = self._rooms.get(code)
                if rm_fin:
                    rm_fin.refresh_inflight = False

    async def _send_parallel(self, code: str, targets: list[PeerConn], payload: dict) -> None:
        if not targets:
            return
        raw = _safe_json_dumps(payload)

        async def _send_one(p: PeerConn) -> Optional[str]:
            try:
                await asyncio.wait_for(p.ws.send_text(raw), timeout=WS_SEND_TIMEOUT_SEC)
                return None
            except Exception:
                return p.peer_id

        results = await asyncio.gather(*(_send_one(p) for p in targets), return_exceptions=True)
        dead = [r for r in results if isinstance(r, str)]
        if dead:
            with self._lock:
                rm_now = self._rooms.get(code)
                if rm_now:
                    for pid in dead:
                        rm_now.peers.pop(pid, None)

    async def broadcast(self, code: str, payload: dict, exclude_peer: Optional[str] = None) -> None:
        rm = self.get_room(code)
        if not rm:
            return
        with self._lock:
            targets = [p for pid, p in rm.peers.items() if pid != exclude_peer]
        await self._send_parallel(code, targets, payload)

    async def send_to_hosts(self, code: str, payload: dict) -> None:
        rm = self.get_room(code)
        if not rm:
            return
        with self._lock:
            targets = [p for p in rm.peers.values() if p.role == "host"]
        await self._send_parallel(code, targets, payload)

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
        role: str = "guest",
        secret_or_key: str = "",
        name: str = "",
        client_ip: str = "",
    ) -> None:
        rm = self.get_room(code)
        if not rm:
            await ws.close(code=4404, reason="Room not found")
            return

        with self._lock:
            if len(rm.peers) >= MAX_PEERS_PER_ROOM:
                await ws.close(code=4429, reason="Room full")
                return

        # Support BOTH secure first-frame JSON auth (zero secrets in WS URL!) and legacy query-key auth
        eff_role = role
        eff_key = secret_or_key
        eff_name = name

        if eff_key:
            if eff_role == "host":
                if not self.verify_host_secret(code, eff_key):
                    await ws.close(code=4403, reason="Invalid host secret")
                    return
            else:
                eff_role = "guest"
                if not self.verify_guest_key(code, eff_key):
                    await ws.close(code=4403, reason="Invalid room key")
                    return
            await ws.accept()
        else:
            await ws.accept()
            try:
                raw_auth = await asyncio.wait_for(ws.receive_text(), timeout=WS_AUTH_TIMEOUT_SEC)
                auth_msg = json.loads(raw_auth) if len(raw_auth) <= 2048 else None
            except Exception:
                await ws.close(code=4401, reason="Auth timeout")
                return
            if not isinstance(auth_msg, dict) or auth_msg.get("type") != "auth":
                await ws.close(code=4401, reason="Auth required")
                return
            eff_role = str(auth_msg.get("role") or "guest")
            eff_key = str(auth_msg.get("key") or "")
            eff_name = str(auth_msg.get("name") or name or "")
            if eff_role == "host":
                if not self.verify_host_secret(code, eff_key):
                    await ws.close(code=4403, reason="Invalid host secret")
                    return
            else:
                eff_role = "guest"
                if not self.verify_guest_key(code, eff_key):
                    await ws.close(code=4403, reason="Invalid room key")
                    return

        peer_id = secrets.token_hex(6)
        clean_name = sanitize_short_text(eff_name, 20, default=("電視主機" if eff_role == "host" else "朋友"))
        if eff_role == "guest" and clean_name.lower() in _RESERVED_HOST_NAMES:
            clean_name = "朋友"
        peer = PeerConn(ws=ws, peer_id=peer_id, role=eff_role, name=clean_name, client_ip=client_ip)

        with self._lock:
            rm_now = self._rooms.get(code)
            if not rm_now or len(rm_now.peers) >= MAX_PEERS_PER_ROOM:
                await ws.close(code=4429, reason="Room unavailable")
                return
            rm_now.peers[peer_id] = peer
            rm_now.last_activity = time.time()

        await self.broadcast_state(code, toast=(f"📱 {clean_name} 加入咗 K 房" if eff_role == "guest" else ""))

        stop_bg = asyncio.Event()

        async def _status_poller() -> None:
            while not stop_bg.is_set():
                try:
                    await asyncio.wait_for(stop_bg.wait(), timeout=4.0)
                    break
                except asyncio.TimeoutError:
                    pass
                rm_check = self.get_room(code)
                if not rm_check:
                    break
                with self._lock:
                    first_pid = next(iter(rm_check.peers), None)
                    has_pending = any(q.get("sep_status") != "ready" for q in rm_check.queue[:8])
                if first_pid == peer_id and has_pending:
                    changed = await asyncio.to_thread(self.refresh_queue_statuses, code, False)
                    if changed:
                        await self.broadcast_state(code)

        poller_task = asyncio.create_task(_status_poller())
        try:
            while True:
                raw_msg = await asyncio.wait_for(ws.receive_text(), timeout=WS_RECV_IDLE_TIMEOUT_SEC)
                if len(raw_msg) > 8192:
                    continue
                if not peer.allow_ws_message():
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
                await asyncio.wait_for(peer.ws.send_text('{"type":"pong"}'), timeout=WS_SEND_TIMEOUT_SEC)
            except Exception:
                pass
            return

        if mtype == "set_name":
            new_n = sanitize_short_text(msg.get("name"), 20)
            if new_n and (peer.role == "host" or new_n.lower() not in _RESERVED_HOST_NAMES):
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
                int(_finite_float(msg.get("duration"), 0.0, 86400.0, 0.0)),
                peer.name,
                peer.peer_id,
            )
            auto_started = False
            with self._lock:
                if rm.current is None and rm.has_host_online():
                    rm.current = {
                        "video_id": entry["video_id"],
                        "title": entry["title"],
                        "artist": entry.get("artist", ""),
                        "duration": entry.get("duration", 0),
                        "thumbnail": entry.get("thumbnail", ""),
                        "added_by": entry.get("added_by", peer.name),
                        "audio_ver": entry.get("audio_ver", ""),
                    }
                    rm.player["paused"] = False
                    rm.player["current_time"] = 0.0
                    rm.player["duration"] = float(entry.get("duration") or 0.0)
                    rm.player["semitones"] = 0
                    rm.player["loading_text"] = "準備伴奏..."
                    rm.player["autoplay_blocked"] = False
                    auto_started = True
                else:
                    if len(rm.queue) >= MAX_QUEUE_LEN:
                        return
                    if play_next:
                        rm.queue.insert(0, entry)
                    else:
                        rm.queue.append(entry)
            if auto_started:
                self._emit_stat(
                    "room_queue", code,
                    video_id=entry["video_id"], title=entry["title"], artist=entry.get("artist", ""),
                    duration_sec=float(entry.get("duration") or 0), party_size=max(1, len(rm.peers)),
                    actor_key=peer.client_ip or peer.peer_id,
                )
                self._emit_stat(
                    "room_play_start", code,
                    video_id=entry["video_id"], title=entry["title"], artist=entry.get("artist", ""),
                    duration_sec=float(entry.get("duration") or 0), party_size=max(1, len(rm.peers)),
                    actor_key=peer.client_ip or peer.peer_id,
                )
                await self.send_to_hosts(
                    code,
                    {
                        "type": "cmd",
                        "action": "play_video",
                        "video_id": entry["video_id"],
                        "title": entry["title"],
                        "artist": entry.get("artist", ""),
                        "audio_ver": entry.get("audio_ver", ""),
                        "by": peer.name,
                    },
                )
                await self.broadcast_state(code, toast=f"▶ {peer.name} 點唱《{entry['title']}》")
            else:
                self._emit_stat(
                    "room_queue", code,
                    video_id=entry["video_id"], title=entry["title"], artist=entry.get("artist", ""),
                    duration_sec=float(entry.get("duration") or 0), party_size=max(1, len(rm.peers)),
                    actor_key=peer.client_ip or peer.peer_id, extra={"play_next": play_next},
                )
                toast = (
                    f"⬆️ {peer.name} 插播了《{entry['title']}》"
                    if play_next
                    else f"🎵 {peer.name} 點了《{entry['title']}》"
                )
                await self.broadcast_state(code, toast=toast)
                changed = await asyncio.to_thread(self.refresh_queue_statuses, code, True)
                if changed:
                    await self.broadcast_state(code)
            return

        if mtype == "queue_play":
            uid = str(msg.get("uid") or "")
            picked = None
            with self._lock:
                if peer.role == "host" or rm.current is None:
                    idx = next((i for i, q in enumerate(rm.queue) if q.get("uid") == uid), -1)
                    if idx >= 0:
                        picked = rm.queue.pop(idx)
                        rm.current = {
                            "video_id": picked["video_id"],
                            "title": picked["title"],
                            "artist": picked.get("artist", ""),
                            "duration": picked.get("duration", 0),
                            "thumbnail": picked.get("thumbnail", ""),
                            "added_by": picked.get("added_by", peer.name),
                            "audio_ver": picked.get("audio_ver", ""),
                        }
                        rm.player["paused"] = False
                        rm.player["current_time"] = 0.0
                        rm.player["duration"] = float(picked.get("duration") or 0.0)
                        rm.player["semitones"] = 0
                        rm.player["loading_text"] = "準備伴奏..."
                        rm.player["autoplay_blocked"] = False
            if picked:
                self._emit_stat(
                    "room_play_start", code,
                    video_id=picked["video_id"], title=picked["title"], artist=picked.get("artist", ""),
                    duration_sec=float(picked.get("duration") or 0), party_size=max(1, len(rm.peers)),
                    actor_key=peer.client_ip or peer.peer_id,
                )
                await self.send_to_hosts(
                    code,
                    {
                        "type": "cmd",
                        "action": "play_video",
                        "video_id": picked["video_id"],
                        "title": picked["title"],
                        "artist": picked.get("artist", ""),
                        "audio_ver": picked.get("audio_ver", ""),
                        "by": peer.name,
                    },
                )
                await self.broadcast_state(code, toast=f"▶ {peer.name} 即播《{picked['title']}》")
                changed = await asyncio.to_thread(self.refresh_queue_statuses, code, False)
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
                changed = await asyncio.to_thread(self.refresh_queue_statuses, code, False)
                if changed:
                    await self.broadcast_state(code)
            return

        if mtype == "queue_remove":
            uid = str(msg.get("uid") or "")
            removed_title = ""
            denied = False
            with self._lock:
                idx = next((i for i, q in enumerate(rm.queue) if q.get("uid") == uid), -1)
                if idx >= 0:
                    owner_pid = rm.queue[idx].get("added_by_peer_id", "")
                    owner_name = rm.queue[idx].get("added_by", "")
                    if peer.role == "host" or not owner_pid or owner_pid == peer.peer_id or (owner_name and owner_name == peer.name):
                        removed_title = rm.queue.pop(idx).get("title", "")
                    else:
                        denied = True
            if removed_title:
                await self.broadcast_state(code, toast=f"✕ {peer.name} 移除了《{removed_title}》")
            elif denied:
                try:
                    await peer.ws.send_text(json.dumps({"type": "toast", "message": "只可移除自己點嘅歌（或由房主移除）"}, ensure_ascii=False))
                except Exception:
                    pass
            return

        if mtype == "set_vocal_volume":
            val = int(round(_finite_float(msg.get("value"), 0.0, 100.0, 0.0)))
            with self._lock:
                rm.player["vocal_volume"] = val
                cur_v_info = dict(rm.current) if rm.current else {}
                p_cnt = max(1, len(rm.peers))
            self._emit_stat(
                "room_vocal_change", code,
                video_id=str(cur_v_info.get("video_id") or ""), title=str(cur_v_info.get("title") or ""),
                vocal_volume=val, party_size=p_cnt, actor_key=peer.client_ip or peer.peer_id,
            )
            lbl = "純伴奏 0%" if val == 0 else (f"導唱 {val}%" if val < 95 else "原唱 100%")
            await self.send_to_hosts(code, {"type": "cmd", "action": "set_vocal_volume", "value": val, "by": peer.name})
            await self.broadcast_state(code, toast=f"🎛️ {peer.name} 切換至：{lbl}")
            return

        if mtype == "set_master_volume":
            val = int(round(_finite_float(msg.get("value"), 0.0, 100.0, 100.0)))
            muted = bool(msg.get("muted")) if "muted" in msg else (val <= 0)
            with self._lock:
                rm.player["master_volume"] = val
                rm.player["muted"] = muted
            await self.send_to_hosts(
                code,
                {"type": "cmd", "action": "set_master_volume", "value": val, "muted": muted, "by": peer.name},
            )
            await self.broadcast_state(code)
            return

        if mtype == "set_semitones":
            val = int(round(_finite_float(msg.get("value"), -6.0, 6.0, 0.0)))
            with self._lock:
                rm.player["semitones"] = val
                cur_s_info = dict(rm.current) if rm.current else {}
                p_cnt = max(1, len(rm.peers))
            self._emit_stat(
                "room_key_change", code,
                video_id=str(cur_s_info.get("video_id") or ""), title=str(cur_s_info.get("title") or ""),
                semitones=val, party_size=p_cnt, actor_key=peer.client_ip or peer.peer_id,
            )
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

        if mtype == "seek":
            sec = round(_finite_float(msg.get("value"), 0.0, 86400.0, 0.0), 2)
            with self._lock:
                dur = float(rm.player.get("duration") or 0.0)
                if dur > 0:
                    sec = min(sec, dur)
                rm.player["current_time"] = round(sec, 1)
            await self.send_to_hosts(code, {"type": "cmd", "action": "seek", "value": sec, "by": peer.name})
            await self.broadcast_state(code)
            return

        if mtype == "set_mv_enabled":
            en = bool(msg.get("enabled", False))
            with self._lock:
                rm.player["mv_enabled"] = en
            await self.send_to_hosts(code, {"type": "cmd", "action": "set_mv_enabled", "enabled": en, "by": peer.name})
            await self.broadcast_state(code, toast=f"🎬 {peer.name} {'開啟' if en else '關閉'}了 MV 畫面")
            return

        if mtype == "set_lyrics_offset":
            off = round(_finite_float(msg.get("value"), -5.0, 5.0, 0.0), 1)
            with self._lock:
                rm.player["lyrics_offset"] = off
            await self.send_to_hosts(code, {"type": "cmd", "action": "set_lyrics_offset", "value": off, "by": peer.name})
            await self.broadcast_state(code)
            return

        if mtype in ("skip_next", "host_song_ended", "host_song_failed"):
            if mtype in ("host_song_ended", "host_song_failed") and peer.role != "host":
                return
            fail_reason = sanitize_short_text(msg.get("reason"), 80) if mtype == "host_song_failed" else ""
            next_item = None
            prev_cur = None
            p_cnt_tr = 1
            with self._lock:
                prev_cur = dict(rm.current) if rm.current else None
                p_cnt_tr = max(1, len(rm.peers))
                if rm.queue:
                    # Strictly honor queue order (including promoted / 插播 tracks at index 0!)
                    next_item = rm.queue.pop(0)
                    rm.current = {
                        "video_id": next_item["video_id"],
                        "title": next_item["title"],
                        "artist": next_item.get("artist", ""),
                        "duration": next_item.get("duration", 0),
                        "thumbnail": next_item.get("thumbnail", ""),
                        "added_by": next_item.get("added_by", "朋友"),
                        "audio_ver": next_item.get("audio_ver", ""),
                    }
                    rm.player["paused"] = False
                    rm.player["current_time"] = 0.0
                    rm.player["semitones"] = 0
                    rm.player["loading_text"] = "準備伴奏..."
                    rm.player["autoplay_blocked"] = False
            if prev_cur and prev_cur.get("video_id"):
                if mtype == "host_song_ended":
                    self._emit_stat("room_song_ended", code, video_id=str(prev_cur["video_id"]), party_size=p_cnt_tr)
                elif mtype == "skip_next":
                    self._emit_stat("room_skip", code, video_id=str(prev_cur["video_id"]), party_size=p_cnt_tr)
            if next_item:
                self._emit_stat(
                    "room_play_start", code,
                    video_id=next_item["video_id"], title=next_item["title"], artist=next_item.get("artist", ""),
                    duration_sec=float(next_item.get("duration") or 0), party_size=p_cnt_tr,
                    actor_key=peer.client_ip or peer.peer_id,
                )
                await self.send_to_hosts(
                    code,
                    {
                        "type": "cmd",
                        "action": "play_video",
                        "video_id": next_item["video_id"],
                        "title": next_item["title"],
                        "artist": next_item.get("artist", ""),
                        "audio_ver": next_item.get("audio_ver", ""),
                        "by": peer.name,
                    },
                )
                toast = (
                    f"⏭ {peer.name} 切歌：《{next_item['title']}》"
                    if mtype == "skip_next"
                    else (
                        f"⚠️ 播放失敗，自動跳至下一首：《{next_item['title']}》"
                        if mtype == "host_song_failed"
                        else f"🎵 自動播放下一首：《{next_item['title']}》"
                    )
                )
                await self.broadcast_state(code, toast=toast)
                changed = await asyncio.to_thread(self.refresh_queue_statuses, code, False)
                if changed:
                    await self.broadcast_state(code)
            elif mtype in ("host_song_ended", "host_song_failed"):
                with self._lock:
                    rm.current = None
                    rm.player["paused"] = True
                    rm.player["current_time"] = 0.0
                    rm.player["duration"] = 0.0
                    rm.player["loading_text"] = ""
                    rm.player["autoplay_blocked"] = False
                end_msg = f"⚠️ {fail_reason}" if (mtype == "host_song_failed" and fail_reason) else "歌單已播完"
                await self.broadcast_state(code, toast=end_msg)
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
            raw_col = sanitize_short_text(msg.get("color"), 16, default="#ffffff")
            safe_col = raw_col if re.match(r"^#[0-9a-fA-F]{3,6}$", raw_col) else "#ffffff"
            cur_dm = dict(rm.current) if rm.current else {}
            self._emit_stat(
                "room_danmaku", code,
                video_id=str(cur_dm.get("video_id") or ""), title=str(cur_dm.get("title") or ""),
                party_size=max(1, len(rm.peers)), actor_key=peer.client_ip or peer.peer_id,
            )
            await self.broadcast(
                code,
                {
                    "type": "danmaku",
                    "text": txt,
                    "by": peer.name,
                    "color": safe_col,
                },
            )
            return

        if mtype == "host_sync" and peer.role == "host":
            vid = str(msg.get("video_id") or "")
            new_sync_item = None
            sync_peers = 1
            with self._lock:
                sync_peers = max(1, len(rm.peers))
                if vid and VIDEO_ID_RE.match(vid):
                    cur_v = (rm.current or {}).get("video_id")
                    if cur_v != vid:
                        rm.current = {
                            "video_id": vid,
                            "title": sanitize_short_text(msg.get("title") or vid, 120),
                            "artist": sanitize_short_text(msg.get("artist") or "", 60),
                            "duration": int(round(_finite_float(msg.get("duration"), 0.0, 86400.0, 0.0))),
                            "thumbnail": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
                            "added_by": "房主",
                        }
                        new_sync_item = dict(rm.current)
                    elif msg.get("title") and rm.current:
                        rm.current["title"] = sanitize_short_text(msg.get("title"), 120)
                if "vocal_volume" in msg:
                    rm.player["vocal_volume"] = int(round(_finite_float(msg.get("vocal_volume"), 0.0, 100.0, 0.0)))
                if "master_volume" in msg:
                    rm.player["master_volume"] = int(round(_finite_float(msg.get("master_volume"), 0.0, 100.0, 100.0)))
                if "muted" in msg:
                    rm.player["muted"] = bool(msg.get("muted"))
                if "semitones" in msg:
                    rm.player["semitones"] = int(round(_finite_float(msg.get("semitones"), -6.0, 6.0, 0.0)))
                if "paused" in msg:
                    rm.player["paused"] = bool(msg.get("paused"))
                if "lyrics_enabled" in msg:
                    rm.player["lyrics_enabled"] = bool(msg.get("lyrics_enabled"))
                if "lyrics_offset" in msg:
                    rm.player["lyrics_offset"] = round(_finite_float(msg.get("lyrics_offset"), -5.0, 5.0, 0.0), 1)
                if "mv_enabled" in msg:
                    rm.player["mv_enabled"] = bool(msg.get("mv_enabled"))
                if "current_time" in msg:
                    rm.player["current_time"] = round(_finite_float(msg.get("current_time"), 0.0, 86400.0, 0.0), 1)
                if "duration" in msg:
                    rm.player["duration"] = round(_finite_float(msg.get("duration"), 0.0, 86400.0, 0.0), 1)
                if "loading_text" in msg:
                    rm.player["loading_text"] = sanitize_short_text(msg.get("loading_text"), 48)
                if "autoplay_blocked" in msg:
                    rm.player["autoplay_blocked"] = bool(msg.get("autoplay_blocked"))
            if new_sync_item:
                self._emit_stat(
                    "room_play_start", code,
                    video_id=new_sync_item["video_id"], title=new_sync_item["title"],
                    artist=new_sync_item.get("artist", ""), duration_sec=float(new_sync_item.get("duration") or 0),
                    party_size=sync_peers, actor_key=peer.client_ip or peer.peer_id,
                )
            await self.broadcast_state(code)
            return

        if mtype == "close_room" and peer.role == "host":
            await self.broadcast(code, {"type": "room_closed", "reason": "房主已關閉客廳 K 房"})
            with self._lock:
                self._rooms.pop(code, None)
            return
