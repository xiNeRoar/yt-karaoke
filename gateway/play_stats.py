"""Production-grade SQLite WAL analytics & statistics engine for YouTube AI Karaoke.

Shared identically between `backend/play_stats.py` (PC GPU Node) and `gateway/play_stats.py` (24/7 NAS Gateway).
Zero third-party dependencies (stdlib sqlite3 only), privacy-preserving anonymized actor hashing (no raw IPs/tokens),
anti-spam session deduplication (immune to HTTP Range requests, hover prefetch, and rapid seeks),
idempotent cross-node sync, and rich query methods ready for future frontend features:
  - Hot Songs Charts (24h / 7d / 30d / all-time)
  - Rising / Trending Velocity Charts
  - Party Room Favorites & Completion-Rate "True Favorites"
  - Co-Sung Collaborative Filtering ("People who sang X also sang Y")
  - Top Searches & Uncached Demand Radar (with keystroke prefix coalescing)
  - Key-Shift (Semitones) & Vocal-Guide Preferences per song
  - Lyrics Quality Radar (songs where users clicked "AI 對齊")
  - DAU / WAU / MAU, Hourly Activity, Daily Trends & Surface Breakdown
"""

from __future__ import annotations

from contextlib import contextmanager
import datetime
import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
SCHEMA_VERSION = "1"
SESSION_IDLE_MERGE_SEC = 75.0
QUALIFIED_MIN_SUNG_SEC = 20.0
QUALIFIED_MIN_RATIO = 0.30
COMPLETED_MIN_RATIO = 0.75
SEARCH_PREFIX_COALESCE_SEC = 6.0
SEARCH_DEDUP_SEC = 30.0
WAL_CHECKPOINT_EVERY = 400

_WINDOW_SECONDS: dict[str, Optional[float]] = {
    "24h": 86400.0,
    "1d": 86400.0,
    "7d": 7 * 86400.0,
    "30d": 30 * 86400.0,
    "90d": 90 * 86400.0,
    "all": None,
}


def infer_surface(client_id: str = "", origin: str = "", user_agent: str = "") -> str:
    """Classify playback/search surface cleanly without storing PII."""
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


class PlayStatsStore:
    """Thread-safe, crash-safe SQLite WAL statistics store with in-memory session coalescing."""

    def __init__(
        self,
        db_path: Path,
        node_id: str = "local",
        source_origin: str = "local",
        meta_lookup_fn: Optional[Callable[[str], dict]] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.node_id = (node_id or "local")[:32]
        self.source_origin = (source_origin or "local")[:16]
        self._meta_lookup_fn = meta_lookup_fn
        self._lock = threading.RLock()
        self._write_count = 0

        # Active in-memory singing sessions keyed by actor_hash (or "room:<room_hash>")
        self._open_sessions: dict[str, dict[str, Any]] = {}
        # Recent search per actor_hash for live keystroke prefix coalescing
        self._recent_searches: dict[str, dict[str, Any]] = {}

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ephemeral_conn = (os.environ.get("KARAOKE_TEST_MODE") == "1")
        self._conn: Optional[sqlite3.Connection] = None
        self._schema_ready = False
        self._salt = ""
        if not self._ephemeral_conn:
            self._init_schema()

    def _open_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        return conn

    @contextmanager
    def _db(self):
        if not self._schema_ready:
            self._init_schema()
        if self._ephemeral_conn:
            conn = self._open_conn()
            try:
                yield conn
            finally:
                conn.close()
        else:
            if self._conn is None:
                self._conn = self._open_conn()
            yield self._conn

    def close(self) -> None:
        with self._lock:
            try:
                if self._open_sessions:
                    self.flush_stale_sessions(idle_sec=0.0)
            except Exception:
                pass
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def _init_schema(self) -> None:
        with self._lock:
            if self._schema_ready:
                return
            conn = self._open_conn()
            try:
                cur = conn.cursor()
                cur.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS song_catalog_meta (
                        video_id TEXT PRIMARY KEY,
                        title TEXT NOT NULL DEFAULT '',
                        artist TEXT NOT NULL DEFAULT '',
                        duration_sec REAL NOT NULL DEFAULT 0,
                        updated_at REAL NOT NULL DEFAULT 0
                    );

                    CREATE TABLE IF NOT EXISTS play_sessions (
                        session_id TEXT PRIMARY KEY,
                        node_id TEXT NOT NULL,
                        video_id TEXT NOT NULL,
                        title TEXT NOT NULL DEFAULT '',
                        artist TEXT NOT NULL DEFAULT '',
                        duration_sec REAL NOT NULL DEFAULT 0,
                        actor_hash TEXT NOT NULL,
                        surface TEXT NOT NULL DEFAULT 'unknown',
                        source_origin TEXT NOT NULL DEFAULT 'local',
                        started_at REAL NOT NULL,
                        last_heartbeat_at REAL NOT NULL,
                        ended_at REAL,
                        sung_sec REAL NOT NULL DEFAULT 0,
                        completion_ratio REAL NOT NULL DEFAULT 0,
                        qualified INTEGER NOT NULL DEFAULT 0,
                        completed INTEGER NOT NULL DEFAULT 0,
                        skipped INTEGER NOT NULL DEFAULT 0,
                        semitones INTEGER,
                        vocal_volume INTEGER,
                        party_size INTEGER NOT NULL DEFAULT 1,
                        room_hash TEXT NOT NULL DEFAULT '',
                        invite_label TEXT NOT NULL DEFAULT '',
                        synced_at REAL NOT NULL DEFAULT 0
                    );

                    CREATE INDEX IF NOT EXISTS idx_ps_video_time ON play_sessions(video_id, started_at);
                    CREATE INDEX IF NOT EXISTS idx_ps_started ON play_sessions(started_at);
                    CREATE INDEX IF NOT EXISTS idx_ps_actor_time ON play_sessions(actor_hash, started_at);
                    CREATE INDEX IF NOT EXISTS idx_ps_qual_time ON play_sessions(qualified, started_at);
                    CREATE INDEX IF NOT EXISTS idx_ps_sync ON play_sessions(synced_at, last_heartbeat_at);

                    CREATE TABLE IF NOT EXISTS song_actions (
                        event_id TEXT PRIMARY KEY,
                        node_id TEXT NOT NULL,
                        ts REAL NOT NULL,
                        action TEXT NOT NULL,
                        video_id TEXT NOT NULL DEFAULT '',
                        title TEXT NOT NULL DEFAULT '',
                        actor_hash TEXT NOT NULL DEFAULT '',
                        surface TEXT NOT NULL DEFAULT 'unknown',
                        meta_json TEXT NOT NULL DEFAULT '{}',
                        synced_at REAL NOT NULL DEFAULT 0
                    );

                    CREATE INDEX IF NOT EXISTS idx_sa_action_ts ON song_actions(action, ts);
                    CREATE INDEX IF NOT EXISTS idx_sa_video_action ON song_actions(video_id, action, ts);
                    CREATE INDEX IF NOT EXISTS idx_sa_sync ON song_actions(synced_at);

                    CREATE TABLE IF NOT EXISTS search_events (
                        event_id TEXT PRIMARY KEY,
                        node_id TEXT NOT NULL,
                        ts REAL NOT NULL,
                        query_norm TEXT NOT NULL,
                        query_raw TEXT NOT NULL,
                        result_count INTEGER NOT NULL DEFAULT 0,
                        cached_hits INTEGER NOT NULL DEFAULT 0,
                        is_youtube_url INTEGER NOT NULL DEFAULT 0,
                        actor_hash TEXT NOT NULL DEFAULT '',
                        surface TEXT NOT NULL DEFAULT 'unknown',
                        synced_at REAL NOT NULL DEFAULT 0
                    );

                    CREATE INDEX IF NOT EXISTS idx_se_ts ON search_events(ts);
                    CREATE INDEX IF NOT EXISTS idx_se_q_ts ON search_events(query_norm, ts);
                    CREATE INDEX IF NOT EXISTS idx_se_sync ON search_events(synced_at);
                    """
                )
                cur.execute("INSERT OR IGNORE INTO meta(key, value) VALUES('schema_version', ?)", (SCHEMA_VERSION,))
                row = cur.execute("SELECT value FROM meta WHERE key = 'salt'").fetchone()
                if row and row["value"]:
                    self._salt = str(row["value"])
                else:
                    self._salt = secrets.token_hex(16)
                    cur.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('salt', ?)", (self._salt,))
                conn.commit()
                self._schema_ready = True
                if self._ephemeral_conn:
                    conn.close()
                else:
                    self._conn = conn
            except Exception:
                conn.close()
                raise

    def _after_write_locked(self, conn: sqlite3.Connection) -> None:
        self._write_count += 1
        if self._write_count >= WAL_CHECKPOINT_EVERY:
            self._write_count = 0
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except Exception:
                pass

    def anonymize_actor(self, raw_key: str) -> str:
        raw = (raw_key or "").strip()
        if not raw:
            return "anon"
        if not self._salt:
            self._init_schema()
        return hashlib.sha256(f"{self._salt}:{raw}".encode("utf-8")).hexdigest()[:16]

    def _resolve_meta(self, video_id: str, title: str = "", artist: str = "", duration_sec: float = 0.0) -> tuple[str, str, float]:
        t = (title or "").strip()[:120]
        a = (artist or "").strip()[:80]
        d = max(0.0, min(86400.0, float(duration_sec or 0.0)))
        if (not t or t == video_id or d <= 0.0) and self._meta_lookup_fn is not None:
            try:
                m = self._meta_lookup_fn(video_id) or {}
                if not t or t == video_id:
                    mt = str(m.get("title") or "").strip()[:120]
                    if mt:
                        t = mt
                if not a:
                    ma = str(m.get("artist") or m.get("channel") or "").strip()[:80]
                    if ma:
                        a = ma
                if d <= 0.0:
                    d = max(0.0, min(86400.0, float(m.get("duration") or 0.0)))
            except Exception:
                pass
        if (not t or t == video_id or d <= 0.0):
            try:
                with self._db() as conn:
                    row = conn.execute(
                        "SELECT title, artist, duration_sec FROM song_catalog_meta WHERE video_id = ?",
                        (video_id,),
                    ).fetchone()
                if row:
                    if (not t or t == video_id) and row["title"]:
                        t = str(row["title"])
                    if not a and row["artist"]:
                        a = str(row["artist"])
                    if d <= 0.0 and float(row["duration_sec"] or 0.0) > 0.0:
                        d = float(row["duration_sec"])
            except Exception:
                pass
        return t, a, d

    def upsert_song_meta(self, video_id: str, title: str = "", artist: str = "", duration_sec: float = 0.0) -> None:
        if not video_id or not VIDEO_ID_RE.match(video_id):
            return
        t = (title or "").strip()[:120]
        a = (artist or "").strip()[:80]
        d = max(0.0, min(86400.0, float(duration_sec or 0.0)))
        if not t and not a and d <= 0.0:
            return
        now = time.time()
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute(
                        """
                        INSERT INTO song_catalog_meta(video_id, title, artist, duration_sec, updated_at)
                        VALUES(?, ?, ?, ?, ?)
                        ON CONFLICT(video_id) DO UPDATE SET
                            title = CASE WHEN excluded.title != '' AND excluded.title != excluded.video_id THEN excluded.title ELSE song_catalog_meta.title END,
                            artist = CASE WHEN excluded.artist != '' THEN excluded.artist ELSE song_catalog_meta.artist END,
                            duration_sec = CASE WHEN excluded.duration_sec > 0 THEN excluded.duration_sec ELSE song_catalog_meta.duration_sec END,
                            updated_at = excluded.updated_at
                        """,
                        (video_id, t, a, d, now),
                    )
                    conn.commit()
            except Exception:
                pass

    def _persist_session_locked(self, s: dict[str, Any]) -> None:
        with self._db() as conn:
            conn.execute(
                """
                INSERT INTO play_sessions(
                    session_id, node_id, video_id, title, artist, duration_sec,
                    actor_hash, surface, source_origin, started_at, last_heartbeat_at, ended_at,
                    sung_sec, completion_ratio, qualified, completed, skipped,
                    semitones, vocal_volume, party_size, room_hash, invite_label, synced_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(session_id) DO UPDATE SET
                    title = CASE WHEN excluded.title != '' AND excluded.title != excluded.video_id THEN excluded.title ELSE play_sessions.title END,
                    artist = CASE WHEN excluded.artist != '' THEN excluded.artist ELSE play_sessions.artist END,
                    duration_sec = CASE WHEN excluded.duration_sec > 0 THEN excluded.duration_sec ELSE play_sessions.duration_sec END,
                    last_heartbeat_at = MAX(play_sessions.last_heartbeat_at, excluded.last_heartbeat_at),
                    ended_at = COALESCE(excluded.ended_at, play_sessions.ended_at),
                    sung_sec = MAX(play_sessions.sung_sec, excluded.sung_sec),
                    completion_ratio = MAX(play_sessions.completion_ratio, excluded.completion_ratio),
                    qualified = MAX(play_sessions.qualified, excluded.qualified),
                    completed = MAX(play_sessions.completed, excluded.completed),
                    skipped = MAX(play_sessions.skipped, excluded.skipped),
                    semitones = COALESCE(excluded.semitones, play_sessions.semitones),
                    vocal_volume = COALESCE(excluded.vocal_volume, play_sessions.vocal_volume),
                    party_size = MAX(play_sessions.party_size, excluded.party_size)
                """,
                (
                    s["session_id"], s["node_id"], s["video_id"], s["title"], s["artist"], s["duration_sec"],
                    s["actor_hash"], s["surface"], s["source_origin"], s["started_at"], s["last_heartbeat_at"], s["ended_at"],
                    round(float(s["sung_sec"]), 2), round(float(s["completion_ratio"]), 4),
                    int(s["qualified"]), int(s["completed"]), int(s["skipped"]),
                    s["semitones"], s["vocal_volume"], int(s["party_size"]), s["room_hash"], s["invite_label"],
                ),
            )
            if s["title"] or s["artist"] or s["duration_sec"] > 0:
                conn.execute(
                    """
                    INSERT INTO song_catalog_meta(video_id, title, artist, duration_sec, updated_at)
                    VALUES(?, ?, ?, ?, ?)
                    ON CONFLICT(video_id) DO UPDATE SET
                        title = CASE WHEN excluded.title != '' AND excluded.title != excluded.video_id THEN excluded.title ELSE song_catalog_meta.title END,
                        artist = CASE WHEN excluded.artist != '' THEN excluded.artist ELSE song_catalog_meta.artist END,
                        duration_sec = CASE WHEN excluded.duration_sec > 0 THEN excluded.duration_sec ELSE song_catalog_meta.duration_sec END,
                        updated_at = excluded.updated_at
                    """,
                    (s["video_id"], s["title"], s["artist"], s["duration_sec"], s["last_heartbeat_at"]),
                )
            conn.commit()
            self._after_write_locked(conn)

    @staticmethod
    def _recompute_session_flags(s: dict[str, Any]) -> None:
        dur = float(s.get("duration_sec") or 0.0)
        sung = float(s.get("sung_sec") or 0.0)
        ratio = min(1.0, sung / dur) if dur >= 20.0 else 0.0
        s["completion_ratio"] = max(float(s.get("completion_ratio") or 0.0), ratio)
        if sung >= QUALIFIED_MIN_SUNG_SEC or s["completion_ratio"] >= QUALIFIED_MIN_RATIO or s.get("completed"):
            s["qualified"] = 1
        if s["completion_ratio"] >= COMPLETED_MIN_RATIO:
            s["completed"] = 1

    def _close_open_session_locked(self, sess_key: str, end_ts: Optional[float] = None) -> None:
        cur = self._open_sessions.pop(sess_key, None)
        if not cur:
            return
        cur["ended_at"] = float(end_ts if end_ts is not None else cur["last_heartbeat_at"])
        self._recompute_session_flags(cur)
        self._persist_session_locked(cur)

    def _prune_open_sessions_locked(self, now: float, idle_sec: float = SESSION_IDLE_MERGE_SEC + 15.0) -> None:
        stale_keys = [k for k, v in self._open_sessions.items() if (now - float(v["last_heartbeat_at"])) >= idle_sec]
        for k in stale_keys:
            self._close_open_session_locked(k)
        # Hard safety cap in memory
        while len(self._open_sessions) > 2048:
            oldest_k = min(self._open_sessions, key=lambda k: self._open_sessions[k]["last_heartbeat_at"])
            self._close_open_session_locked(oldest_k)

    def flush_stale_sessions(self, idle_sec: float = 90.0, now_ts: Optional[float] = None) -> int:
        now = float(now_ts if now_ts is not None else time.time())
        with self._lock:
            before = len(self._open_sessions)
            self._prune_open_sessions_locked(now, idle_sec=idle_sec)
            return max(0, before - len(self._open_sessions))

    def record_heartbeat(
        self,
        actor_key: str,
        video_id: Optional[str],
        singing: bool,
        leaving: bool = False,
        surface: str = "unknown",
        title: str = "",
        artist: str = "",
        duration_sec: float = 0.0,
        invite_label: str = "",
        room_code: str = "",
        party_size: int = 1,
        now_ts: Optional[float] = None,
    ) -> Optional[str]:
        """Record a 15s client singing heartbeat with anti-spam session coalescing & room de-duplication."""
        now = float(now_ts if now_ts is not None else time.time())
        actor_h = self.anonymize_actor(actor_key)
        room_h = self.anonymize_actor(f"room:{room_code}") if room_code else ""
        sess_key = f"room:{room_h}" if room_h else actor_h

        with self._lock:
            try:
                self._prune_open_sessions_locked(now)
                if leaving or not singing or not video_id or not VIDEO_ID_RE.match(video_id):
                    if not room_h:
                        self._close_open_session_locked(actor_h, end_ts=now)
                    return None

                eff_t, eff_a, eff_d = self._resolve_meta(video_id, title, artist, duration_sec)
                existing = self._open_sessions.get(sess_key)
                if (
                    existing is not None
                    and existing["video_id"] == video_id
                    and (now - float(existing["last_heartbeat_at"])) <= SESSION_IDLE_MERGE_SEC
                ):
                    delta = min(30.0, max(0.0, now - float(existing["last_heartbeat_at"])))
                    existing["sung_sec"] = float(existing["sung_sec"]) + delta
                    existing["last_heartbeat_at"] = now
                    if eff_t and (not existing["title"] or existing["title"] == video_id):
                        existing["title"] = eff_t
                    if eff_a and not existing["artist"]:
                        existing["artist"] = eff_a
                    if eff_d > 0 and float(existing["duration_sec"] or 0.0) <= 0.0:
                        existing["duration_sec"] = eff_d
                    if party_size > int(existing["party_size"]):
                        existing["party_size"] = int(party_size)
                    self._recompute_session_flags(existing)
                    self._persist_session_locked(existing)
                    return existing["session_id"]

                # Close any previous open session on a different song (or expired replay window)
                if existing is not None:
                    self._close_open_session_locked(sess_key, end_ts=existing["last_heartbeat_at"])

                # Initial 5.0s start credit: 1st heartbeat at t=0s -> 5s (not yet qualified, filters 3s misclicks);
                # 2nd heartbeat at t=15s -> 5+15=20s (qualified=1!).
                sid = f"{self.node_id}_{int(now * 1000)}_{secrets.token_hex(4)}"
                sess = {
                    "session_id": sid,
                    "node_id": self.node_id,
                    "video_id": video_id,
                    "title": eff_t,
                    "artist": eff_a,
                    "duration_sec": eff_d,
                    "actor_hash": actor_h,
                    "surface": "party_room" if room_h else (surface or "unknown")[:24],
                    "source_origin": self.source_origin,
                    "started_at": now,
                    "last_heartbeat_at": now,
                    "ended_at": None,
                    "sung_sec": 5.0,
                    "completion_ratio": 0.0,
                    "qualified": 0,
                    "completed": 0,
                    "skipped": 0,
                    "semitones": None,
                    "vocal_volume": None,
                    "party_size": max(1, int(party_size or 1)),
                    "room_hash": room_h,
                    "invite_label": (invite_label or "").strip()[:40],
                }
                self._recompute_session_flags(sess)
                self._open_sessions[sess_key] = sess
                self._persist_session_locked(sess)
                return sid
            except Exception:
                return None

    def record_room_event(
        self,
        event_type: str,
        room_code: str,
        video_id: str = "",
        title: str = "",
        artist: str = "",
        duration_sec: float = 0.0,
        party_size: int = 1,
        actor_key: str = "",
        semitones: Optional[int] = None,
        vocal_volume: Optional[int] = None,
        extra: Optional[dict] = None,
        now_ts: Optional[float] = None,
    ) -> None:
        """Record Party Room lifecycle events (play, queue, end, skip, key/vocal shift, danmaku)."""
        now = float(now_ts if now_ts is not None else time.time())
        room_h = self.anonymize_actor(f"room:{room_code}") if room_code else ""
        sess_key = f"room:{room_h}" if room_h else ""
        actor_h = self.anonymize_actor(actor_key or f"room:{room_code}")

        with self._lock:
            try:
                if event_type == "room_play_start" and video_id and VIDEO_ID_RE.match(video_id) and sess_key:
                    eff_t, eff_a, eff_d = self._resolve_meta(video_id, title, artist, duration_sec)
                    existing = self._open_sessions.get(sess_key)
                    if existing and existing["video_id"] == video_id and (now - float(existing["last_heartbeat_at"])) <= 15.0:
                        existing["party_size"] = max(int(existing["party_size"]), max(1, int(party_size or 1)))
                        existing["last_heartbeat_at"] = now
                        self._persist_session_locked(existing)
                        return
                    if existing:
                        self._close_open_session_locked(sess_key, end_ts=now)
                    sid = f"{self.node_id}_rm_{int(now * 1000)}_{secrets.token_hex(4)}"
                    sess = {
                        "session_id": sid,
                        "node_id": self.node_id,
                        "video_id": video_id,
                        "title": eff_t,
                        "artist": eff_a,
                        "duration_sec": eff_d,
                        "actor_hash": actor_h,
                        "surface": "party_room",
                        "source_origin": self.source_origin,
                        "started_at": now,
                        "last_heartbeat_at": now,
                        "ended_at": None,
                        "sung_sec": 5.0,
                        "completion_ratio": 0.0,
                        "qualified": 0,
                        "completed": 0,
                        "skipped": 0,
                        "semitones": int(semitones) if semitones is not None else None,
                        "vocal_volume": int(vocal_volume) if vocal_volume is not None else None,
                        "party_size": max(1, int(party_size or 1)),
                        "room_hash": room_h,
                        "invite_label": "",
                    }
                    self._open_sessions[sess_key] = sess
                    self._persist_session_locked(sess)
                    return

                if event_type == "room_song_ended" and sess_key:
                    existing = self._open_sessions.get(sess_key)
                    if existing and (not video_id or existing["video_id"] == video_id):
                        if float(existing["duration_sec"] or 0.0) > 0:
                            existing["sung_sec"] = max(float(existing["sung_sec"]), float(existing["duration_sec"]))
                        else:
                            existing["sung_sec"] = max(float(existing["sung_sec"]), now - float(existing["started_at"]))
                        existing["completion_ratio"] = 1.0
                        existing["qualified"] = 1
                        existing["completed"] = 1
                        existing["last_heartbeat_at"] = now
                        self._close_open_session_locked(sess_key, end_ts=now)
                    return

                if event_type == "room_skip" and sess_key:
                    existing = self._open_sessions.get(sess_key)
                    if existing and (not video_id or existing["video_id"] == video_id):
                        elapsed = max(0.0, now - float(existing["started_at"]))
                        existing["sung_sec"] = max(float(existing["sung_sec"]), min(elapsed, float(existing["duration_sec"] or elapsed)))
                        self._recompute_session_flags(existing)
                        if float(existing["completion_ratio"]) < 0.50:
                            existing["skipped"] = 1
                        existing["last_heartbeat_at"] = now
                        self._close_open_session_locked(sess_key, end_ts=now)
                    return

                if event_type == "room_key_change" and semitones is not None:
                    if sess_key and sess_key in self._open_sessions:
                        self._open_sessions[sess_key]["semitones"] = int(semitones)
                        self._persist_session_locked(self._open_sessions[sess_key])
                    self._record_action_locked(
                        "key_change", video_id, title, actor_h, "party_room",
                        {"semitones": int(semitones), "party_size": int(party_size or 1)}, now,
                    )
                    return

                if event_type == "room_vocal_change" and vocal_volume is not None:
                    if sess_key and sess_key in self._open_sessions:
                        self._open_sessions[sess_key]["vocal_volume"] = int(vocal_volume)
                        self._persist_session_locked(self._open_sessions[sess_key])
                    self._record_action_locked(
                        "vocal_mode", video_id, title, actor_h, "party_room",
                        {"vocal_volume": int(vocal_volume)}, now,
                    )
                    return

                if event_type == "room_queue" and video_id and VIDEO_ID_RE.match(video_id):
                    eff_t, eff_a, eff_d = self._resolve_meta(video_id, title, artist, duration_sec)
                    if eff_t or eff_a or eff_d > 0:
                        self.upsert_song_meta(video_id, eff_t, eff_a, eff_d)
                    self._record_action_locked(
                        "room_queue", video_id, eff_t, actor_h, "party_room",
                        {"party_size": max(1, int(party_size or 1)), **(extra or {})}, now,
                    )
                    return

                if event_type == "room_danmaku":
                    self._record_action_locked(
                        "danmaku", video_id, title, actor_h, "party_room",
                        {"party_size": max(1, int(party_size or 1))}, now,
                    )
            except Exception:
                pass

    def _record_action_locked(
        self,
        action: str,
        video_id: str,
        title: str,
        actor_hash: str,
        surface: str,
        meta: Optional[dict],
        now: float,
    ) -> None:
        vid = video_id if (video_id and VIDEO_ID_RE.match(video_id)) else ""
        t = (title or "").strip()[:120]
        if vid and (not t or t == vid):
            t, _, _ = self._resolve_meta(vid, t)
        eid = f"{self.node_id}_act_{int(now * 1000)}_{secrets.token_hex(4)}"
        mjson = json.dumps(meta or {}, ensure_ascii=False, separators=(",", ":"))[:512]
        with self._db() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO song_actions(
                    event_id, node_id, ts, action, video_id, title, actor_hash, surface, meta_json, synced_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (eid, self.node_id, now, action[:32], vid, t, actor_hash[:32], (surface or "unknown")[:24], mjson),
            )
            conn.commit()
            self._after_write_locked(conn)

    def record_action(
        self,
        action: str,
        video_id: str = "",
        title: str = "",
        actor_key: str = "",
        surface: str = "unknown",
        meta: Optional[dict] = None,
        now_ts: Optional[float] = None,
    ) -> None:
        now = float(now_ts if now_ts is not None else time.time())
        actor_h = self.anonymize_actor(actor_key)
        with self._lock:
            try:
                self._record_action_locked(action, video_id, title, actor_h, surface, meta, now)
            except Exception:
                pass

    def record_search(
        self,
        query: str,
        result_count: int = 0,
        cached_hits: int = 0,
        is_youtube_url: bool = False,
        actor_key: str = "",
        surface: str = "unknown",
        now_ts: Optional[float] = None,
    ) -> None:
        """Record search query with live keystroke prefix coalescing & 30s exact deduplication."""
        q_raw = re.sub(r"\s+", " ", (query or "").strip())[:80]
        q_norm = q_raw.lower()
        if len(q_norm) < 2:
            return
        now = float(now_ts if now_ts is not None else time.time())
        actor_h = self.anonymize_actor(actor_key)

        with self._lock:
            try:
                prev = self._recent_searches.get(actor_h)
                if prev:
                    dt = now - float(prev["ts"])
                    prev_q = str(prev["query_norm"])
                    # Same exact query repeated within 30s (e.g. filter toggle) -> ignore duplicate
                    if prev_q == q_norm and dt <= SEARCH_DEDUP_SEC:
                        return
                    # Keystroke prefix extension within 6s (e.g. "周杰" -> "周杰倫") -> update previous row in-place!
                    if dt <= SEARCH_PREFIX_COALESCE_SEC and (q_norm.startswith(prev_q) or prev_q.startswith(q_norm)) and len(q_norm) >= len(prev_q):
                        prev["query_norm"] = q_norm
                        prev["query_raw"] = q_raw
                        prev["ts"] = now
                        with self._db() as conn:
                            conn.execute(
                                """
                                UPDATE search_events
                                SET ts = ?, query_norm = ?, query_raw = ?, result_count = ?, cached_hits = ?, is_youtube_url = ?, synced_at = 0
                                WHERE event_id = ?
                                """,
                                (now, q_norm, q_raw, int(result_count), int(cached_hits), int(bool(is_youtube_url)), prev["event_id"]),
                            )
                            conn.commit()
                        return

                eid = f"{self.node_id}_sr_{int(now * 1000)}_{secrets.token_hex(4)}"
                with self._db() as conn:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO search_events(
                            event_id, node_id, ts, query_norm, query_raw, result_count, cached_hits, is_youtube_url, actor_hash, surface, synced_at
                        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                        """,
                        (
                            eid, self.node_id, now, q_norm, q_raw,
                            int(result_count), int(cached_hits), int(bool(is_youtube_url)),
                            actor_h, (surface or "unknown")[:24],
                        ),
                    )
                    conn.commit()
                    self._after_write_locked(conn)
                self._recent_searches[actor_h] = {"event_id": eid, "query_norm": q_norm, "query_raw": q_raw, "ts": now}
                if len(self._recent_searches) > 1024:
                    oldest_k = min(self._recent_searches, key=lambda k: self._recent_searches[k]["ts"])
                    self._recent_searches.pop(oldest_k, None)
            except Exception:
                pass

    # -------------------- Cross-Node Idempotent Sync & Snapshot Backup --------------------
    def export_unsynced(self, limit: int = 200) -> dict[str, Any]:
        lim = max(1, min(1000, int(limit)))
        with self._lock:
            with self._db() as conn:
                ps_rows = conn.execute(
                    """
                    SELECT * FROM play_sessions
                    WHERE synced_at = 0 OR last_heartbeat_at > synced_at
                    ORDER BY last_heartbeat_at ASC
                    LIMIT ?
                    """,
                    (lim,),
                ).fetchall()
                sa_rows = conn.execute(
                    "SELECT * FROM song_actions WHERE synced_at = 0 ORDER BY ts ASC LIMIT ?",
                    (lim,),
                ).fetchall()
                se_rows = conn.execute(
                    "SELECT * FROM search_events WHERE synced_at = 0 ORDER BY ts ASC LIMIT ?",
                    (lim,),
                ).fetchall()
            return {
                "node_id": self.node_id,
                "exported_at": time.time(),
                "play_sessions": [dict(r) for r in ps_rows],
                "song_actions": [dict(r) for r in sa_rows],
                "search_events": [dict(r) for r in se_rows],
            }

    def mark_synced(
        self,
        session_ids: list[str],
        action_ids: list[str],
        search_ids: list[str],
        sync_ts: Optional[float] = None,
    ) -> None:
        ts = float(sync_ts if sync_ts is not None else time.time())
        with self._lock:
            with self._db() as conn:
                if session_ids:
                    conn.executemany(
                        "UPDATE play_sessions SET synced_at = ? WHERE session_id = ? AND last_heartbeat_at <= ?",
                        [(ts, sid, ts) for sid in session_ids],
                    )
                if action_ids:
                    conn.executemany(
                        "UPDATE song_actions SET synced_at = ? WHERE event_id = ?",
                        [(ts, eid) for eid in action_ids],
                    )
                if search_ids:
                    conn.executemany(
                        "UPDATE search_events SET synced_at = ? WHERE event_id = ?",
                        [(ts, eid) for eid in search_ids],
                    )
                conn.commit()

    def merge_remote_batch(self, batch: dict[str, Any]) -> dict[str, int]:
        """Idempotently merge play_sessions, song_actions & search_events from another node (or Drive backup)."""
        if not isinstance(batch, dict):
            return {"sessions": 0, "actions": 0, "searches": 0}
        n_ps = 0
        n_sa = 0
        n_se = 0
        now = time.time()
        with self._lock:
            with self._db() as conn:
                for r in (batch.get("play_sessions") or [])[:1000]:
                    if not isinstance(r, dict):
                        continue
                    sid = str(r.get("session_id") or "")[:96]
                    vid = str(r.get("video_id") or "")
                    if not sid or not VIDEO_ID_RE.match(vid):
                        continue
                    title = str(r.get("title") or "")[:120]
                    artist = str(r.get("artist") or "")[:80]
                    dur = max(0.0, min(86400.0, float(r.get("duration_sec") or 0.0)))
                    conn.execute(
                        """
                        INSERT INTO play_sessions(
                            session_id, node_id, video_id, title, artist, duration_sec,
                            actor_hash, surface, source_origin, started_at, last_heartbeat_at, ended_at,
                            sung_sec, completion_ratio, qualified, completed, skipped,
                            semitones, vocal_volume, party_size, room_hash, invite_label, synced_at
                        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(session_id) DO UPDATE SET
                            title = CASE WHEN excluded.title != '' AND excluded.title != excluded.video_id THEN excluded.title ELSE play_sessions.title END,
                            artist = CASE WHEN excluded.artist != '' THEN excluded.artist ELSE play_sessions.artist END,
                            duration_sec = CASE WHEN excluded.duration_sec > 0 THEN excluded.duration_sec ELSE play_sessions.duration_sec END,
                            last_heartbeat_at = MAX(play_sessions.last_heartbeat_at, excluded.last_heartbeat_at),
                            ended_at = COALESCE(excluded.ended_at, play_sessions.ended_at),
                            sung_sec = MAX(play_sessions.sung_sec, excluded.sung_sec),
                            completion_ratio = MAX(play_sessions.completion_ratio, excluded.completion_ratio),
                            qualified = MAX(play_sessions.qualified, excluded.qualified),
                            completed = MAX(play_sessions.completed, excluded.completed),
                            skipped = MAX(play_sessions.skipped, excluded.skipped),
                            semitones = COALESCE(excluded.semitones, play_sessions.semitones),
                            vocal_volume = COALESCE(excluded.vocal_volume, play_sessions.vocal_volume),
                            party_size = MAX(play_sessions.party_size, excluded.party_size),
                            synced_at = MAX(play_sessions.synced_at, excluded.synced_at)
                        """,
                        (
                            sid, str(r.get("node_id") or "remote")[:32], vid, title, artist, dur,
                            str(r.get("actor_hash") or "anon")[:32],
                            str(r.get("surface") or "unknown")[:24],
                            str(r.get("source_origin") or "public")[:16],
                            float(r.get("started_at") or now),
                            float(r.get("last_heartbeat_at") or now),
                            float(r["ended_at"]) if r.get("ended_at") is not None else None,
                            max(0.0, float(r.get("sung_sec") or 0.0)),
                            max(0.0, min(1.0, float(r.get("completion_ratio") or 0.0))),
                            1 if r.get("qualified") else 0,
                            1 if r.get("completed") else 0,
                            1 if r.get("skipped") else 0,
                            int(r["semitones"]) if r.get("semitones") is not None else None,
                            int(r["vocal_volume"]) if r.get("vocal_volume") is not None else None,
                            max(1, int(r.get("party_size") or 1)),
                            str(r.get("room_hash") or "")[:32],
                            str(r.get("invite_label") or "")[:40],
                            now,
                        ),
                    )
                    if title or artist or dur > 0:
                        conn.execute(
                            """
                            INSERT INTO song_catalog_meta(video_id, title, artist, duration_sec, updated_at)
                            VALUES(?, ?, ?, ?, ?)
                            ON CONFLICT(video_id) DO UPDATE SET
                                title = CASE WHEN excluded.title != '' AND excluded.title != excluded.video_id THEN excluded.title ELSE song_catalog_meta.title END,
                                artist = CASE WHEN excluded.artist != '' THEN excluded.artist ELSE song_catalog_meta.artist END,
                                duration_sec = CASE WHEN excluded.duration_sec > 0 THEN excluded.duration_sec ELSE song_catalog_meta.duration_sec END,
                                updated_at = excluded.updated_at
                            """,
                            (vid, title, artist, dur, now),
                        )
                    n_ps += 1

                for r in (batch.get("song_actions") or [])[:1000]:
                    if not isinstance(r, dict):
                        continue
                    eid = str(r.get("event_id") or "")[:96]
                    act = str(r.get("action") or "")[:32]
                    if not eid or not act:
                        continue
                    vid = str(r.get("video_id") or "")
                    if vid and not VIDEO_ID_RE.match(vid):
                        vid = ""
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO song_actions(
                            event_id, node_id, ts, action, video_id, title, actor_hash, surface, meta_json, synced_at
                        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            eid, str(r.get("node_id") or "remote")[:32],
                            float(r.get("ts") or now), act, vid,
                            str(r.get("title") or "")[:120],
                            str(r.get("actor_hash") or "anon")[:32],
                            str(r.get("surface") or "unknown")[:24],
                            str(r.get("meta_json") or "{}")[:512],
                            now,
                        ),
                    )
                    n_sa += 1

                for r in (batch.get("search_events") or [])[:1000]:
                    if not isinstance(r, dict):
                        continue
                    eid = str(r.get("event_id") or "")[:96]
                    qn = str(r.get("query_norm") or "")[:80]
                    if not eid or len(qn) < 2:
                        continue
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO search_events(
                            event_id, node_id, ts, query_norm, query_raw, result_count, cached_hits, is_youtube_url, actor_hash, surface, synced_at
                        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            eid, str(r.get("node_id") or "remote")[:32],
                            float(r.get("ts") or now), qn, str(r.get("query_raw") or qn)[:80],
                            int(r.get("result_count") or 0),
                            int(r.get("cached_hits") or 0),
                            1 if r.get("is_youtube_url") else 0,
                            str(r.get("actor_hash") or "anon")[:32],
                            str(r.get("surface") or "unknown")[:24],
                            now,
                        ),
                    )
                    n_se += 1

                conn.commit()
                if n_ps or n_sa or n_se:
                    self._after_write_locked(conn)
        return {"sessions": n_ps, "actions": n_sa, "searches": n_se}

    def export_snapshot(self, max_rows_per_table: int = 20000) -> dict[str, Any]:
        """Export a portable JSON backup snapshot for cloud disaster recovery."""
        lim = max(100, min(100000, int(max_rows_per_table)))
        with self._lock:
            with self._db() as conn:
                return {
                    "version": 1,
                    "node_id": self.node_id,
                    "exported_at": time.time(),
                    "play_sessions": [dict(r) for r in conn.execute("SELECT * FROM play_sessions ORDER BY started_at DESC LIMIT ?", (lim,)).fetchall()],
                    "song_actions": [dict(r) for r in conn.execute("SELECT * FROM song_actions ORDER BY ts DESC LIMIT ?", (lim,)).fetchall()],
                    "search_events": [dict(r) for r in conn.execute("SELECT * FROM search_events ORDER BY ts DESC LIMIT ?", (lim,)).fetchall()],
                }

    def is_empty(self) -> bool:
        with self._lock:
            with self._db() as conn:
                r = conn.execute("SELECT COUNT(*) AS c FROM play_sessions").fetchone()
            return int(r["c"] if r else 0) == 0

    # -------------------- Ready-To-Use Analytics Queries (Future Frontend APIs) --------------------
    def get_summary(self, days: int = 30, now_ts: Optional[float] = None) -> dict[str, Any]:
        now = float(now_ts if now_ts is not None else time.time())
        d_clamped = max(1, min(3650, int(days or 30)))
        cutoff = now - d_clamped * 86400.0
        cut_1d = now - 86400.0
        cut_7d = now - 7 * 86400.0
        cut_30d = now - 30 * 86400.0

        with self._lock:
            with self._db() as conn:
                ov = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS raw_starts,
                        SUM(CASE WHEN qualified = 1 THEN 1 ELSE 0 END) AS qualified_plays,
                        SUM(CASE WHEN qualified = 1 AND completed = 1 THEN 1 ELSE 0 END) AS completed_plays,
                        SUM(CASE WHEN qualified = 1 AND surface = 'party_room' THEN 1 ELSE 0 END) AS party_plays,
                        COALESCE(SUM(CASE WHEN qualified = 1 THEN sung_sec ELSE 0 END), 0.0) AS total_sung_sec,
                        COUNT(DISTINCT CASE WHEN qualified = 1 THEN actor_hash END) AS unique_singers,
                        COUNT(DISTINCT CASE WHEN qualified = 1 THEN video_id END) AS unique_songs
                    FROM play_sessions
                    WHERE started_at >= ?
                    """,
                    (cutoff,),
                ).fetchone()

                all_time = conn.execute(
                    """
                    SELECT
                        SUM(CASE WHEN qualified = 1 THEN 1 ELSE 0 END) AS qualified_plays,
                        COUNT(DISTINCT CASE WHEN qualified = 1 THEN actor_hash END) AS unique_singers,
                        COUNT(DISTINCT CASE WHEN qualified = 1 THEN video_id END) AS unique_songs
                    FROM play_sessions
                    """
                ).fetchone()

                dau = conn.execute("SELECT COUNT(DISTINCT actor_hash) AS c FROM play_sessions WHERE qualified = 1 AND started_at >= ?", (cut_1d,)).fetchone()["c"]
                wau = conn.execute("SELECT COUNT(DISTINCT actor_hash) AS c FROM play_sessions WHERE qualified = 1 AND started_at >= ?", (cut_7d,)).fetchone()["c"]
                mau = conn.execute("SELECT COUNT(DISTINCT actor_hash) AS c FROM play_sessions WHERE qualified = 1 AND started_at >= ?", (cut_30d,)).fetchone()["c"]

                sr = conn.execute(
                    """
                    SELECT COUNT(*) AS total_searches,
                           SUM(CASE WHEN cached_hits = 0 THEN 1 ELSE 0 END) AS uncached_searches
                    FROM search_events WHERE ts >= ?
                    """,
                    (cutoff,),
                ).fetchone()

                sep_n = conn.execute(
                    "SELECT COUNT(*) AS c FROM song_actions WHERE action = 'separate_new' AND ts >= ?",
                    (cutoff,),
                ).fetchone()["c"]

                surf_rows = conn.execute(
                    """
                    SELECT surface, COUNT(*) AS plays
                    FROM play_sessions
                    WHERE qualified = 1 AND started_at >= ?
                    GROUP BY surface
                    ORDER BY plays DESC
                    """,
                    (cutoff,),
                ).fetchall()

                # Hourly distribution (0..23 local server hour) & daily trend
                time_rows = conn.execute(
                    """
                    SELECT started_at, actor_hash, sung_sec
                    FROM play_sessions
                    WHERE qualified = 1 AND started_at >= ?
                    """,
                    (cutoff,),
                ).fetchall()

        hourly = [0] * 24
        daily_map: dict[str, dict[str, Any]] = {}
        for tr in time_rows:
            dt = datetime.datetime.fromtimestamp(float(tr["started_at"]))
            hourly[dt.hour] += 1
            day_k = dt.strftime("%Y-%m-%d")
            bucket = daily_map.setdefault(day_k, {"date": day_k, "plays": 0, "actors": set(), "sung_sec": 0.0})
            bucket["plays"] += 1
            bucket["actors"].add(str(tr["actor_hash"]))
            bucket["sung_sec"] += float(tr["sung_sec"] or 0.0)

        daily_trend = [
            {
                "date": v["date"],
                "plays": v["plays"],
                "unique_singers": len(v["actors"]),
                "sung_minutes": round(v["sung_sec"] / 60.0, 1),
            }
            for _, v in sorted(daily_map.items())
        ]

        q_plays = int(ov["qualified_plays"] or 0)
        comp_plays = int(ov["completed_plays"] or 0)
        party_plays = int(ov["party_plays"] or 0)
        return {
            "days": d_clamped,
            "qualified_plays": q_plays,
            "raw_starts": int(ov["raw_starts"] or 0),
            "unique_singers": int(ov["unique_singers"] or 0),
            "unique_songs": int(ov["unique_songs"] or 0),
            "total_sung_minutes": round(float(ov["total_sung_sec"] or 0.0) / 60.0, 1),
            "completion_rate": round(comp_plays / q_plays, 3) if q_plays > 0 else 0.0,
            "party_room_plays": party_plays,
            "party_room_share": round(party_plays / q_plays, 3) if q_plays > 0 else 0.0,
            "dau": int(dau or 0),
            "wau": int(wau or 0),
            "mau": int(mau or 0),
            "all_time": {
                "qualified_plays": int(all_time["qualified_plays"] or 0),
                "unique_singers": int(all_time["unique_singers"] or 0),
                "unique_songs": int(all_time["unique_songs"] or 0),
            },
            "total_searches": int(sr["total_searches"] or 0),
            "uncached_searches": int(sr["uncached_searches"] or 0),
            "new_song_separations": int(sep_n or 0),
            "surface_breakdown": {str(r["surface"]): int(r["plays"]) for r in surf_rows},
            "hourly_activity": hourly,
            "daily_trend": daily_trend,
        }

    def get_chart(
        self,
        kind: str = "hot",
        window: str = "7d",
        limit: int = 50,
        min_plays: int = 2,
        now_ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Query ranked song/search charts across multiple product dimensions."""
        now = float(now_ts if now_ts is not None else time.time())
        lim = max(1, min(200, int(limit or 50)))
        win_key = (window or "7d").strip().lower()
        win_sec = _WINDOW_SECONDS.get(win_key, 7 * 86400.0)
        cutoff = (now - win_sec) if win_sec is not None else 0.0
        k = (kind or "hot").strip().lower()

        with self._lock:
            with self._db() as conn:
                if k in ("searches", "uncached_searches"):
                    where_extra = " AND cached_hits = 0" if k == "uncached_searches" else ""
                    rows = conn.execute(
                        f"""
                        SELECT
                            query_norm,
                            MAX(query_raw) AS query_display,
                            COUNT(*) AS search_count,
                            COUNT(DISTINCT actor_hash) AS unique_searchers,
                            AVG(result_count) AS avg_results,
                            SUM(CASE WHEN cached_hits = 0 THEN 1 ELSE 0 END) AS uncached_count,
                            MAX(ts) AS last_searched_at
                        FROM search_events
                        WHERE ts >= ? {where_extra}
                        GROUP BY query_norm
                        ORDER BY search_count DESC, unique_searchers DESC, last_searched_at DESC
                        LIMIT ?
                        """,
                        (cutoff, lim),
                    ).fetchall()
                    items = [
                        {
                            "query": str(r["query_display"] or r["query_norm"]),
                            "query_norm": str(r["query_norm"]),
                            "search_count": int(r["search_count"]),
                            "unique_searchers": int(r["unique_searchers"]),
                            "avg_results": round(float(r["avg_results"] or 0.0), 1),
                            "uncached_count": int(r["uncached_count"] or 0),
                            "last_searched_at": float(r["last_searched_at"] or 0.0),
                        }
                        for r in rows
                    ]
                    return {"kind": k, "window": win_key, "count": len(items), "items": items}

                if k == "needs_lyrics":
                    rows = conn.execute(
                        """
                        SELECT
                            sa.video_id,
                            COALESCE(NULLIF(m.title, ''), MAX(sa.title), sa.video_id) AS title,
                            COALESCE(m.artist, '') AS artist,
                            COUNT(*) AS force_ai_clicks,
                            COUNT(DISTINCT sa.actor_hash) AS unique_reporters,
                            MAX(sa.ts) AS last_clicked_at
                        FROM song_actions sa
                        LEFT JOIN song_catalog_meta m ON m.video_id = sa.video_id
                        WHERE sa.action = 'lyrics_force_ai' AND sa.video_id != '' AND sa.ts >= ?
                        GROUP BY sa.video_id
                        ORDER BY force_ai_clicks DESC, unique_reporters DESC, last_clicked_at DESC
                        LIMIT ?
                        """,
                        (cutoff, lim),
                    ).fetchall()
                    items = [
                        {
                            "video_id": str(r["video_id"]),
                            "title": str(r["title"]),
                            "artist": str(r["artist"]),
                            "force_ai_clicks": int(r["force_ai_clicks"]),
                            "unique_reporters": int(r["unique_reporters"]),
                            "last_clicked_at": float(r["last_clicked_at"] or 0.0),
                        }
                        for r in rows
                    ]
                    return {"kind": k, "window": win_key, "count": len(items), "items": items}

                if k == "trending":
                    eff_win = win_sec if win_sec is not None else (7 * 86400.0)
                    cur_cut = now - eff_win
                    prev_cut = now - (2.0 * eff_win)
                    rows = conn.execute(
                        """
                        SELECT
                            ps.video_id,
                            COALESCE(NULLIF(m.title, ''), MAX(ps.title), ps.video_id) AS title,
                            COALESCE(NULLIF(m.artist, ''), MAX(ps.artist), '') AS artist,
                            COALESCE(NULLIF(m.duration_sec, 0), MAX(ps.duration_sec), 0) AS duration_sec,
                            SUM(CASE WHEN ps.started_at >= ? THEN 1 ELSE 0 END) AS cur_plays,
                            SUM(CASE WHEN ps.started_at < ? AND ps.started_at >= ? THEN 1 ELSE 0 END) AS prev_plays,
                            COUNT(DISTINCT CASE WHEN ps.started_at >= ? THEN ps.actor_hash END) AS cur_singers,
                            MAX(ps.started_at) AS last_sung_at
                        FROM play_sessions ps
                        LEFT JOIN song_catalog_meta m ON m.video_id = ps.video_id
                        WHERE ps.qualified = 1 AND ps.started_at >= ?
                        GROUP BY ps.video_id
                        HAVING cur_plays >= 1
                        """,
                        (cur_cut, cur_cut, prev_cut, cur_cut, prev_cut),
                    ).fetchall()
                    scored = []
                    for r in rows:
                        cp = int(r["cur_plays"] or 0)
                        pp = int(r["prev_plays"] or 0)
                        cs = int(r["cur_singers"] or 0)
                        # Bayesian smoothed velocity score: rewards both growth ratio AND absolute volume
                        velocity = ((cp + 1.0) / (pp + 2.0)) * (1.0 + 0.35 * min(cp, 20) + 0.25 * min(cs, 15))
                        scored.append({
                            "video_id": str(r["video_id"]),
                            "title": str(r["title"]),
                            "artist": str(r["artist"]),
                            "duration": int(round(float(r["duration_sec"] or 0.0))),
                            "plays": cp,
                            "prev_plays": pp,
                            "unique_singers": cs,
                            "trend_score": round(velocity, 3),
                            "last_sung_at": float(r["last_sung_at"] or 0.0),
                        })
                    scored.sort(key=lambda x: (x["trend_score"], x["plays"], x["last_sung_at"]), reverse=True)
                    items = scored[:lim]
                    return {"kind": k, "window": win_key, "count": len(items), "items": items}

                if k == "recent":
                    rows = conn.execute(
                        """
                        SELECT
                            ps.video_id,
                            COALESCE(NULLIF(m.title, ''), MAX(ps.title), ps.video_id) AS title,
                            COALESCE(NULLIF(m.artist, ''), MAX(ps.artist), '') AS artist,
                            COALESCE(NULLIF(m.duration_sec, 0), MAX(ps.duration_sec), 0) AS duration_sec,
                            COUNT(*) AS plays,
                            MAX(ps.started_at) AS last_sung_at,
                            MAX(ps.surface) AS last_surface
                        FROM play_sessions ps
                        LEFT JOIN song_catalog_meta m ON m.video_id = ps.video_id
                        WHERE ps.qualified = 1 AND ps.started_at >= ?
                        GROUP BY ps.video_id
                        ORDER BY last_sung_at DESC
                        LIMIT ?
                        """,
                        (cutoff, lim),
                    ).fetchall()
                    items = [
                        {
                            "video_id": str(r["video_id"]),
                            "title": str(r["title"]),
                            "artist": str(r["artist"]),
                            "duration": int(round(float(r["duration_sec"] or 0.0))),
                            "plays": int(r["plays"]),
                            "last_sung_at": float(r["last_sung_at"] or 0.0),
                            "last_surface": str(r["last_surface"] or ""),
                        }
                        for r in rows
                    ]
                    return {"kind": k, "window": win_key, "count": len(items), "items": items}

                if k == "party":
                    rows = conn.execute(
                        """
                        SELECT
                            ps.video_id,
                            COALESCE(NULLIF(m.title, ''), MAX(ps.title), ps.video_id) AS title,
                            COALESCE(NULLIF(m.artist, ''), MAX(ps.artist), '') AS artist,
                            COALESCE(NULLIF(m.duration_sec, 0), MAX(ps.duration_sec), 0) AS duration_sec,
                            COUNT(*) AS party_plays,
                            COUNT(DISTINCT ps.room_hash) AS unique_rooms,
                            AVG(ps.party_size) AS avg_party_size,
                            AVG(ps.completion_ratio) AS avg_completion,
                            MAX(ps.started_at) AS last_sung_at
                        FROM play_sessions ps
                        LEFT JOIN song_catalog_meta m ON m.video_id = ps.video_id
                        WHERE ps.qualified = 1 AND ps.surface = 'party_room' AND ps.started_at >= ?
                        GROUP BY ps.video_id
                        ORDER BY party_plays DESC, unique_rooms DESC, last_sung_at DESC
                        LIMIT ?
                        """,
                        (cutoff, lim),
                    ).fetchall()
                    items = [
                        {
                            "video_id": str(r["video_id"]),
                            "title": str(r["title"]),
                            "artist": str(r["artist"]),
                            "duration": int(round(float(r["duration_sec"] or 0.0))),
                            "party_plays": int(r["party_plays"]),
                            "unique_rooms": int(r["unique_rooms"]),
                            "avg_party_size": round(float(r["avg_party_size"] or 1.0), 1),
                            "completion_rate": round(float(r["avg_completion"] or 0.0), 3),
                            "last_sung_at": float(r["last_sung_at"] or 0.0),
                        }
                        for r in rows
                    ]
                    return {"kind": k, "window": win_key, "count": len(items), "items": items}

                # Default: "hot" or "completed"
                having_clause = f"HAVING plays >= {max(1, int(min_plays))}" if k == "completed" else ""
                order_clause = (
                    "ORDER BY completion_rate DESC, plays DESC, unique_singers DESC"
                    if k == "completed"
                    else "ORDER BY plays DESC, unique_singers DESC, total_sung_sec DESC, last_sung_at DESC"
                )
                rows = conn.execute(
                    f"""
                    SELECT
                        ps.video_id,
                        COALESCE(NULLIF(m.title, ''), MAX(ps.title), ps.video_id) AS title,
                        COALESCE(NULLIF(m.artist, ''), MAX(ps.artist), '') AS artist,
                        COALESCE(NULLIF(m.duration_sec, 0), MAX(ps.duration_sec), 0) AS duration_sec,
                        COUNT(*) AS plays,
                        COUNT(DISTINCT ps.actor_hash) AS unique_singers,
                        SUM(ps.sung_sec) AS total_sung_sec,
                        AVG(ps.completion_ratio) AS completion_rate,
                        SUM(CASE WHEN ps.completed = 1 THEN 1 ELSE 0 END) AS completed_plays,
                        SUM(CASE WHEN ps.surface = 'party_room' THEN 1 ELSE 0 END) AS room_plays,
                        AVG(CASE WHEN ps.semitones IS NOT NULL THEN ps.semitones END) AS avg_semitones,
                        MAX(ps.started_at) AS last_sung_at
                    FROM play_sessions ps
                    LEFT JOIN song_catalog_meta m ON m.video_id = ps.video_id
                    WHERE ps.qualified = 1 AND ps.started_at >= ?
                    GROUP BY ps.video_id
                    {having_clause}
                    {order_clause}
                    LIMIT ?
                    """,
                    (cutoff, lim),
                ).fetchall()
                items = [
                    {
                        "video_id": str(r["video_id"]),
                        "title": str(r["title"]),
                        "artist": str(r["artist"]),
                        "duration": int(round(float(r["duration_sec"] or 0.0))),
                        "plays": int(r["plays"]),
                        "unique_singers": int(r["unique_singers"]),
                        "total_sung_minutes": round(float(r["total_sung_sec"] or 0.0) / 60.0, 1),
                        "completion_rate": round(float(r["completion_rate"] or 0.0), 3),
                        "completed_plays": int(r["completed_plays"] or 0),
                        "room_plays": int(r["room_plays"] or 0),
                        "avg_semitones": round(float(r["avg_semitones"]), 2) if r["avg_semitones"] is not None else None,
                        "last_sung_at": float(r["last_sung_at"] or 0.0),
                    }
                    for r in rows
                ]
                return {"kind": k, "window": win_key, "count": len(items), "items": items}

    def get_related_songs(
        self,
        video_id: str,
        limit: int = 10,
        window_days: int = 90,
        session_gap_sec: float = 5400.0,
        now_ts: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """Co-sung collaborative filtering: songs sung by the same actor within 90 min of `video_id`."""
        if not video_id or not VIDEO_ID_RE.match(video_id):
            return []
        now = float(now_ts if now_ts is not None else time.time())
        cutoff = now - max(1, int(window_days)) * 86400.0
        lim = max(1, min(50, int(limit or 10)))
        with self._lock:
            with self._db() as conn:
                rows = conn.execute(
                    """
                    SELECT
                        b.video_id,
                        COALESCE(NULLIF(m.title, ''), MAX(b.title), b.video_id) AS title,
                        COALESCE(NULLIF(m.artist, ''), MAX(b.artist), '') AS artist,
                        COUNT(DISTINCT a.actor_hash) AS co_singers,
                        COUNT(*) AS co_pairs,
                        MAX(b.started_at) AS last_sung_at
                    FROM play_sessions a
                    JOIN play_sessions b
                      ON a.actor_hash = b.actor_hash
                     AND b.video_id != a.video_id
                     AND b.qualified = 1
                     AND ABS(b.started_at - a.started_at) <= ?
                    LEFT JOIN song_catalog_meta m ON m.video_id = b.video_id
                    WHERE a.video_id = ? AND a.qualified = 1 AND a.started_at >= ?
                    GROUP BY b.video_id
                    ORDER BY co_singers DESC, co_pairs DESC, last_sung_at DESC
                    LIMIT ?
                    """,
                    (float(session_gap_sec), video_id, cutoff, lim),
                ).fetchall()
        return [
            {
                "video_id": str(r["video_id"]),
                "title": str(r["title"]),
                "artist": str(r["artist"]),
                "co_singers": int(r["co_singers"]),
                "co_pairs": int(r["co_pairs"]),
                "last_sung_at": float(r["last_sung_at"] or 0.0),
            }
            for r in rows
        ]

    def get_song_stats(self, video_id: str) -> dict[str, Any]:
        """Deep per-song analytics (plays, singers, completion, skip, key shift histogram, vocal guide, lyrics clicks)."""
        if not video_id or not VIDEO_ID_RE.match(video_id):
            return {}
        with self._lock:
            with self._db() as conn:
                ov = conn.execute(
                    """
                    SELECT
                        COALESCE(NULLIF(m.title, ''), MAX(ps.title), ?) AS title,
                        COALESCE(NULLIF(m.artist, ''), MAX(ps.artist), '') AS artist,
                        COALESCE(NULLIF(m.duration_sec, 0), MAX(ps.duration_sec), 0) AS duration_sec,
                        COUNT(*) AS raw_starts,
                        SUM(CASE WHEN ps.qualified = 1 THEN 1 ELSE 0 END) AS qualified_plays,
                        COUNT(DISTINCT CASE WHEN ps.qualified = 1 THEN ps.actor_hash END) AS unique_singers,
                        COALESCE(SUM(CASE WHEN ps.qualified = 1 THEN ps.sung_sec ELSE 0 END), 0.0) AS total_sung_sec,
                        AVG(CASE WHEN ps.qualified = 1 THEN ps.completion_ratio END) AS avg_completion,
                        SUM(CASE WHEN ps.qualified = 1 AND ps.completed = 1 THEN 1 ELSE 0 END) AS completed_plays,
                        SUM(CASE WHEN ps.skipped = 1 THEN 1 ELSE 0 END) AS skipped_plays,
                        SUM(CASE WHEN ps.qualified = 1 AND ps.surface = 'party_room' THEN 1 ELSE 0 END) AS party_plays,
                        AVG(CASE WHEN ps.semitones IS NOT NULL THEN ps.semitones END) AS avg_semitones,
                        AVG(CASE WHEN ps.vocal_volume IS NOT NULL THEN ps.vocal_volume END) AS avg_vocal_volume,
                        MIN(CASE WHEN ps.qualified = 1 THEN ps.started_at END) AS first_sung_at,
                        MAX(CASE WHEN ps.qualified = 1 THEN ps.started_at END) AS last_sung_at
                    FROM play_sessions ps
                    LEFT JOIN song_catalog_meta m ON m.video_id = ps.video_id
                    WHERE ps.video_id = ?
                    """,
                    (video_id, video_id),
                ).fetchone()

                key_rows = conn.execute(
                    """
                    SELECT semitones, COUNT(*) AS cnt
                    FROM play_sessions
                    WHERE video_id = ? AND semitones IS NOT NULL
                    GROUP BY semitones
                    ORDER BY semitones ASC
                    """,
                    (video_id,),
                ).fetchall()

                act_rows = conn.execute(
                    """
                    SELECT action, COUNT(*) AS cnt
                    FROM song_actions
                    WHERE video_id = ?
                    GROUP BY action
                    """,
                    (video_id,),
                ).fetchall()

        q_plays = int(ov["qualified_plays"] or 0)
        return {
            "video_id": video_id,
            "title": str(ov["title"] or video_id),
            "artist": str(ov["artist"] or ""),
            "duration": int(round(float(ov["duration_sec"] or 0.0))),
            "qualified_plays": q_plays,
            "raw_starts": int(ov["raw_starts"] or 0),
            "unique_singers": int(ov["unique_singers"] or 0),
            "total_sung_minutes": round(float(ov["total_sung_sec"] or 0.0) / 60.0, 1),
            "completion_rate": round(float(ov["avg_completion"] or 0.0), 3),
            "completed_plays": int(ov["completed_plays"] or 0),
            "skipped_plays": int(ov["skipped_plays"] or 0),
            "party_plays": int(ov["party_plays"] or 0),
            "avg_semitones": round(float(ov["avg_semitones"]), 2) if ov["avg_semitones"] is not None else None,
            "semitone_histogram": {str(r["semitones"]): int(r["cnt"]) for r in key_rows},
            "avg_vocal_volume": round(float(ov["avg_vocal_volume"]), 1) if ov["avg_vocal_volume"] is not None else None,
            "actions": {str(r["action"]): int(r["cnt"]) for r in act_rows},
            "first_sung_at": float(ov["first_sung_at"]) if ov["first_sung_at"] is not None else None,
            "last_sung_at": float(ov["last_sung_at"]) if ov["last_sung_at"] is not None else None,
        }
