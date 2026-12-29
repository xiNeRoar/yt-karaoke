"""Optional Zero-Cost Free-Tier Gemini 2.5 Flash Audio Lyrics Transcriber with Circuit Breaker.

Strictly opt-in (only active when a billing-disabled Free-Tier `GEMINI_API_KEY` is configured):
- Zero extra pip dependencies (reuses `httpx` + `atomic_io`).
- Hard daily call cap (`GEMINI_MAX_DAILY_CALLS`, default 40/day) persisted atomically in `gemini_quota.json`.
- Fail-open circuit breaker: HTTP 429 (quota exhausted), 401/403 (key invalid / free tier retired),
  network timeouts, or 18+ safety refusals ALL fail silently and fall back immediately to our free local GPU
  engines (`FireRedASR2-AED` / `koelony/Qwen3-ASR-1.7B-Cantonese-HK` / `Whisper`).
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx

from atomic_io import write_json_atomic
from lyrics_text import clean_lyric_lines, to_hk_traditional

GEMINI_MODEL = os.environ.get("GEMINI_LYRICS_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
GEMINI_MAX_AUDIO_BYTES = 14 * 1024 * 1024  # 14 MB inline base64 cap (~12 min MP3)
GEMINI_TIMEOUT_SEC = 45.0

_REFUSAL_RE = re.compile(
    r"(?:i\s+(?:cannot|can't|am\s+unable|apologize|sorry)|cannot\s+(?:transcribe|fulfill|assist|process)|"
    r"as\s+an\s+ai|content\s+policy|explicit\s+content|抱歉|無法(?:轉錄|提供|處理)|不能(?:轉錄|提供)|違反.*政策)",
    re.IGNORECASE,
)

_TIMESTAMP_PREFIX_RE = re.compile(r"^\s*(?:\[\d{1,2}:\d{2}(?:\.\d{1,3})?\]|\d{1,2}:\d{2}(?:\.\d{1,3})?\s*[-–—:]?)\s*")
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•·]|\d+[.)、])\s+")

_TRANSCRIBE_PROMPT = (
    "You are a professional karaoke lyrics transcriber. Listen carefully to the isolated singing vocal track "
    "from start to finish and transcribe ONLY the sung lyrics line by line.\n"
    "Rules:\n"
    "1. Output ONLY the lyrics — one natural singable phrase per line. No timestamps, no explanations, no section labels like [Verse]/[Chorus], no markdown.\n"
    "2. If the song is Cantonese (廣東話/粵語), write authentic Hong Kong Traditional Chinese preserving exact sung colloquial Cantonese words (e.g. 係、喺、嘅、咗、唔、咩、啲、佢、㗎、啦、喎) and mixed English words verbatim.\n"
    "3. If the song is Mandarin, Japanese, Korean, or English, transcribe accurately in its native script (Hong Kong Traditional Chinese for Chinese).\n"
    "4. Do NOT invent lyrics during pure instrumental breaks or wordless vocalizations (ooh/ah/la la la).\n"
    "5. Repeat chorus lines every time they are actually sung."
)


def _utc_today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _load_quota_state(state_path: Path) -> dict:
    today = _utc_today_str()
    default = {
        "date": today,
        "calls_today": 0,
        "consecutive_429": 0,
        "cooldown_until": 0.0,
        "last_error": "",
    }
    if not state_path.exists():
        return default
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return default
        if raw.get("date") != today:
            # New UTC day: reset daily counters, preserve multi-hour 401/403 block if still active
            cd = float(raw.get("cooldown_until") or 0.0)
            return {
                "date": today,
                "calls_today": 0,
                "consecutive_429": 0,
                "cooldown_until": cd if cd > time.time() else 0.0,
                "last_error": raw.get("last_error", "") if cd > time.time() else "",
            }
        return {**default, **raw}
    except Exception:
        return default


def _save_quota_state(state_path: Path, state: dict) -> None:
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(state_path, state)
    except Exception:
        pass


def can_use_gemini_free_tier(state_path: Path, api_key: str, max_daily_calls: int = 40) -> tuple[bool, str]:
    """Check whether optional Free-Tier Gemini API is configured and allowed by daily cap & circuit breaker."""
    key = (api_key or "").strip()
    if not key:
        return False, "no_key"
    if max_daily_calls <= 0:
        return False, "disabled_by_cap"
    st = _load_quota_state(state_path)
    now = time.time()
    if float(st.get("cooldown_until") or 0.0) > now:
        rem = int(float(st["cooldown_until"]) - now)
        return False, f"circuit_open({rem}s:{st.get('last_error', '')})"
    if int(st.get("calls_today") or 0) >= max_daily_calls:
        return False, f"daily_cap_reached({st['calls_today']}/{max_daily_calls})"
    return True, "ok"


def _parse_and_validate_gemini_lyrics(raw_text: str, active_vocal_sec: float) -> list[str]:
    """Parse raw Gemini response into clean KTV lyric lines and reject refusals / severely truncated outputs."""
    if not raw_text or not raw_text.strip():
        return []
    txt = raw_text.strip()
    # Strip accidental markdown code fences
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    if _REFUSAL_RE.search(txt[:400]):
        return []

    raw_lines: list[str] = []
    for ln in txt.splitlines():
        s = _TIMESTAMP_PREFIX_RE.sub("", ln).strip()
        s = _BULLET_PREFIX_RE.sub("", s).strip()
        if not s:
            continue
        if _REFUSAL_RE.search(s):
            return []
        raw_lines.append(s)

    cleaned = clean_lyric_lines(raw_lines)
    if len(cleaned) < 4:
        return []

    # Reject truncated/censored outputs that fail to cover active singing duration
    non_space_chars = sum(len(re.sub(r"\s+", "", ln)) for ln in cleaned)
    min_expected_chars = max(14, int(min(180.0, max(0.0, active_vocal_sec)) * 0.65))
    if non_space_chars < min_expected_chars:
        return []

    # Whole-song script-safe HK Traditional normalization already ran inside clean_lyric_lines()
    # (never re-apply per-line OpenCC, which would mangle pure-Kanji lines inside Japanese songs!).
    return cleaned


def transcribe_vocals_with_gemini_free_tier(
    vocals_path: Path,
    state_path: Path,
    active_vocal_sec: float = 0.0,
    title_hint: str = "",
    api_key: Optional[str] = None,
    max_daily_calls: Optional[int] = None,
) -> list[str]:
    """Attempt one-shot full-song lyrics transcription using billing-disabled Free-Tier Gemini 2.5 Flash.

    Returns clean list[str] of lyric lines on verified success, or `[]` on ANY error / quota / refusal
    so the caller seamlessly falls back to 100% free local GPU engines (`FireRedASR2-AED` / `Qwen3-ASR`).
    """
    key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
    cap = (
        int(max_daily_calls)
        if max_daily_calls is not None
        else int(os.environ.get("GEMINI_MAX_DAILY_CALLS", "40") or "40")
    )
    ok, reason = can_use_gemini_free_tier(state_path, key, max_daily_calls=cap)
    if not ok:
        if reason != "no_key":
            print(f"[Lyrics] Gemini Free-Tier skipped ({reason}); using local GPU ASR.", file=sys.stderr, flush=True)
        return []

    if not vocals_path or not vocals_path.exists():
        return []
    try:
        audio_bytes = vocals_path.read_bytes()
    except Exception:
        return []
    if not audio_bytes or len(audio_bytes) > GEMINI_MAX_AUDIO_BYTES:
        return []

    ext = vocals_path.suffix.lower()
    mime = "audio/mpeg" if ext == ".mp3" else ("audio/wav" if ext == ".wav" else "audio/mp4")
    b64_audio = base64.b64encode(audio_bytes).decode("ascii")

    prompt = _TRANSCRIBE_PROMPT
    if title_hint and title_hint.strip():
        safe_hint = re.sub(r"[\r\n]+", " ", title_hint.strip())[:100]
        prompt = f"{prompt}\nSong title hint (for language/context only, transcribe what is actually sung): {safe_hint}"

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime, "data": b64_audio}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 4096,
        },
        "safetySettings": [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ],
    }

    st = _load_quota_state(state_path)
    st["calls_today"] = int(st.get("calls_today") or 0) + 1
    _save_quota_state(state_path, st)

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    try:
        with httpx.Client(timeout=httpx.Timeout(GEMINI_TIMEOUT_SEC, connect=10.0)) as client:
            r = client.post(
                url,
                json=payload,
                headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            )
    except Exception as exc:
        print(f"[Lyrics] Gemini Free-Tier network error ({exc}); falling back to local GPU ASR.", file=sys.stderr, flush=True)
        return []

    if r.status_code == 429:
        st["consecutive_429"] = int(st.get("consecutive_429") or 0) + 1
        # 1st 429 -> 15 min RPM cooldown; 2nd+ 429 -> pause 6h (protects daily RPD & avoids latency overhead)
        backoff_sec = 900.0 if st["consecutive_429"] == 1 else 21600.0
        st["cooldown_until"] = time.time() + backoff_sec
        st["last_error"] = "429_resource_exhausted"
        _save_quota_state(state_path, st)
        print(
            f"[Lyrics] Gemini Free-Tier 429 quota hit (cooldown {int(backoff_sec)}s); falling back to local GPU ASR.",
            file=sys.stderr,
            flush=True,
        )
        return []

    if r.status_code in (401, 403):
        st["cooldown_until"] = time.time() + 86400.0
        st["last_error"] = f"http_{r.status_code}"
        _save_quota_state(state_path, st)
        print(
            f"[Lyrics] Gemini Free-Tier HTTP {r.status_code} (disabled 24h); falling back to local GPU ASR.",
            file=sys.stderr,
            flush=True,
        )
        return []

    if r.status_code != 200:
        print(
            f"[Lyrics] Gemini Free-Tier HTTP {r.status_code}; falling back to local GPU ASR.",
            file=sys.stderr,
            flush=True,
        )
        return []

    try:
        data = r.json()
    except Exception:
        return []

    st["consecutive_429"] = 0
    st["last_error"] = ""
    _save_quota_state(state_path, st)

    # Check prompt-level safety block
    pf = data.get("promptFeedback") or {}
    if pf.get("blockReason"):
        print(
            f"[Lyrics] Gemini Free-Tier safety-blocked ({pf.get('blockReason')}); falling back to uncensored local GPU ASR.",
            file=sys.stderr,
            flush=True,
        )
        return []

    cands = data.get("candidates") or []
    if not cands or not isinstance(cands[0], dict):
        return []
    finish = str(cands[0].get("finishReason") or "").upper()
    if finish in ("SAFETY", "PROHIBITED_CONTENT", "RECITATION", "BLOCKLIST"):
        print(
            f"[Lyrics] Gemini Free-Tier refused ({finish}); falling back to uncensored local GPU ASR.",
            file=sys.stderr,
            flush=True,
        )
        return []

    parts = ((cands[0].get("content") or {}).get("parts") or [])
    raw_text = "\n".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
    lines = _parse_and_validate_gemini_lyrics(raw_text, active_vocal_sec=active_vocal_sec)
    if not lines:
        print(
            "[Lyrics] Gemini Free-Tier output failed coverage/refusal validation; falling back to local GPU ASR.",
            file=sys.stderr,
            flush=True,
        )
        return []

    print(
        f"[Lyrics] Gemini Free-Tier ({GEMINI_MODEL}) transcribed {len(lines)} lines (call {st['calls_today']}/{cap}).",
        file=sys.stderr,
        flush=True,
    )
    return lines
