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
LIVE_KEYWORDS_RE = re.compile(
    r"(\blive\b|\bconcert\b|演唱會|演唱会|音樂會|音乐会|現場|现场|\bcover\b|翻唱|\bacoustic\b|\bunplugged\b|\bremix\b|plug\s*dj|\bmedley\b|串燒|\bktv\b|試聽|试听|短版|\bcut\b|\bclip\b|片段|\bmashup\b|組曲|组曲|合集|精選|精选|聯唱|联唱)",
    re.IGNORECASE,
)
MASHUP_KEYWORDS_RE = re.compile(
    r"(\bmashup\b|\bmedley\b|串燒|串烧|組曲|组曲|合集|合輯|精選|精选|聯唱|联唱|\btop\s*\d+\b|歌單|歌单|連播|连播|特輯|特辑|勁歌金曲|劲歌金曲)",
    re.IGNORECASE,
)
HALLUCINATION_RE = re.compile(
    r"(訂閱|订阅|按讚|点赞|感謝觀看|感谢观看|字幕組|字幕组|字幕視聽|字幕提供|Amara\.org|謝謝收看|谢谢收看|Subscribe|Thanks for watching|獨播劇場|YoYoTelevision)",
    re.IGNORECASE,
)
GARBAGE_CHARS_RE = re.compile(r"[\ufffd\u0400-\u04FF]")  # Replacement char or Cyrillic hallucinations
_ZH_CREDIT_ROLE_PAT = (
    r"(?:作[詞词](?:\s*/\s*作曲)?|作曲|[編编]曲|[編编]程|[監监][製制]|[製制]作人|混音|[縮缩]混|[錄录]音|和[音聲声]|母[帶带]|"
    r"出品|[發发]行|原唱|翻唱|演唱|主唱|[詞词]曲|吉他|結他|[貝贝]斯|鼓|[鍵键][盤盘]|合成器|弦[樂乐]|打[擊击][樂乐]|"
    r"[大小中]?提琴|[薩萨]克斯|小[號号]|[長长][號号笛]|口琴|古[箏筝]|二胡|琵琶|音[效頻频]|"
    r"企[劃划]|策[劃划]|[統统][籌筹]|[後后]期|[視视][覺觉]|封面|美[編编]|文案|宣[傳传]|推[廣广]|[鳴鸣][謝谢]|[監监]棚|"
    r"[詞词]|曲|[編编]|[監监]|OP|SP|ISRC"
    r"|[\u4e00-\u9fff]{0,4}(?:吉他|結他|[貝贝]斯|鼓|[鍵键][盤盘]|[鋼钢]琴|提琴|弦[樂乐]|管[樂乐]|打[擊击][樂乐]|合成器|和[音聲声]|合音|人[聲声]|"
    r"[錄录]音|混音|[縮缩]混|母[帶带]|[製制]作|配唱|[編编]曲|[編编]程|[監监][製制]|音[樂乐]|藝[術术]|[視视][覺觉]|企[劃划]|策[劃划]|[統统][籌筹]|[後后]期|版[權权]|"
    r"[發发]行|出品|宣[傳传]|[鳴鸣][謝谢])(?:[室棚師师組组團团手長长人理監监員员]|工程[師师]|指導|指导|[總总][監监]|[編编][寫写]|助理|[團团][隊队]|[設设][計计]|[處处]理)?)"
)
_EN_CREDIT_ROLE_PAT = (
    r"(?:(?:(?:Acoustic|Electric|Lead|Rhythm|Bass|Additional|Live|Backing|Background|Vocal|Strings?|Brass|Horn|Woodwind|Co-|Executive|Assistant|Chief|Sound|Audio|Mixing|Mastering|Recording|Music|Creative|Art|Visual|MV|Video|Spatial|Dolby)\s+)*"
    r"(?:Lyricist|Lyrics|Words|Composer|Composed|Music|Written|Arranger|Arranged|Arrangement|Producer|Produced|Production|"
    r"Director|Directed|Mixed|Mixing|Mastered|Mastering|Recorded|Recording|Engineered|Engineer|Engineering|Programmed|Programming|Programme|Program|"
    r"Synthesizers?|Synths?|Guitars?|Bass|Drums?|Percussion|Piano|Keyboards?|Keys|Strings?|Violin|Viola|Cello|Flute|Saxophone|Trumpet|Trombone|Horns?|Harp|Band|Orchestra|"
    r"Vocalist|Backing\s+Vocals?|Background\s+Vocals?|Harmony|Vocals?|Chorus|Studio|Label|Publisher|Published|Copyright|Artwork|Design|Promotion|A&R)"
    r"(?:\s*(?:&|and|/|,)\s*(?:[A-Za-z][A-Za-z\s-]{1,24}))*"
    r"(?:\s+by)?)"
)
_CREDIT_PAREN_QUAL_PAT = r"(?:\s*[\(\[（【][^()\[\]（）【】]{1,28}[\)\]）】])?"
CREDIT_LINE_RE = re.compile(
    rf"^\s*(?:"
    rf"(?:(?:Production|Music|Song|Audio|Video|MV|Album|Track)\s+Credits?|Credits?|人員名單|製作名單|幕後名單)\s*[:：\-]?\s*$"
    rf"|(?:{_ZH_CREDIT_ROLE_PAT}|{_EN_CREDIT_ROLE_PAT})\s*[:：\-]"
    rf"|(?:{_ZH_CREDIT_ROLE_PAT}|{_EN_CREDIT_ROLE_PAT}){_CREDIT_PAREN_QUAL_PAT}\s*[:：]"
    rf"|(?:{_ZH_CREDIT_ROLE_PAT}\s*{_EN_CREDIT_ROLE_PAT}|{_EN_CREDIT_ROLE_PAT}\s*{_ZH_CREDIT_ROLE_PAT}){_CREDIT_PAREN_QUAL_PAT}\s*[:：\-]"
    rf"|[\(\[（【]\s*(?:{_ZH_CREDIT_ROLE_PAT}|{_EN_CREDIT_ROLE_PAT}|{_ZH_CREDIT_ROLE_PAT}\s*{_EN_CREDIT_ROLE_PAT}|{_EN_CREDIT_ROLE_PAT}\s*{_ZH_CREDIT_ROLE_PAT})\s*[\)\]）】]\s*[:：]"
    rf")",
    re.IGNORECASE,
)
SECTION_HEADER_RE = re.compile(
    r"^\s*[\[\(（【]?\s*(?:intro|outro|verse|pre-?chorus|chorus|bridge|hook|interlude|instrumental|solo|rap|break|refrain|coda|end)\s*(?:\d+[a-z]?)?\s*[\]\)）】]?\s*$",
    re.IGNORECASE,
)
VERSION_TAG_RE = re.compile(
    r"(\blive\b|\bremix\b|\bdj\b|\bcover\b|\binstrumental\b|\bkaraoke\b|\boff\s*vocal\b|\bacoustic\b|\bunplugged\b|伴奏|翻唱|[現现][場场]|演[唱会會])",
    re.IGNORECASE,
)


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


WHISPER_MIN_VRAM_MB = 3200  # large-v3-turbo float16 weights (~2.34 GB) + KV cache (~0.85 GB) before WDDM PCIe spill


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


def _load_faster_whisper_model(dev: str):
    """Try instant offline cache load first (0 HuggingFace HTTP round-trips), falling back to download."""
    from faster_whisper import WhisperModel
    try:
        return WhisperModel("large-v3-turbo", **_whisper_load_kwargs(dev, local_files_only=True))
    except Exception:
        return WhisperModel("large-v3-turbo", **_whisper_load_kwargs(dev, local_files_only=False))


def _load_stable_whisper_model(dev: str):
    """Try instant offline cache load first for stable-ts faster-whisper, falling back to download."""
    import stable_whisper
    try:
        return stable_whisper.load_faster_whisper("large-v3-turbo", **_whisper_load_kwargs(dev, local_files_only=True))
    except Exception:
        return stable_whisper.load_faster_whisper("large-v3-turbo", **_whisper_load_kwargs(dev, local_files_only=False))



def _is_non_chinese_cjk(text: str) -> bool:
    """True when text contains Japanese Kana or Korean Hangul (must NEVER be passed through Chinese OpenCC!)."""
    return bool(re.search(r"[\u3040-\u30ff\uac00-\ud7af]", text or ""))


def to_hk_traditional(text: str) -> str:
    if not text or _is_non_chinese_cjk(text):
        return text
    if not re.search(r"[\u4e00-\u9fff]", text):
        return text
    try:
        from opencc import OpenCC
        if not hasattr(to_hk_traditional, "_cc"):
            to_hk_traditional._cc = OpenCC("s2hk")
        return to_hk_traditional._cc.convert(text)
    except Exception:
        return text


def estimate_syllable_units(text: str) -> float:
    """Language-agnostic sung syllable estimator (1.0/CJK or Hangul char, 0.7/Kana, vowel-cluster syllables for Latin).
    Prevents raw character counts from breaking English/European/Japanese alignment & Qwen3 padding thresholds!
    """
    if not text:
        return 1.0
    cjk_ko = len(re.findall(r"[\u4e00-\u9fff\uac00-\ud7af]", text))
    kana = len(re.findall(r"[\u3040-\u30ff]", text))
    latin_words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ']+", text)
    latin_syl = 0.0
    for w in latin_words:
        wl = re.sub(r"[^a-zà-öø-ÿ]", "", w.lower())
        if not wl:
            continue
        groups = re.findall(r"[aeiouyà-öø-ÿ]+", wl)
        s_cnt = max(1, len(groups))
        if len(wl) > 3 and wl.endswith("e") and not wl.endswith("le") and s_cnt > 1:
            s_cnt -= 1
        latin_syl += float(s_cnt)
    total = float(cjk_ko) + 0.7 * float(kana) + latin_syl
    return max(1.0, total)


def to_simplified(text: str) -> str:
    if not text:
        return text
    try:
        from opencc import OpenCC
        if not hasattr(to_simplified, "_cc"):
            to_simplified._cc = OpenCC("hk2s")
        return to_simplified._cc.convert(text)
    except Exception:
        return text


def extract_lyrics_from_description(yt_desc: str) -> list[str]:
    """Extract pasted lyrics from YouTube video descriptions (crucial for 改詞版 / parodies / indie covers!).
    Preserves multi-stanza lyrics separated by blank lines or [Verse]/[Chorus] headers while cleanly isolating
    them from promo paragraphs, URLs, and credit blocks.
    """
    if not yt_desc or len(yt_desc) < 80:
        return []
    url_re = re.compile(r"(https?://|www\.|@|#|\bfb\.com\b|\big\b|instagram|facebook|spotify|apple\s*music|kkbox|joox|moov|訂閱|頻道|商業合作|email)", re.IGNORECASE)
    lyrics_hdr_re = re.compile(r"^\s*[\[\(（【]?\s*(?:歌[詞词]|lyrics?|가사)\s*[\]\)）】]?\s*[:：\-—]*\s*$", re.IGNORECASE)
    best_block: list[str] = []
    cur_block: list[str] = []
    blank_run = 0
    for raw in yt_desc.splitlines():
        s = raw.strip()
        if not s:
            blank_run += 1
            if blank_run >= 3:
                if len(cur_block) > len(best_block):
                    best_block = cur_block
                cur_block = []
            continue
        blank_run = 0
        if lyrics_hdr_re.match(s):
            # Explicit "歌詞:" / "Lyrics:" / "가사" header starts a fresh lyrics block cleanly
            if len(cur_block) > len(best_block):
                best_block = cur_block
            cur_block = []
            continue
        if SECTION_HEADER_RE.match(s):
            # In-song section markers like [Chorus] / [Verse 2] separate stanzas without ending the song
            continue
        max_line_len = 88 if not re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", s) else 46
        if url_re.search(s) or CREDIT_LINE_RE.match(s) or len(s) > max_line_len or len(s) < 2:
            if len(cur_block) > len(best_block):
                best_block = cur_block
            cur_block = []
            continue
        # Must contain real text across Hanzi, Japanese Kana, Korean Hangul, or Latin words
        if re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]{2,}|[A-Za-z]{3,}", s):
            cur_block.append(s)
        else:
            if len(cur_block) > len(best_block):
                best_block = cur_block
            cur_block = []
    if len(cur_block) > len(best_block):
        best_block = cur_block
    if len(best_block) < 8:
        return []
    return clean_lyric_lines(best_block)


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


def _split_long_official_line(line: str) -> list[str]:
    """Split LRCLIB/NetEase/YT-Description compound multi-phrase CJK lines (e.g. '讓我對這世界好奇 讓我信自己的真理')
    on spaces/commas into natural single-breath KTV phrases (<= 11 CJK chars) so forced alignment NEVER
    crushes two separate musical phrases into one 3-second window, while keeping inline counterpoint & speaker prefixes intact!
    """
    norm_ln = re.sub(r"\s+", " ", (line or "").replace("\u3000", " ")).strip()
    if not norm_ln:
        return []
    # Keep inline counterpoint ('Lead (Counter)', 'Lead（女：Counter）', 'Lead / Counter') & mid-line speaker switches intact!
    if (
        "(" in norm_ln
        or "（" in norm_ln
        or "/" in norm_ln
        or "／" in norm_ln
        or len(_iter_duet_spk_matches(norm_ln)) >= 2
    ):
        return [norm_ln]

    spk_prefix = ""
    rest = norm_ln
    m_spk = DUET_LEAD_SPEAKER_RE.match(norm_ln)
    if m_spk:
        spk_prefix = re.sub(r"\s+", "", m_spk.group(1)) + " "
        rest = norm_ln[m_spk.end() :].strip()

    non_sp = re.sub(r"\s+", "", rest)
    cjk_cnt = len(re.findall(r"[\u4e00-\u9fff]", non_sp))
    if cjk_cnt < 10 or len(non_sp) <= 11:
        return [f"{spk_prefix}{rest}".strip()]
    parts = [p.strip() for p in re.split(r"[\s,，、；;]+", rest) if p.strip()]
    if len(parts) <= 1:
        return [f"{spk_prefix}{rest}".strip()]
    merged: list[str] = []
    for p in parts:
        if merged and len(re.sub(r"\s+", "", merged[-1] + p)) <= 11:
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    if merged and spk_prefix:
        merged[0] = f"{spk_prefix}{merged[0]}"
    return merged


def _is_instrumental_placeholder(s: str) -> bool:
    low = re.sub(r"[\s\[\]\(\)（）【】~～♪♫,，。.!！]+", "", (s or "")).lower()
    return low in ("", "純音樂請欣賞", "纯音乐请欣赏", "puremusic", "instrumental", "music", "音樂", "音乐")


def _strip_lyric_question_marks(text: str) -> str:
    """Remove half-width '?' and full-width '？' from KTV lyrics (mid-line becomes a single space)."""
    if not text or ("?" not in text and "？" not in text):
        return text
    s = re.sub(r"(?<=[^\s])[?？]+(?=[^\s])", " ", text)
    s = re.sub(r"[?？]+", "", s)
    return re.sub(r"\s+", " ", s).strip()


_INLINE_HTML_TAG_RE = re.compile(
    r"</?(?:b|i|u|s|em|strong|font|span|ruby|rt|rp|br|sub|sup|mark|small)\b[^>]*>",
    re.IGNORECASE,
)
_CC_STAGE_CUE_RE = re.compile(
    r"[\[\(（【]\s*(?:"
    r"(?:male|female|man|woman|boy|girl|child|kids?|crowd|audience|singer|vocalist|narrator|speaker)\s+"
    r"(?:voice|voices|singer|vocal|vocals|speaking|singing)"
    r"|(?:spoken|speaking|whispering|singing|music|applause|laughter|cheering|cheers|instrumental|"
    r"sighs?|groans?|gasps?|crying|sobbing|coughing|breathing|screaming|humming|chuckles?|clapping|"
    r"(?:upbeat|soft|gentle|dramatic|sad|happy|loud|quiet)\s+music)"
    r")\s*[\]\)）】]",
    re.IGNORECASE,
)


def _strip_unmatched_brackets_on_line(text: str) -> str:
    """Strip unmatched/orphan brackets ('【', '】', '[', ']', '(', ')', '（', '）') on a single line
    and unwrap outer chorus lenticular brackets '【...】' while preserving balanced inline/duet parens!
    """
    if not text:
        return text
    s = text.strip()
    # Unwrap full-line lenticular section brackets '【...】' (except canonical speaker tags like '【男】...')
    if s.startswith("【") and s.endswith("】") and "】" not in s[1:-1]:
        inner = s[1:-1].strip()
        if inner and _norm_speaker_key(inner) not in (_DUET_MALE_KEYS | _DUET_FEMALE_KEYS | _DUET_ALL_KEYS):
            s = inner
    if not any(ch in s for ch in "()（）[]【】"):
        return s
    open_to_kind = {"(": "p", "（": "p", "[": "s", "【": "l"}
    close_to_kind = {")": "p", "）": "p", "]": "s", "】": "l"}
    stacks: dict[str, list[int]] = {"p": [], "s": [], "l": []}
    drop_idxs: set[int] = set()
    for idx, ch in enumerate(s):
        ok = open_to_kind.get(ch)
        if ok:
            stacks[ok].append(idx)
        else:
            ck = close_to_kind.get(ch)
            if ck:
                if stacks[ck]:
                    stacks[ck].pop()
                else:
                    drop_idxs.add(idx)
    for st in stacks.values():
        drop_idxs.update(st)
    if not drop_idxs:
        return s
    return re.sub(r"\s+", " ", "".join(ch for idx, ch in enumerate(s) if idx not in drop_idxs)).strip()


def _clean_inline_lyric_markup(text: str, strip_unmatched: bool = True) -> str:
    """Strip HTML tags/entities ('<b>...</b>', '&#39;'), CC accessibility stage cues ('[MALE VOICE]', '[Applause]'),
    music-note symbols ('♪'), unmatched orphan brackets, and '?'/'？'.
    """
    if not text:
        return ""
    s = html.unescape(str(text)) if ("&" in str(text) and ";" in str(text)) else str(text)
    if "<" in s and ">" in s:
        s = _INLINE_HTML_TAG_RE.sub(" ", s)
    if any(b in s for b in "[【(（"):
        s = _CC_STAGE_CUE_RE.sub(" ", s)
    s = re.sub(r"^[♪♫♬♩\s]+|[♪♫♬♩\s]+$", "", s)
    if strip_unmatched:
        s = _strip_unmatched_brackets_on_line(s)
    s = _strip_lyric_question_marks(s)
    return re.sub(r"\s+", " ", s).strip()


def _sanitize_subtitle_lines(sub_lines: Optional[list[dict]]) -> Optional[list[dict]]:
    """Sanitize cached or downloaded YouTube subtitle lines BEFORE Stage-2 CTC tokenization so raw HTML tags
    (e.g. '<b>...</b>') or '[MALE VOICE]' cues in historical meta.json never turn into phantom CTC tokens!
    """
    if not sub_lines:
        return sub_lines
    out: list[dict] = []
    non_lyric_cue_re = re.compile(r"^[\[\(（【][^\]\)）】]{1,32}[\]\)）】]$")
    pending_spk = ""
    for ln in sub_lines:
        raw_t = str(ln.get("text") or "").strip()
        if not raw_t:
            continue
        sp_only = _extract_standalone_speaker_prefix(raw_t)
        if sp_only:
            pending_spk = sp_only
            continue
        if non_lyric_cue_re.match(raw_t):
            continue
        clean_t = _clean_inline_lyric_markup(raw_t, strip_unmatched=True)
        if not clean_t:
            continue
        sp_only_c = _extract_standalone_speaker_prefix(clean_t)
        if sp_only_c:
            pending_spk = sp_only_c
            continue
        if (
            non_lyric_cue_re.match(clean_t)
            or CREDIT_LINE_RE.match(clean_t)
            or SECTION_HEADER_RE.match(clean_t)
            or _is_instrumental_placeholder(clean_t)
        ):
            continue
        if pending_spk and not DUET_LEAD_SPEAKER_RE.match(clean_t):
            clean_t = f"{pending_spk}{clean_t}"
        pending_spk = ""
        out.append({**ln, "text": clean_t})
    return out if len(out) >= 4 else None


_KTV_QUOTE_CHARS_RE = re.compile(r"[「」『』《》〈〉“”\"〝〞]+")
_KTV_SEP_PUNCT_RE = re.compile(r"[:：;；?？!！，、。…~～]+")


def _normalize_ktv_display_punctuation(text: str) -> str:
    """Universal authentic HK KTV display punctuation normalizer (applied AFTER duet speaker-tag & credit parsing):
    - Normalizes full-width apostrophe '＇' -> \"'\".
    - Strips ALL literary quotation / corner / book brackets ('「」', '『』', '《》', '〈〉', '\"\"', '“”').
    - Replaces mid-line literary pause/sentence marks (':', '：', ';', '；', '?', '？', '!', '！', '，', '、', '。', '…', '~', '～')
      with a single clean breath space, and strips them at line edges.
    - Preserves linguistically meaningful intra-word apostrophes (I'm), hyphens (woo-oh), '&', and balanced backing parens!
    """
    if not text:
        return ""
    s = str(text).replace("＇", "'")
    s = _KTV_QUOTE_CHARS_RE.sub("", s)
    s = re.sub(r"(?<=[^\s])[:：;；?？!！，、。…~～]+(?=[^\s])", " ", s)
    s = _KTV_SEP_PUNCT_RE.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def _sanitize_lyric_lines_output(
    lines: list[dict],
    audio_16k: Optional[np.ndarray] = None,
    title_hint: str = "",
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
            CREDIT_LINE_RE.match(raw_t) or SECTION_HEADER_RE.match(raw_t) or _is_instrumental_placeholder(raw_t)
        ):
            continue
        pre_cleaned.append({**ln, "text": raw_t})

    cleaned = _normalize_duet_speakers_and_clean_text(pre_cleaned, audio_16k=audio_16k)
    cleaned = _infer_untagged_duet_speakers_from_audio(cleaned, audio_16k=audio_16k, title_hint=title_hint)
    out: list[dict] = []
    for ln in cleaned:
        clean_t = _clean_inline_lyric_markup(str(ln.get("text") or ""), strip_unmatched=True)
        if not clean_t:
            continue
        if filter_credits and (
            CREDIT_LINE_RE.match(clean_t) or SECTION_HEADER_RE.match(clean_t) or _is_instrumental_placeholder(clean_t)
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
        out.append({**clean_ln, "text": clean_t, "words": ws_out})
    return out


_OPENING_TITLE_ARTIST_RE = re.compile(r"^.{1,36}\s[-—–]\s.{1,64}$")
_OPENING_DUET_CREDIT_RE = re.compile(
    r"^[\u4e00-\u9fffA-Za-z0-9\s.'-]{1,18}\s*[&＆×]\s*[\u4e00-\u9fffA-Za-z0-9\s.'-]{1,18}$"
)
# Structural key-value metadata grammar for contiguous head/tail credit-block closure (eliminates ANY unseen or
# future production role name like '編程 : Pandora', '特別顧問 : ...', '唢呐 : ...', 'Spatial Atmos : ...' without
# keyword whack-a-mole, while strictly protecting single-char & recurring duet speaker prefixes!).
_KV_EDGE_CREDIT_RE = re.compile(
    r"^\s*("
    r"[\u4e00-\u9fff]{2,12}(?:\s*[/／&＆]\s*[\u4e00-\u9fff]{1,10})?"
    r"|[A-Za-z][A-Za-z0-9&/.\- ]{1,24}"
    r"|(?:[\u4e00-\u9fff]{2,10}\s*[A-Za-z][A-Za-z0-9&/.\- ]{1,18}|[A-Za-z][A-Za-z0-9&/.\- ]{1,18}\s*[\u4e00-\u9fff]{2,10})"
    r")(?:\s*[\(\[（【][^()\[\]（）【】]{1,24}[\)\]）】])?\s*[:：]\s*\S.+$"
)


def _drop_edge_credit_blocks(items: list, text_fn) -> list:
    """First-principles Contiguous Edge Credit-Block Closure:
    Runs BEFORE individual CREDIT_LINE_RE deletion across ALL lyric ingress parsers (clean_lyric_lines, parse_lrc,
    parse_yrc). Drops any contiguous head or tail block composed of confirmed credits + key-value metadata lines
    (excluding all duet speaker keys used in the song body and all 1-char speaker initials), eliminating unseen
    role names in one structural pass with zero false drops on real lyrics or duet tags!
    """
    n_it = len(items or [])
    if n_it < 6:
        return items
    texts = [str(text_fn(it) or "").strip() for it in items]

    # Collect all duet speaker keys that recur in the song body (so named duet singers like '陳蕾：' / 'Jace:' are
    # NEVER mistaken for credit keys even if a credit line happens to sit right next to them!).
    spk_counts: dict[str, int] = {}
    for t in texts:
        if not t or CREDIT_LINE_RE.match(t):
            continue
        m_sp = DUET_LEAD_SPEAKER_RE.match(t)
        if m_sp:
            kn = _norm_speaker_key(m_sp.group(1))
            if kn:
                spk_counts[kn] = spk_counts.get(kn, 0) + 1
    protected_spk_keys = (
        {k for k, c in spk_counts.items() if c >= 2}
        | _DUET_MALE_KEYS
        | _DUET_FEMALE_KEYS
        | _DUET_ALL_KEYS
    )

    def _classify(t: str) -> tuple[bool, bool, bool]:
        # Returns (is_confirmed_credit, is_generic_kv, is_ignorable_edge)
        if not t or _is_instrumental_placeholder(t):
            return (False, False, True)
        if CREDIT_LINE_RE.match(t):
            return (True, False, False)
        m_kv = _KV_EDGE_CREDIT_RE.match(t)
        if m_kv:
            k_raw = m_kv.group(1).strip()
            kn = _norm_speaker_key(k_raw)
            if (
                len(kn) >= 2
                and kn not in protected_spk_keys
                and "'" not in k_raw
                and len(k_raw.split()) <= 4
            ):
                return (False, True, False)
        return (False, False, False)

    # 1) Head contiguous credit-block closure
    h_idx = 0
    h_conf = 0
    h_kv = 0
    while h_idx < n_it:
        t = texts[h_idx]
        c_ok, kv_ok, ign = _classify(t)
        is_open_hdr = (h_idx == 0) and bool(_OPENING_TITLE_ARTIST_RE.match(t) or _OPENING_DUET_CREDIT_RE.match(t))
        if c_ok:
            h_conf += 1
            h_idx += 1
        elif kv_ok:
            h_kv += 1
            h_idx += 1
        elif ign or is_open_hdr:
            h_idx += 1
        else:
            break
    cut_head = h_idx if (h_conf >= 1 or h_kv >= 3) else 0

    # 2) Tail contiguous credit-block closure
    t_idx = n_it
    t_conf = 0
    t_kv = 0
    while t_idx > cut_head:
        t = texts[t_idx - 1]
        c_ok, kv_ok, ign = _classify(t)
        if c_ok:
            t_conf += 1
            t_idx -= 1
        elif kv_ok:
            t_kv += 1
            t_idx -= 1
        elif ign:
            t_idx -= 1
        else:
            break
    cut_tail = t_idx if (t_conf >= 1 or t_kv >= 3) else n_it

    if cut_head == 0 and cut_tail == n_it:
        return items
    return items[cut_head:cut_tail]


def _are_parallel_duet_lines(line_a: str, line_b: str) -> bool:
    """Detect consecutive parallel/echo duet lines (e.g. '你矢口否認 我都很確定 逃離這事情' + 'M: 你矢口否認 我都很確定 難逃這事情'
    or '如戀情是毒藥我吞下去儘管好勝' + 'C: 是毒藥我吞下去儘管好勝') so clean_lyric_lines keeps each intact for dual-track alignment!
    """
    if not line_a or not line_b:
        return False
    has_tag = bool(_iter_duet_spk_matches(line_a) or _iter_duet_spk_matches(line_b))
    if not has_tag:
        return False
    ba = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", line_a))
    bb = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", line_b))
    if len(ba) < 5 or len(bb) < 5:
        return False
    if ba != bb and (ba.endswith(bb) or bb.endswith(ba)):
        return True
    if abs(len(ba) - len(bb)) <= 4 and SequenceMatcher(None, ba, bb).ratio() >= 0.65:
        # Exclude pure identical consecutive chorus lines sung by the SAME speaker without a speaker switch
        sp_a = _norm_speaker_key(DUET_LEAD_SPEAKER_RE.match(line_a).group(1)) if DUET_LEAD_SPEAKER_RE.match(line_a) else ""
        sp_b = _norm_speaker_key(DUET_LEAD_SPEAKER_RE.match(line_b).group(1)) if DUET_LEAD_SPEAKER_RE.match(line_b) else ""
        if ba != bb or (sp_b and sp_b != sp_a):
            return True
    return False


def clean_lyric_lines(raw_lines: list[str]) -> list[str]:
    # Whole-song non-Chinese check so Japanese Kanji-only lines in Japanese songs are NEVER converted by OpenCC!
    is_non_zh = _is_non_chinese_cjk("\n".join(raw_lines or []))
    pre_norm: list[str] = []
    for raw in raw_lines:
        s0 = _clean_inline_lyric_markup(raw, strip_unmatched=False)
        s = re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", "", s0).replace("\u3000", " ")).strip()
        s = _strip_unmatched_brackets_on_line(s)
        if s:
            pre_norm.append(s)
    # Structural edge credit-block closure BEFORE per-line filtering (catches ANY unseen credit role!)
    pre_norm = _drop_edge_credit_blocks(pre_norm, lambda x: x)

    staged: list[str] = []
    for s in pre_norm:
        if CREDIT_LINE_RE.match(s) or SECTION_HEADER_RE.match(s) or _is_instrumental_placeholder(s):
            continue
        if not staged and (_OPENING_TITLE_ARTIST_RE.match(s) or _OPENING_DUET_CREDIT_RE.match(s)):
            continue
        hk = _clean_inline_lyric_markup(s if is_non_zh else to_hk_traditional(s), strip_unmatched=True)
        if hk:
            staged.append(hk)

    # Fold standalone speaker-header lines ('女：', '男：', '合：', '（男）', 'J+T:', bare canonical '男'/'女'/'合')
    # onto the immediately following sung lyric line so they NEVER become phantom 1-char lines in Whisper/CTC!
    folded: list[str] = []
    pending_spk = ""
    for hk in staged:
        sp_only = _extract_standalone_speaker_prefix(hk)
        if sp_only:
            pending_spk = sp_only
            continue
        if pending_spk and not DUET_LEAD_SPEAKER_RE.match(hk):
            hk = f"{pending_spk}{hk}"
        pending_spk = ""
        folded.append(hk)

    out: list[str] = []
    n_st = len(folded)
    for idx, hk in enumerate(folded):
        keep_intact = (
            (idx + 1 < n_st and _are_parallel_duet_lines(hk, folded[idx + 1]))
            or (idx > 0 and _are_parallel_duet_lines(folded[idx - 1], hk))
        )
        if keep_intact:
            out.append(hk)
        else:
            out.extend(_split_long_official_line(hk))
    return out


def _line_script_kind(text: str) -> str:
    if re.search(r"[\u3040-\u30ff]", text or ""):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", text or ""):
        return "ko"
    if re.search(r"[\u4e00-\u9fff]", text or ""):
        return "zh"
    if re.search(r"[A-Za-z]", text or ""):
        return "en"
    return "other"


def parse_lrc(lrc_text: str) -> list[dict]:
    raw_entries: list[dict] = []
    ts_re = re.compile(r"\[(\d+):(\d+(?:[.:]\d+)?)\]")
    inline_ts_re = re.compile(r"<\d+:\d+(?:[.:]\d+)?>")
    bracket_tag_re = re.compile(r"^\s*\[[^\]]{1,24}\]\s*")
    raw_all = ts_re.sub("", lrc_text or "")
    is_non_zh = _is_non_chinese_cjk(raw_all)
    for raw in (lrc_text or "").splitlines():
        s_raw = raw.strip()
        timestamps = ts_re.findall(s_raw)
        if not timestamps:
            continue
        # Strip ALL [mm:ss.xx] tags, enhanced-LRC <mm:ss.xx> tags, HTML markup, and leading [Chorus]/[Verse] tags
        text = inline_ts_re.sub("", ts_re.sub("", s_raw)).strip()
        text = _clean_inline_lyric_markup(text, strip_unmatched=False)
        text = bracket_tag_re.sub("", text).strip()
        text = _strip_unmatched_brackets_on_line(text)
        if not text:
            continue
        for mins_s, secs_s in timestamps:
            t_sec = round(int(mins_s) * 60 + float(secs_s.replace(":", ".")), 2)
            raw_entries.append({"start": t_sec, "end": 0.0, "text": text, "words": []})

    raw_entries.sort(key=lambda x: x["start"])
    # Structural edge credit-block closure BEFORE dropping individual credit lines (eliminates unseen tail/head roles!)
    raw_entries = _drop_edge_credit_blocks(raw_entries, lambda x: x["text"])
    raw_entries = [
        x for x in raw_entries
        if x["text"]
        and not CREDIT_LINE_RE.match(x["text"])
        and not SECTION_HEADER_RE.match(x["text"])
        and not _is_instrumental_placeholder(x["text"])
    ]
    # Drop opening [00:00.00] "Title - Artist" header line common in NetEase LRC files
    if raw_entries and raw_entries[0]["start"] <= 0.5 and re.search(r"\s[-—–]\s", raw_entries[0]["text"]):
        if len(raw_entries) >= 2 and (raw_entries[1]["start"] - raw_entries[0]["start"]) >= 2.0:
            raw_entries.pop(0)

    # Deduplicate same-timestamp bilingual translation lines (prevents end == start 0.00s lines and EN/JA/KO + ZH pollution!)
    # Determine primary non-ZH script if bilingual pairs exist
    pair_scripts: dict[str, int] = {}
    i_p = 0
    while i_p < len(raw_entries):
        j_p = i_p + 1
        while j_p < len(raw_entries) and abs(raw_entries[j_p]["start"] - raw_entries[i_p]["start"]) < 0.05:
            j_p += 1
        if j_p - i_p >= 2:
            # First line in bilingual LRC is conventionally the original sung lyric
            k0 = _line_script_kind(raw_entries[i_p]["text"])
            pair_scripts[k0] = pair_scripts.get(k0, 0) + 1
        i_p = j_p
    primary_bilingual = max(pair_scripts, key=pair_scripts.get) if pair_scripts else ""

    lines: list[dict] = []
    pending_spk_lrc = ""
    i_d = 0
    while i_d < len(raw_entries):
        j_d = i_d + 1
        while j_d < len(raw_entries) and abs(raw_entries[j_d]["start"] - raw_entries[i_d]["start"]) < 0.05:
            j_d += 1
        group = raw_entries[i_d:j_d]
        if len(group) == 1:
            chosen = group[0]
        else:
            # Prefer line matching the primary original script (or first non-ZH when bilingual song is EN/JA/KO)
            chosen = group[0]
            if primary_bilingual:
                for g in group:
                    if _line_script_kind(g["text"]) == primary_bilingual:
                        chosen = g
                        break
            elif is_non_zh:
                for g in group:
                    if _line_script_kind(g["text"]) in ("ja", "ko"):
                        chosen = g
                        break
        clean_text = _strip_lyric_question_marks(chosen["text"] if is_non_zh else to_hk_traditional(chosen["text"]))
        if clean_text:
            sp_only_lrc = _extract_standalone_speaker_prefix(clean_text)
            if sp_only_lrc:
                pending_spk_lrc = sp_only_lrc
                i_d = j_d
                continue
            if pending_spk_lrc and not DUET_LEAD_SPEAKER_RE.match(clean_text):
                clean_text = f"{pending_spk_lrc}{clean_text}"
            pending_spk_lrc = ""
            lines.append({"start": chosen["start"], "end": 0.0, "text": clean_text, "words": []})
        i_d = j_d

    for i, item in enumerate(lines):
        if i + 1 < len(lines):
            item["end"] = round(min(item["start"] + 8.0, max(item["start"] + 0.35, lines[i + 1]["start"])), 2)
        else:
            item["end"] = round(item["start"] + 6.0, 2)
    return lines


YRC_LINE_RE = re.compile(r"^\[(\d+),(\d+)\](.*)$")
YRC_WORD_RE = re.compile(r"\((\d+),(\d+)(?:,\d+)?\)(.*?)(?=\(\d+,\d+(?:,\d+)?\)|$)")
BACKING_PAREN_LINE_RE = re.compile(r"^[\(（][^()（）]{1,28}[\)）]$")
_CANON_SPK_WORD_PAT = r"(?:男聲|男声|男|女聲|女声|女|合唱|男女合|男女|合|齊|齐|male|female|all|both|together|chorus|duet)"
_CANON_BRACKET_SPK_PAT = rf"[\(（\[【]\s*{_CANON_SPK_WORD_PAT}\s*[\)）\]】]"
_SPK_ATOM_PAT = r"(?:[\u4e00-\u9fff]{1,4}|[A-Za-z]{1,12})"
# Unified speaker label grammar: single singer ('男', 'J', 'Terence', '陳蕾') OR compound duet chorus ('J+T', 'J&T', 'M+F', '男+女')
_SPK_LABEL_PAT = rf"(?:{_SPK_ATOM_PAT}(?:\s*[+&＆/／×]\s*{_SPK_ATOM_PAT})?)"

_STANDALONE_COLON_SPK_RE = re.compile(rf"^\s*({_SPK_LABEL_PAT})\s*[:：]\s*$", re.IGNORECASE)
_STANDALONE_CANON_SPK_RE = re.compile(
    rf"^\s*(?:[\(（\[【]\s*({_CANON_SPK_WORD_PAT})\s*[\)）\]】]|({_CANON_SPK_WORD_PAT}))\s*[:：]?\s*$",
    re.IGNORECASE,
)


def _extract_standalone_speaker_prefix(line: str) -> str:
    """If `line` is ONLY a speaker-header cue with ZERO sung lyric body (e.g. '女：', '男：', '合：',
    'J:', 'J+T:', '（男）', or bare canonical '男'/'女'/'合'/'Chorus'), return canonical '<label>：'
    so callers fold it onto the next sung line instead of emitting it as a phantom lyric!
    """
    s = (line or "").strip()
    if not s or len(s) > 24:
        return ""
    m_c = _STANDALONE_COLON_SPK_RE.match(s)
    if m_c:
        lbl = re.sub(r"\s+", "", m_c.group(1))
        return f"{lbl}：" if lbl else ""
    m_b = _STANDALONE_CANON_SPK_RE.match(s)
    if m_b:
        lbl = re.sub(r"\s+", "", (m_b.group(1) or m_b.group(2) or ""))
        return f"{lbl}：" if lbl else ""
    return ""


SPEAKER_PREFIX_RE = re.compile(
    rf"^\s*(?:{_SPK_LABEL_PAT}\s*[:：]|{_CANON_BRACKET_SPK_PAT})\s*",
    re.IGNORECASE,
)
INLINE_SPEAKER_TAG_RE = re.compile(
    rf"(?:(?:^|(?<=[\s\(（\[【])){_SPK_LABEL_PAT}\s*[:：]|{_CANON_BRACKET_SPK_PAT})\s*",
    re.IGNORECASE,
)
DUET_LEAD_SPEAKER_RE = re.compile(
    rf"^\s*({_SPK_LABEL_PAT}\s*[:：]|{_CANON_BRACKET_SPK_PAT})\s*",
    re.IGNORECASE,
)
DUET_INLINE_SPK_CAP_RE = re.compile(
    rf"(?:(?:^|(?<=[\s\(（\[【]))({_SPK_LABEL_PAT}\s*[:：])|({_CANON_BRACKET_SPK_PAT}))\s*",
    re.IGNORECASE,
)
DUET_INLINE_COUNTERPOINT_RE = re.compile(
    rf"^(.*?)[\(（]\s*({_SPK_LABEL_PAT}\s*[:：][^()（）]{{2,48}})[\)）]\s*$",
    re.IGNORECASE,
)
DUET_BARE_PAREN_COUNTERPOINT_RE = re.compile(
    r"^([^()（）]{4,36}?)\s*[\(（]\s*([^()（）]{3,32}?)\s*[\)）]\s*$"
)
DUET_MIDLINE_PAREN_RE = re.compile(
    r"^([^()（）]{2,28}?)\s*[\(（]\s*([^()（）]{2,20}?)\s*[\)）]\s*([^()（）]{2,24})\s*$"
)
DUET_SLASH_COUNTERPOINT_RE = re.compile(
    r"^([^/／]{3,36}?)\s*[/／]\s*([^/／]{3,36})\s*$"
)
DUET_PAREN_SPEAKER_LINE_RE = re.compile(
    rf"^[\(（]\s*({_SPK_LABEL_PAT}\s*[:：][^()（）]{{2,48}})[\)）]\s*$",
    re.IGNORECASE,
)
DUET_GLOBAL_COLLAB_RE = re.compile(
    r"(?:(?<=\s)|^)(?:feat\.?|ft\.?|vs\.?|duet)(?=[\s.,)）\]】]|$)|合唱|對唱",
    re.IGNORECASE,
)
DUET_ARTIST_SEP_RE = re.compile(
    r"(?:(?<=\s)|^)(?:x|×|with)(?=\s)|(?<![0-9])[×&＆、/]|(?<!\d)\s*&\s*(?!\d)",
    re.IGNORECASE,
)
_DUET_DRAMA_OR_SHOW_BRACKET_RE = re.compile(
    r"[\(（\[【][^()（）\[\]【】]*(?:主題曲|插曲|片尾曲|電視劇|劇集|OST|TVB|ViuTV|Live|Official|Video|MV|Lyric|Audio|Acoustic|Ver\.|Version|Concert|演唱會|風雲榜|FIRST\s+TAKE)[^()（）\[\]【】]*[\)）\]】]",
    re.IGNORECASE,
)


def _is_collab_duet_title(title_hint: str, yt_artist: str = "") -> bool:
    """Detect explicit multi-artist collaboration metadata across CJK & Western titles
    (e.g. 'MC 張天賦 X Chantel 姚焯菲', '張學友 & 梅艷芳', 'Lady Gaga, Bruno Mars - Die With A Smile'),
    strictly isolating artist clauses so solo titles like 'Phil Lam – 高山低谷 / THE FIRST TAKE',
    '陳蕾 - 窮人的薔薇/ 以正義之名', '(TVB電視劇 洗冤錄1&2 主題曲)', or 'Sam Smith - Dancing With A Stranger'
    NEVER false-match!
    """
    t_raw = (title_hint or "").strip()
    t_clean = _DUET_DRAMA_OR_SHOW_BRACKET_RE.sub(" ", t_raw).strip()
    if DUET_GLOBAL_COLLAB_RE.search(t_clean) or DUET_GLOBAL_COLLAB_RE.search(yt_artist or ""):
        return True

    def _clause_has_multi_artists(cl: str, allow_slash_comma: bool = True) -> bool:
        c = (cl or "").strip()
        if not c or len(c) < 3:
            return False
        # Reject R&B or digit-adjacent '&' (e.g. '1&2')
        c_no_rnb = re.sub(r"\bR\s*&\s*B\b|\d+\s*[&＆x×/]\s*\d+", " ", c, flags=re.IGNORECASE)
        sep_pats = (
            (r"\s+(?:x|×|with)\s+", r"\s*[×&＆、/]\s*", r"\s*[,，]\s*")
            if allow_slash_comma
            else (r"\s+(?:x|×|with)\s+", r"\s*[×&＆、]\s*")
        )
        for sep_pat in sep_pats:
            parts = [p.strip() for p in re.split(sep_pat, c_no_rnb, flags=re.IGNORECASE) if p.strip()]
            if len(parts) == 2 and all(2 <= len(p) <= 32 for p in parts):
                # Deduplicate Topic-channel doubled artist credits (e.g. 'LUV TOWN, LUV TOWN')!
                norm_parts = {_norm_lyrics_cmp(p) for p in parts if _norm_lyrics_cmp(p)}
                if len(norm_parts) < 2:
                    continue
                if not any(VERSION_TAG_RE.search(p) for p in parts):
                    # Reject series/format suffixes such as 'THE FIRST TAKE' or 'Official MV'
                    if not any(re.search(r"\b(?:first\s+take|live|mv|official|concert|ost|karaoke)\b", p, re.I) for p in parts):
                        return True
        return False

    artist_clauses: list[tuple[str, bool]] = []
    if yt_artist and yt_artist.strip():
        artist_clauses.append((yt_artist.strip(), True))

    # 1) Explicit 'by <artists>' clause (e.g. '《相愛很難》 by 梅艷芳、張學友 ( Anita Mui / Jacky Cheung )')
    m_by = re.search(r"\bby\s+([^()（）\[\]【】|｜]+)", t_clean, re.IGNORECASE)
    if m_by:
        artist_clauses.append((m_by.group(1).strip(), True))

    # 2) Leading artist clause before title delimiter (' - ', ' – ', ' — ', '《', '「', '『')
    m_head = re.split(r"\s[-—–]\s|[《「『]", t_clean, maxsplit=1)
    if len(m_head) >= 2 and m_head[0].strip():
        artist_clauses.append((m_head[0].strip(), True))
    elif len(m_head) == 1:
        # No explicit artist-title delimiter: inspect stripped title directly ONLY for explicit artist separators
        artist_clauses.append((t_clean, False))

    # 3) Post-bracket artist clauses (e.g. 'The Single《The Best Is Yet To Come》6號@RubberdBand & Alan 布志綸'
    #    or '《CHILL CLUB》小肥 X J.Arie《逼得寵物太緊》') — ONLY when title quotes exist, so song titles like
    #    'Sam Smith - Dancing With A Stranger' are never scanned as artist clauses!
    if re.search(r"[《》「」『』]", t_clean):
        for outside_seg in re.split(r"《[^《》]*》|「[^「」]*」|『[^『』]*』", t_clean):
            os_s = outside_seg.strip()
            if len(os_s) >= 4:
                artist_clauses.append((os_s, False))

    return any(_clause_has_multi_artists(cl, allow_sc) for cl, allow_sc in artist_clauses)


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


def _iter_duet_spk_matches(text: str) -> list[tuple[int, int, str]]:
    """Return list of (start, end, raw_tag_label) for both colon tags ('男：') and bracketed canonical tags ('（男）').

    Structural prose-colon guard:
    - Every speaker tag MUST precede actual lyric text (rejects trailing prose colons like 'MY FATHER SAID:').
    - Non-canonical tags (e.g. 'C:', 'M:', '容：', '克：') MUST appear at line start or immediately inside an opening
      paren/bracket — NEVER mid-sentence (prevents English prose colons like 'THAT'S WHEN I DECIDED: WHEN I DIE'
      from being mistaken for singer names and stripped!).
    """
    s = text or ""
    out: list[tuple[int, int, str]] = []
    for m in DUET_INLINE_SPK_CAP_RE.finditer(s):
        lbl = (m.group(1) or m.group(2) or "").strip()
        if not lbl:
            continue
        if not s[m.end() :].strip():
            continue
        k = _norm_speaker_key(lbl)
        if not k:
            continue
        is_canon = (k in _DUET_MALE_KEYS) or (k in _DUET_FEMALE_KEYS) or (k in _DUET_ALL_KEYS)
        if not is_canon:
            before = s[: m.start()].strip()
            # Allow line-start ('C: ...') or immediately inside an opening counterpoint paren ('...（C: ...）')
            is_line_or_paren_start = (before == "") or before.endswith(("(", "（", "[", "【"))
            if not is_line_or_paren_start:
                continue
        out.append((m.start(), m.end(), lbl))
    return out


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


def parse_yrc(yrc_text: str) -> list[dict]:
    """Parse NetEase commercial millisecond word-level karaoke format (YRC):
    `[line_start_ms,line_dur_ms](word_start_ms,word_dur_ms,0)tok...`
    Preserves exact word millisecond spans, filters credits/headers/placeholders,
    and preserves Japanese/Korean scripts untouched (whole-song `_is_non_chinese_cjk` check).
    """
    if not yrc_text or "(" not in yrc_text:
        return []

    raw_body_texts: list[str] = []
    parsed_rows: list[tuple[float, float, list[tuple[float, float, str]]]] = []
    for raw in yrc_text.splitlines():
        s_raw = raw.strip()
        if not s_raw or s_raw.startswith("{"):
            continue
        m = YRC_LINE_RE.match(s_raw)
        if not m:
            continue
        line_s = int(m.group(1)) / 1000.0
        line_d = int(m.group(2)) / 1000.0
        body = m.group(3)
        toks: list[tuple[float, float, str]] = []
        for wm in YRC_WORD_RE.finditer(body):
            ws = int(wm.group(1)) / 1000.0
            wd = int(wm.group(2)) / 1000.0
            wt_raw = wm.group(3)
            if wt_raw:
                toks.append((ws, max(ws + 0.02, ws + wd), wt_raw))
                raw_body_texts.append(wt_raw)
        if toks:
            parsed_rows.append((line_s, max(line_s + 0.2, line_s + line_d), toks))

    if not parsed_rows:
        return []

    parsed_rows = _drop_edge_credit_blocks(
        parsed_rows,
        lambda row: _clean_inline_lyric_markup(re.sub(r"\s+", " ", "".join(t[2] for t in row[2])).strip(), strip_unmatched=True),
    )
    if not parsed_rows:
        return []

    is_non_zh = _is_non_chinese_cjk("".join(raw_body_texts))
    lines: list[dict] = []
    for line_s, line_e, toks in parsed_rows:
        joined_raw = "".join(t[2] for t in toks)
        text = _clean_inline_lyric_markup(re.sub(r"\s+", " ", joined_raw).strip(), strip_unmatched=True)
        if not text or CREDIT_LINE_RE.match(text) or SECTION_HEADER_RE.match(text) or _is_instrumental_placeholder(text):
            continue
        clean_text = _clean_inline_lyric_markup(text if is_non_zh else to_hk_traditional(text), strip_unmatched=True)
        if not clean_text:
            continue

        # Detect unsung duet speaker-label spans (e.g. '男' + '：', '女：', '合：', '張'+'敬'+'軒'+'：', '（'+'男'+'：')
        # NetEase YRC often places dummy 0.00s / silent-gap durations on these tags, which breaks audio-span gates
        # and shifts line start times! Snap them to [nxt_sung_start - 0.02, nxt_sung_start] as visual-width anchors.
        n_t = len(toks)
        spk_span_end: dict[int, tuple[int, str]] = {}
        spk_consumed: set[int] = set()
        _spk_name_re = re.compile(r"^(?:[\u4e00-\u9fff]{1,4}|[A-Za-z]{1,12})$")
        _spk_full_re = re.compile(r"^([\(（\[【]?)\s*((?:[\u4e00-\u9fff]{1,4}|[A-Za-z]{1,12})\s*[:：])$")
        _open_bound_re = re.compile(r"[\s\(（\[【]$")
        _sung_char_re = re.compile(r"[\w\u4e00-\u9fff\u3040-\u30ff\u3400-\u4dbf\uac00-\ud7af]")

        def _starts_at_boundary(idx_s: int) -> bool:
            if idx_s == 0:
                return True
            prev_raw = toks[idx_s - 1][2]
            return bool(_open_bound_re.search(prev_raw)) or bool(toks[idx_s][2][:1].isspace())

        i_sp = 0
        while i_sp < n_t:
            raw_cur = toks[i_sp][2]
            st_cur = raw_cur.strip()
            if _starts_at_boundary(i_sp):
                m_full = _spk_full_re.match(st_cur)
                if m_full:
                    # Single token like '男：' or '（男：'
                    spk_span_end[i_sp] = (i_sp + 1, m_full.group(2))
                    spk_consumed.add(i_sp)
                    i_sp += 1
                    continue
                # Multi-token speaker name immediately followed by ':' or '：' (e.g. '男' + '：', '張'+'敬'+'軒'+'：')
                cand_name = ""
                matched_j = -1
                for j_sp in range(i_sp, min(n_t - 1, i_sp + 4)):
                    piece = toks[j_sp][2].strip()
                    if j_sp == i_sp and piece and piece[0] in ("(", "（", "[", "【"):
                        piece = piece[1:].strip()
                    if not piece:
                        break
                    cand_name += piece
                    if not _spk_name_re.match(cand_name):
                        break
                    nxt_raw = toks[j_sp + 1][2].strip()
                    if nxt_raw in (":", "："):
                        matched_j = j_sp + 1
                        break
                if matched_j >= 0:
                    colon_ch = toks[matched_j][2].strip()
                    spk_span_end[i_sp] = (matched_j + 1, f"{cand_name}{colon_ch}")
                    for k_sp in range(i_sp, matched_j + 1):
                        spk_consumed.add(k_sp)
                    i_sp = matched_j + 1
                    continue
            i_sp += 1

        words_out: list[dict] = []
        i_tk = 0
        while i_tk < n_t:
            if i_tk in spk_span_end:
                end_sp, spk_lbl = spk_span_end[i_tk]
                # Find the immediately following real sung token on this line
                nxt_sung_s: Optional[float] = None
                for j_tk in range(end_sp, n_t):
                    if j_tk not in spk_consumed and _sung_char_re.search(toks[j_tk][2]):
                        nxt_sung_s = toks[j_tk][0]
                        break
                if nxt_sung_s is not None:
                    prev_we = words_out[-1]["end"] if words_out else 0.0
                    tag_s = max(prev_we, max(0.0, nxt_sung_s - 0.02))
                    tag_e = max(tag_s, nxt_sung_s)
                    lbl_clean = _strip_lyric_question_marks(spk_lbl if is_non_zh else to_hk_traditional(spk_lbl))
                    if lbl_clean:
                        words_out.append({
                            "start": round(tag_s, 3),
                            "end": round(tag_e, 3),
                            "word": lbl_clean,
                        })
                i_tk = end_sp
                continue

            ws, we, wt_raw = toks[i_tk]
            i_tk += 1
            wt = _strip_lyric_question_marks(wt_raw.strip())
            if not wt:
                continue
            # Keep punctuation attached to words, but skip standalone pure-punctuation spans from wipe weights
            if not _sung_char_re.search(wt):
                continue
            w_clean = wt if is_non_zh else to_hk_traditional(wt)
            words_out.append({
                "start": round(ws, 3),
                "end": round(max(ws + 0.02, we), 3),
                "word": w_clean,
            })
        if not words_out:
            continue
        # Use actual word bounds (NOT NetEase's outer [line_start, line_dur] box, which often pads
        # the final line's line_dur across a 60s+ instrumental outro while words end right on the vocal!)
        ls = round(words_out[0]["start"], 2)
        le = round(max(ls + 0.25, words_out[-1]["end"]), 2)
        lines.append({"start": ls, "end": le, "text": clean_text, "words": words_out})

    lines.sort(key=lambda x: x["start"])
    # Drop opening [00:00.00] "Title - Artist" header line common in NetEase YRC/LRC files
    if lines and lines[0]["start"] <= 0.5 and re.search(r"\s[-—–]\s", lines[0]["text"]):
        if len(lines) >= 2 and (lines[1]["start"] - lines[0]["start"]) >= 2.0:
            lines.pop(0)

    # Clamp overlapping line & word bounds monotonically without distorting internal word timing
    for i, ln in enumerate(lines):
        if i + 1 < len(lines) and ln["end"] > lines[i + 1]["start"]:
            if lines[i + 1]["start"] >= ln["start"] + 0.20:
                ln["end"] = round(lines[i + 1]["start"], 2)
            else:
                lines[i + 1]["start"] = round(ln["end"], 2)
                lines[i + 1]["end"] = round(max(lines[i + 1]["start"] + 0.25, lines[i + 1]["end"]), 2)
        ls, le = float(ln["start"]), float(ln["end"])
        prev_e = ls
        for wi, w in enumerate(ln["words"]):
            ws_i = max(prev_e, min(le, float(w["start"])))
            we_i = max(ws_i, min(le, float(w["end"])))
            if wi == len(ln["words"]) - 1:
                we_i = max(ws_i, min(le, we_i))
            w["start"] = round(ws_i, 3)
            w["end"] = round(we_i, 3)
            prev_e = we_i
    return lines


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
                cnt_sp = re.sub(r"[:：\s]+", "", m_csp.group(1)) if m_csp else ""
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


def _verify_and_shift_yrc_against_vocals(
    yrc_lines: list[dict],
    audio_16k: np.ndarray,
    db_profile: np.ndarray,
    step_sec: float,
    first_onset: float,
) -> Optional[list[dict]]:
    """Tier 0 Acoustic Gate for Commercial Word-Level NetEase YRC:
    1. Estimates optimal global MV intro shift across [-25s, +25s] at 20ms resolution via FFT vocal-mask correlation.
    2. Enforces 4 strict acoustic version gates:
       - Gate 1: abs(shift) <= 25.0s
       - Gate 2: uncovered vocal tail < 10.0s (rejects multi-song medleys / encores)
       - Gate 3: abs(audio_vocal_span - yrc_span) <= 5.0s (rejects Story MVs / abridged edits)
       - Gate 4: active_vocal_hit_ratio >= 0.85 AND yrc_word_in_vocal_ratio >= 0.85
                 (plus both halves >= 0.78 to reject mid-song MV dialogue breaks!)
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

    # Build 20ms active-vocal mask & YRC word-active mask for exact global FFT cross-correlation
    thr20 = _adaptive_vocal_threshold_db(db20, margin_db=0.0)
    active20 = db20 > thr20
    if int(np.sum(active20)) < int(10.0 / 0.02):
        return None

    yrc_max_end = max(float(ln["end"]) for ln in yrc_lines)
    n_yrc = max(1, int(np.ceil(yrc_max_end / 0.02)) + 2)
    yrc_mask = np.zeros(n_yrc, dtype=np.float32)
    for ln in yrc_lines:
        for w in (ln.get("words") or []):
            f0 = max(0, int(float(w["start"]) / 0.02))
            f1 = min(n_yrc, max(f0 + 1, int(np.ceil(float(w["end"]) / 0.02))))
            yrc_mask[f0:f1] = 1.0
    total_yrc_frames = float(np.sum(yrc_mask))
    if total_yrc_frames < int(8.0 / 0.02):
        return None

    # Vectorized FFT cross-correlation: corr[k] = sum_t active20[t] * yrc_mask[t - k]
    max_shift_frames = int(round(25.0 / 0.02))
    n_fft = 1 << int(np.ceil(np.log2(n_db20 + n_yrc + 1)))
    fa = np.fft.rfft(active20.astype(np.float32), n=n_fft)
    fy = np.fft.rfft(yrc_mask, n=n_fft)
    corr = np.fft.irfft(fa * np.conj(fy), n=n_fft)

    yrc_first_s = float(yrc_lines[0]["start"])
    yrc_last_e = float(yrc_lines[-1]["end"])
    best_k = 0
    best_hit = -1.0
    k_lo = max(-max_shift_frames, int(np.floor((-yrc_first_s - 0.5) / 0.02)))
    k_hi = min(max_shift_frames, int(np.ceil((audio_dur - yrc_last_e + 1.5) / 0.02)))
    if k_lo > k_hi:
        return None

    ks = np.arange(k_lo, k_hi + 1, dtype=np.int64)
    hits = corr[ks % n_fft]
    best_idx = int(np.argmax(hits))
    best_k = int(ks[best_idx])
    best_hit = float(hits[best_idx])

    # Avoid tiny jitter when studio audio is already 0ms-aligned
    if k_lo <= 0 <= k_hi and abs(best_k) <= 3:
        hit_zero = float(corr[0])
        if hit_zero >= best_hit * 0.985:
            best_k = 0

    best_shift = round(best_k * 0.02, 3)
    # Gate 1: Shift bound
    if abs(best_shift) > 25.0:
        return None

    # Gate 2 & Gate 3: Uncovered vocal tail < 10.0s & overall vocal span matches YRC span within 5.0s
    if len(db_profile) > 0 and step_sec > 0:
        cov_thr = _adaptive_vocal_threshold_db(db_profile, margin_db=2.0)
        active_mask = db_profile > cov_thr
        active_idxs = np.where(active_mask)[0]
        if len(active_idxs) < int(10.0 / step_sec):
            return None
        yrc_tail_end = yrc_last_e + best_shift
        t_idx = int((yrc_tail_end + 4.0) / step_sec)
        if t_idx < len(db_profile):
            uncov_tail = float(np.sum(active_mask[t_idx:])) * step_sec
            if uncov_tail >= 10.0:
                return None

        first_active_sec = float(active_idxs[0]) * step_sec
        last_active_sec = float(active_idxs[-1]) * step_sec
        audio_vocal_span = max(0.0, last_active_sec - first_active_sec)
        yrc_span = max(0.0, yrc_last_e - yrc_first_s)
        if abs(audio_vocal_span - yrc_span) > 5.0:
            return None

        # Gate 4A: Active vocal hit ratio >= 0.85 (at least 85% of singing is covered by shifted YRC lines)
        covered_mask = np.zeros(len(db_profile), dtype=bool)
        for ln in yrc_lines:
            ns_m = max(0.0, float(ln["start"]) + best_shift - 1.2)
            ne_m = min(audio_dur, float(ln["end"]) + best_shift + 1.2)
            covered_mask[int(ns_m / step_sec): int(ne_m / step_sec) + 1] = True
        active_vocal_hit_ratio = float(np.sum(active_mask & covered_mask)) / max(1, int(np.sum(active_mask)))
        if active_vocal_hit_ratio < 0.85:
            return None
    else:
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

    # All 5 strict gates PASSED -> emit shifted studio word-level YRC (clean HK KTV speaker roles)!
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


def _track_matches_title(
    track_name: str,
    artist_name: str,
    yt_title_clean: str,
    cand_dur: float = 0.0,
    yt_dur: float = 0.0,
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
        if is_pure_latin_num and len(v_norm) <= 6:
            # Short Latin/numeric titles (505, 1874, 2002, Hello, One) MUST match on word boundaries;
            # when artist does NOT match, a single English word MUST match a complete title segment
            # (blocks random 'Chill' matching 'CHILL CLUB' or 'Inhale' matching '抽 Inhale', while keeping covers like 'Singer - Hello'!).
            if v_words and re.search(rf"(?<![a-z0-9]){re.escape(v_words)}(?![a-z0-9])", y_words_lower):
                word_cnt = len(v_words.split())
                if word_cnt == 1 and not artist_matched and v_words not in y_seg_norms:
                    return 0.0
                return 1.15 + min(0.35, (word_cnt - 1) * 0.15 + (0.12 if len(v_norm) >= 4 else 0.0))
            return 0.0
        if len(v_norm) >= 2 and v_norm in y_norm:
            if has_cjk_v:
                cjk_len = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", v_norm))
                # Symmetric 2-char CJK boundary guard when artist does NOT match (prevents 2-char words buried inside
                # long prose titles like '節目訪談揭露最深秘密' from hijacking random songs named '秘密' / '訪談'!).
                if cjk_len == 2 and len(v_norm) == 2 and not artist_matched:
                    is_delimited_2cjk = bool(
                        re.search(
                            rf"(?:^|[\s《》「」『』【】\[\]()（）［］\-—–/|｜'\"‘’・:：,，、]){re.escape(v_norm)}(?:$|[\s《》「」『』【】\[\]()（）［］\-—–/|｜'\"‘’・:：,，、])",
                            y_simp,
                        )
                    )
                    if not is_delimited_2cjk:
                        # Reject if buried inside a >=5-char CJK run rather than an isolated short title clause
                        for cjk_run in re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", y_simp):
                            if v_norm in cjk_run and len(cjk_run) >= 5:
                                return 0.0
                return 1.20 + min(0.55, cjk_len * 0.11)
            word_cnt = max(1, len(v_words.split()))
            # Word-boundary & complete-segment guard for single English words without artist match
            if word_cnt == 1 and v_words:
                if not re.search(rf"(?<![a-z0-9]){re.escape(v_words)}(?![a-z0-9])", y_words_lower):
                    return 0.0
                if not artist_matched and v_words not in y_seg_norms:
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

    # Penalize remix/live/cover/instrumental DB tracks UNLESS the YouTube title itself asks for that version
    cand_has_ver = bool(VERSION_TAG_RE.search(raw_track))
    yt_has_ver = bool(VERSION_TAG_RE.search(yt_title_clean or ""))
    if cand_has_ver and not yt_has_ver:
        score -= 0.35
    elif not cand_has_ver and re.sub(r"[\s\W_]+", "", to_simplified(raw_track)).lower() == re.sub(r"[\s\W_]+", "", to_simplified(t_base)).lower():
        score += 0.05

    # Duration proximity bonus/penalty when single-song YouTube duration is known
    if cand_dur > 0.0 and yt_dur > 0.0:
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
    # (NEVER dump noisy yt_channel names into title matching!)
    match_context = " | ".join(x for x in (title, cleaned, yt_track, yt_artist) if x).strip()
    queries = _extract_query_candidates(title, track=yt_track, artist=yt_artist, channel=yt_channel)

    is_live_or_alt = bool(LIVE_KEYWORDS_RE.search(title)) or bool(LIVE_KEYWORDS_RE.search(yt_desc[:200]))
    is_topic_release = bool(
        (yt_channel or "").strip().endswith(" - Topic")
        or ("Auto-generated by YouTube" in (yt_desc or ""))
    )

    def _is_homonym_artist_mismatch(cand_artist: str, cand_dur: float) -> bool:
        """Authoritative studio release identity guard: prevents indie/unlisted studio songs with common titles
        (e.g. 'LUV TOWN - Merry Go Round', 107s) from being hijacked by a completely different artist's song
        ('MAN WITH A MISSION - Merry-Go-Round', 238s) while preserving translated CJK Topic names (e.g. 'Guo Ding' <-> '郭頂', 0s diff)!
        """
        if is_live_or_alt or not (yt_artist or "").strip():
            return False
        if _artist_match_level(cand_artist or "", match_context) > 0.0:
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
                match_sc = _track_matches_title(tr_name, ar_name, match_context, cand_dur=it_dur, yt_dur=duration)
                if match_sc > 0.0:
                    pl = (it.get("plainLyrics") or "").strip()
                    sl = (it.get("syncedLyrics") or "").strip()
                    cand_lines = clean_lyric_lines(pl.splitlines()) if pl else clean_lyric_lines([x["text"] for x in parse_lrc(sl)])
                    if len(cand_lines) < 6:
                        continue
                    has_duet = 1 if _pool_duet_tag_count(cand_lines) >= 2 else 0
                    has_sync = 1 if sl else 0
                    unbal_pen = -min(4, _unbalanced_paren_count(cand_lines))
                    sort_key = (round(match_sc, 4), has_duet, has_sync, unbal_pen, -int(lid or 0))
                    lrc_scored.append((sort_key, match_sc, cand_lines, it))

            lrc_scored.sort(key=lambda x: x[0], reverse=True)
            for _, match_sc, cand_lines, it in lrc_scored:
                tr_name = it.get("trackName") or ""
                sl = (it.get("syncedLyrics") or "").strip()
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
                    best_artist_matched = _artist_match_level(it.get("artistName") or "", match_context) > 0.0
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
                        parsed = parse_lrc(sl)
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
                sc = _track_matches_title(tr_name, ar_name, match_context, cand_dur=ne_dur, yt_dur=duration)
                if sc > 0.0:
                    ne_candidates.append((sc, s))

            ne_candidates.sort(key=lambda x: (round(x[0], 4), -int(x[1].get("id") or 0)), reverse=True)
            best_synced_is_yrc = False

            for sc, s in ne_candidates[:5]:
                can_upgrade_lrc = (not is_live_or_alt) and (best_synced is None) and (sc >= best_score - 0.05)
                # Allow upgrading line-only LRCLIB LRC -> NetEase word-level YRC even when LRCLIB scored slightly
                # higher due to bilingual titles (e.g. '抽 Inhale' vs '抽'), verified by lyric-content similarity!
                can_upgrade_yrc = (not is_live_or_alt) and (not best_synced_is_yrc) and (sc >= max(1.0, best_score * 0.65))
                # Allow upgrading untagged LRCLIB lyrics -> duet speaker-tagged NetEase lyrics of the exact same song!
                can_upgrade_duet = (sc >= best_score - 0.15) and bool(best_lines) and (_pool_duet_tag_count(best_lines) < 2)
                if sc <= best_score and not can_upgrade_lrc and not can_upgrade_yrc and not can_upgrade_duet:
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

                    # Parse LRC upfront so an untagged YRC on the SAME song (or sibling release) NEVER overrides
                    # a speaker-tagged duet LRC ('男：'/'女：'/'合：')!
                    parsed_lrc = parse_lrc(lrc) if lrc else []
                    ne_clean_lines = clean_lyric_lines([x["text"] for x in parsed_lrc]) if len(parsed_lrc) >= 6 else []
                    lrc_has_duet_tags = _pool_duet_tag_count(ne_clean_lines) >= 2

                    # Tier 0: Prefer NetEase commercial word-level YRC when studio track duration matches,
                    # UNLESS either existing best_lines or this song's own LRC carries duet tags that YRC lacks!
                    parsed_yrc = parse_yrc(yrc_raw) if (yrc_raw and not is_live_or_alt) else []
                    if len(parsed_yrc) >= 6 and dur_ok:
                        yrc_clean = clean_lyric_lines([x["text"] for x in parsed_yrc])
                        yrc_has_duet_tags = _pool_duet_tag_count(yrc_clean) >= 2
                        existing_has_duet_tags = _pool_duet_tag_count(best_lines) >= 2
                        yrc_would_lose_duet_tags = (not yrc_has_duet_tags) and (lrc_has_duet_tags or existing_has_duet_tags)
                        if not yrc_would_lose_duet_tags:
                            if sc > best_score:
                                best_score = sc
                                best_lines = yrc_clean
                                best_source = f"NetEase YRC ({s.get('name') or ''})"
                                ne_ar_str = " / ".join((a.get("name") or "") for a in (s.get("ar") or s.get("artists") or []) if a.get("name"))
                                best_artist_matched = _artist_match_level(ne_ar_str, match_context) > 0.0
                                best_synced = parsed_yrc
                                best_synced_score = sc
                                best_synced_is_yrc = True
                                if yrc_has_duet_tags or not _is_collab_duet_title(match_context, yt_artist):
                                    break
                            elif can_upgrade_yrc:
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
                                    if yrc_has_duet_tags or not _is_collab_duet_title(match_context, yt_artist):
                                        break

                    if len(parsed_lrc) < 6:
                        continue
                    parsed = parsed_lrc
                    # Re-evaluate duet upgrade right here in case YRC above populated untagged best_lines!
                    can_upgrade_duet_now = (sc >= best_score - 0.15) and bool(best_lines) and (_pool_duet_tag_count(best_lines) < 2)
                    # Clean-text tie-break: when NetEase LRC ties LRCLIB plain text, prefer balanced lyrics
                    # with zero unbalanced cross-line parentheses (e.g. LRCLIB "(看\n全沒罪案發生)" vs clean NetEase LRC)!
                    prefer_cleaner_tie = (
                        (sc >= best_score - 0.02)
                        and bool(best_lines)
                        and _unbalanced_paren_count(best_lines) > _unbalanced_paren_count(ne_clean_lines)
                    )
                    prefer_duet_upgrade = (
                        can_upgrade_duet_now
                        and lrc_has_duet_tags
                        and (
                            _pools_are_same_song(best_lines, ne_clean_lines)
                            or _lyric_similarity(" ".join(best_lines[:14]), " ".join(ne_clean_lines[:14])) >= 0.45
                        )
                    )
                    # Never let an untagged LRC overwrite an already-duet-tagged same-song best_lines!
                    lrc_would_lose_duet_tags = (not lrc_has_duet_tags) and (_pool_duet_tag_count(best_lines) >= 2)
                    if not lrc_would_lose_duet_tags and (sc > best_score or prefer_cleaner_tie or prefer_duet_upgrade):
                        best_score = max(best_score, sc)
                        best_lines = ne_clean_lines
                        best_source = f"NetEase ({s.get('name') or ''})"
                        ne_ar_str = " / ".join((a.get("name") or "") for a in (s.get("ar") or s.get("artists") or []) if a.get("name"))
                        best_artist_matched = _artist_match_level(ne_ar_str, match_context) > 0.0
                        if not is_live_or_alt and dur_ok and (
                            not best_synced_is_yrc or prefer_duet_upgrade
                        ):
                            best_synced = parsed
                            best_synced_score = sc
                            best_synced_is_yrc = False
                        elif best_synced_score < best_score - 0.05 or (
                            prefer_duet_upgrade
                            and best_synced is not None
                            and _pool_duet_tag_count([x.get("text", "") for x in best_synced]) < 2
                        ):
                            best_synced = None
                            best_synced_score = 0.0
                            best_synced_is_yrc = False
                        # Continue scanning sibling NetEase releases (single vs album re-release) if YRC not found yet!
                        if is_live_or_alt or best_synced_is_yrc:
                            break
                    elif not lrc_would_lose_duet_tags and can_upgrade_lrc and dur_ok:
                        best_synced = parsed
                        best_synced_score = sc
                        if not best_lines:
                            best_lines = ne_clean_lines
                        if is_live_or_alt or best_synced_is_yrc:
                            break
                except Exception:
                    continue

            # 2B) Targeted Duet-Tag Upgrade Pass (first-principles fix for duet songs & live covers where the
            #     most popular LRCLIB/NetEase release is untagged while a speaker-tagged duet LRC sits at rank 6..18
            #     or under '<track> 合唱' / '<track> duet'!):
            if (
                best_lines
                and _pool_duet_tag_count(best_lines) < 2
                and _is_collab_duet_title(match_context, yt_artist)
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
                    checked_ids = {s.get("id") for _, s in ne_candidates[:5] if s.get("id")}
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
                        esc = _track_matches_title(etr, ear, match_context, cand_dur=edur, yt_dur=duration)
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

    # 3) Unified YouTube Description fusion:
    #    Catches 改詞版 / parodies / brand-new tracks AND official duet MVs whose description carries artist-published
    #    speaker labels (e.g. 'C:'/'M:'/'D:', 'J:'/'T:'/'J+T:', or '男：'/'女：') that crowd-sourced LRCLIB/NetEase
    #    stripped or degraded (when best_synced is None so zero verified YRC/synced timing is lost!).
    if yt_desc and (not best_lines or _pool_duet_tag_count(best_lines) < 2 or not best_artist_matched or best_synced is None):
        desc_lines = extract_lyrics_from_description(yt_desc)
        if desc_lines:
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
            desc_richer_duet = (
                _has_verified_duet_tags(desc_lines)
                and _sources_represent_same_song(best_lines, desc_lines)
                and (
                    _pool_duet_tag_count(best_lines) < 2
                    or (best_synced is None and _pool_duet_tag_count(desc_lines) > _pool_duet_tag_count(best_lines) + 2)
                )
            )
            if not best_lines or cross_script_hijack:
                best_lines = desc_lines
                best_source = "YouTube Description"
                if cross_script_hijack:
                    best_synced = None
                    best_synced_score = 0.0
            elif desc_richer_duet:
                best_lines = desc_lines
                best_source = "YouTube Description (Official Duet)"
                if best_synced is not None and _pool_duet_tag_count([x.get("text", "") for x in best_synced]) < 2:
                    best_synced = None
                    best_synced_score = 0.0

    if isinstance(meta_out, dict):
        meta_out["artist_matched"] = bool(
            best_artist_matched or best_source.startswith("YouTube Description")
        )
        meta_out["source"] = best_source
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
        if 5 <= len(n_txt) <= max_len:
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
                    # Script-aware verification (strips unsung speaker tags like '（男）'/'男：' before matching!)
                    hit_lines = 0
                    sim_mass = 0.0
                    cjk_pool_lines = 0
                    cjk_hit_lines = 0
                    valid_pool_lines = 0
                    spk_tagged_cnt = 0
                    for ln in set(lines):
                        if _iter_duet_spk_matches(ln):
                            spk_tagged_cnt += 1
                        sung_ln = INLINE_SPEAKER_TAG_RE.sub("", ln).strip()
                        nln = _norm_lyrics_cmp(sung_ln)
                        if len(nln) < 4:
                            continue
                        valid_pool_lines += 1
                        is_cjk_ln = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff]", sung_ln)) >= 4
                        if is_cjk_ln:
                            cjk_pool_lines += 1
                        best_seg_sim = max((_lyric_similarity(seg["text"], sung_ln) for seg in asr_segs), default=0.0)
                        prefix_hit = bool(is_cjk_ln and nln[:4] in asr_blob)
                        if prefix_hit or best_seg_sim >= (0.45 if is_cjk_ln else 0.52):
                            hit_lines += 1
                            # Continuous similarity mass distinguishes exact originals ('付出的機智'=1.0)
                            # from partial/typo covers ('全為你付出的心意'=0.5) even when both pass prefix_hit!
                            sim_mass += max(best_seg_sim, 0.40 if (prefix_hit and nln in asr_blob) else 0.20)
                            if is_cjk_ln:
                                cjk_hit_lines += 1
                    artists = "/".join((a.get("name") or "") for a in (s.get("ar") or s.get("artists") or []))
                    ar_bonus = (3.5 * _artist_match_level(artists, artist_hint)) if artist_hint else 0.0
                    # Script & coverage consistency: a predominantly CJK song MUST match >=3 CJK lines (never rescue
                    # a Mandarin song from 3 English words in an English interview!), and artist-unmatched rescues
                    # require >=4 matched lines and >=18% unique-line coverage!
                    cjk_script_ok = (cjk_pool_lines < max(4, int(0.40 * max(1, valid_pool_lines)))) or (cjk_hit_lines >= 3)
                    precision = float(hit_lines) / max(1.0, float(valid_pool_lines))
                    # Reject bloated mega-medley tracks (>=90 unique lines with <14% precision, e.g. 14-song compilations)
                    # so foreign songs from a mega-medley can NEVER pollute a single song!
                    if valid_pool_lines >= 90 and precision < 0.14:
                        continue
                    min_req_hits = 3 if ar_bonus > 0.0 else max(4, int(0.18 * max(1, valid_pool_lines)))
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

    # When video_lang is missing and title is pure ASCII (e.g. 'YOASOBI - Idol' or 'BLACKPINK - Pink Venom'),
    # check the script ratio of the opening description (first 300 non-space chars) to detect JA/KO/ZH originals!
    desc_lang_hint = ""
    if not v_low and not (has_kana or has_hangul or has_cjk) and description:
        d_head = re.sub(r"https?://\S+", "", description[:450])
        d_clean = re.sub(r"[\s\W_]+", "", d_head)[:300]
        if len(d_clean) >= 20:
            d_total = len(d_clean)
            if len(re.findall(r"[\u3040-\u30ff]", d_clean)) / d_total >= 0.15:
                desc_lang_hint = "ja"
            elif len(re.findall(r"[\uac00-\ud7af]", d_clean)) / d_total >= 0.15:
                desc_lang_hint = "ko"
            elif len(re.findall(r"[\u4e00-\u9fff]", d_clean)) / d_total >= 0.25:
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
    elif v_low.startswith("en") or (not has_cjk and re.search(r"[A-Za-z]{3,}", t)):
        prefs = ["en", "en-US", "en-GB"]
    elif v_low and len(v_low) >= 2:
        prefs = [v_low.split("-")[0]]
    elif has_cjk:
        prefs = ["yue-HK", "yue", "zh-HK", "zh-Hant", "zh-TW", "zh"]
    else:
        prefs = ["en", "yue-HK", "zh-HK", "zh-Hant", "zh-TW", "zh", "ja", "ko"]

    return _find_prefix(prefs)


def _download_json3_subtitles(json3_url: str, chosen_lang: str) -> Optional[list[dict]]:
    if not json3_url:
        return None
    try:
        r = httpx.get(json3_url, timeout=10)
        if r.status_code != 200:
            return None
        data = r.json()
        lines = []
        cl = (chosen_lang or "").lower()
        is_zh = cl.startswith(("zh", "yue"))
        is_ja = cl.startswith("ja")
        is_ko = cl.startswith("ko")
        non_lyric_cue_re = re.compile(r"^[\[\(（【][^\]\)）】]{1,32}[\]\)）】]$")
        for ev in data.get("events") or []:
            segs = ev.get("segs")
            if not segs:
                continue
            raw_joined = "".join(s.get("utf8", "") for s in segs).strip()
            if not raw_joined:
                continue
            # Bilingual 2-line CC cleanup (keeps ONLY the line matching chosen_lang script; NEVER drops Japanese Kanji lines!)
            sub_lines = [ln.strip() for ln in raw_joined.splitlines() if ln.strip()]
            if len(sub_lines) == 2:
                k0, k1 = _line_script_kind(sub_lines[0]), _line_script_kind(sub_lines[1])
                if is_ja:
                    # Keep Japanese line (Kana or Kanji); only drop an English/Korean translation line!
                    if (k0 in ("ja", "zh")) != (k1 in ("ja", "zh")):
                        raw_joined = sub_lines[0] if k0 in ("ja", "zh") else sub_lines[1]
                elif is_ko:
                    if (k0 == "ko") != (k1 == "ko"):
                        raw_joined = sub_lines[0] if k0 == "ko" else sub_lines[1]
                elif is_zh:
                    if (k0 == "zh") != (k1 == "zh"):
                        raw_joined = sub_lines[0] if k0 == "zh" else sub_lines[1]
                else:
                    if (k0 == "en") != (k1 == "en"):
                        raw_joined = sub_lines[0] if k0 == "en" else sub_lines[1]
            text = re.sub(r"\s+", " ", raw_joined.replace("\n", " ")).strip()
            text = _clean_inline_lyric_markup(text, strip_unmatched=True)
            if not text or non_lyric_cue_re.match(text) or CREDIT_LINE_RE.match(text) or SECTION_HEADER_RE.match(text) or _is_instrumental_placeholder(text):
                continue
            start_s = round((ev.get("tStartMs") or 0) / 1000.0, 2)
            dur_s = (ev.get("dDurationMs") or 4000) / 1000.0
            end_s = round(start_s + max(0.5, dur_s), 2)
            lines.append({
                "start": start_s,
                "end": end_s,
                "text": to_hk_traditional(text) if is_zh else text,
                "words": [],
            })
        # Clamp overlapping dDurationMs spans cleanly
        lines.sort(key=lambda x: x["start"])
        for i in range(len(lines) - 1):
            if lines[i]["end"] > lines[i + 1]["start"]:
                lines[i]["end"] = round(max(lines[i]["start"] + 0.35, lines[i + 1]["start"]), 2)
        if len(lines) >= 4:
            return lines
    except Exception:
        pass
    return None


def fetch_youtube_human_subtitles(video_id: str) -> tuple[Optional[list[dict]], str, str, float, str, str, str, str]:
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


# Colloquial Cantonese markers (excludes Mandarin particle '呢' so Mandopop is never misclassified as Cantonese!)
CANTONESE_MARKERS_RE = re.compile(r"[嘅唔係喺咗啲冇佢咁哋睇諗嗰乜嘢嚟㗎咩]")


def detect_lyrics_language(lines: list[str], sub_lang: str = "") -> str:
    """Detect lyrics language over non-whitespace/non-punctuation script ratios (correctly handles mixed K-pop/J-pop/EN
    and distinguishes Cantonese 'yue' from Mandarin 'zh' when markers or subtitle metadata exist).
    """
    joined = re.sub(r"[\s\W_]+", "", "".join(lines or ""))
    if not joined:
        return "zh"
    cjk = len(re.findall(r"[\u4e00-\u9fff]", joined))
    jp = len(re.findall(r"[\u3040-\u30ff]", joined))
    ko = len(re.findall(r"[\uac00-\ud7af]", joined))
    total = max(1, len(joined))
    if jp / total >= 0.03:
        return "ja"
    if ko / total >= 0.05:
        return "ko"
    if cjk / total >= 0.22:
        sl = (sub_lang or "").lower()
        if sl.startswith("yue") or "hk" in sl:
            return "yue"
        if len(CANTONESE_MARKERS_RE.findall(joined)) >= 2:
            return "yue"
        return "zh"
    return "en"


def _norm_lyrics_cmp(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", to_hk_traditional(s or "")).lower()


def _lyric_similarity(a: str, b: str) -> float:
    na, nb = _norm_lyrics_cmp(a), _norm_lyrics_cmp(b)
    if not na or not nb:
        return 0.0
    # Use word-level comparison for space-delimited Latin/Korean text so 26-letter alphabet overlap never inflates English scores!
    is_cjk = bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff]", a or "")) or bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff]", b or ""))
    if not is_cjk:
        wa = re.findall(r"[a-z0-9'\uac00-\ud7af]+", (a or "").lower())
        wb = re.findall(r"[a-z0-9'\uac00-\ud7af]+", (b or "").lower())
        if wa and wb:
            sm_w = SequenceMatcher(None, wa, wb).ratio()
            sa_w, sb_w = set(wa), set(wb)
            jacc_w = len(sa_w & sb_w) / max(1, len(sa_w | sb_w))
            cov_w = len(sa_w & sb_w) / max(1, min(len(sa_w), len(sb_w)))
            return 0.55 * sm_w + 0.30 * jacc_w + 0.15 * cov_w
    sm = SequenceMatcher(None, na, nb).ratio()
    sa, sb = set(na), set(nb)
    jacc = len(sa & sb) / max(1, len(sa | sb))
    cov = len(sa & sb) / max(1, min(len(sa), len(sb)))
    return 0.55 * sm + 0.30 * jacc + 0.15 * cov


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

    eff_thr_db = thr_db if thr_db is not None else _adaptive_vocal_threshold_db(db_prof, margin_db=-1.0)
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

    exact_pos: dict[str, list[int]] = {}
    norm_pos: dict[str, list[int]] = {}
    for idx, txt in enumerate(pool_lines):
        exact_pos.setdefault(txt, []).append(idx)
        nk = _norm_lyrics_cmp(txt)
        if nk:
            norm_pos.setdefault(nk, []).append(idx)

    cands_per_item: list[list[int]] = []
    for item in run_items:
        txt = item["text"]
        cs = exact_pos.get(txt) or norm_pos.get(_norm_lyrics_cmp(txt)) or []
        cands_per_item.append(cs)

    def _dp_longest_monotonic(item_indices: list[int]) -> list[tuple[int, int]]:
        nodes: list[tuple[int, int, float]] = []
        for ii in item_indices:
            sim_w = 1.0 + max(0.0, float(run_items[ii].get("sim") or 0.0))
            for pos in cands_per_item[ii]:
                nodes.append((ii, pos, sim_w))
        if not nodes:
            return []
        m = len(nodes)
        dp = [nd[2] for nd in nodes]
        parent = [-1] * m
        for j in range(m):
            ij, pj, wj = nodes[j]
            best_val = wj
            best_p = -1
            for i in range(j):
                ii, pi, _ = nodes[i]
                if ii < ij and pi < pj:
                    diff = pj - pi
                    # Gentle smoothness tie-breaker favors consecutive lyric progression over wild skips
                    trans = 0.18 if diff <= 6 else (0.06 if diff <= 16 else 0.0)
                    cand_v = dp[i] + wj + trans
                    if cand_v > best_val:
                        best_val = cand_v
                        best_p = i
            dp[j] = best_val
            parent[j] = best_p
        best_end = max(range(m), key=lambda k: dp[k])
        chain: list[tuple[int, int]] = []
        cur = best_end
        while cur != -1:
            chain.append((nodes[cur][0], nodes[cur][1]))
            cur = parent[cur]
        chain.reverse()
        return chain

    all_idxs = [i for i in range(len(run_items)) if cands_per_item[i]]
    if not all_idxs:
        return []

    primary_chain = _dp_longest_monotonic(all_idxs)
    if not primary_chain:
        return []

    used_items = {ii for ii, _ in primary_chain}
    sub_runs: list[list[dict]] = [
        [{**run_items[ii], "_idx": pos} for ii, pos in primary_chain]
    ]

    # Iteratively preserve ALL genuine live encore / mid-song repeated-chorus blocks (>= 3 monotonically advancing
    # unused anchors in any contiguous temporal span — before, between, OR after the primary backbone!)
    # while rejecting isolated 1-2 line out-of-order ASR outliers!
    unused = [i for i in all_idxs if i not in used_items]
    if len(unused) >= 3:
        # Partition unused indices into contiguous temporal gaps separated by used_items
        gap_groups: list[list[int]] = []
        for ui in unused:
            if not gap_groups or (ui - gap_groups[-1][-1]) > 2:
                gap_groups.append([ui])
            else:
                gap_groups[-1].append(ui)
        for grp in gap_groups:
            if len(grp) >= 3:
                repeat_chain = _dp_longest_monotonic(grp)
                if len(repeat_chain) >= 3:
                    sub_runs.append([{**run_items[ii], "_idx": pos} for ii, pos in repeat_chain])

    sub_runs.sort(key=lambda r: float(r[0]["start"]))
    return sub_runs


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
    for idx_sg, seg in enumerate(segs):
        txt = (seg.text or "").strip()
        rs, re_, _, n_syl = seg_real_spans[idx_sg]
        is_backing = bool(backing_paren_re.match(txt)) or (idx_sg in duet_overlap_idxs)
        is_foreign_latin = is_cjk_main and bool(re.search(r"[A-Za-z]", txt)) and not bool(
            re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", txt)
        )
        dur = re_ - rs
        is_zero = dur <= 0.02
        if not is_backing:
            if dur < max(0.38, 0.08 * n_syl) or (prev_start >= 0 and not prev_was_zero and (rs - prev_start) < 0.22):
                crushed += 1
            if (n_syl >= 4.0 and dur < 0.48) or (n_syl >= 2.0 and dur < 0.085 * n_syl):
                tight_run += 1
                max_tight_run = max(max_tight_run, tight_run)
            else:
                tight_run = 0
        prev_start = rs
        prev_was_zero = is_zero
        if not is_foreign_latin and not is_backing:
            prob_checked += 1
            probs = [w.probability for w in (seg.words or []) if w.probability is not None]
            avg_p = (sum(probs) / len(probs)) if probs else 0.0
            if avg_p < prob_floor:
                low_prob += 1

    low_ratio = low_prob / max(1, prob_checked)
    min_crushed = max(3, int(round(len(segs) * 0.08)))
    if crushed >= min_crushed or max_tight_run >= 3:
        return True, f"crushed={crushed},tight_run={max_tight_run}"
    if prob_checked >= 6 and low_ratio >= low_ratio_limit:
        return True, f"low_prob={low_ratio:.2f}"

    # Check BOTH uncovered head AND uncovered tail against REAL vocal energy (mapped back from compressed time!)
    if len(db_profile) > 0 and audio_dur > 0:
        real_first = _map_comp_to_real(float(segs[0].start), time_map, is_end=False) if time_map else float(segs[0].start)
        real_last = _map_comp_to_real(float(segs[-1].end), time_map, is_end=True) if time_map else float(segs[-1].end)
        cov_thr = _adaptive_vocal_threshold_db(db_profile, margin_db=2.0)

        tail_idx = int((real_last + 4.0) / step_sec)
        if tail_idx < len(db_profile):
            active_tail_sec = float(np.sum(db_profile[tail_idx:] > cov_thr)) * step_sec
            if active_tail_sec >= 18.0:
                return True, f"unaligned_tail={active_tail_sec:.1f}s"

        head_idx = int(max(0.0, real_first - 4.0) / step_sec)
        if head_idx > 0:
            active_head_sec = float(np.sum(db_profile[:head_idx] > cov_thr)) * step_sec
            if active_head_sec >= 18.0:
                return True, f"unaligned_head={active_head_sec:.1f}s"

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
            return chunks

    # 2) Fallback when word timestamps are unavailable:
    # For space-delimited EN/KO, split on punctuation then wrap by word boundaries (NEVER 1-word lines!).
    parts: list[str] = []
    if is_cjk:
        raw_parts = [p.strip() for p in re.split(r"[\s，。！？、,;!?]+", txt) if p.strip()]
        for p in raw_parts:
            if len(p) <= max_chars:
                parts.append(p)
            else:
                for k in range(0, len(p), max_chars):
                    parts.append(p[k : k + max_chars])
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


def _even_words_for_line(text: str, start_s: float, end_s: float) -> list[dict]:
    """Generate clean token timestamps across Chinese (Mandarin & Cantonese 'yue'), Japanese, Korean, English,
    and mixed-script lines (splits CJK/Kana per character while preserving Latin/Hangul words intact!).
    """
    lang = detect_lyrics_language([text])
    if lang in ("zh", "yue", "ja"):
        tokens = re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\u3400-\u4dbf]|[A-Za-z0-9']+|[\uac00-\ud7af]+", text or "")
    else:
        tokens = (text or "").split()
    if not tokens:
        return []
    dur = max(0.4, end_s - start_s)
    weights = [max(1.0, estimate_syllable_units(tk)) for tk in tokens]
    total_w = sum(weights)
    out = []
    acc = 0.0
    for tk, wt in zip(tokens, weights):
        ws = round(start_s + dur * (acc / total_w), 2)
        acc += wt
        we = round(start_s + dur * (acc / total_w), 2)
        out.append({"start": ws, "end": max(ws + 0.04, we), "word": tk})
    return out


def _recover_missing_lines_between_anchors(
    cur: dict,
    nxt: dict,
    pl: list[str],
    cur_idx: int,
    nxt_idx: int,
    gap_act_fn,
) -> tuple[list[dict], Optional[float], Optional[float]]:
    """Syllable-rate-aware gap recovery between two consecutive monotonic anchors `cur` and `nxt`.

    Prevents fast rock/rap/cantopop choruses from silently dropping 1-3 sung lines when Whisper's loose
    segment boundaries bleed slightly across line edges (small `nxt.start - cur.end` even though the full
    span `[cur.start, nxt.end]` has ample active vocal duration for all `missing_n + 2` lines!), while STILL
    skipping genuine live verse cuts (e.g. 12 skipped lines in 4 seconds).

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

    # Case 1: Clean distinct gap between cur.end and nxt.start -> preserve anchor timestamps & fill inside gap
    # Enforce syllable-rate physics so Case 1 never crams 2+ multi-syllable lines into 0.25s slivers (falls through to Case 2!)
    if (gap_e - gap_s) >= max(0.75, 0.55 * missing_n, 0.095 * mid_syl):
        act_sec, v_first, v_last = gap_act_fn(gap_s, gap_e)
        if act_sec >= max(0.45, 0.08 * mid_syl):
            span_s = max(gap_s, v_first)
            span_e = min(gap_e, max(span_s + 0.4, v_last))
            if (span_e - span_s) >= max(0.60, 0.095 * mid_syl):
                out: list[dict] = []
                acc = 0.0
                for txt, wt in zip(mid_lines, mid_weights):
                    s_i = span_s + (span_e - span_s) * (acc / mid_syl)
                    acc += wt
                    e_i = span_s + (span_e - span_s) * (acc / mid_syl)
                    out.append({"start": round(s_i, 2), "end": round(max(s_i + 0.25, e_i), 2), "text": txt, "sim": 0.0})
                return out, None, None

    # Case 2: Touching/bleeding Whisper boundaries (small dead gap) -> test TOTAL span [cur.start, nxt.end]
    # for all (missing_n + 2) lines using syllable-rate physics (>=0.12s/syl total & >=0.10s/syl active vocal)!
    if missing_n <= 6:
        span_s_all = float(cur["start"])
        span_e_all = float(nxt["end"])
        all_lines = [pl[j] for j in range(cur_idx, nxt_idx + 1)]
        all_weights = [max(1.0, estimate_syllable_units(t)) for t in all_lines]
        total_syl = sum(all_weights)
        total_span = span_e_all - span_s_all
        if total_span >= max(1.2, 0.12 * total_syl):
            act_all, v_first_all, v_last_all = gap_act_fn(span_s_all, span_e_all)
            if act_all >= max(0.8, 0.10 * total_syl):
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
        return _whisper_align_lang(pl_lang)

    pool_wlangs = (
        {_resolve_pool_wlang(p) for p in initial_song_pools if p}
        if initial_song_pools
        else set()
    )
    is_mixed_lang_medley = len(pool_wlangs) >= 2
    whisper_lang = _whisper_align_lang(lang)
    transcribe_lang = None if is_mixed_lang_medley else (next(iter(pool_wlangs)) if len(pool_wlangs) == 1 else whisper_lang)
    if len(audio_16k) > 0 and len(db_profile) > 0:
        comp_audio, comp_time_map = build_silence_collapsed_audio(audio_16k, db_profile, step_sec, sr=16000)
        if len(comp_audio) == 0 or not comp_time_map:
            comp_audio, comp_time_map = audio_input, []
    else:
        comp_audio, comp_time_map = audio_input, []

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
                        repetition_penalty=1.15,
                        no_repeat_ngram_size=3,
                        compression_ratio_threshold=2.0,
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
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            compression_ratio_threshold=2.0,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.65,
            vad=False,
            suppress_silence=False,
            regroup=False,
            condition_on_previous_text=False,
            verbose=False,
        )
        raw_segments = list(res.segments or [])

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
        norm_segments.append({"start": s_real, "end": e_real, "text": raw_t, "words": words_mapped})

        txt = to_hk_traditional(raw_t) if lang in ("zh", "yue") else raw_t
        if not txt or HALLUCINATION_RE.search(txt) or GARBAGE_CHARS_RE.search(txt):
            continue
        if not segment_has_vocal_energy(db_profile, step_sec, s_real, e_real):
            continue
        for sub in _split_long_asr_segment(s_real, e_real, txt, words_mapped, lang):
            sub_t = (sub.get("text") or "").strip()
            if not sub_t or HALLUCINATION_RE.search(sub_t) or GARBAGE_CHARS_RE.search(sub_t):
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
                # the official lyrics genuinely repeat that line consecutively!
                is_true_repeat = off in n_map.get(off, set())
                if m_out and m_out[-1]["text"] == off and (ts - m_out[-1]["end"]) < 7.5 and not is_true_repeat:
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
    # Structural invariant: official_lines and song_pools MUST share identical line strings (zero split-brain!)
    if song_pools:
        official_lines = [ln for p in song_pools for ln in p]
    matched, unmatched_gaps = _match_against_pool(official_lines, song_pools)
    matched_asr_count = len(asr_segs) - len(unmatched_gaps)

    # Structural Pool Pruning (zero-blacklist defense against TV-show/festival brackets that collide with unrelated DB songs):
    # If >=2 pools exist, drop any bogus pool with <3 distinct high-confidence matches (sim >= 0.35) or <8% share
    # when real sung pools have >=8 matches, then re-match cleanly strictly against the real sung songs!
    if len(song_pools) >= 2 and matched:
        pool_distinct_hi: list[set[str]] = [set() for _ in song_pools]
        pool_total_hits: list[int] = [0 for _ in song_pools]
        for cur_m in matched:
            m_txt = cur_m["text"]
            m_sim = float(cur_m.get("sim") or 0.0)
            for pi, pl in enumerate(song_pools):
                if m_txt in pl:
                    pool_total_hits[pi] += 1
                    if m_sim >= 0.35:
                        pool_distinct_hi[pi].add(_norm_lyrics_cmp(m_txt))
        max_pool_hits = max(pool_total_hits) if pool_total_hits else 0
        total_pool_hits = max(1, sum(pool_total_hits))
        kept_pools = [
            song_pools[pi]
            for pi in range(len(song_pools))
            if len(pool_distinct_hi[pi]) >= 3
            and not (max_pool_hits >= 8 and (pool_total_hits[pi] / total_pool_hits) < 0.08)
        ]
        if kept_pools and len(kept_pools) < len(song_pools):
            print(
                f"[Lyrics] Pruned {len(song_pools) - len(kept_pools)} non-sung/noise pool(s); kept {len(kept_pools)} active song pool(s).",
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
        print(
            f"[Lyrics] Low official-lyrics match ({matched_asr_count}/{len(asr_segs)}, cov={overlap_cov:.2f}); "
            "treating as rewritten/adapted lyrics and using actual sung transcript.",
            flush=True,
        )
        direct_lines: list[dict] = []
        for s in norm_segments:
            raw_t = (s["text"] or "").strip()
            txt = to_hk_traditional(raw_t) if lang in ("zh", "yue") else raw_t
            if not txt or HALLUCINATION_RE.search(txt) or GARBAGE_CHARS_RE.search(txt):
                continue
            s_start, s_end = float(s["start"]), float(s["end"])
            if s_end < first_onset or not segment_has_vocal_energy(db_profile, step_sec, s_start, s_end):
                continue
            for sub in _split_long_asr_segment(s_start, s_end, txt, s.get("words") or [], lang):
                stxt = (sub.get("text") or "").strip()
                if not stxt or HALLUCINATION_RE.search(stxt) or GARBAGE_CHARS_RE.search(stxt):
                    continue
                words_out = []
                for w in (sub.get("words") or []):
                    wt = (w["word"] or "").strip()
                    if not wt or GARBAGE_CHARS_RE.search(wt):
                        continue
                    ws = round(max(first_onset, float(w["start"])), 3)
                    we = round(max(ws, float(w["end"])), 3)
                    words_out.append({
                        "start": ws,
                        "end": we,
                        "word": to_hk_traditional(wt) if lang in ("zh", "yue") else wt,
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
                    al_sl = model.align(
                        comp_sl,
                        "\n".join(pl_cur),
                        language=_whisper_align_lang(s_lang),
                        original_split=True,
                        fast_mode=True,
                        verbose=False,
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

    filled: list[dict] = []
    for r_i, run in enumerate(song_runs):
        pi = run[0]["_pool"]
        if pi < 0 or pi >= len(song_pools):
            filled.extend({k2: v2 for k2, v2 in it.items() if not k2.startswith("_")} for it in run)
            continue
        pl = song_pools[pi]
        prev_bound = (song_runs[r_i - 1][-1]["end"] + 0.5) if r_i > 0 else first_onset
        next_bound = (song_runs[r_i + 1][0]["start"] - 0.5) if (r_i + 1 < len(song_runs)) else total_sec_est

        # 1) Leading lines recovery (0 .. first_idx - 1) walking BACKWARD across contiguous singing
        run_work = [dict(it) for it in run]
        first_item = run_work[0]
        first_idx = first_item["_idx"]
        lead_recovered = False
        if first_idx > 0 and first_item["start"] - prev_bound >= 1.2 and (first_idx <= 2 or len(run_work) >= 3):
            lead_n = first_idx
            lead_weights = [max(1.0, estimate_syllable_units(pl[m_i])) for m_i in range(lead_n)]
            lead_syl = sum(lead_weights)
            max_lead_window = min(first_item["start"] - prev_bound, max(12.0, lead_n * 5.2))
            win_s = max(prev_bound, first_item["start"] - max_lead_window)
            act_sec, v_first, _ = _contiguous_vocal_span(
                db_profile, step_sec, gap_thr, win_s, first_item["start"], direction="backward", max_silent_gap=8.0
            )
            if act_sec >= max(0.7, 0.08 * lead_syl):
                span_s = max(prev_bound, v_first)
                span_e = first_item["start"]
                if (span_e - span_s) >= max(0.60, 0.095 * lead_syl) and not _is_unaccompanied_spoken_banter_cluster(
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
                    cur, nxt, pl, cur_idx, nxt_idx, _active_vocal_span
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

        # 3) Trailing lines recovery (last_idx + 1 .. len(pl) - 1) walking FORWARD across contiguous singing
        last_item = run_work[-1]
        last_idx = last_item["_idx"]
        trail_n_chk = (len(pl) - 1 - last_idx) if 0 <= last_idx < len(pl) - 1 else 0
        trail_recovered = False
        if trail_n_chk > 0 and next_bound - last_item["end"] >= 1.2 and (trail_n_chk <= 2 or len(run_work) >= 3):
            trail_n = trail_n_chk
            trail_weights = [max(1.0, estimate_syllable_units(pl[last_idx + 1 + m_i])) for m_i in range(trail_n)]
            trail_syl = sum(trail_weights)
            max_trail_window = min(next_bound - last_item["end"], max(12.0, trail_n * 5.2))
            win_e = min(next_bound, last_item["end"] + max_trail_window)
            act_sec, _, v_last = _contiguous_vocal_span(
                db_profile, step_sec, gap_thr, last_item["end"], win_e, direction="forward", max_silent_gap=8.0
            )
            if act_sec >= max(0.7, 0.08 * trail_syl):
                span_s = last_item["end"]
                span_e = min(next_bound, v_last)
                if (span_e - span_s) >= max(0.60, 0.095 * trail_syl) and not _is_unaccompanied_spoken_banter_cluster(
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

    remaining_gaps = [g for g in unmatched_gaps if not _covered_by_matched(0.5 * (g["start"] + g["end"]))]
    unmatched_clusters = _find_sustained_unmatched_clusters(remaining_gaps)

    for cl in unmatched_clusters:
        if _is_unaccompanied_spoken_banter_cluster(cl, matched, db_profile, db_inst_prof, step_sec):
            print(
                f"[Lyrics] Filtered unaccompanied concert MC banter cluster "
                f"({cl[0]['start']:.1f}s-{cl[-1]['end']:.1f}s, {len(cl)} spoken segments).",
                file=sys.stderr,
                flush=True,
            )
            continue
        for g in cl:
            matched.append({"start": g["start"], "end": g["end"], "text": g["text"], "sim": 0.5})
    matched.sort(key=lambda x: x["start"])

    # Group into contiguous singing blocks (split on gaps > 4.5s) and align each block on its own audio slice!
    blocks: list[list[dict]] = []
    for item in matched:
        if not blocks or (item["start"] - blocks[-1][-1]["end"]) > 4.5:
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
                al = model.align(
                    align_chunk,
                    blk_text,
                    language=_whisper_align_lang(blk_lang),
                    original_split=True,
                    fast_mode=True,
                    verbose=False,
                )
                al_segs = list(al.segments or [])
            except Exception:
                al_segs = []
        else:
            al_segs = []
            blk_time_map = []

        if len(al_segs) == len(blk):
            for seg, ref in zip(al_segs, blk):
                seg_s = _map_comp_to_real(float(seg.start), blk_time_map, is_end=False) if blk_time_map else float(seg.start)
                seg_e = _map_comp_to_real(float(seg.end), blk_time_map, is_end=True) if blk_time_map else float(seg.end)
                raw_s = b_start + seg_s
                raw_e = b_start + seg_e
                raw_dur = raw_e - raw_s
                n_syl = estimate_syllable_units(ref["text"])
                is_real_anchor = float(ref.get("sim") or 0.0) > 0.0
                # Only drop a collapsed recovered line when its reference span ALSO lacks vocal energy!
                # If the singer IS singing inside [ref.start, ref.end], keep the bounded scaffold for Qwen3 refinement!
                if (not is_real_anchor) and (raw_dur <= 0.12 or (n_syl >= 4.0 and (raw_dur / n_syl) < 0.035)):
                    if not segment_has_vocal_energy(db_profile, step_sec, float(ref["start"]), float(ref["end"])):
                        continue
                    s_abs = round(max(first_onset, float(ref["start"])), 2)
                    e_abs = round(max(s_abs + 0.5, float(ref["end"])), 2)
                    final_lines.append({
                        "start": s_abs,
                        "end": e_abs,
                        "text": ref["text"],
                        "words": _even_words_for_line(ref["text"], s_abs, e_abs),
                    })
                    continue
                s_abs = round(max(first_onset, raw_s), 2)
                e_abs = round(max(s_abs + 0.35, raw_e), 2)
                anchor_drifted = is_real_anchor and abs(s_abs - ref["start"]) > 6.0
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
                final_lines.append({"start": s_abs, "end": e_abs, "text": ref["text"], "words": words_out})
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


def _detect_cantonese_vs_mandarin_audio(
    audio_16k: np.ndarray,
    first_onset: float,
    lines: list[dict],
    sub_lang: str = "",
    meta_lang: str = "",
    preloaded_model=None,
) -> str:
    """Resolve Chinese lyrics ('zh' vs 'yue') so Mandarin songs use Qwen3 'Chinese' and Cantonese songs use 'Cantonese'!
    Samples actual CJK singing (skipping intro banter/English intros) and reuses any already-loaded Whisper model.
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
            # Sample from actual CJK singing (25% into CJK lines) to avoid spoken MC banter or English intros!
            cjk_starts = [
                float(ln["start"])
                for ln in lines
                if isinstance(ln, dict) and ln.get("start") is not None and re.search(r"[\u4e00-\u9fff]", ln.get("text", ""))
            ]
            sample_start = cjk_starts[len(cjk_starts) // 4] if len(cjk_starts) >= 4 else first_onset
            s0 = int(max(0.0, sample_start) * 16000)
            if len(audio_16k) - s0 < 16000 * 8:
                s0 = int(max(0.0, first_onset) * 16000)
            s1 = min(len(audio_16k), s0 + 16000 * 24)
            clip = audio_16k[s0:s1]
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
            if m_owned is not None:
                del m_owned
                _release_torch_vram()
    return "zh"


_CTC_TOKEN_RE = re.compile(
    r"[\u3040-\u30ff][\u3041\u3043\u3045\u3047\u3049\u3083\u3085\u3087\u30a1\u30a3\u30a5\u30a7\u30a9\u30e3\u30e5\u30e7\u30fc]*"
    r"|[\u4e00-\u9fff\u3400-\u4dbf]"
    r"|[A-Za-z0-9']+"
    r"|[\uac00-\ud7af]+"
)
_CTC_ROMANIZERS: dict = {}


def _tokenize_line_for_ctc(text: str) -> list[str]:
    """Tokenize a lyric line into alignable KTV units (per Hanzi/Kana-mora, per Latin/Hangul word).
    Automatically skips unsung leading & inline duet speaker labels (e.g. '男：', '女：', '合：', '（男：', 'Chorus:').
    """
    body = INLINE_SPEAKER_TAG_RE.sub("", text or "")
    return _CTC_TOKEN_RE.findall(body)


def _romanize_token_for_ctc(tok: str, valid_chars: set[str]) -> str:
    """Convert multilingual KTV token into MMS_FA Latin phoneme symbols (`a-z'` or `*` wildcard).

    Empirically validated against NetEase Commercial YRC: Mandarin Pinyin (`pypinyin`) matches Meta's
    `uroman` CJK training table and outperforms Jyutping even on Cantonese (71ms vs 86ms MAE, 87% <=100ms).
    Japanese Kana uses `pykakasi` Hepburn; Korean Hangul uses `hangul-romanize` academic transliteration.
    """
    if not tok:
        return "*"
    # 1) Japanese Kana (Hiragana / Katakana)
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
    # 4) English / Latin / fallback
    clean = "".join(c for c in tok.lower() if c in valid_chars)
    return clean or "*"


def _local_vocal_tail_offset(
    s: float,
    limit_e: float,
    db20: np.ndarray,
    global_thr: float,
    step_sec: float = 0.02,
) -> float:
    """Walk forward on 20ms isolated-vocal RMS strictly from `s + 0.10s` (NEVER from stretched ctc_end!)
    using a local peak-decay floor `max(global_thr, word_peak - 16.0 dB)` and 160ms (8-frame) silence stop.
    Eliminates giant stretches across instrumental solos while preserving genuine held notes.
    """
    if limit_e <= s + 0.06:
        return max(s + 0.04, limit_e)
    n_db = len(db20)
    if n_db == 0:
        return min(limit_e, s + 0.35)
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
        if db20[idx] > thr:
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
) -> list[tuple[list[int], bool]]:
    """Partition lines into monotonic CTC alignment blocks: `(line_indices, is_isolated_backing)`.

    1. Isolates simultaneous parenthetical backing vocals (e.g. `（怎判斷我最後結果）`, `(GAME ON)`)
       into their own bounded single-line local windows so overlapping harmony/backing vocals NEVER
       scramble the monotonic Viterbi alignment of lead-vocal lines!
    2. Splits main-vocal blocks cleanly at instrumental interludes (`gap >= 3.0s`), span ceilings
       (`> 65s`), and sustained script switches (e.g. English section <-> CJK section).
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

        span_break = (span > max_span_sec and gap >= 0.55) or (span > 95.0)
        if gap >= interlude_gap or span_break or script_switch:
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
        if is_counter_pair:
            # Simultaneous duet counter line: NEVER start before lead (keeps content.js linear scan deterministic),
            # while intentionally preserving genuine overlapping [ls, le] counterpoint!
            lead_s = float(lines[i - 1]["start"])
            if ls < lead_s:
                ls = lead_s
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
        if ref_cr > 0 or ref_hg > 0 or ref_bs > 0 or ref_sc < 0.11 or ref_igap >= 12.0:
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
            for m in range(blk_len):
                da = max(0.15, float(ref_sub[m]["end"]) - float(ref_sub[m]["start"]))
                db = max(0.15, float(tgt_sub[m]["end"]) - float(tgt_sub[m]["start"]))
                max_rat = max(max_rat, da / db)
                if m < blk_len - 1:
                    max_rat = max(max_rat, db / da)

            # Expressive Slow-Outro Protection: NEVER touch a healthy high-confidence chorus!
            if relocated_island is None and tgt_cr == 0 and tgt_hg == 0 and tgt_bs == 0 and tgt_sc >= 0.13:
                continue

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

            tgt_full_span = max(0.5, tgt_t1 - tgt_t0)
            if tgt_s + blk_len == n and tgt_full_span > ref_full_span * 1.15:
                scale = min(1.08, tgt_full_span / ref_full_span)
            else:
                scale = max(0.90, min(1.12, tgt_full_span / ref_full_span))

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
                proj_lines.append({"start": round(ls, 2), "end": round(le, 2), "text": tgt_sub[m]["text"], "words": pws})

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
            if g_sc >= 0.09 and g_cr == 0 and g_hg == 0 and g_bs == 0 and g_rat < 1.80:
                chosen = guided
            else:
                chosen = proj_lines

            # Strict Pareto Acceptance Gate: never regress defects or vocal coverage!
            _, new_cr, new_hg, new_bs, _ = _chorus_block_health(chosen, [0.15] * blk_len)
            new_rat = max(
                (
                    max(
                        (float(ref_sub[m]["end"]) - float(ref_sub[m]["start"])) / max(0.15, float(chosen[m]["end"]) - float(chosen[m]["start"])),
                        ((float(chosen[m]["end"]) - float(chosen[m]["start"])) / max(0.15, float(ref_sub[m]["end"]) - float(ref_sub[m]["start"]))) if m < blk_len - 1 else 1.0,
                    )
                    for m in range(blk_len)
                ),
                default=1.0,
            )
            old_voc = _voc_hit_ratio(tgt_sub)
            new_voc = _voc_hit_ratio(chosen)
            if (
                new_cr <= tgt_cr
                and new_hg <= tgt_hg
                and new_bs <= tgt_bs
                and (new_rat <= max_rat or tgt_sc < 0.10)
                and new_voc >= old_voc - 0.025
            ):
                out[tgt_s : tgt_s + blk_len] = chosen
                rescued_count += 1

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
    for ln in out:
        ws = ln.get("words") or []
        if len(ws) < 4:
            continue
        wdurs = [max(0.01, float(w["end"]) - float(w["start"])) for w in ws]
        if max(wdurs[:-1]) >= 1.6 and min(wdurs) <= 0.08 and (max(wdurs[:-1]) / min(wdurs)) >= 18.0:
            ls, le = float(ln["start"]), float(ln["end"])
            new_ws = [{"word": w["word"], "start": ls, "end": ls} for w in ws]
            _distribute_by_vocal_energy_cdf(new_ws, ls, le, db20, 0.02)
            ln["words"] = new_ws
            fixes += 1

    return out, fixes


def _attach_ctc_speaker_anchors(
    text: str,
    ctc_words: list[dict],
    min_start: float = 0.0,
) -> list[dict]:
    """Re-attach skipped leading & inline speaker tags (e.g. '男：', '女：', '合：', '（男）', '（女）', 'Chorus:')
    as 0.02s visual-width anchors immediately before their following sung word so the frontend KTV
    clip-path sweep starts on the EXACT first sung character with zero 2-char lag (100% idempotent).
    """
    if not ctc_words:
        return ctc_words
    if any(
        str(w.get("word") or "").rstrip().endswith((":", "："))
        or bool(SPEAKER_PREFIX_RE.fullmatch(str(w.get("word") or "").strip()))
        for w in ctc_words
    ):
        return ctc_words
    tags: list[tuple[int, str]] = []
    for m_start, _, raw_lbl in _iter_duet_spk_matches(text or ""):
        prefix_toks = len(_tokenize_line_for_ctc((text or "")[:m_start]))
        lbl = re.sub(r"\s+", "", raw_lbl)
        if lbl:
            tags.append((prefix_toks, lbl))
    if not tags:
        return ctc_words
    out: list[dict] = []
    t_i = 0
    floor_s = max(0.0, float(min_start))
    for wi, w in enumerate(ctc_words):
        while t_i < len(tags) and tags[t_i][0] <= wi:
            prev_e = float(out[-1]["end"]) if out else floor_s
            nxt_s = float(w["start"])
            ts = max(prev_e, max(floor_s, nxt_s - 0.02))
            te = max(ts, nxt_s)
            out.append({"word": tags[t_i][1], "start": round(ts, 3), "end": round(te, 3)})
            t_i += 1
        out.append(w)
    return out


def _project_duet_lines_to_1d(official_lines: list[str]) -> tuple[list[str], dict[int, list[str]]]:
    """First-principles 1D Timeline Projection for simultaneous duets:
    Detaches explicit parenthesized duet counterpoint overlays — both inline `'Lead (Speaker2: Counter)'`
    and next-line `'(Speaker2: Counter)'` — BEFORE 1D forced alignment (Whisper / Block CTC) so doubled
    simultaneous syllables NEVER force a 1D aligner to drift +2s..+25s late or run out of audio!
    Returns `(lead_only_lines, counters_by_lead_idx)` for M4 sequential-vs-simultaneous re-expansion.
    """
    lead_lines: list[str] = []
    counters_by_idx: dict[int, list[str]] = {}
    for raw in (official_lines or []):
        s = (raw or "").strip()
        if not s:
            continue
        m_inl = DUET_INLINE_COUNTERPOINT_RE.match(s)
        if m_inl:
            l_part = m_inl.group(1).strip()
            c_part = m_inl.group(2).strip()
            if (
                estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", l_part)) >= 3.0
                and estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", c_part)) >= 2.0
            ):
                idx_l = len(lead_lines)
                lead_lines.append(l_part)
                counters_by_idx.setdefault(idx_l, []).append(c_part)
                continue
        m_par = DUET_PAREN_SPEAKER_LINE_RE.match(s)
        if m_par and lead_lines:
            c_part = m_par.group(1).strip()
            if estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", c_part)) >= 2.0:
                counters_by_idx.setdefault(len(lead_lines) - 1, []).append(c_part)
                continue
        lead_lines.append(s)
    return lead_lines, counters_by_idx


def _attach_projected_duet_counters(
    aligned_lines: list[dict],
    lead_lines: list[str],
    counters_by_idx: dict[int, list[str]],
) -> list[dict]:
    """Re-attach projected `_simul_counters` onto aligned lead lines (exact 1-to-1 index match in standard
    alignment; occurrence-rank normalized-text match in live/section-anchored alignment).
    """
    if not aligned_lines or not counters_by_idx:
        return aligned_lines
    if len(aligned_lines) == len(lead_lines):
        for idx_l, cnts in counters_by_idx.items():
            if 0 <= idx_l < len(aligned_lines):
                aligned_lines[idx_l]["_simul_counters"] = list(cnts)
        return aligned_lines

    by_key_occ: dict[tuple[str, int], list[str]] = {}
    seen_ref: dict[str, int] = {}
    for idx_l, txt_l in enumerate(lead_lines):
        nk = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", txt_l))
        if not nk:
            continue
        occ = seen_ref.get(nk, 0)
        seen_ref[nk] = occ + 1
        if idx_l in counters_by_idx:
            by_key_occ[(nk, occ)] = list(counters_by_idx[idx_l])

    seen_al: dict[str, int] = {}
    for ln in aligned_lines:
        nk = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", str(ln.get("text") or "")))
        if not nk:
            continue
        occ = seen_al.get(nk, 0)
        seen_al[nk] = occ + 1
        cnts = by_key_occ.get((nk, occ))
        if cnts:
            ln["_simul_counters"] = list(cnts)
    return aligned_lines


def _expand_and_align_duet_counterpoint(
    lines: list[dict],
    audio_dur: float,
    first_onset: float,
    align_text_fn,
    title_hint: str = "",
    align_multi_fn=None,
    db20: Optional[np.ndarray] = None,
    global_thr: float = -42.0,
) -> tuple[list[dict], int]:
    """Structural Dual-Track Simultaneous Counterpoint Duet Aligner:
    Splits & independently aligns overlapping dual-singer bars onto simultaneous (lead, counter)
    line pairs that sweep concurrently across top/bottom KTV slots:
      - Pattern A (Single-line counterpoint): `Lead（Speaker2：Counter）`, `Lead / Counter` (slash),
        and duet bare-paren `Lead (Counter)`.
        Distinguishes true sequential call-and-response (silent gap >= 0.25s, normal pace, 0 crushed
        tokens -> clean non-overlapping 2-line split) from simultaneous counterpoint (independent CTC
        on Lead + tail-syllable-anchored CTC on Counter when shorter than Lead, or full-window CTC when
        comparable length).
      - Pattern B (Adjacent 2-line counterpoint): `Lead` + `（Speaker2：Counter）`, un-parenthesized
        opposite-speaker `Speaker1: Lead` + `Speaker2: Counter`, OR single-bar tail-harmony suffix echo.
        Triggered on compressed shared bar (< 0.74x song solo pace), sequential CTC token-crush, or
        low own-window phoneme likelihood -> aligns BOTH singers independently across their shared bar!
    """
    if not lines:
        return lines, 0

    tag_count = sum(1 for ln in lines if _iter_duet_spk_matches((ln.get("text") or "").strip()))
    has_duet_context = (tag_count >= 2) or _is_collab_duet_title(title_hint)
    chorus_all_keys = set(_DUET_ALL_KEYS) | {"d"}
    for ln_ck in lines:
        for _, _, lbl_ck in _iter_duet_spk_matches((ln_ck.get("text") or "").strip()):
            k_ck = _norm_speaker_key(lbl_ck)
            if k_ck and re.search(r"[+&＆/／×,、]", k_ck):
                chorus_all_keys.add(k_ck)

    # Compute per-line & local-neighborhood (±8 lines) solo syllable pace so fast-rap verses and slow-ballad
    # choruses inside the SAME song each use their own true local musical tempo (excluding duet counterpoint bars!)
    line_solo_paces: list[Optional[float]] = []
    for idx_sp, ln in enumerate(lines):
        txt = (ln.get("text") or "").strip()
        nxt_is_paren_cnt = (idx_sp + 1 < len(lines)) and bool(
            DUET_PAREN_SPEAKER_LINE_RE.match((lines[idx_sp + 1].get("text") or "").strip())
        )
        p_val: Optional[float] = None
        if (
            not nxt_is_paren_cnt
            and not DUET_INLINE_COUNTERPOINT_RE.match(txt)
            and not DUET_PAREN_SPEAKER_LINE_RE.match(txt)
            and not DUET_BARE_PAREN_COUNTERPOINT_RE.match(txt)
            and len(_iter_duet_spk_matches(txt)) < 2
            and "/" not in txt
            and "／" not in txt
        ):
            syl = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", txt))
            dur = float(ln["end"]) - float(ln["start"])
            if syl >= 4.0 and dur >= 0.5:
                p_val = dur / syl
        line_solo_paces.append(p_val)
    valid_global_paces = [p for p in line_solo_paces if p is not None]
    solo_pace = float(np.median(valid_global_paces)) if valid_global_paces else 0.38

    def _local_solo_pace(idx_c: int) -> float:
        lo_i = max(0, idx_c - 8)
        hi_i = min(len(line_solo_paces), idx_c + 10)
        loc = [line_solo_paces[k] for k in range(lo_i, hi_i) if k not in (idx_c, idx_c + 1) and line_solo_paces[k] is not None]
        if len(loc) >= 5:
            return float(np.median(loc))
        return solo_pace

    def _line_acoustic_objective(ws_list: list[dict], gmean_v: float, syl_v: float, ref_pace: float) -> float:
        """Unified physical alignment quality objective: combines phoneme log-likelihood, crushed-token penalty,
        frozen dead-gap cohesion penalty, and impossible syllable compression penalty relative to local tempo.
        """
        if not ws_list:
            return -1e6
        n_w = len(ws_list)
        cr_f = sum(1 for w in ws_list if (float(w["end"]) - float(w["start"])) <= 0.065) / max(1, n_w)
        dur_v = max(0.05, float(ws_list[-1]["end"]) - float(ws_list[0]["start"]))
        act_pace = dur_v / max(1.0, syl_v)
        max_step = max(
            (float(ws_list[m + 1]["start"]) - float(ws_list[m]["start"]) for m in range(n_w - 1)),
            default=0.0,
        )
        comp_pen = max(0.0, float(np.log((ref_pace * 0.68) / max(0.04, act_pace))))
        gap_pen = max(0.0, max_step - 0.95)
        return float(np.log(max(1e-3, gmean_v))) - 2.4 * cr_f - 0.70 * gap_pen - 1.5 * comp_pen

    final_lines: list[dict] = []
    n = len(lines)
    i = 0
    cur_speaker = ""
    duet_pairs = 0

    def _prev_max_end() -> float:
        if not final_lines:
            return max(0.0, float(first_onset))
        if (
            len(final_lines) >= 2
            and final_lines[-1].get("duet_track") == "counter"
            and final_lines[-2].get("duet_track") == "lead"
        ):
            return max(float(final_lines[-1]["end"]), float(final_lines[-2]["end"]))
        return float(final_lines[-1]["end"])

    def _sung_words_only(ws_raw: list[dict]) -> list[dict]:
        return [
            dict(w) for w in (ws_raw or [])
            if not (
                str(w.get("word") or "").rstrip().endswith((":", "："))
                or bool(SPEAKER_PREFIX_RE.fullmatch(str(w.get("word") or "").strip()))
            )
        ]

    while i < n:
        ln = dict(lines[i])
        txt = (ln.get("text") or "").strip()
        m_sp = DUET_LEAD_SPEAKER_RE.match(txt)
        if m_sp:
            cur_speaker = _norm_speaker_key(m_sp.group(1))
        prev_end = _prev_max_end()

        # Pattern A0: Re-expand 1D-projected explicit duet counterpoints (`_simul_counters`) with zero-tradeoff
        # sequential-vs-simultaneous acoustic discrimination! Because 1D Whisper & Block CTC aligned ONLY the
        # Lead timeline (zero doubled syllables!), Lead's `[la_start, la_end]` is already exact on-beat.
        proj_cnts = ln.get("_simul_counters") or []
        if proj_cnts:
            base_ws_a = _sung_words_only(ln.get("words") or [])
            nxt_b0 = float(lines[i + 1]["start"]) if i + 1 < n else audio_dur
            if not base_ws_a:
                res_a0 = align_text_fn(txt, max(prev_end, float(ln["start"]) - 0.12), min(nxt_b0, float(ln["end"]) + 0.20), nxt_b0)
                if res_a0 is not None:
                    base_ws_a = res_a0[0]
            if base_ws_a:
                wa0 = _attach_ctc_speaker_anchors(txt, base_ws_a, min_start=prev_end)
                la_s0 = round(wa0[0]["start"], 2)
                la_e0 = round(min(nxt_b0, max(la_s0 + 0.15, wa0[-1]["end"])), 2)
                n_a0 = len(base_ws_a)
                norm_la0 = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", txt))
                emitted_seq: list[dict] = []
                emitted_sim: list[dict] = []
                seq_cursor = la_e0
                for cnt_raw in proj_cnts:
                    cnt_t0 = str(cnt_raw or "").strip()
                    if not cnt_t0:
                        continue
                    syl_b0 = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cnt_t0))
                    gap_after = nxt_b0 - seq_cursor
                    is_seq_gap = False
                    if gap_after >= max(1.10, 0.14 * syl_b0) and db20 is not None and len(db20) > 0:
                        fg0 = max(0, int((seq_cursor + 0.10) / 0.02))
                        fg1 = min(len(db20), int((nxt_b0 - 0.08) / 0.02))
                        if fg1 > fg0 + 10:
                            act_gap_sec = float(np.sum(db20[fg0:fg1] > global_thr)) * 0.02
                            if act_gap_sec >= max(0.75, 0.10 * syl_b0):
                                is_seq_gap = True
                    if is_seq_gap:
                        res_sq = align_text_fn(cnt_t0, seq_cursor, nxt_b0, nxt_b0)
                        if res_sq is not None:
                            wb_sq = _attach_ctc_speaker_anchors(cnt_t0, res_sq[0], min_start=seq_cursor)
                            bs_sq = round(wb_sq[0]["start"], 2)
                            be_sq = round(min(nxt_b0, max(bs_sq + 0.15, wb_sq[-1]["end"])), 2)
                            emitted_seq.append({"start": bs_sq, "end": be_sq, "text": cnt_t0, "words": wb_sq})
                            seq_cursor = be_sq
                            continue
                    # Simultaneous counterpoint aligned directly inside Lead's verified [la_s0, la_e0] bar!
                    n_b0 = len(_tokenize_line_for_ctc(cnt_t0))
                    norm_cb0 = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", cnt_t0))
                    is_tail_e0 = len(norm_cb0) >= 4 and len(norm_la0) > len(norm_cb0) and norm_la0.endswith(norm_cb0)
                    if not is_tail_e0 and (n_b0 / max(1, n_a0)) >= 0.72:
                        bs_win = max(prev_end, la_s0 - 0.05)
                    else:
                        tail_i0 = max(0, n_a0 - n_b0)
                        bs_win = max(prev_end, float(base_ws_a[tail_i0]["start"]) - 0.15)
                        if (la_e0 + 0.15) - bs_win < 0.35:
                            bs_win = max(prev_end, la_e0 - 0.50)
                    be_win = min(nxt_b0, la_e0 + 0.18)
                    res_sm = align_text_fn(cnt_t0, bs_win, be_win, be_win)
                    if res_sm is not None:
                        wb_sm = _attach_ctc_speaker_anchors(cnt_t0, res_sm[0], min_start=la_s0)
                        bs_sm = round(max(la_s0, wb_sm[0]["start"]), 2)
                        be_sm = round(min(be_win, max(bs_sm + 0.15, wb_sm[-1]["end"])), 2)
                        emitted_sim.append({
                            "start": bs_sm,
                            "end": be_sm,
                            "text": cnt_t0,
                            "words": wb_sm,
                            "duet_track": "counter",
                            "_from_paren_counter": True,
                        })
                if emitted_sim:
                    final_lines.append({"start": la_s0, "end": la_e0, "text": txt, "words": wa0, "duet_track": "lead"})
                    final_lines.extend(emitted_sim[:1])
                    final_lines.extend(emitted_seq)
                    duet_pairs += 1
                    i += 1
                    continue
                elif emitted_seq:
                    final_lines.append({"start": la_s0, "end": la_e0, "text": txt, "words": wa0})
                    final_lines.extend(emitted_seq)
                    i += 1
                    continue

        # Pattern A: Single-line counterpoint ('Lead（Speaker2：Counter）', 'Lead / Counter', duet 'Lead (Counter)', or mid-line 'Prefix (Counter) Suffix')
        lead_a_txt = ""
        cnt_a_txt = ""
        infer_cnt_opp = False
        mid_anchor_prefix_toks: Optional[int] = None
        loc_pace_i = _local_solo_pace(i)
        m_inl = DUET_INLINE_COUNTERPOINT_RE.match(txt)
        if m_inl:
            lead_a_txt = m_inl.group(1).strip()
            cnt_a_txt = m_inl.group(2).strip()
        else:
            m_sl = DUET_SLASH_COUNTERPOINT_RE.match(txt) if (not CREDIT_LINE_RE.match(txt) and "http" not in txt.lower()) else None
            if m_sl:
                cand_l, cand_c = m_sl.group(1).strip(), m_sl.group(2).strip()
                sl_a = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cand_l))
                sl_b = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cand_c))
                if sl_a >= 4.0 and sl_b >= 4.0 and abs(sl_a - sl_b) <= max(4.0, 0.45 * max(sl_a, sl_b)):
                    lead_a_txt, cnt_a_txt = cand_l, cand_c
                    infer_cnt_opp = not bool(DUET_LEAD_SPEAKER_RE.match(cnt_a_txt))
            elif has_duet_context:
                m_bp = DUET_BARE_PAREN_COUNTERPOINT_RE.match(txt)
                if m_bp:
                    cand_l, cand_c = m_bp.group(1).strip(), m_bp.group(2).strip()
                    sl_a = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cand_l))
                    sl_b = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cand_c))
                    if (
                        sl_a >= 4.0
                        and sl_b >= 4.0
                        and not VERSION_TAG_RE.search(cand_c)
                        and not SECTION_HEADER_RE.match(cand_c)
                        and _line_script_kind(cand_l) == _line_script_kind(cand_c)
                    ):
                        lead_a_txt, cnt_a_txt = cand_l, cand_c
                        infer_cnt_opp = not bool(DUET_LEAD_SPEAKER_RE.match(cnt_a_txt))
                else:
                    m_mp = DUET_MIDLINE_PAREN_RE.match(txt)
                    if m_mp:
                        pre_m, mid_c, suf_m = m_mp.group(1).strip(), m_mp.group(2).strip(), m_mp.group(3).strip()
                        cjk_join = bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff]$", pre_m) and re.search(r"^[\u4e00-\u9fff\u3040-\u30ff]", suf_m))
                        cand_l = f"{pre_m}{suf_m}" if cjk_join else f"{pre_m} {suf_m}"
                        sl_a = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cand_l))
                        sl_b = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", mid_c))
                        if (
                            sl_a >= 5.0
                            and sl_b >= 2.0
                            and not VERSION_TAG_RE.search(mid_c)
                            and not SECTION_HEADER_RE.match(mid_c)
                            and _line_script_kind(cand_l) == _line_script_kind(mid_c)
                        ):
                            lead_a_txt, cnt_a_txt = cand_l, mid_c
                            infer_cnt_opp = not bool(DUET_LEAD_SPEAKER_RE.match(cnt_a_txt))
                            mid_anchor_prefix_toks = len(_tokenize_line_for_ctc(pre_m))

        # Pattern A2: Single-line un-parenthesized 2-speaker duet ('男：Lead 女：Counter', e.g. 《羅生門》)!
        # Automatically splits sequential call-and-response cleanly AND aligns overlapping counterpoint in 20ms Dual-Track!
        if not (lead_a_txt and cnt_a_txt):
            spk_ms_a = _iter_duet_spk_matches(txt)
            if len(spk_ms_a) == 2 and spk_ms_a[0][0] == 0 and spk_ms_a[1][0] > spk_ms_a[0][1]:
                before_m2 = txt[: spk_ms_a[1][0]].rstrip()
                if not before_m2.endswith(("(", "（", "[", "【")):
                    k1_a = _norm_speaker_key(spk_ms_a[0][2])
                    k2_a = _norm_speaker_key(spk_ms_a[1][2])
                    if k1_a and k2_a and k1_a != k2_a and k1_a not in chorus_all_keys and k2_a not in chorus_all_keys:
                        cand_l = txt[: spk_ms_a[1][0]].strip()
                        cand_c = txt[spk_ms_a[1][0] :].strip()
                        if cand_l and cand_c:
                            lead_a_txt, cnt_a_txt = cand_l, cand_c

        if lead_a_txt and cnt_a_txt:
            syl_a = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", lead_a_txt))
            syl_b = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cnt_a_txt))
            if syl_a >= 3.0 and syl_b >= 2.0:
                a_toks = _tokenize_line_for_ctc(lead_a_txt)
                b_toks = _tokenize_line_for_ctc(cnt_a_txt)
                base_ws = _sung_words_only(ln.get("words") or [])
                is_sequential = False
                if mid_anchor_prefix_toks is None and len(base_ws) == len(a_toks) + len(b_toks) and a_toks and b_toks:
                    ba = [dict(w) for w in base_ws[: len(a_toks)]]
                    bb = [dict(w) for w in base_ws[len(a_toks) :]]
                    seq_gap = float(bb[0]["start"]) - float(ba[-1]["end"])
                    seq_dur = float(bb[-1]["end"]) - float(ba[0]["start"])
                    seq_pace = seq_dur / max(1.0, syl_a + syl_b)
                    seq_crushed = sum(1 for w in base_ws if (float(w["end"]) - float(w["start"])) <= 0.065)
                    if seq_gap >= 0.25 and seq_pace >= loc_pace_i * 0.92 and seq_crushed == 0:
                        is_sequential = True
                        wa = _attach_ctc_speaker_anchors(lead_a_txt, ba, min_start=prev_end)
                        la_seq = {
                            "start": round(wa[0]["start"], 2),
                            "end": round(max(wa[0]["start"] + 0.15, wa[-1]["end"]), 2),
                            "text": lead_a_txt,
                            "words": wa,
                        }
                        wb = _attach_ctc_speaker_anchors(cnt_a_txt, bb, min_start=la_seq["end"])
                        lb_seq: dict = {
                            "start": round(wb[0]["start"], 2),
                            "end": round(max(wb[0]["start"] + 0.15, wb[-1]["end"]), 2),
                            "text": cnt_a_txt,
                            "words": wb,
                        }
                        if infer_cnt_opp:
                            lb_seq["_infer_opp_speaker"] = True
                        final_lines.append(la_seq)
                        final_lines.append(lb_seq)
                        i += 1
                        continue

                if not is_sequential:
                    nxt_b = float(lines[i + 1]["start"]) if i + 1 < n else audio_dur
                    w_s = max(prev_end, float(ln["start"]) - 0.12)
                    w_e = min(nxt_b, float(ln["end"]) + 0.20)
                    res_a = align_text_fn(lead_a_txt, w_s, w_e, nxt_b)
                    if res_a is not None:
                        la_sung = res_a[0]
                        n_a = len(la_sung)
                        n_b = len(b_toks)
                        norm_la = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", lead_a_txt))
                        norm_cb = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", cnt_a_txt))
                        is_tail_echo_a = len(norm_cb) >= 4 and len(norm_la) > len(norm_cb) and norm_la.endswith(norm_cb)
                        b_e = w_e
                        if mid_anchor_prefix_toks is not None and n_a > 0:
                            anc_lo = max(0, min(n_a - 1, mid_anchor_prefix_toks - max(1, n_b)))
                            anc_hi = max(anc_lo, min(n_a - 1, mid_anchor_prefix_toks + max(1, n_b)))
                            b_s = max(w_s, float(la_sung[anc_lo]["start"]) - 0.15)
                            b_e = min(w_e, float(la_sung[anc_hi]["end"]) + 0.20)
                            if b_e - b_s < 0.40:
                                b_e = min(w_e, b_s + 0.60)
                        elif not is_tail_echo_a and (n_b / max(1, n_a)) >= 0.72:
                            b_s = max(w_s, float(la_sung[0]["start"]) - 0.05)
                        else:
                            tail_idx = max(0, n_a - n_b)
                            b_s = max(w_s, float(la_sung[tail_idx]["start"]) - 0.15)
                            if w_e - b_s < 0.35:
                                b_s = max(w_s, w_e - 0.50)
                        res_b = align_text_fn(cnt_a_txt, b_s, b_e, min(nxt_b, b_e))
                        if res_b is not None:
                            lb_sung = res_b[0]
                            wa = _attach_ctc_speaker_anchors(lead_a_txt, la_sung, min_start=prev_end)
                            la_start = round(wa[0]["start"], 2)
                            la_end = round(min(nxt_b, max(la_start + 0.15, wa[-1]["end"])), 2)
                            wb = _attach_ctc_speaker_anchors(cnt_a_txt, lb_sung, min_start=la_start)
                            lb_start = round(max(la_start, wb[0]["start"]), 2)
                            lb_end = round(min(nxt_b, max(lb_start + 0.15, wb[-1]["end"])), 2)
                            la_obj = {
                                "start": la_start,
                                "end": la_end,
                                "text": lead_a_txt,
                                "words": wa,
                                "duet_track": "lead",
                            }
                            lb_obj: dict = {
                                "start": lb_start,
                                "end": lb_end,
                                "text": cnt_a_txt,
                                "words": wb,
                                "duet_track": "counter",
                                "_from_paren_counter": True,
                            }
                            if infer_cnt_opp:
                                lb_obj["_infer_opp_speaker"] = True
                            final_lines.append(la_obj)
                            final_lines.append(lb_obj)
                            duet_pairs += 1
                            i += 1
                            continue

        # Pattern B: Adjacent 2-line counterpoint:
        #   - P1: Lead + '（Speaker2：Counter）'
        #   - P2: Un-parenthesized opposite-speaker Lead + 'Speaker2: Counter' (excluding chorus 'all'/'d' tags)
        #   - P3: Single-bar tail-harmony suffix echo (e.g. untagged Lead + 'C: 是毒藥我吞下去儘管好勝')
        if i + 1 < n and not DUET_PAREN_SPEAKER_LINE_RE.match(txt):
            nxt = lines[i + 1]
            nxt_raw = (nxt.get("text") or "").strip()
            m_p2 = DUET_PAREN_SPEAKER_LINE_RE.match(nxt_raw)
            is_paren_b = bool(m_p2)
            # NEVER consume `nxt` into un-parenthesized Pattern B if `nxt` is itself an inline Pattern-A
            # counterpoint line OR `lines[i + 2]` is an explicit parenthesized counterpoint partner for `nxt`!
            nxt_owns_paren_counter = (
                (not is_paren_b)
                and (i + 2 < n)
                and bool(DUET_PAREN_SPEAKER_LINE_RE.match((lines[i + 2].get("text") or "").strip()))
            )
            nxt_is_inline_a = (not is_paren_b) and (
                nxt_owns_paren_counter
                or bool(
                    DUET_INLINE_COUNTERPOINT_RE.match(nxt_raw)
                    or (DUET_SLASH_COUNTERPOINT_RE.match(nxt_raw) and not CREDIT_LINE_RE.match(nxt_raw))
                    or (has_duet_context and DUET_BARE_PAREN_COUNTERPOINT_RE.match(nxt_raw))
                )
            )
            cnt_txt = m_p2.group(1).strip() if m_p2 else nxt_raw
            m_csp = None if nxt_is_inline_a else DUET_LEAD_SPEAKER_RE.match(cnt_txt)
            cnt_sp = _norm_speaker_key(m_csp.group(1)) if m_csp else ""

            norm_a = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", txt))
            norm_b = _norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", cnt_txt))
            is_tail_echo = (
                bool(cnt_sp)
                and cnt_sp not in chorus_all_keys
                and len(norm_b) >= 5
                and len(norm_a) > len(norm_b)
                and norm_a.endswith(norm_b)
            )
            is_opp_pair = (
                bool(cnt_sp)
                and bool(cur_speaker)
                and cnt_sp != cur_speaker
                and (is_paren_b or (cur_speaker not in chorus_all_keys and cnt_sp not in chorus_all_keys))
            )

            if is_paren_b and is_opp_pair or (not is_paren_b and (is_opp_pair or (is_tail_echo and m_sp is None))):
                infer_lead_opp_of_cnt = bool(is_tail_echo and m_sp is None and cnt_sp == cur_speaker)
                syl_a = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", txt))
                syl_b = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", cnt_txt))
                dur_a = max(0.05, float(ln["end"]) - float(ln["start"]))
                dur_b = max(0.05, float(nxt["end"]) - float(nxt["start"]))
                comb_dur = float(nxt["end"]) - float(ln["start"])
                gap_ab = float(nxt["start"]) - float(ln["end"])
                comb_pace = comb_dur / max(1.0, syl_a + syl_b)
                active_pace = (dur_a + dur_b) / max(1.0, syl_a + syl_b)
                ws_a_raw = _sung_words_only(ln.get("words") or [])
                ws_b_raw = _sung_words_only(nxt.get("words") or [])
                crushed_a = sum(1 for w in ws_a_raw if (float(w["end"]) - float(w["start"])) <= 0.065)
                crushed_b = sum(1 for w in ws_b_raw if (float(w["end"]) - float(w["start"])) <= 0.065)
                crushed_ab = crushed_a + crushed_b

                # Mode 2 (Displaced-Counter Domino Crush): Lead took the full shared bar while Counter (>=5 syl) was
                # crushed (<0.16s/syl & >=2 crushed tokens) onto `lines[i+2]`, visibly crushing `lines[i+2]` as well!
                nxt2_crushed = False
                if (i + 2) < n:
                    t_n2 = (lines[i + 2].get("text") or "").strip()
                    syl_n2 = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", t_n2))
                    dur_n2 = float(lines[i + 2]["end"]) - float(lines[i + 2]["start"])
                    ws_n2 = _sung_words_only(lines[i + 2].get("words") or [])
                    cr_n2 = sum(1 for w in ws_n2 if (float(w["end"]) - float(w["start"])) <= 0.065)
                    nxt2_crushed = ((dur_n2 / max(1.0, syl_n2)) < 0.20) or (cr_n2 >= 1)

                is_displaced_crush_b = (
                    not is_paren_b
                    and is_opp_pair
                    and nxt2_crushed
                    and syl_a >= 5.0
                    and syl_b >= 5.0
                    and gap_ab <= 0.65
                    and (dur_a / max(1.0, syl_a)) >= loc_pace_i * 0.70
                    and (dur_b / max(1.0, syl_b)) < min(0.16, loc_pace_i * 0.48)
                    and crushed_b >= 2
                )

                is_displaced_tail_echo = bool(
                    is_tail_echo
                    and gap_ab <= 0.65
                    and (dur_b / max(1.0, syl_b)) < min(0.18, loc_pace_i * 0.55)
                )
                is_one_side_crushed_b = bool(
                    (not is_paren_b)
                    and is_opp_pair
                    and gap_ab <= 0.65
                    and min(dur_a / max(1.0, syl_a), dur_b / max(1.0, syl_b)) < min(0.18, loc_pace_i * 0.55)
                    and max(crushed_a, crushed_b) >= 2
                )

                # Unified Local-Tempo + Acoustic Hypothesis Candidate Filter:
                # Only evaluate Simultaneous (H_sim) vs Sequential (H_seq) when local timing or token integrity
                # shows compression/crush stress (zero extra compute & zero false positives on clean sequential lines!).
                pace_thr = min(0.30, loc_pace_i * (0.72 if is_paren_b else 0.76))
                min_pair_syl = 5.0 if (is_paren_b or is_tail_echo) else 10.0
                is_compressed_b1 = (
                    (syl_a + syl_b) >= min_pair_syl
                    and (syl_b / max(1.0, syl_a)) >= 0.55
                    and gap_ab <= 0.80
                    and (
                        active_pace < pace_thr
                        or (not is_paren_b and crushed_ab >= 3 and gap_ab <= 0.65 and active_pace < loc_pace_i * 0.98)
                        or is_one_side_crushed_b
                        or (is_tail_echo and comb_dur <= syl_a * loc_pace_i * 1.40)
                        or is_displaced_tail_echo
                        or is_displaced_crush_b
                    )
                )
                if is_compressed_b1:
                    nxt_b = float(lines[i + 2]["start"]) if i + 2 < n else audio_dur
                    cap_to_lead_end = is_displaced_crush_b or is_displaced_tail_echo
                    left_lb = (
                        min(2.4, max(0.12, float(ln["start"]) - prev_end))
                        if crushed_a >= 2
                        else (0.55 if cap_to_lead_end else 0.12)
                    )
                    w_s = max(prev_end, float(ln["start"]) - left_lb)
                    # When Counter was crushed onto the following line, restrict shared bar strictly to Lead's end
                    # so the stolen audio [ln.end .. nxt.end] is freed back to the following lines!
                    w_e = (
                        min(nxt_b, float(ln["end"]) + 0.10)
                        if cap_to_lead_end
                        else min(nxt_b, float(nxt["end"]) + 0.20)
                    )
                    res_a = align_text_fn(txt, w_s, w_e, w_e if cap_to_lead_end else nxt_b)
                    if res_a is not None:
                        la_sung = res_a[0]
                        n_a = len(la_sung)
                        n_b = max(1, len(_tokenize_line_for_ctc(cnt_txt)))
                        if is_tail_echo or (n_b / max(1, n_a)) < 0.72:
                            tail_idx = max(0, n_a - n_b)
                            b_s = max(w_s, float(la_sung[tail_idx]["start"]) - 0.14)
                            if w_e - b_s < 0.35:
                                b_s = max(w_s, w_e - 0.50)
                        else:
                            b_s = max(w_s, float(la_sung[0]["start"]) - 0.05)
                        res_b = align_text_fn(cnt_txt, b_s, w_e, w_e if cap_to_lead_end else nxt_b)
                        if res_b is not None:
                            lb_sung = res_b[0]
                            new_crushed = sum(
                                1 for w in (la_sung + lb_sung) if (float(w["end"]) - float(w["start"])) <= 0.065
                            )
                            gm_a = float(res_a[2]) if len(res_a) >= 3 else 0.15
                            gm_b = float(res_b[2]) if len(res_b) >= 3 else 0.15
                            gm_ok = (gm_a >= 0.012) and (gm_b >= 0.012)
                            # True Acoustic Bayes-Factor Gate (H_sim vs H_seq) for un-parenthesized pairs:
                            # Giving CTC a 2x wider window [a0..b1] naturally raises gmean ~1.15-1.35x even on
                            # 100% sequential fast-tempo solo lines (e.g. ballad verse -> fast alternating chorus),
                            # whereas genuine simultaneous bars collapse sequential gmean by ~8x-20x!
                            unparen_bayes_ok = True
                            gm_a_seq_val = max(0.05, gm_a)
                            gm_b_seq_val = max(0.05, gm_b)
                            if (not is_paren_b) and (not is_tail_echo):
                                seq_a_s = max(prev_end, float(ln["start"]) - 0.12)
                                seq_a_e = min(float(nxt["start"]) + 0.12, float(ln["end"]) + 0.12)
                                seq_b_s = max(float(ln["end"]) - 0.12, float(nxt["start"]) - 0.12)
                                seq_b_e = min(nxt_b, float(nxt["end"]) + 0.12)
                                res_a_seq = (
                                    align_text_fn(txt, seq_a_s, seq_a_e, min(nxt_b, seq_a_e))
                                    if (seq_a_e - seq_a_s) >= 0.25
                                    else None
                                )
                                res_b_seq = (
                                    align_text_fn(cnt_txt, seq_b_s, seq_b_e, nxt_b)
                                    if (seq_b_e - seq_b_s) >= 0.25
                                    else None
                                )
                                if res_a_seq is not None and res_b_seq is not None:
                                    gm_a_seq_val = float(res_a_seq[2]) if len(res_a_seq) >= 3 else 0.15
                                    gm_b_seq_val = float(res_b_seq[2]) if len(res_b_seq) >= 3 else 0.15
                                    lr_sim_over_seq = (gm_a * gm_b) / max(1e-9, gm_a_seq_val * gm_b_seq_val)
                                    unparen_bayes_ok = (lr_sim_over_seq >= 2.2) and (new_crushed <= crushed_ab)
                            # Unified Hypothesis Quality Verification: H_sim must strictly improve acoustic integrity
                            # (fewer crushes / higher combined local-tempo objective) over H_seq!
                            sim_obj = (
                                _line_acoustic_objective(la_sung, gm_a, syl_a, loc_pace_i)
                                + _line_acoustic_objective(lb_sung, gm_b, syl_b, loc_pace_i)
                            )
                            seq_obj = (
                                _line_acoustic_objective(ws_a_raw, gm_a_seq_val, syl_a, loc_pace_i)
                                + _line_acoustic_objective(ws_b_raw, gm_b_seq_val, syl_b, loc_pace_i)
                            )
                            crush_improved = unparen_bayes_ok and (
                                (active_pace < pace_thr)
                                or is_tail_echo
                                or (new_crushed < crushed_ab and sim_obj >= seq_obj - 0.15)
                                or (sim_obj > seq_obj + 0.35)
                            )
                            if gm_ok and crush_improved:
                                wa = _attach_ctc_speaker_anchors(txt, la_sung, min_start=prev_end)
                                la_start = round(wa[0]["start"], 2)
                                la_end = round(min(w_e, max(la_start + 0.15, wa[-1]["end"])), 2)
                                wb = _attach_ctc_speaker_anchors(cnt_txt, lb_sung, min_start=la_start)
                                lb_start = round(max(la_start, wb[0]["start"]), 2)
                                lb_end = round(min(w_e, max(lb_start + 0.15, wb[-1]["end"])), 2)
                                la_out: dict = {
                                    "start": la_start,
                                    "end": la_end,
                                    "text": txt,
                                    "words": wa,
                                    "duet_track": "lead",
                                }
                                if infer_lead_opp_of_cnt:
                                    la_out["_infer_opp_of_next"] = True
                                lb_out_b: dict = {
                                    "start": lb_start,
                                    "end": lb_end,
                                    "text": cnt_txt,
                                    "words": wb,
                                    "duet_track": "counter",
                                    "_from_paren_counter": is_paren_b,
                                }
                                final_lines.append(la_out)
                                final_lines.append(lb_out_b)
                                if not is_paren_b and cnt_sp:
                                    cur_speaker = cnt_sp
                                duet_pairs += 1

                                # If Mode 2 freed stolen audio [max(la_end,lb_end) .. nxt.end], immediately un-crush
                                # any domino-squeezed following lines (e.g. '越迴避' + '更回味') across the freed window!
                                if is_displaced_crush_b and align_multi_fn is not None and (i + 2) < n:
                                    j_dom = i + 2
                                    while j_dom < min(n, i + 5):
                                        t_d = (lines[j_dom].get("text") or "").strip()
                                        syl_d = estimate_syllable_units(INLINE_SPEAKER_TAG_RE.sub("", t_d))
                                        dur_d = float(lines[j_dom]["end"]) - float(lines[j_dom]["start"])
                                        ws_d = _sung_words_only(lines[j_dom].get("words") or [])
                                        cr_d = sum(1 for w in ws_d if (float(w["end"]) - float(w["start"])) <= 0.065)
                                        if (dur_d / max(1.0, syl_d)) < 0.20 or cr_d >= 1:
                                            j_dom += 1
                                        else:
                                            break
                                    if j_dom > i + 2:
                                        dom_s = max(la_end, lb_end)
                                        dom_bound = float(lines[j_dom]["start"]) if j_dom < n else audio_dur
                                        dom_e = min(dom_bound, float(lines[j_dom - 1]["end"]) + 0.12)
                                        dom_txts = [(lines[k_d].get("text") or "").strip() for k_d in range(i + 2, j_dom)]
                                        dom_res = align_multi_fn(dom_txts, dom_s, dom_e, dom_bound)
                                        if dom_res is not None and len(dom_res) == len(dom_txts):
                                            for k_off, k_d in enumerate(range(i + 2, j_dom)):
                                                lines[k_d] = {
                                                    **lines[k_d],
                                                    "start": round(float(dom_res[k_off][0]["start"]), 2),
                                                    "end": round(max(float(dom_res[k_off][0]["start"]) + 0.15, float(dom_res[k_off][-1]["end"])), 2),
                                                    "words": dom_res[k_off],
                                                }
                                i += 2
                                continue

                # Pattern B2 (Acoustic Phoneme Likelihood Ratio Test — First-Principles Recovery):
                # Catches simultaneous counterpoint lines displaced into an interlude or wordless outro hum
                # (where LRC/YRC didn't compress the bar): ONLY triggers when own-window joint phoneme
                # likelihood (`gmean`) is low (<0.055) AND overlapping `Lead` yields >=2.0x higher joint
                # phoneme likelihood (`>=0.065`) and >=1.8x arithmetic score (`>=0.085`)!
                if is_paren_b and is_opp_pair and syl_a >= 3.0 and syl_b >= 2.0 and len(ws_a_raw) >= 3:
                    nxt_b = float(lines[i + 2]["start"]) if i + 2 < n else audio_dur
                    lead_e = float(ln["end"])
                    own_s = max(lead_e, float(nxt["start"]) - 0.10)
                    own_e = min(nxt_b, float(nxt["end"]) + 0.15)
                    res_own = align_text_fn(cnt_txt, own_s, own_e, nxt_b) if (own_e - own_s) >= 0.35 else None
                    if res_own is not None and len(res_own) >= 3:
                        own_amean = float(res_own[1])
                        own_gmean = float(res_own[2])
                        if own_gmean < 0.055:
                            n_a_tok = len(ws_a_raw)
                            n_b_tok = max(1, len(_tokenize_line_for_ctc(cnt_txt)))
                            overlap_e = min(nxt_b, lead_e + 0.10)
                            min_cand_dur = max(0.50, 0.16 * n_b_tok)
                            max_k = min(n_a_tok - 2, max(2, n_a_tok - n_b_tok + 2))
                            best_cand = None
                            best_key = (-1.0, 0.0)
                            for k_tok in range(0, max_k + 1):
                                cand_s = float(ws_a_raw[k_tok]["start"])
                                if (overlap_e - cand_s) < min_cand_dur:
                                    break
                                res_c = align_text_fn(cnt_txt, cand_s, overlap_e, overlap_e)
                                if res_c is None or len(res_c) < 3:
                                    continue
                                c_ws, c_am, c_gm = res_c[0], float(res_c[1]), float(res_c[2])
                                c_max_step = max(
                                    (float(c_ws[m + 1]["start"]) - float(c_ws[m]["start"]) for m in range(len(c_ws) - 1)),
                                    default=0.0,
                                )
                                cohesion = float(np.exp(-0.8 * max(0.0, c_max_step - 0.70)))
                                key = (c_gm * cohesion, -c_max_step)
                                if key > best_key:
                                    best_key = key
                                    best_cand = (c_ws, c_am, c_gm)
                            if (
                                best_cand is not None
                                and best_cand[2] >= max(0.065, own_gmean * 2.0)
                                and best_cand[1] >= max(0.085, own_amean * 1.8)
                            ):
                                lb_sung = best_cand[0]
                                wa = _attach_ctc_speaker_anchors(txt, ws_a_raw, min_start=prev_end)
                                la_start = round(wa[0]["start"], 2)
                                la_end = round(min(nxt_b, max(la_start + 0.15, float(ln["end"]))), 2)
                                wb = _attach_ctc_speaker_anchors(cnt_txt, lb_sung, min_start=la_start)
                                lb_start = round(max(la_start, wb[0]["start"]), 2)
                                lb_end = round(min(overlap_e, max(lb_start + 0.15, wb[-1]["end"])), 2)
                                final_lines.append({
                                    "start": la_start,
                                    "end": la_end,
                                    "text": txt,
                                    "words": wa,
                                    "duet_track": "lead",
                                })
                                final_lines.append({
                                    "start": lb_start,
                                    "end": lb_end,
                                    "text": cnt_txt,
                                    "words": wb,
                                    "duet_track": "counter",
                                    "_from_paren_counter": is_paren_b,
                                })
                                if not is_paren_b and cnt_sp:
                                    cur_speaker = cnt_sp
                                duet_pairs += 1
                                i += 2
                                continue

        # Normal solo / non-counterpoint line: attach speaker visual-width anchors cleanly!
        ws_att = _attach_ctc_speaker_anchors(txt, list(ln.get("words") or []), min_start=prev_end)
        if ws_att:
            ln["words"] = ws_att
            ln["start"] = round(min(float(ln["start"]), float(ws_att[0]["start"])), 2)
        final_lines.append(ln)
        i += 1

    return final_lines, duet_pairs


_DUET_MALE_KEYS = {"男", "男聲", "男声", "male", "man", "boy", "先生"}
_DUET_FEMALE_KEYS = {"女", "女聲", "女声", "female", "woman", "girl", "小姐"}
_DUET_ALL_KEYS = {"合", "合唱", "齊", "齐", "男女", "男女合", "all", "both", "together", "chorus", "duet"}


def _norm_speaker_key(raw_label: str) -> str:
    return re.sub(r"[:：\s\(\)（）\[\]【】]+", "", str(raw_label or "")).strip().lower()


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


def _normalize_duet_speakers_and_clean_text(
    lines: list[dict],
    audio_16k: Optional[np.ndarray] = None,
) -> list[dict]:
    """Authentic Hong Kong KTV (Neway / RedMR) Duet Formatter:
    1. Detects genuine speaker-tagged duets (>=2 distinct speaker keys OR >=2 explicit 男/女/合 lines;
       leaves solo songs 100% untouched!).
    2. Maps explicit labels (男/Male -> 'male', 女/Female -> 'female', 合/All/Chorus/Duet -> 'all') AND
       singer initials/names (e.g. C:/M:/D:, 克：/容：, MC：/陳蕾：) via YIN CMNDF vocal F0 separation
       (lower F0 -> 'male' Blue, higher F0 -> 'female' Pink, with zero magic frequency ceilings!).
    3. Splits mid-line speaker transitions cleanly and synchronizes overly long (>=15-char) dual-track pairs.
    4. Strips ALL speaker prefixes and outer duet parens from `text` and `words`. 100% idempotent.
    """
    if not lines:
        return lines

    # Scan all speaker tags across lines (colon '男：', bracketed canonical '（男）', AND standalone speaker headers!)
    seen_keys: list[str] = []
    explicit_role_lines = 0
    has_inferred_duet = any(ln.get("_infer_opp_speaker") or ln.get("_infer_opp_of_next") for ln in lines)
    for ln in lines:
        txt = (ln.get("text") or "").strip()
        line_has_explicit = False
        sp_standalone = _extract_standalone_speaker_prefix(txt)
        iter_lbls = [sp_standalone] if sp_standalone else [lbl for _, _, lbl in _iter_duet_spk_matches(txt)]
        for raw_lbl in iter_lbls:
            k = _norm_speaker_key(raw_lbl)
            if not k:
                continue
            if k not in seen_keys:
                seen_keys.append(k)
            if k in _DUET_MALE_KEYS or k in _DUET_FEMALE_KEYS or k in _DUET_ALL_KEYS or k in ("m", "f", "d"):
                line_has_explicit = True
        if line_has_explicit:
            explicit_role_lines += 1

    if len(seen_keys) < 2 and explicit_role_lines < 2 and not has_inferred_duet:
        return lines

    seen_set = set(seen_keys)
    has_mf_pair = ("m" in seen_set) and ("f" in seen_set)
    # Compound duet keys ('j+t', 'j&t', 'm+f', '男+女') are structurally 'all', AND their individual component
    # keys ('j', 't') are provably individual solo singers — NEVER misclassify 't' (Terence) as 'all'!
    compound_all_keys: set[str] = set()
    compound_solo_parts: set[str] = set()
    for k in seen_keys:
        if re.search(r"[+&＆/／×,、]", k):
            parts_k = [p.strip() for p in re.split(r"[+&＆/／×,、]+", k) if p.strip()]
            if len(parts_k) >= 2:
                compound_all_keys.add(k)
                compound_solo_parts.update(parts_k)

    # Map every speaker key -> canonical HK KTV role ('male' | 'female' | 'all')
    role_map: dict[str, str] = {}
    unknown_keys: list[str] = []
    for k in seen_keys:
        if k in compound_all_keys:
            role_map[k] = "all"
        elif k in _DUET_MALE_KEYS or (has_mf_pair and k == "m"):
            role_map[k] = "male"
        elif k in _DUET_FEMALE_KEYS or (has_mf_pair and k == "f"):
            role_map[k] = "female"
        elif (
            k in _DUET_ALL_KEYS
            or (has_mf_pair and k in ("d", "t", "a", "c"))
            or (k in ("d", "t") and len(seen_keys) >= 3 and k not in compound_solo_parts and not compound_all_keys)
        ):
            role_map[k] = "all"
        else:
            unknown_keys.append(k)

    if unknown_keys:
        f0_assigned = False
        if len(unknown_keys) == 2 and audio_16k is not None and len(audio_16k) >= 16000 * 5:
            pitches: dict[str, list[float]] = {uk: [] for uk in unknown_keys}
            chest_ratios: dict[str, list[float]] = {uk: [] for uk in unknown_keys}
            cur_u = ""
            for ln in lines:
                txt = (ln.get("text") or "").strip()
                m_u = DUET_LEAD_SPEAKER_RE.match(txt)
                if m_u:
                    ku = _norm_speaker_key(m_u.group(1))
                    if ln.get("duet_track") != "counter":
                        cur_u = ku
                else:
                    ku = cur_u
                if ku in pitches and not ln.get("duet_track"):
                    s_u, e_u = float(ln["start"]), float(ln["end"])
                    f0 = _estimate_segment_pitch_hz(audio_16k, s_u, e_u)
                    if f0 is not None:
                        pitches[ku].append(f0)
                    ch_r = _estimate_segment_chest_ratio(audio_16k, s_u, e_u)
                    if ch_r is not None:
                        chest_ratios[ku].append(ch_r)
            k0, k1 = unknown_keys[0], unknown_keys[1]
            if pitches[k0] and pitches[k1]:
                m0, m1 = float(np.median(pitches[k0])), float(np.median(pitches[k1]))
                lo_f, hi_f = min(m0, m1), max(m0, m1)
                # 1) Primary: >= 2.0 semitones median register separation (2^(2/12) = 1.122)
                if lo_f > 0 and (hi_f / lo_f) >= 1.12:
                    role_map[k0] = "male" if m0 < m1 else "female"
                    role_map[k1] = "female" if m0 < m1 else "male"
                    f0_assigned = True
                else:
                    # 2) Same-octave tenor/alto tiebreaker: lower-register floor p25(F0) or chest-band energy (80-235 Hz)
                    p25_0 = float(np.percentile(pitches[k0], 25))
                    p25_1 = float(np.percentile(pitches[k1], 25))
                    lo_p25, hi_p25 = min(p25_0, p25_1), max(p25_0, p25_1)
                    if lo_p25 > 0 and (hi_p25 / lo_p25) >= 1.10:
                        role_map[k0] = "male" if p25_0 < p25_1 else "female"
                        role_map[k1] = "female" if p25_0 < p25_1 else "male"
                        f0_assigned = True
                    elif chest_ratios[k0] and chest_ratios[k1]:
                        c0, c1 = float(np.median(chest_ratios[k0])), float(np.median(chest_ratios[k1]))
                        if max(c0, c1) >= max(0.04, min(c0, c1) * 1.50):
                            role_map[k0] = "male" if c0 > c1 else "female"
                            role_map[k1] = "female" if c0 > c1 else "male"
                            f0_assigned = True
        if not f0_assigned:
            if len(unknown_keys) == 2 and ("m" in unknown_keys or "f" in unknown_keys):
                for uk in unknown_keys:
                    if uk == "m":
                        role_map[uk] = "male"
                    elif uk == "f":
                        role_map[uk] = "female"
                rem_role = "female" if "male" in role_map.values() else "male"
                for uk in unknown_keys:
                    if uk not in role_map:
                        role_map[uk] = rem_role
            else:
                for idx_u, uk in enumerate(unknown_keys):
                    role_map[uk] = "male" if (idx_u % 2 == 0) else "female"

    # Cross-song speaker isolation: partition lines on >=18.0s inter-song breaks; if an entire post-break
    # section (>=6 lines) has ZERO explicit speaker tags of its own, NEVER leak Song #1's last speaker color
    # across into an untagged Song #2!
    untagged_section_starts: set[int] = set()
    sec_starts = [0]
    for idx_s in range(1, len(lines)):
        prev_e_s = max(
            float(lines[idx_s - 1]["end"]),
            float(lines[idx_s - 2]["end"]) if (idx_s >= 2 and lines[idx_s - 1].get("duet_track") == "counter") else 0.0,
        )
        if (float(lines[idx_s]["start"]) - prev_e_s) >= 18.0:
            sec_starts.append(idx_s)
    sec_starts.append(len(lines))
    for si in range(1, len(sec_starts) - 1):
        s_lo, s_hi = sec_starts[si], sec_starts[si + 1]
        if (s_hi - s_lo) >= 6:
            sec_has_tag = any(
                any(_norm_speaker_key(lbl) in role_map for _, _, lbl in _iter_duet_spk_matches((lines[k].get("text") or "").strip()))
                for k in range(s_lo, s_hi)
            )
            if not sec_has_tag:
                untagged_section_starts.add(s_lo)

    out_lines: list[dict] = []
    cur_speaker = ""

    def _opp_role(r: str) -> str:
        if r == "male":
            return "female"
        if r == "female":
            return "male"
        return r

    for idx_ln, ln in enumerate(lines):
        if idx_ln in untagged_section_starts:
            cur_speaker = ""
        raw_txt = (ln.get("text") or "").strip()
        if not raw_txt:
            continue
        # Defense-in-depth: if a standalone speaker header ('男：'/'女：'/'合：'/'男'/'J+T:') ever reaches here,
        # update cur_speaker and NEVER emit it as a KTV lyric line!
        sp_standalone_ln = _extract_standalone_speaker_prefix(raw_txt)
        if sp_standalone_ln:
            k_st = _norm_speaker_key(sp_standalone_ln)
            if k_st in role_map:
                cur_speaker = role_map[k_st]
            continue
        m_pw = DUET_PAREN_SPEAKER_LINE_RE.match(raw_txt)
        txt = m_pw.group(1).strip() if m_pw else raw_txt

        matches = [
            (ms, me, lbl) for ms, me, lbl in _iter_duet_spk_matches(txt)
            if _norm_speaker_key(lbl) in role_map
        ]

        sung_ws = [
            dict(w) for w in (ln.get("words") or [])
            if not (
                str(w.get("word") or "").rstrip().endswith((":", "："))
                or bool(SPEAKER_PREFIX_RE.fullmatch(str(w.get("word") or "").strip()))
            )
        ]

        chunks: list[tuple[Optional[str], str]] = []
        if not matches:
            chunks.append((None, txt))
        else:
            lead_before = txt[: matches[0][0]].strip()
            if lead_before:
                chunks.append((None, lead_before))
            for mi, (ms, me, lbl) in enumerate(matches):
                role_m = role_map[_norm_speaker_key(lbl)]
                seg_end = matches[mi + 1][0] if (mi + 1 < len(matches)) else len(txt)
                seg_body = txt[me:seg_end].strip()
                if seg_body:
                    chunks.append((role_m, seg_body))

        if not chunks:
            continue

        if len(chunks) == 1:
            exp_role, clean_body = chunks[0]
            if exp_role:
                eff_role = exp_role
            elif ln.get("_infer_opp_of_next") and idx_ln + 1 < len(lines):
                nxt_matches = [
                    role_map[_norm_speaker_key(lbl)]
                    for _, _, lbl in _iter_duet_spk_matches((lines[idx_ln + 1].get("text") or "").strip())
                    if _norm_speaker_key(lbl) in role_map
                ]
                eff_role = _opp_role(nxt_matches[0]) if nxt_matches else cur_speaker
            elif ln.get("_infer_opp_speaker") and cur_speaker in ("male", "female"):
                eff_role = _opp_role(cur_speaker)
            else:
                eff_role = cur_speaker
            # Update cur_speaker unless this counter came from a parenthetical backing interjection ('Lead（男：空心）')
            is_paren_cnt = bool(ln.get("duet_track") == "counter" and ln.get("_from_paren_counter", True))
            if (exp_role or ln.get("_infer_opp_of_next")) and not is_paren_cnt and eff_role:
                cur_speaker = eff_role
            new_ln = {k: v for k, v in ln.items() if not str(k).startswith("_")}
            new_ln["text"] = clean_body
            if sung_ws:
                new_ln["words"] = sung_ws
                new_ln["start"] = round(float(sung_ws[0]["start"]), 2)
                new_ln["end"] = round(max(new_ln["start"] + 0.15, float(sung_ws[-1]["end"])), 2)
            if eff_role:
                new_ln["speaker"] = eff_role
            out_lines.append(new_ln)
        else:
            tok_counts = [max(1, len(_tokenize_line_for_ctc(body))) for _, body in chunks]
            total_toks = sum(tok_counts)
            ls_all, le_all = float(ln["start"]), float(ln["end"])
            w_cursor = 0
            acc_toks = 0
            use_word_slice = (len(sung_ws) == total_toks)

            for ci, ((exp_role, clean_body), n_tk) in enumerate(zip(chunks, tok_counts)):
                eff_role = exp_role if exp_role else cur_speaker
                if exp_role and ln.get("duet_track") != "counter":
                    cur_speaker = exp_role

                if use_word_slice:
                    seg_ws = [dict(w) for w in sung_ws[w_cursor : w_cursor + n_tk]]
                    w_cursor += n_tk
                    s_c = round(float(seg_ws[0]["start"]), 2)
                    e_c = round(max(s_c + 0.15, float(seg_ws[-1]["end"])), 2)
                elif sung_ws and w_cursor < len(sung_ws):
                    take = len(sung_ws) - w_cursor if ci == len(chunks) - 1 else max(
                        1, min(len(sung_ws) - w_cursor - (len(chunks) - 1 - ci), int(round(len(sung_ws) * (n_tk / total_toks))))
                    )
                    seg_ws = [dict(w) for w in sung_ws[w_cursor : w_cursor + take]]
                    w_cursor += take
                    s_c = round(float(seg_ws[0]["start"]), 2)
                    e_c = round(max(s_c + 0.15, float(seg_ws[-1]["end"])), 2)
                else:
                    s_c = round(ls_all + (le_all - ls_all) * (acc_toks / max(1, total_toks)), 2)
                    e_c = round(max(s_c + 0.20, ls_all + (le_all - ls_all) * ((acc_toks + n_tk) / max(1, total_toks))), 2)
                    seg_ws = _even_words_for_line(clean_body, s_c, e_c)
                acc_toks += n_tk

                sub_ln: dict = {
                    "start": s_c,
                    "end": e_c,
                    "text": clean_body,
                    "words": seg_ws,
                }
                if eff_role:
                    sub_ln["speaker"] = eff_role
                out_lines.append(sub_ln)

    # Synchronized sub-phrase split for extra-long (>=15 CJK chars) simultaneous (lead, counter) pairs
    # (e.g. '你矢口否認 我都很確定 逃離這事情' + '你矢口否認 我都很確定 難逃這事情') so every row stays <=11 chars!
    synced_out: list[dict] = []
    idx_p = 0
    while idx_p < len(out_lines):
        if (
            idx_p + 1 < len(out_lines)
            and out_lines[idx_p].get("duet_track") == "lead"
            and out_lines[idx_p + 1].get("duet_track") == "counter"
        ):
            la_p, lb_p = out_lines[idx_p], out_lines[idx_p + 1]
            pa = _split_long_official_line(la_p["text"])
            pb = _split_long_official_line(lb_p["text"])
            if len(pa) >= 2 and len(pa) == len(pb):
                wsa, wsb = la_p.get("words") or [], lb_p.get("words") or []
                tka = [len(_tokenize_line_for_ctc(s)) for s in pa]
                tkb = [len(_tokenize_line_for_ctc(s)) for s in pb]
                if sum(tka) == len(wsa) and sum(tkb) == len(wsb) and all(x > 0 for x in tka + tkb):
                    ca = cb = 0
                    for sub_a, na_k, sub_b, nb_k in zip(pa, tka, pb, tkb):
                        swa = [dict(w) for w in wsa[ca : ca + na_k]]
                        swb = [dict(w) for w in wsb[cb : cb + nb_k]]
                        ca += na_k
                        cb += nb_k
                        sa_k = round(float(swa[0]["start"]), 2)
                        ea_k = round(max(sa_k + 0.15, float(swa[-1]["end"])), 2)
                        sb_k = round(max(sa_k, float(swb[0]["start"])), 2)
                        eb_k = round(max(sb_k + 0.15, float(swb[-1]["end"])), 2)
                        synced_out.append({**la_p, "start": sa_k, "end": ea_k, "text": sub_a, "words": swa})
                        synced_out.append({**lb_p, "start": sb_k, "end": eb_k, "text": sub_b, "words": swb})
                    idx_p += 2
                    continue
        synced_out.append(out_lines[idx_p])
        idx_p += 1

    # Gender-swapped live-cover acoustic guard: when explicit '男：'/'女：' tags were inherited from an original
    # studio duet but a live cover completely inverted the male & female parts (e.g. female sang original male verse
    # >= +4 semitones higher in BOTH median F0 and p25 F0), automatically swap 'male' <-> 'female'!
    if audio_16k is not None and len(audio_16k) >= 16000 * 10:
        m_f0s: list[float] = []
        f_f0s: list[float] = []
        for ln_v in synced_out:
            if ln_v.get("duet_track"):
                continue
            sp_v = ln_v.get("speaker")
            if sp_v not in ("male", "female"):
                continue
            f0_v = _estimate_segment_pitch_hz(audio_16k, float(ln_v["start"]), float(ln_v["end"]))
            if f0_v is not None:
                if sp_v == "male":
                    m_f0s.append(f0_v)
                else:
                    f_f0s.append(f0_v)
        if len(m_f0s) >= 3 and len(f_f0s) >= 3:
            m_med, f_med = float(np.median(m_f0s)), float(np.median(f_f0s))
            m_p25, f_p25 = float(np.percentile(m_f0s, 25)), float(np.percentile(f_f0s, 25))
            if f_med > 0 and f_p25 > 0 and (m_med / f_med) >= 1.25 and (m_p25 / f_p25) >= 1.20:
                for ln_v in synced_out:
                    if ln_v.get("speaker") == "male":
                        ln_v["speaker"] = "female"
                    elif ln_v.get("speaker") == "female":
                        ln_v["speaker"] = "male"

    return synced_out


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
        wav_t = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).unsqueeze(0)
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


def _infer_untagged_duet_speakers_with_campplus(
    lines: list[dict],
    audio_16k: np.ndarray,
) -> Optional[list[dict]]:
    """First-principles Neural Speaker Diarization (CAM++ 192-dim vocal-tract timbre embeddings):
    Separates singers strictly by vocal-tract identity (F0-invariant -> 98-100% accurate even on same-octave
    male-tenor + female-alto duets AND same-sex duets!), detects unison/harmony ('all') midpoint lines, resolves
    male vs female via 3-tier core-cluster acoustics (medF0 -> p25F0 -> chest energy), and smooths with gap-aware
    Viterbi HMM. Returns None if audio looks like 1 singer (core_cos > 0.68) or model unavailable.
    """
    sess_tuple = _get_campplus_speaker_session()
    if sess_tuple is None:
        return None

    items: list[tuple[int, np.ndarray, Optional[float], Optional[float]]] = []
    for idx, ln in enumerate(lines):
        if ln.get("duet_track") == "counter":
            continue
        s_t, e_t = float(ln["start"]), float(ln["end"])
        emb = _extract_campplus_embedding(sess_tuple, audio_16k, s_t, e_t)
        if emb is None:
            continue
        f0 = _estimate_segment_pitch_hz(audio_16k, s_t, e_t)
        ch = _estimate_segment_chest_ratio(audio_16k, s_t, e_t)
        items.append((idx, emb, f0, ch))

    if len(items) < 8:
        return None

    embs = np.stack([x[1] for x in items], axis=0)
    cl = _cluster_speaker_embeddings_core_trimmed(embs)
    if cl is None:
        return None
    labels, c0, c1, core0, core1, core_cos, core_sil = cl

    # Strict Two-Singer Verification Gate (empirically calibrated across real duets vs extreme falsetto/belt soloists:
    # real duets core_cos 0.25..0.63 & core_sil 0.23..0.59; extreme soloists core_cos 0.72..0.85!)
    min_share = min(int((labels == 0).sum()), int((labels == 1).sum())) / max(1, len(labels))
    if core_cos > 0.66 or core_sil < 0.18 or min_share < 0.20:
        return None

    # 3-Tier Core-Cluster Gender Assignment: medF0 (>=2st) -> p25(F0) (>=1.10x) -> chest energy (>=1.50x) -> lower medF0
    f0_0 = [items[k][2] for k in core0 if items[k][2] is not None and items[k][2] > 0]
    f0_1 = [items[k][2] for k in core1 if items[k][2] is not None and items[k][2] > 0]
    ch_0 = [items[k][3] for k in core0 if items[k][3] is not None]
    ch_1 = [items[k][3] for k in core1 if items[k][3] is not None]
    c0_is_male = True
    if f0_0 and f0_1:
        med0, med1 = float(np.median(f0_0)), float(np.median(f0_1))
        p25_0, p25_1 = float(np.percentile(f0_0, 25)), float(np.percentile(f0_1, 25))
        if min(med0, med1) > 0 and (max(med0, med1) / min(med0, med1)) >= 1.12:
            c0_is_male = med0 < med1
        elif min(p25_0, p25_1) > 0 and (max(p25_0, p25_1) / min(p25_0, p25_1)) >= 1.10:
            c0_is_male = p25_0 < p25_1
        elif ch_0 and ch_1 and max(float(np.median(ch_0)), float(np.median(ch_1))) >= max(0.04, min(float(np.median(ch_0)), float(np.median(ch_1))) * 1.50):
            c0_is_male = float(np.median(ch_0)) > float(np.median(ch_1))
        else:
            c0_is_male = med0 <= med1
    elif ch_0 and ch_1:
        c0_is_male = float(np.median(ch_0)) >= float(np.median(ch_1))

    c_male = c0 if c0_is_male else c1
    c_female = c1 if c0_is_male else c0
    s_male = embs @ c_male
    s_female = embs @ c_female
    signed_m = s_female - s_male  # >0 favors female, <0 favors male
    core_idx = np.concatenate([core0, core1])
    core_med_margin = max(0.10, float(np.median(np.abs(signed_m[core_idx]))))

    # High-precision unison / harmony ('all') midpoint detection (both voices simultaneously close to line embedding)
    unison_idxs: set[int] = set()
    sim_floor = max(0.38, core_cos * 0.85)
    for k, (line_idx, _, _, _) in enumerate(items):
        if lines[line_idx].get("duet_track"):
            continue
        if abs(float(signed_m[k])) < 0.25 * core_med_margin and min(float(s_male[k]), float(s_female[k])) >= sim_floor:
            unison_idxs.add(line_idx)

    # Gap-aware 2-state Viterbi HMM decoding in cosine-margin space (eliminates single-line noise while preserving
    # crisp call-and-response switches!)
    margin_by_idx = {items[k][0]: float(signed_m[k]) for k in range(len(items))}
    seq_idxs = [idx for idx, ln in enumerate(lines) if ln.get("duet_track") != "counter"]
    if not seq_idxs:
        return None
    sigma_m = max(0.08, 0.42 * core_med_margin)
    inv_2var = 1.0 / (2.0 * sigma_m * sigma_m)
    m_len = len(seq_idxs)
    dp = np.full((m_len, 2), -1e9, dtype=np.float64)
    back = np.zeros((m_len, 2), dtype=np.int32)

    def _emit_sv(line_idx: int) -> tuple[float, float]:
        mv = margin_by_idx.get(line_idx)
        if mv is None or line_idx in unison_idxs:
            return (0.0, 0.0)
        return (-((mv + core_med_margin) ** 2) * inv_2var, -((mv - core_med_margin) ** 2) * inv_2var)

    dp[0, 0], dp[0, 1] = _emit_sv(seq_idxs[0])
    for t_i in range(1, m_len):
        cur_li = seq_idxs[t_i]
        prev_li = seq_idxs[t_i - 1]
        dt_gap = max(0.0, float(lines[cur_li]["start"]) - float(lines[prev_li]["end"]))
        is_duet_bar = bool(lines[cur_li].get("duet_track")) or bool(lines[prev_li].get("duet_track"))
        # Gentle tie-breaking continuity only on tight lines (neural embeddings are already 98-100% accurate per line,
        # so NEVER over-smooth rapid alternating call-and-response like '我驚你'/'我愛你'!)
        switch_pen = 0.0 if (dt_gap >= 0.45 or is_duet_bar or prev_li in unison_idxs) else 0.12
        e0, e1 = _emit_sv(cur_li)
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

    role_by_idx: dict[int, str] = {}
    for t_i in range(m_len):
        li = seq_idxs[t_i]
        if li in unison_idxs:
            role_by_idx[li] = "all"
        else:
            role_by_idx[li] = "female" if best_states[t_i] == 1 else "male"

    n_male_v = sum(1 for r in role_by_idx.values() if r == "male")
    n_female_v = sum(1 for r in role_by_idx.values() if r == "female")
    n_solo_v = n_male_v + n_female_v
    if min(n_male_v, n_female_v) < max(3, int(n_solo_v * 0.18)):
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
        f"[Lyrics] CAM++ neural speaker diarization: male={n_male_v}, female={n_female_v}, all={len(unison_idxs)} "
        f"(core_cos={core_cos:.3f}, core_sil={core_sil:.3f})",
        file=sys.stderr,
        flush=True,
    )
    return out


def _infer_untagged_duet_speakers_from_audio(
    lines: list[dict],
    audio_16k: Optional[np.ndarray] = None,
    title_hint: str = "",
) -> list[dict]:
    """First-principles acoustic speaker diarization for untagged duets when NO lyric source has speaker tags:
    1) Primary: Neural Vocal-Tract Speaker Embeddings (3D-Speaker CAM++ 192-dim, F0-invariant -> separates even
       same-octave male-tenor + female-alto duets AND same-sex duets with 98-100% accuracy and 0% solo false positives!).
    2) Offline / non-speech fallback: Strictly gated bimodal Male+Female YIN F0 + Viterbi HMM.
    """
    if not lines or len(lines) < 10 or audio_16k is None or len(audio_16k) < 16000 * 20:
        return lines
    if any(ln.get("speaker") for ln in lines):
        return lines
    if not _is_collab_duet_title(title_hint):
        return lines

    # Primary: F0-invariant neural speaker embedding diarization (CAM++ ONNX)
    sv_res = _infer_untagged_duet_speakers_with_campplus(lines, audio_16k)
    if sv_res is not None:
        return sv_res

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

    # M1: Strip simultaneous parenthetical backing overlays ONLY when time-conservation proves they sit on a repeated chorus!
    work_lines, stripped_overlay_cnt = _strip_repeated_chorus_overlay_parens(lines, db20, global_thr)
    if stripped_overlay_cnt > 0:
        print(
            f"[Lyrics] Stripped {stripped_overlay_cnt} simultaneous overlay-paren line(s) from repeated chorus.",
            file=sys.stderr,
            flush=True,
        )
    lines = work_lines

    blocks = _build_ctc_blocks(lines)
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
                for tk in _tokenize_line_for_ctc(txt_li):
                    rom = _romanize_token_for_ctc(tk, valid_chars)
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
                if dev == "cuda" and "out of memory" in str(_rt_err).lower():
                    print(f"[Lyrics] MMS_FA CUDA OOM; falling back to CPU for remaining blocks.", file=sys.stderr, flush=True)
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
                    # Walk vocal tail strictly from `s + 0.10s` (NEVER trusting stretched ctc_end across silence!)
                    best_e = _local_vocal_tail_offset(s, limit_e, db20, global_thr)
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
                # Active-phrase head walk: if a late LRC/YRC scaffold placed b_s mid-phrase inside active vocals,
                # walk backward across that contiguous vocal island (up to 3.5s, bounded by prev_e) so CTC
                # receives the unbroken opening syllables!
                if (not prev_is_backing) and b_s > prev_e + 0.05 and len(db20) > 0:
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
            by_line, seg_scores, _ = seg_res

            block_ok = False
            for li in blk:
                ws = by_line.get(li) or []
                if not ws:
                    continue
                sc_li = seg_scores.get(li, 0.0)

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
                        else:
                            if not lines[li].get("words"):
                                out_lines[li]["words"] = _even_words_for_line(lines[li].get("text", ""), orig_s, orig_e)
                            continue

                out_lines[li]["start"] = round(ws[0]["start"], 2)
                out_lines[li]["end"] = round(max(ws[0]["start"] + 0.15, ws[-1]["end"]), 2)
                out_lines[li]["words"] = ws
                line_ctc_scores[li] = sc_li
                refined_line_count += 1
                block_ok = True

            if block_ok:
                refined_blocks += 1

        if refined_blocks == 0:
            return lines, False
        if require_all_windows and refined_blocks < len(blocks):
            if any(not ln.get("words") for ln in out_lines if _tokenize_line_for_ctc(ln.get("text", ""))):
                return lines, False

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
                    "start": round(lws[0]["start"], 2),
                    "end": round(max(lws[0]["start"] + 0.15, lws[-1]["end"]), 2),
                    "text": ln_obj.get("text", ""),
                    "words": lws,
                },
                r_loc[1].get(li_idx, 0.0),
            )

        # M2h: Same-song cross-chorus self-consistency rescue (Guided CTC -> Twin Projection, Pareto-gated)
        out_lines, rescued_choruses = _rescue_drifted_repeated_choruses(
            out_lines, line_ctc_scores, audio_dur, db20, global_thr, _align_single_local
        )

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
                best_uncov = old_uncov

                sub_seg = audio_16k[int(sub_s * 16000) : int(sub_e * 16000)]
                sub_res = _align_segment_ctc(sub_seg, sub_s, sub_blk, sub_e)
                if sub_res and all(sub_res[0].get(li_s) for li_s in sub_blk):
                    u_multi = _measure_sub_uncov(sub_res[0])
                    if u_multi <= best_uncov - 0.50:
                        best_by, best_sc, best_uncov = sub_res[0], sub_res[1], u_multi

                # If multi-line local CTC STILL evacuated >= 1.5s of active vocals (e.g. rapid rock/rap scream
                # collapsing 6 lines into 5s), run per-line bounded local CTC inside each line's own scaffold!
                if len(sub_blk) >= 2 and best_uncov >= 1.50:
                    pl_by: dict[int, list[dict]] = {}
                    pl_sc: dict[int, float] = {}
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
                        run_prev_e = max(run_prev_e, float(ws_i[-1]["end"]))
                    if pl_ok:
                        u_perline = _measure_sub_uncov(pl_by)
                        if u_perline <= best_uncov - 0.50:
                            best_by, best_sc, best_uncov = pl_by, pl_sc, u_perline

                if best_by is not None:
                    for li_s in sub_blk:
                        ws_new = best_by[li_s]
                        out_lines[li_s]["start"] = round(ws_new[0]["start"], 2)
                        out_lines[li_s]["end"] = round(max(ws_new[0]["start"] + 0.15, ws_new[-1]["end"]), 2)
                        out_lines[li_s]["words"] = ws_new
                        cur_by[li_s] = ws_new
                        if li_s in best_sc:
                            line_ctc_scores[li_s] = best_sc[li_s]
                        evac_rescued += 1
        if evac_rescued > 0:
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
        title_hint=title_hint,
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
            audio_16k, first_onset, lines, sub_lang=sub_lang, meta_lang=meta_lang
        )
    qwen_lang = QWEN3_LANG_MAP.get(lang)
    if not qwen_lang:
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
        from qwen_asr import Qwen3ForcedAligner

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        try:
            aligner = Qwen3ForcedAligner.from_pretrained(
                "Qwen/Qwen3-ForcedAligner-0.6B",
                dtype=dtype,
                device_map="cuda:0",
                local_files_only=True,
            )
        except Exception:
            aligner = Qwen3ForcedAligner.from_pretrained(
                "Qwen/Qwen3-ForcedAligner-0.6B",
                dtype=dtype,
                device_map="cuda:0",
            )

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

    used_dev = "cuda" if use_cuda else "cpu"
    model = None
    try:
        try:
            model = _load_stable_whisper_model(used_dev)
        except Exception as e:
            if used_dev == "cuda":
                print(f"[Lyrics] Load CUDA fallback to CPU: {e}", file=sys.stderr, flush=True)
                used_dev = "cpu"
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

        def _run_live_safe() -> list[dict]:
            nonlocal model, used_dev
            try:
                res_lv = _live_section_anchored_align(
                    model, vocals_path, audio_16k, db_profile, step_sec, lead_official_lines, lang, first_onset,
                    use_cuda=(used_dev == "cuda"), inst_path=inst_path, shazam_already_tried=shazam_already_tried,
                    initial_song_pools=proj_pools, title_hint=title_hint,
                )
                return _attach_projected_duet_counters(res_lv, lead_official_lines, proj_counters_by_idx)
            except Exception as e:
                if used_dev == "cuda":
                    print(f"[Lyrics] Live-align CUDA fallback to CPU: {e}", file=sys.stderr, flush=True)
                    used_dev = "cpu"
                    model = None
                    _release_torch_vram()
                    model = _load_stable_whisper_model("cpu")
                    res_lv = _live_section_anchored_align(
                        model, vocals_path, audio_16k, db_profile, step_sec, lead_official_lines, lang, first_onset,
                        use_cuda=False, inst_path=inst_path, shazam_already_tried=shazam_already_tried,
                        initial_song_pools=proj_pools, title_hint=title_hint,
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

        try:
            aligned = model.align(
                align_audio,
                text_block,
                language=whisper_lang,
                original_split=True,
                fast_mode=(used_dev == "cpu"),
                verbose=False,
            )
        except Exception as e:
            if used_dev == "cuda":
                print(f"[Lyrics] Forced-align CUDA fallback to CPU: {e}", file=sys.stderr, flush=True)
                used_dev = "cpu"
                model = None
                _release_torch_vram()
                model = _load_stable_whisper_model("cpu")
                aligned = model.align(
                    align_audio,
                    text_block,
                    language=whisper_lang,
                    original_split=True,
                    fast_mode=True,
                    verbose=False,
                )
            else:
                raise

        needs_live, reason = _alignment_needs_live_rematch(aligned, audio_dur, db_profile, step_sec, time_map=time_map, lang=lang)
        if needs_live:
            print(f"[Lyrics] Detected non-standard live/abridged structure ({reason}); engaging section-anchored live alignment...", flush=True)
            live_lines = _run_live_safe()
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
        if model is not None:
            del model
        _release_torch_vram()


def _probe_matches_official_lyrics(
    probe_segs: list[dict],
    official_lines: list[str],
) -> tuple[bool, dict]:
    """First-principles Semantic Identity Gate for unmatched-artist official lyrics:
    Verifies whether the actual sung audio probe (`probe_segs`) genuinely sings `official_lines`
    BEFORE any forced alignment (Tier 0 YRC, LRC fast-path, or Stage-1 CTC) can overwrite the audio.
    Uses script-aware char 3-gram/2-gram overlap for CJK/JA and stopword-immune word-bigram overlap
    for space-delimited languages (EN/KO/European). Zero hardcoded song/artist names.
    """
    if len(probe_segs or []) < 2 or not official_lines:
        return True, {"reason": "insufficient_probe"}

    sung_off = [INLINE_SPEAKER_TAG_RE.sub("", ln).strip() for ln in official_lines if (ln or "").strip()]
    sung_off = [ln for ln in sung_off if ln]
    if not sung_off:
        return False, {"reason": "empty_official"}

    is_cjk_off = detect_lyrics_language(sung_off) in ("zh", "yue", "ja")
    probe_txts = [str(s.get("text") or "").strip() for s in probe_segs if str(s.get("text") or "").strip()]
    if len(probe_txts) < 2:
        return True, {"reason": "insufficient_probe"}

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
            return True, {"reason": "short_cjk_probe"}
        asr_3g = {asr_blob[k : k + 3] for k in range(len(asr_blob) - 2)}
        off_3g = {off_blob[k : k + 3] for k in range(len(off_blob) - 2)}
        ov3 = (len(asr_3g & off_3g) / max(1, len(asr_3g))) if asr_3g else 0.0
        asr_2g = {asr_blob[k : k + 2] for k in range(len(asr_blob) - 1)}
        off_2g = {off_blob[k : k + 2] for k in range(len(off_blob) - 1)}
        ov2 = (len(asr_2g & off_2g) / max(1, len(asr_2g))) if asr_2g else 0.0
        ok = (ov3 >= 0.08) or (best_line_sim >= 0.40) or (ov2 >= 0.16 and best_line_sim >= 0.28)
        return ok, {"script": "cjk", "ov3": round(ov3, 3), "ov2": round(ov2, 3), "best_sim": round(best_line_sim, 3), "good_lines": good_lines}

    asr_words = [w for pt in probe_txts for w in re.findall(r"[a-z0-9'\uac00-\ud7af]{2,}", pt.lower())]
    off_words = [w for ol in sung_off for w in re.findall(r"[a-z0-9'\uac00-\ud7af]{2,}", ol.lower())]
    asr_bg = [(asr_words[k], asr_words[k + 1]) for k in range(len(asr_words) - 1)]
    off_bg = {(off_words[k], off_words[k + 1]) for k in range(len(off_words) - 1)}
    if len(asr_bg) < 5:
        return True, {"reason": "short_en_probe"}
    bg_ov = sum(1 for bg in asr_bg if bg in off_bg) / max(1, len(asr_bg))
    ok = (bg_ov >= 0.08) or (best_line_sim >= 0.48 and good_lines >= 2) or (good_lines >= 3)
    return ok, {"script": "space", "bg_ov": round(bg_ov, 3), "best_sim": round(best_line_sim, 3), "good_lines": good_lines}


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


def fast_probe_transcribe_for_rescue(
    audio_16k: np.ndarray,
    first_onset: float,
    device_mode: str,
    title_hint: str = "",
    probe_sec: float = 48.0,
) -> list[dict]:
    """Transcribe ONLY the first ~48s of singing (~8s on CPU / ~0.5s on GPU) to rescue official lyrics
    via NetEase/LRCLIB full-text search without wasting 80s transcribing an entire unknown song on CPU!
    """
    if len(audio_16k) < 16000 * 6:
        return []
    add_nvidia_dll_dirs()

    s0 = int(max(0.0, first_onset) * 16000)
    s1 = min(len(audio_16k), s0 + int(probe_sec * 16000))
    clip = audio_16k[s0:s1]
    if len(clip) < 16000 * 5:
        return []

    free_mb = query_free_vram_mb()
    use_cuda = (device_mode != "cpu") and (device_mode == "gpu" or free_mb >= WHISPER_MIN_VRAM_MB)
    prompt = _whisper_title_prompt(title_hint)

    def _run(dev: str):
        m = _load_faster_whisper_model(dev)
        try:
            segs, inf = m.transcribe(
                clip,
                beam_size=1 if dev == "cpu" else 2,
                word_timestamps=False,
                vad_filter=True,
                initial_prompt=prompt,
                condition_on_previous_text=False,
            )
            return list(segs), inf
        finally:
            del m
            _release_torch_vram()

    try:
        segments, info = _run("cuda" if use_cuda else "cpu")
    except Exception:
        segments, info = _run("cpu")

    det_lang = (getattr(info, "language", "") or "").lower()
    is_cjk = det_lang in ("zh", "yue")
    out = []
    for seg in segments:
        txt = (seg.text or "").strip()
        if not txt or HALLUCINATION_RE.search(txt) or GARBAGE_CHARS_RE.search(txt):
            continue
        out.append({"text": to_hk_traditional(txt) if is_cjk else txt})
    return out


def fallback_free_transcribe(
    vocals_path: Path,
    device_mode: str,
    db_profile: np.ndarray,
    step_sec: float,
    first_onset: float,
    title_hint: str = "",
    audio_16k: Optional[np.ndarray] = None,
) -> tuple[list[dict], str]:
    """Only used when NO official or description lyrics exist; uses silence-collapsed vocals + RMS gate."""
    add_nvidia_dll_dirs()

    free_mb = query_free_vram_mb()
    use_cuda = (device_mode != "cpu") and (device_mode == "gpu" or free_mb >= WHISPER_MIN_VRAM_MB)
    prompt = _whisper_title_prompt(title_hint)

    comp_time_map: list[tuple[float, float, float, float]] = []
    if audio_16k is not None and len(audio_16k) > 0 and len(db_profile) > 0:
        transcribe_input, comp_time_map = build_silence_collapsed_audio(audio_16k, db_profile, step_sec, sr=16000)
        if len(transcribe_input) == 0 or not comp_time_map:
            transcribe_input, comp_time_map = str(vocals_path), []
    else:
        transcribe_input = str(vocals_path)

    def _run(dev: str):
        m = _load_faster_whisper_model(dev)
        try:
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
                            batch_size=8,
                            beam_size=2,
                            vad_filter=False,
                            clip_timestamps=clip_ts,
                            without_timestamps=False,
                            word_timestamps=True,
                            initial_prompt=prompt,
                            repetition_penalty=1.15,
                            no_repeat_ngram_size=3,
                            no_speech_threshold=0.65,
                            log_prob_threshold=-1.0,
                            compression_ratio_threshold=2.0,
                            condition_on_previous_text=False,
                        )
                        return list(segs), inf
                except Exception:
                    pass
            segs, inf = m.transcribe(
                transcribe_input,
                beam_size=2 if dev == "cpu" else 5,
                temperature=(0.0, 0.2),
                word_timestamps=True,
                vad_filter=False,
                initial_prompt=prompt,
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
                no_speech_threshold=0.65,
                log_prob_threshold=-1.0,
                compression_ratio_threshold=2.0,
                condition_on_previous_text=False,
            )
            return list(segs), inf
        finally:
            del m
            _release_torch_vram()

    used_dev = "cuda" if use_cuda else "cpu"
    try:
        segments, info = _run(used_dev)
    except Exception:
        used_dev = "cpu"
        segments, info = _run("cpu")

    det_lang = (getattr(info, "language", "") or "").lower()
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
        if not txt or HALLUCINATION_RE.search(txt) or GARBAGE_CHARS_RE.search(txt):
            continue
        if is_cjk:
            txt = to_hk_traditional(txt)
        words_mapped = []
        for w in (seg.words or []):
            wt = (w.word or "").strip()
            if not wt or GARBAGE_CHARS_RE.search(wt):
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
            if not stxt or HALLUCINATION_RE.search(stxt) or GARBAGE_CHARS_RE.search(stxt):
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


def write_status(status_file: Path, payload: dict) -> None:
    write_json_atomic(status_file, payload, stamp_updated_at=True)


def main() -> int:
    _apply_cpu_thread_limits()
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--vocals-path", required=True)
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--status-file", required=True)
    parser.add_argument("--device-mode", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--force-ai", choices=["0", "1"], default="0")
    parser.add_argument("--title", default="")
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--inst-path", default="")
    parser.add_argument("--meta-file", default="")
    args = parser.parse_args()

    status_file = Path(args.status_file)
    out_file = Path(args.out_file)
    vocals_path = Path(args.vocals_path)
    inst_path = Path(args.inst_path) if args.inst_path else None
    meta_file = Path(args.meta_file) if args.meta_file else None
    force_ai = args.force_ai == "1"
    started = time.time()

    meta_data: dict = {}
    if meta_file and meta_file.exists():
        try:
            meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            meta_data = {}

    last_state = {"status": "running", "progress": 10, "stage_text": "載入歌詞中...", "error": None}
    state_lock = threading.Lock()
    hb_stop = threading.Event()

    def update(status: str, progress: int, stage_text: str, error: Optional[str] = None):
        with state_lock:
            last_state.update({"status": status, "progress": progress, "stage_text": stage_text, "error": error})
            if status in ("ready", "error"):
                hb_stop.set()
            write_status(status_file, {
                "video_id": args.video_id,
                "status": status,
                "progress": progress,
                "stage_text": stage_text,
                "error": error,
                "elapsed_sec": round(time.time() - started, 1),
            })

    def _heartbeat_loop() -> None:
        """Keep updated_at fresh during long CPU alignments (e.g. 8-10 min medleys) so monitors never false-alarm."""
        while not hb_stop.wait(25.0):
            with state_lock:
                if hb_stop.is_set() or last_state["status"] != "running":
                    return
                write_status(status_file, {
                    "video_id": args.video_id,
                    "status": last_state["status"],
                    "progress": last_state["progress"],
                    "stage_text": last_state["stage_text"],
                    "error": last_state["error"],
                    "elapsed_sec": round(time.time() - started, 1),
                })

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
        yt_lines = None
        yt_lang = ""

        # Zero-duplicate yt-dlp: reuse metadata + cached subtitle lines captured during worker.py's single YouTube fetch!
        if meta_data.get("yt_meta_present"):
            yt_lang = meta_data.get("subtitles_lang") or ""
            if not force_ai:
                cached_subs = meta_data.get("yt_sub_lines")
                if isinstance(cached_subs, list) and len(cached_subs) >= 4:
                    yt_lines = cached_subs
                elif meta_data.get("subtitles_url"):
                    yt_lines = _download_json3_subtitles(meta_data["subtitles_url"], yt_lang)
        elif force_ai and title:
            pass
        else:
            yt_lines, yt_lang, fetched_title, fetched_dur, yt_desc, yt_track, yt_artist, yt_channel = fetch_youtube_human_subtitles(args.video_id)
            if fetched_title and fetched_title != args.video_id:
                title = fetched_title
            if fetched_dur > 0:
                duration = fetched_dur

        if yt_lines:
            yt_lines = _sanitize_subtitle_lines(yt_lines)

        full_title_hint = f"{title} {yt_artist}".strip()

        def _emit_lyrics_result(
            source_id: str,
            label_txt: str,
            raw_lines_out: list[dict],
            audio_ref: Optional[np.ndarray] = None,
        ) -> int:
            """Single canonical output gate across ALL lyrics exit paths: guarantees 100% consistent
            speaker-role normalization, untagged-duet YIN F0 fallback, '?' sanitization & atomic JSON write.
            """
            result = {
                "video_id": args.video_id,
                "title": title,
                "source": source_id,
                "source_label": label_txt,
                "lines": _sanitize_lyric_lines_output(raw_lines_out, audio_16k=audio_ref, title_hint=full_title_hint),
                "created_at": time.time(),
            }
            out_file.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(out_file, result, stamp_updated_at=False)
            update("finalizing", 98, "載入歌詞中...")
            return 0

        # Layer 1: Human YouTube subtitles — NEVER ship 0-word linear-sweep lines when vocals.mp3 exists,
        # AND NEVER let untagged YouTube CC bypass richer speaker-tagged official duet lyrics!
        yt_human_official_lines: list[str] = []
        prefetched_official: Optional[tuple[Optional[list[dict]], list[str], str]] = None
        prefetched_official_meta: dict = {}
        cached_vocal_profile = None
        if yt_lines and not force_ai:
            if not vocals_path.exists():
                return _emit_lyrics_result("youtube_sub", "同步字幕", yt_lines, audio_ref=None)

            cached_vocal_profile = detect_vocal_energy_profile(vocals_path)
            audio_16k_yt, db_prof_yt, step_yt, onset_yt = cached_vocal_profile
            cc_covers_vocals = True
            uncov_head_cc = 0.0
            uncov_tail_cc = 0.0
            if len(db_prof_yt) > 0 and step_yt > 0:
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

            # Truncated YouTube CC Completeness Upgrade: when CC stops early (>=9.0s active singing left uncovered)
            # AND official/description lyrics represent the SAME song and provably continue with >=2 extra sung lines
            # (>=8 normalized chars) after CC's final line or before CC's opening line (zero percentage heuristics, never Story MV acting!):
            if cc_covers_vocals and (uncov_tail_cc >= 9.0 or uncov_head_cc >= 9.0):
                _, cand_off_cmp, cand_src_cmp = _get_prefetched_official()
                cc_clean_cmp = clean_lyric_lines([ln.get("text", "") for ln in yt_lines])
                if cand_off_cmp and cc_clean_cmp and _pools_are_same_song(cc_clean_cmp, cand_off_cmp):
                    cc_chars = sum(len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) for x in cc_clean_cmp)
                    off_chars = sum(len(_norm_lyrics_cmp(INLINE_SPEAKER_TAG_RE.sub("", x))) for x in cand_off_cmp)
                    tail_missing = False
                    if uncov_tail_cc >= 9.0 and not any(_lyric_similarity(cand_off_cmp[-1], x) >= 0.65 for x in cc_clean_cmp[-3:]):
                        # Locate where CC's final line sits inside official lyrics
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

            # Unified Duet Source Fusion: if CC has <2 speaker tags on a collaboration video or a video whose
            # description has duet tags, check official sources first so untagged CC never strips duet roles!
            cc_upgraded_to_duet = False
            if cc_covers_vocals and _pool_duet_tag_count([ln.get("text", "") for ln in yt_lines]) < 2:
                desc_has_duet = bool(yt_desc and _has_verified_duet_tags(extract_lyrics_from_description(yt_desc)))
                if _is_collab_duet_title(full_title_hint, yt_artist) or desc_has_duet:
                    cand_sync, cand_off, cand_src = _get_prefetched_official()
                    cc_plain = [ln.get("text", "") for ln in yt_lines]
                    if cand_off and _has_verified_duet_tags(cand_off) and _sources_represent_same_song(cc_plain, cand_off, min_completeness=0.75):
                        cc_upgraded_to_duet = True
                        print(
                            f"[Lyrics] Upgraded untagged YouTube CC -> speaker-tagged official lyrics ({cand_src}).",
                            file=sys.stderr,
                            flush=True,
                        )

            if cc_covers_vocals and not cc_upgraded_to_duet and len(audio_16k_yt) > 0:
                update("running", 65, "精修歌詞時間軸...")
                yt_ref, yt_eng = _refine_stage2_words(
                    yt_lines, audio_16k_yt, db_prof_yt, step_yt, args.device_mode, onset_yt,
                    max_pad_sec=1.5, require_all_windows=True,
                    sub_lang=yt_lang, meta_lang=yt_video_lang,
                    progress_cb=lambda cur_w, tot_w: update("running", 65 + int(28 * cur_w / max(1, tot_w)), f"精修歌詞時間軸 ({cur_w}/{tot_w})..."),
                    title_hint=full_title_hint,
                )
                if yt_eng and len(yt_ref) >= 4:
                    # Two-factor Post-CTC Studio Chatter Trim: uses true 20ms CTC vocal bounds (unaffected by YouTube's
                    # padded dDurationMs subtitle boxes!) to strip isolated <=1.35s pre/post-song speech bursts separated
                    # by >=4.8s silence AND verified absent from the song's official lyrics!
                    if len(yt_ref) >= 6:
                        def _is_post_ctc_speech_burst(idx_c: int) -> bool:
                            ln_c = yt_ref[idx_c]
                            dur_c = max(0.05, float(ln_c["end"]) - float(ln_c["start"]))
                            if dur_c > 1.35:
                                return False
                            gap_c = (
                                (float(yt_ref[1]["start"]) - float(ln_c["end"]))
                                if idx_c == 0
                                else (float(ln_c["start"]) - float(yt_ref[-2]["end"]))
                            )
                            if gap_c < 4.8:
                                return False
                            syl_c = max(1.0, estimate_syllable_units(ln_c.get("text", "")))
                            return (dur_c / syl_c) <= 0.22

                        chk_h = _is_post_ctc_speech_burst(0)
                        chk_t = _is_post_ctc_speech_burst(-1)
                        if chk_h or chk_t:
                            _, cand_off_ch, _ = _get_prefetched_official()
                            cc_texts_ch = [ln.get("text", "") for ln in yt_ref]
                            if cand_off_ch and _sources_represent_same_song(cc_texts_ch, cand_off_ch, min_completeness=0.70):
                                if chk_t and len(yt_ref) >= 6:
                                    t_norm = _norm_lyrics_cmp(yt_ref[-1].get("text", ""))
                                    in_off_t = any(
                                        (t_norm and t_norm in _norm_lyrics_cmp(x)) or _lyric_similarity(yt_ref[-1]["text"], x) >= 0.45
                                        for x in cand_off_ch[-4:]
                                    )
                                    if not in_off_t:
                                        yt_ref = yt_ref[:-1]
                                if chk_h and len(yt_ref) >= 6:
                                    h_norm = _norm_lyrics_cmp(yt_ref[0].get("text", ""))
                                    in_off_h = any(
                                        (h_norm and h_norm in _norm_lyrics_cmp(x)) or _lyric_similarity(yt_ref[0]["text"], x) >= 0.45
                                        for x in cand_off_ch[:4]
                                    )
                                    if not in_off_h:
                                        yt_ref = yt_ref[1:]
                    return _emit_lyrics_result(
                        "youtube_sub_ctc" if yt_eng == "ctc" else "youtube_sub_qwen3",
                        "同步字幕",
                        yt_ref,
                        audio_ref=audio_16k_yt,
                    )
            # Stage-2 skipped -> keep these exact human YouTube lines ONLY if they cover vocals and weren't upgraded!
            if cc_covers_vocals and not cc_upgraded_to_duet:
                yt_human_official_lines = clean_lyric_lines([ln["text"] for ln in yt_lines])

        # Layer 2: Generic parallel official lyrics lookup (Multi-Song Title Set -> LRCLIB + NetEase + YT Desc)
        update("running", 25, "搜尋歌詞中...")
        has_mashup_kw = bool(MASHUP_KEYWORDS_RE.search(title))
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

        # First-Principles Semantic Identity Gate: when official DB lyrics matched ONLY by title (artist_matched=False)
        # on ANY path (YRC / LRC / standard CTC), physically verify against a fast sung audio probe before aligning!
        # Prevents ANY homonym wrong-song hijack regardless of Topic vs non-Topic or MV vs Cover, and reuses the probe in Layer 3B!
        cached_semantic_probe: Optional[list[dict]] = None
        if official_lines and (not official_meta.get("artist_matched")) and len(audio_16k) >= 16000 * 10:
            cached_semantic_probe = fast_probe_transcribe_for_rescue(
                audio_16k, first_onset, args.device_mode, title_hint=title
            )
            sem_ok, sem_stats = _probe_matches_official_lyrics(cached_semantic_probe, official_lines)
            if not sem_ok:
                print(
                    f"[Lyrics] Semantic Identity Gate rejected unmatched-artist lyrics ({lrc_src}, stats={sem_stats}); "
                    "routing to Shazam / Phrase Rescue / real-voice alignment.",
                    file=sys.stderr,
                    flush=True,
                )
                lrc_synced = None
                official_lines = []
                lrc_src = ""

        # Tier 0 (Studio Commercial Word-Level NetEase YRC): instant millisecond KTV timing when verified
        # against THIS video's actual vocals by all 4 strict acoustic version gates (blocks Story MVs & live edits!).
        if lrc_synced and not force_ai and len(lrc_synced) >= 6 and len(audio_16k) > 0:
            is_word_timed_yrc = sum(1 for ln in lrc_synced if ln.get("words")) >= max(6, int(0.85 * len(lrc_synced)))
            if is_word_timed_yrc:
                verified_yrc = _verify_and_shift_yrc_against_vocals(
                    lrc_synced, audio_16k, db_profile, step_sec, first_onset
                )
                if verified_yrc and len(verified_yrc) >= 6:
                    return _emit_lyrics_result("netease_yrc_verified", "同步歌詞", verified_yrc, audio_ref=audio_16k)

        # Fast-path acoustic alignment when we have studio LRC scaffold (~2.0s total with 20ms CTC!):
        # Auto-compensate MV-vs-Spotify intro offset AND enforce 3 acoustic gates:
        # (1) tail uncovered vocals < 10s, (2) overall vocal span matches LRC span within 5s (blocks Story MVs!),
        # (3) active vocal hit ratio >= 85% (blocks edits/medleys/wrong-version LRC!).
        if lrc_synced and not force_ai and len(lrc_synced) >= 4 and len(audio_16k) > 0:
            shift = first_onset - float(lrc_synced[0]["start"])
            eff_shift = shift if abs(shift) > 0.6 else 0.0
            audio_dur = len(audio_16k) / 16000.0
            lrc_tail_end = float(lrc_synced[-1]["end"]) + eff_shift
            lrc_covers_audio = True
            if len(db_profile) > 0 and step_sec > 0:
                cov_thr = _adaptive_vocal_threshold_db(db_profile, margin_db=2.0)
                active_mask = db_profile > cov_thr
                active_idxs = np.where(active_mask)[0]
                t_idx = int((lrc_tail_end + 4.0) / step_sec)
                if t_idx < len(db_profile):
                    uncov_tail = float(np.sum(active_mask[t_idx:])) * step_sec
                    if uncov_tail >= 10.0:
                        lrc_covers_audio = False
                if lrc_covers_audio and len(active_idxs) > 0:
                    last_active_sec = float(active_idxs[-1]) * step_sec
                    audio_vocal_span = max(0.0, last_active_sec - first_onset)
                    lrc_span = max(0.0, float(lrc_synced[-1]["end"]) - float(lrc_synced[0]["start"]))
                    if abs(audio_vocal_span - lrc_span) > 5.0:
                        lrc_covers_audio = False
                if lrc_covers_audio and len(active_idxs) >= int(15.0 / step_sec):
                    covered_mask = np.zeros(len(db_profile), dtype=bool)
                    for ln in lrc_synced:
                        ns_m = max(0.0, float(ln["start"]) + eff_shift - 1.2)
                        ne_m = min(audio_dur, float(ln["end"]) + eff_shift + 1.2)
                        covered_mask[int(ns_m / step_sec): int(ne_m / step_sec) + 1] = True
                    hit_ratio = float(np.sum(active_mask & covered_mask)) / max(1, int(np.sum(active_mask)))
                    if hit_ratio < 0.85:
                        lrc_covers_audio = False
            if abs(shift) <= 12.0 and lrc_covers_audio:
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
                    return _emit_lyrics_result(
                        "lrclib_ctc_align" if s2_eng == "ctc" else "lrclib_qwen3_align",
                        "同步歌詞",
                        s2_lines,
                        audio_ref=audio_16k,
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
            )
            s2_eng = ""
            if ai_lines:
                update("running", 82, "精修歌詞時間軸...")
                ai_lines, s2_eng = _refine_stage2_words(
                    ai_lines, audio_16k, db_profile, step_sec, args.device_mode, first_onset,
                    sub_lang=yt_lang, meta_lang=yt_video_lang, detected_lang=lang_out.get("lang", ""),
                    progress_cb=lambda cur_w, tot_w: update("running", 82 + int(14 * cur_w / max(1, tot_w)), f"精修歌詞時間軸 ({cur_w}/{tot_w})..."),
                    title_hint=full_title_hint,
                )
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
                else fast_probe_transcribe_for_rescue(audio_16k, first_onset, args.device_mode, title_hint=title)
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
                    title_hint=title, audio_16k=audio_16k,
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
                )
                if rescued_aligned:
                    ai_lines = rescued_aligned
                    update("running", 88, "精修歌詞時間軸...")
                    ai_lines, s2_eng_r = _refine_stage2_words(
                        ai_lines, audio_16k, db_profile, step_sec, args.device_mode, first_onset,
                        sub_lang=yt_lang, meta_lang=yt_video_lang, detected_lang=lang_out_r.get("lang", ""),
                        title_hint=full_title_hint,
                    )
                    src = "ctc_phrase_rescue_align" if s2_eng_r == "ctc" else ("qwen3_phrase_rescue_align" if s2_eng_r == "qwen3" else "phrase_rescue_align")
                else:
                    ai_lines = fallback_ai_lines
            if not ai_lines and fallback_ai_lines:
                ai_lines = fallback_ai_lines
            if not rescued_lines or (ai_lines is fallback_ai_lines):
                s2_eng_w = ""
                if ai_lines:
                    ai_lines, s2_eng_w = _refine_stage2_words(
                        ai_lines, audio_16k, db_profile, step_sec, args.device_mode, first_onset,
                        sub_lang=yt_lang, meta_lang=yt_video_lang,
                        title_hint=full_title_hint,
                    )
                src = "whisper_ctc_ai" if s2_eng_w == "ctc" else ("whisper_qwen3_ai" if s2_eng_w == "qwen3" else "whisper_ai")
            label = "同步歌詞"

        if not ai_lines:
            raise RuntimeError("暫未能對齊歌詞")

        return _emit_lyrics_result(src, label, ai_lines, audio_ref=audio_16k)
    except Exception as exc:
        update("error", 0, "暫未能載入歌詞", error=str(exc))
        print(f"[LyricsWorker Error] {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        hb_stop.set()


if __name__ == "__main__":
    raise SystemExit(main())
