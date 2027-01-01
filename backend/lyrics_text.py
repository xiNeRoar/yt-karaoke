"""Pure text, grammar, parsing, credit-block closure & KTV formatting contracts for YouTube AI Karaoke.

Zero PyTorch / ONNX / audio runtime dependencies — fast to import, strictly deterministic, and independently testable.
"""

from __future__ import annotations

import html
import re
from difflib import SequenceMatcher
from typing import Optional

LIVE_KEYWORDS_RE = re.compile(
    r"(\blive\b|\bconcert\b|演唱會|演唱会|音樂會|音乐会|現場|现场|\bcover\b|翻唱|\bacoustic\b|\bunplugged\b|\bremix\b|"
    r"plug\s*dj|\bmedley\b|串燒|\bktv\b|試聽|试听|短版|\bcut\b|\bclip\b|片段|\bmashup\b|組曲|组曲|合集|精選|精选|聯唱|联唱|"
    r"\bfirst\s+take\b|\btiny\s+desk\b|\bsession\b|\bbusking\b|彈唱|弹唱|不插電|不插电|聲生不息|声生不息|\bchill\s*club\b|"
    r"\bsped\s*up\b|\bslowed\b|\bnightcore\b|改詞|改词|惡搞|恶搞|\bparody\b)",
    re.IGNORECASE,
)


PARODY_OR_ALT_LANG_RE = re.compile(
    r"(改詞|改词|重填|新填詞|新填词|惡搞|恶搞|搞笑版|\bparody\b|\btranslyrics?\b|二創|二创|"
    r"廣東話版|广东话版|廣東話翻唱|广东话翻唱|粵語版|粤语版|粵語翻唱|粤语翻唱|"
    r"國語版|国语版|中文版|日文版|日語版|日语版|英文版|英語歌|中国語|中國語|広東語|韓国語)",
    re.IGNORECASE,
)


SPEED_ALTERED_RE = re.compile(r"(\bsped\s*up\b|\bslowed\b|\bnightcore\b)", re.IGNORECASE)


MASHUP_KEYWORDS_RE = re.compile(
    r"(\bmashup\b|\bmedley\b|串燒|串烧|組曲|组曲|聯唱|联唱|\btop\s*\d+\b|歌單|歌单|連播|连播)",
    re.IGNORECASE,
)


# Compilation/show words that ONLY imply a multi-song medley on long videos (>= 5.5 min),
# NEVER on 3-minute single-song live performances (e.g. 'XXX (勁歌金曲頒獎典禮)').
LONG_ONLY_MASHUP_KEYWORDS_RE = re.compile(
    r"(合集|合輯|精選|精选|特輯|特辑|勁歌金曲|劲歌金曲)",
    re.IGNORECASE,
)


HALLUCINATION_RE = re.compile(
    r"(訂閱|订阅|按讚|点赞|感謝觀看|感谢观看|字幕組|字幕组|字幕視聽|字幕提供|Amara\.org|謝謝收看|谢谢收看|"
    r"Subscribe|Thanks for watching|獨播劇場|YoYoTelevision|"
    r"اشتركوا\s+في\s+القناة|Підписуйтесь|Подписывайтесь|Субтитры\s+(?:создавал|сделал|подготовил)|구독과\s*좋아요|"
    r"\b(?:Subtitles|Captions|Translated)\s+by\b)",
    re.IGNORECASE,
)


# Standalone single-utterance Whisper silence/outro hallucinations — applied ONLY to raw Whisper ASR segments,
# NEVER to official lyrics or human subtitles (so real songs like《謝謝儂》or 'Thank You' stay 100% intact).
ASR_STANDALONE_HALLUCINATION_RE = re.compile(
    r"^\s*(?:謝謝|谢谢|多謝|多谢|Thank\s+you(?:\s+(?:very|so)\s+much)?|Thanks|ご視聴ありがとうございました|다음\s*영상에서\s*만나요)\s*[.!！。~～?？]*\s*$",
    re.IGNORECASE,
)


GARBAGE_CHARS_RE = re.compile(r"[\ufffd\u0400-\u04FF]")  # Legacy replacement char or Cyrillic hallucinations


_SCRIPT_HALLUCINATION_RANGES: tuple[tuple[str, re.Pattern, set[str]], ...] = (
    ("cyrillic", re.compile(r"[\u0400-\u04FF]"), {"ru", "uk", "bg", "sr", "be", "mk", "kk", "mn"}),
    ("arabic", re.compile(r"[\u0600-\u06FF]"), {"ar", "fa", "ur", "ps"}),
    ("hebrew", re.compile(r"[\u0590-\u05FF]"), {"he", "iw", "yi"}),
    ("devanagari", re.compile(r"[\u0900-\u097F]"), {"hi", "mr", "ne", "sa"}),
    ("thai", re.compile(r"[\u0E00-\u0E7F]"), {"th"}),
)


def is_foreign_script_asr_hallucination(text: str, song_lang: str = "") -> bool:
    """Song-level script-consistency guard for free-ASR segments (Whisper / Qwen3 / FireRed2):
    Always rejects Unicode replacement '\ufffd'. Rejects segments containing Cyrillic/Arabic/Hebrew/
    Devanagari/Thai scripts when the song's detected language does NOT belong to that script family,
    while 100% preserving legitimate Russian/Ukrainian/Thai/Arabic/Hindi songs!
    """
    s = text or ""
    if "\ufffd" in s:
        return True
    sl = (song_lang or "").strip().lower().split("-")[0].split("_")[0]
    for _name, pat, allowed_langs in _SCRIPT_HALLUCINATION_RANGES:
        if pat.search(s):
            if sl and sl in allowed_langs:
                continue
            return True
    return False


def is_asr_repetition_loop(text: str) -> bool:
    """Language-agnostic N-gram repetition / runaway-decode loop detector for free-ASR chunk outputs
    (catches Whisper/Qwen3-ASR/FireRed2 infinite repetition loops & wordless-vocalizing stutters like
    'u-u-u-u-u-u-u-u-u-' on instrumental solos or heavy reverb without rejecting natural 2-4x chorus hooks
    like 'la la la', 'oh oh oh', or 'na na na na').
    """
    compact = re.sub(r"[\s，。！？、；：,.!?;:~～\-—]+", "", (text or "").lower())
    n = len(compact)
    if n >= 8:
        # Single-character runaway stutter (e.g. 'w u-u-u-u-u-u-u-u-u-' -> >=8 chars with >=75% one repeated char)
        top_ch = max(compact.count(ch) for ch in set(compact))
        if top_ch >= 7 and (top_ch / float(n)) >= 0.75:
            return True
    if n < 24:
        return False
    # Check repeated substring periods of length 1..12 covering >= 70% of the chunk (and >= 6 repeats)
    for period in range(1, min(13, n // 5 + 1)):
        counts: dict[str, int] = {}
        step = period
        for i in range(0, n - period + 1, step):
            gram = compact[i : i + period]
            counts[gram] = counts.get(gram, 0) + 1
        if not counts:
            continue
        top_cnt = max(counts.values())
        if top_cnt >= 6 and (top_cnt * period) / float(n) >= 0.70:
            return True
    return False


_CENSOR_MASK_TOKEN_RE = re.compile(r"(?:\*{2,}|[A-Za-z]\*+|[○口□×]{2,})")


def censor_mask_score(lines: list[str]) -> int:
    """Count explicit censorship mask tokens ('***', 'f***', '○○') across a candidate lyric sheet."""
    if not lines:
        return 0
    return sum(len(_CENSOR_MASK_TOKEN_RE.findall(ln or "")) for ln in lines)


_ZH_CREDIT_ROLE_PAT = (
    r"(?:作[詞词](?:\s*/\s*作曲)?|作曲|[編编]曲|[編编]程|[監监][製制]|[製制]作人|混音|[縮缩]混|[錄录]音|和[音聲声]|母[帶带]|"
    r"出品|[發发]行|原唱|翻唱|演唱|主唱|[詞词]曲|吉他|結他|[貝贝]斯|鼓|[鍵键][盤盘]|合成器|弦[樂乐]|打[擊击][樂乐]|"
    r"[大小中]?提琴|[薩萨]克斯|小[號号]|[長长][號号笛]|口琴|古[箏筝]|二胡|琵琶|音[效頻频]|"
    r"企[劃划]|策[劃划]|[統统][籌筹]|[後后]期|[視视][覺觉]|封面|美[編编]|文案|宣[傳传]|推[廣广]|[鳴鸣][謝谢]|[監监]棚|"
    r"翻[譯译]|[譯译]者|字幕|校[對对]|[時时][間间][軸轴]|歌[詞词][製制]作|歌名|歌手|[專专][輯辑]|"
    r"(?:助理|副|主|資深|资深|[總总]|[現现][場场]|[後后]期|聲[音學学]|声音|音[訊讯頻频])?工程[師师]|"
    r"[詞词]|曲|[編编]|[監监]|OP|SP|ISRC"
    r"|[\u4e00-\u9fff]{0,4}(?:吉他|結他|[貝贝]斯|鼓|[鍵键][盤盘]|[鋼钢]琴|提琴|弦[樂乐]|管[樂乐]|打[擊击][樂乐]|合成器|和[音聲声]|合音|人[聲声]|"
    r"[錄录]音|混音|[縮缩]混|母[帶带]|[製制]作|配唱|[編编]曲|[編编]程|[監监][製制]|音[樂乐]|藝[術术]|[視视][覺觉]|企[劃划]|策[劃划]|[統统][籌筹]|[後后]期|版[權权](?:[聲声]明)?|法[律务][聲声]明|免[責责][聲声]明|授[權权][聲声]明|"
    r"[發发]行|出品|宣[傳传]|[鳴鸣][謝谢]|翻[譯译]|字幕)(?:[室棚師师組组團团手長长人理監监員员]|工程[師师]|指導|指导|[總总][監监]|[編编][寫写]|助理|[團团][隊队]|[設设][計计]|[處处]理)?)"
)


_EN_CREDIT_ROLE_PAT = (
    r"(?:(?:(?:Acoustic|Electric|Lead|Rhythm|Bass|Additional|Live|Backing|Background|Vocal|Strings?|Brass|Horn|Woodwind|Co-|Executive|Assistant|Chief|Sound|Audio|Mixing|Mastering|Recording|Music|Creative|Art|Visual|MV|Video|Spatial|Dolby)\s+)*"
    r"(?:Lyricist|Lyrics|Words|Composer|Composed|Music|Written|Arranger|Arranged|Arrangement|Producer|Produced|Production|"
    r"Director|Directed|Mixed|Mixing|Mastered|Mastering|Recorded|Recording|Engineered|Engineers?|Engineering|Programmed|Programming|Programme|Program|"
    r"Synthesizers?|Synths?|Guitars?|Bass|Drums?|Percussion|Piano|Keyboards?|Keys|Strings?|Violin|Viola|Cello|Flute|Saxophone|Trumpet|Trombone|Horns?|Harp|Band|Orchestra|"
    r"Vocalist|Backing\s+Vocals?|Background\s+Vocals?|Harmony|Vocals?|Chorus|Studio|Label|Publisher|Published|Copyright|Artwork|Design|Promotion|A&R|"
    r"Translated|Translation|Subtitles?|Subtitled|Captions?|Captioned)"
    r"(?:\s*(?:&|and|/|,)\s*(?:[A-Za-z][A-Za-z\s-]{1,24}))*"
    r"(?:\s+by)?)"
)


_EN_CREDIT_BY_PAT = (
    r"(?:(?:Co-|Executive|Assistant|Chief|Sound|Audio|Vocal|Mixing|Mastering|Recording|Music|All\s+Instruments?)\s+)*"
    r"(?:Mastered|Mixed|Recorded|Produced|Arranged|Composed|Written|Engineered|Directed|Programmed|Edited|Performed|Lyrics|Music|Vocals?|Translated|Subtitled|Subtitles|Captions?)\s+by\s+\S"
)


_CREDIT_PAREN_QUAL_PAT = r"(?:\s*[\(\[（【][^()\[\]（）【】]{1,36}[\)\]）】])?"


CREDIT_LINE_RE = re.compile(
    rf"^\s*(?:"
    rf"(?:(?:Production|Music|Song|Audio|Video|MV|Album|Track)\s+Credits?|Credits?|人員名單|製作名單|幕後名單)\s*[:：\-]?\s*$"
    rf"|(?:{_ZH_CREDIT_ROLE_PAT}|{_EN_CREDIT_ROLE_PAT})\s*[:：\-]"
    rf"|(?:{_ZH_CREDIT_ROLE_PAT}|{_EN_CREDIT_ROLE_PAT}){_CREDIT_PAREN_QUAL_PAT}\s*[:：]"
    rf"|(?:{_ZH_CREDIT_ROLE_PAT}\s*{_EN_CREDIT_ROLE_PAT}|{_EN_CREDIT_ROLE_PAT}\s*{_ZH_CREDIT_ROLE_PAT}){_CREDIT_PAREN_QUAL_PAT}\s*[:：\-]"
    rf"|[\(\[（【]\s*(?:{_ZH_CREDIT_ROLE_PAT}|{_EN_CREDIT_ROLE_PAT}|{_ZH_CREDIT_ROLE_PAT}\s*{_EN_CREDIT_ROLE_PAT}|{_EN_CREDIT_ROLE_PAT}\s*{_ZH_CREDIT_ROLE_PAT})\s*[\)\]）】]\s*[:：]"
    rf"|{_EN_CREDIT_BY_PAT}"
    rf"|{_ZH_CREDIT_ROLE_PAT}\s*[\(\[（【]\s*{_EN_CREDIT_ROLE_PAT}\s*[\)\]）】]\s+\S"
    rf"|(?:℗|©|\(P\)|\(C\)|OP\s*/\s*SP\b|ISRC\b)\s*[:：\-]?\s*\S"
    rf")",
    re.IGNORECASE,
)


SECTION_HEADER_RE = re.compile(
    r"^\s*[\[\(（【\-—–]?\s*(?:intro|outro|verse|pre-?chorus|chorus|bridge|hook|interlude|instrumental|music|solo|rap|break|refrain|coda|end)\s*(?:\d+[a-z]?)?\s*[\]\)）】\-—–]?\s*$",
    re.IGNORECASE,
)


# Universal non-lyric legal / copyright / anti-AI-training / platform boilerplate contract across TC, SC, EN, JA, KO.
# Eliminates the entire 2025/2026 NetEase / QQ Music / YouTube legal-disclaimer class that otherwise steals 6-10s
# of monotonic forced-alignment syllable budget from real song endings.
LEGAL_BOILERPLATE_RE = re.compile(
    r"(?:"
    r"(?:版[權权]|法[律务]|免[責责]|授[權权])[聲声]明"
    r"|著作[權权]人"
    r"|未[經经](?:書面|书面)?(?:[許许]可|授[權权]).{0,24}(?:不得|禁止|翻唱|翻[錄录]|[轉转][載载]|使用|商用)"
    r"|(?:本作品|本歌曲|本[錄录]音|此作品).{0,16}(?:禁止|不得).{0,20}(?:用[於于]|使用|翻唱|\bAI\b|人工智能)"
    r"|禁止用[於于].{0,16}(?:人工智能|\bAI\b|模型|[訓训][練练]|生成)"
    r"|人工智能.{0,16}(?:[訓训][練练]|模仿|學習|学习|生成)"
    r"|版[權权]所有.{0,10}(?:翻版必究|侵[權权]必究|不得|保留|©)"
    r"|侵[權权]必究|翻版必究|保留(?:一切|所有)[權权]利"
    r"|(?:QQ音[樂乐]|網易雲音[樂乐]|网易云音乐|酷狗音[樂乐]|騰訊音[樂乐]|腾讯音乐).{0,12}(?:[獨独]家|版[權权]|授[權权]|正版|提供)"
    r"|\ball\s+rights\s+reserved\b"
    r"|\bunauthorized\s+(?:reproduction|copying|use|distribution|broadcasting)\b"
    r"|\b(?:provided|licensed)\s+to\s+youtube\s+by\b|\bauto-generated\s+by\s+youtube\b"
    r"|\blyrics?\s+(?:powered|provided)\s+by\b"
    r"|無断(?:転載|使用|複製)禁止|무단\s*(?:전재|복제|배포)"
    r")",
    re.IGNORECASE,
)


_STANZA_PERFORMER_HEADER_RE = re.compile(
    r"^\s*[\(\[（【]\s*([^()\[\]（）【】]{1,24})\s*[\)\]）】]\s*$"
)

_SUNG_EXCL_RE = re.compile(
    r"^(?:oh+|ah+|uh+|mm+|hm+|oo+h?|hey+|yo+|yeah+|yea+|yep|yay|woah+|whoa+|la+|na+|ha+|da+|ba+|woo+|ayy+|skrrt|ok|okay|啊+|哦+|喔+|唉+|嗯+|哈+|啦+|耶+)$",
    re.IGNORECASE,
)


VERSION_TAG_RE = re.compile(
    r"(\blive\b|\bremix\b|\bdj\b|\bcover\b|\binstrumental\b|\bkaraoke\b|\boff\s*vocal\b|\bacoustic\b|\bunplugged\b|伴奏|翻唱|[現现][場场]|演[唱会會])",
    re.IGNORECASE,
)


NON_LIVE_VERSION_TAG_RE = re.compile(
    r"(\bremix\b|\bdj\b|\bcover\b|\binstrumental\b|\bkaraoke\b|\boff\s*vocal\b|\bacoustic\b|\bunplugged\b|伴奏|翻唱)",
    re.IGNORECASE,
)


LIVE_RECORDING_TAG_RE = re.compile(
    r"(\blive\b|\bconcert\b|\btour\b|\bunplugged\b|演唱會|演唱会|音樂會|音乐会|現場|现场)",
    re.IGNORECASE,
)


def _is_non_chinese_cjk(text: str) -> bool:
    """True when text is genuinely Japanese or Korean (must NEVER be passed through Chinese OpenCC!).
    Uses script-ratio gating on full songs (>=30 chars) so a single Japanese/Korean loanword inside a
    40-line Chinese song never disables HK Traditional conversion, while short JP/KR titles/lines stay protected!
    """
    s = text or ""
    if not re.search(r"[\u3040-\u30ff\uac00-\ud7af]", s):
        return False
    compact = re.sub(r"[\s\W_]+", "", s)
    total = max(1, len(compact))
    kana = len(re.findall(r"[\u3040-\u30ff]", compact))
    hangul = len(re.findall(r"[\uac00-\ud7af]", compact))
    if total >= 30:
        return (kana / total >= 0.03) or (hangul / total >= 0.05)
    hanzi = len(re.findall(r"[\u4e00-\u9fff]", compact))
    if hanzi == 0:
        return True
    return ((kana + hangul) / total >= 0.15) or ((kana + hangul) >= 2)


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
    First-principles structural safeguards:
    - Rejects YouTube chapter tracklists (`00:00 ...`, `[01:23] ...`).
    - Splits bilingual/translated description blocks cleanly on translation/romanization headers AND abrupt
      cross-script stanza switches so original lyrics + translation NEVER concatenate into a 2x monster block!
    - Preserves multi-stanza lyrics, long rap bars, alphanumeric hooks ('Y2K', '5G'), and canonical duet tags
      while stripping promo paragraphs, social handles/hashtags, URLs, and credit blocks.
    """
    if not yt_desc or len(yt_desc) < 80:
        return []
    url_re = re.compile(
        r"(https?://|www\.|(?:^|\s)[@#][A-Za-z0-9_\u4e00-\u9fff]{2,}|"
        r"\b[a-z0-9](?:[a-z0-9-]{0,30}[a-z0-9])?\.(?:com|net|org|io|me|ee|co|tv|be|jp|hk|tw|kr|cn|fm|gg|ly|to|cc)\b|"
        r"\big\s*[:：]|訂閱|订阅|頻道|频道|商業合作|商业合作|email)",
        re.IGNORECASE,
    )
    lyrics_hdr_re = re.compile(
        r"^\s*[\[\(（【]?\s*(?:歌[詞词]|lyrics?|가사|(?:中|日|韓|韩|英)文歌[詞词])\s*[\]\)）】]?\s*[:：\-—]*\s*$",
        re.IGNORECASE,
    )
    trans_hdr_re = re.compile(
        r"^\s*[\[\(（【]?\s*(?:(?:中文|英文|日文|韓文|韩文|國語|粵語)?翻[譯译]|(?:english|chinese|korean|japanese)?\s*translation|romaji|romanization|羅馬拼音|罗马拼音|拼音|空耳|中文[對对]照)\s*[\]\)）】]?\s*[:：\-—]*\s*$",
        re.IGNORECASE,
    )
    chapter_ts_re = re.compile(r"^\s*[\[\(（]?\d{1,2}:\d{2}(?::\d{2})?[\]\)）]?\s*(?:[-—–|｜]|\s)\s*\S")

    blocks: list[tuple[list[str], bool, bool]] = []  # (lines, is_translation_block, is_explicit_lyrics_block)
    cur_block: list[str] = []
    cur_is_trans = False
    cur_is_explicit = False
    blank_run = 0
    at_stanza_start = True

    def _flush_block() -> None:
        nonlocal cur_block, cur_is_trans, cur_is_explicit
        if cur_block:
            # Reject YouTube chapter/tracklist blocks (>=25% lines starting with timestamps)
            ts_cnt = sum(1 for x in cur_block if chapter_ts_re.match(x))
            if ts_cnt < max(2, int(len(cur_block) * 0.25)):
                blocks.append((cur_block, cur_is_trans, cur_is_explicit))
        cur_block = []

    def _block_dom_script(ls: list[str]) -> str:
        counts: dict[str, int] = {}
        for x in ls:
            k = _line_script_kind(x)
            if k != "other":
                counts[k] = counts.get(k, 0) + 1
        if not counts:
            return "other"
        top_k = max(counts, key=counts.get)
        return top_k if counts[top_k] >= max(4, int(len(ls) * 0.65)) else "mixed"

    for raw in yt_desc.splitlines():
        s = raw.strip()
        if not s:
            blank_run += 1
            at_stanza_start = True
            if blank_run >= 3:
                _flush_block()
                cur_is_trans = False
                cur_is_explicit = False
            continue
        had_blank = blank_run >= 1
        blank_run = 0
        if lyrics_hdr_re.match(s):
            _flush_block()
            cur_is_trans = False
            cur_is_explicit = True
            at_stanza_start = True
            continue
        if trans_hdr_re.match(s):
            _flush_block()
            cur_is_trans = True
            cur_is_explicit = False
            at_stanza_start = True
            continue
        if chapter_ts_re.match(s):
            _flush_block()
            cur_is_trans = False
            cur_is_explicit = False
            at_stanza_start = True
            continue
        if SECTION_HEADER_RE.match(s):
            at_stanza_start = True
            continue
        if at_stanza_start and not _extract_standalone_speaker_prefix(s):
            m_ph = _STANZA_PERFORMER_HEADER_RE.match(s)
            if m_ph:
                inner_ph = m_ph.group(1).strip()
                is_section_kw = bool(
                    re.search(r"\b(?:intro|outro|verse|pre-?chorus|chorus|bridge|hook|rap|part)\b", inner_ph, re.IGNORECASE)
                )
                is_single_handle = (
                    (" " not in inner_ph)
                    and not _SUNG_EXCL_RE.match(inner_ph)
                    and bool(re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", inner_ph))
                )
                if is_section_kw or is_single_handle:
                    continue
        has_cjk_line = bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", s))
        min_line_len = 1 if has_cjk_line else 2
        max_line_len = 135 if not has_cjk_line else 72
        is_editorial_blurb = (
            has_cjk_line
            and len(s) >= 20
            and bool(re.search(r"《[^》]{1,40}》", s))
            and bool(re.search(r"[！!。]\s*$", s))
        )
        if (
            url_re.search(s)
            or is_editorial_blurb
            or CREDIT_LINE_RE.match(s)
            or LEGAL_BOILERPLATE_RE.search(s)
            or HALLUCINATION_RE.search(s)
            or len(s) > max_line_len
            or len(s) < min_line_len
        ):
            _flush_block()
            cur_is_trans = False
            cur_is_explicit = False
            at_stanza_start = True
            continue
        # Must contain real text across CJK/Kana/Hangul/Latin/Extended/Cyrillic/Thai/Arabic/Devanagari or hooks ('Y2K', '5G')
        if re.search(
            r"[\u4e00-\u9fff\U00020000-\U0002FA1F\u3105-\u312F\u3040-\u30ff\uac00-\ud7af\u0400-\u04FF\u0E00-\u0E7F\u0600-\u06FF\u0900-\u097F]"
            r"|[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]{2,}|(?:[A-Za-z][0-9]|[0-9][A-Za-z])",
            s,
        ):
            # Split bilingual stacked full-song blocks on abrupt cross-script stanza switches
            # (e.g. JA/KO -> ZH, EN -> ZH/JA/KO, ZH -> JA/KO) without ever splitting an EN chorus out of a CJK/JP/KP song!
            if had_blank and len(cur_block) >= 8:
                dom_prev = _block_dom_script(cur_block)
                cur_k = _line_script_kind(s)
                is_cross_script_trans = (
                    (dom_prev in ("ja", "ko") and cur_k == "zh")
                    or (dom_prev == "en" and cur_k in ("zh", "ja", "ko"))
                    or (dom_prev == "zh" and cur_k in ("ja", "ko"))
                )
                if is_cross_script_trans:
                    _flush_block()
                    cur_is_trans = True
                    cur_is_explicit = False
            cur_block.append(s)
            at_stanza_start = False
        else:
            _flush_block()
            cur_is_trans = False
            cur_is_explicit = False
            at_stanza_start = True
    _flush_block()

    # Prefer explicit [Lyrics]/[歌詞]-headed non-translation blocks first so promo essays NEVER beat real lyrics;
    # otherwise pick the longest non-translation block (>=8 lines).
    explicit_orig = [b for b, is_tr, is_exp in blocks if (not is_tr) and is_exp and len(b) >= 8]
    if explicit_orig:
        best_block = max(explicit_orig, key=len)
        return clean_lyric_lines(best_block)
    orig_blocks = [b for b, is_tr, _ in blocks if (not is_tr) and len(b) >= 8]
    if not orig_blocks:
        return []
    best_block = max(orig_blocks, key=len)
    return clean_lyric_lines(best_block)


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
    """Universal singability & instrumental/end-marker contract:
    Strips ALL punctuation/wrapper symbols; rejects pure-symbol unsingable lines ('-', '---', '...', '>>>')
    and universal instrumental/end placeholders ('-Music-', '-End-', '[Instrumental]', '純音樂請欣賞').
    """
    low = re.sub(r"[\s\-—–_\[\]\(\)（）【】<>《》「」『』~～♪♫•·*+=/\\|,，。.!！?？:：;；'\"`]+", "", (s or "")).lower()
    return low in ("", "純音樂", "纯音乐", "純音樂請欣賞", "纯音乐请欣赏", "puremusic", "instrumental", "music", "音樂", "音乐", "end", "theend")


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


# Unsung language & vocal-mode annotation tags (e.g. '（國）', '（粵）', '(國/粵)', '(Cantonese)', '(Mandarin)', '（獨白）')
# — stripped from display text AND skipped by CTC tokenization so they NEVER appear on screen or steal word timestamps!
_LANG_ATOM_PAT = (
    r"(?:國語?|国语?|粵語?|粤语?|普通話|普通话|廣東話|广东话|中文|英文|日文|韓文|韩文|閩南語?|闽南语?|台語|台语|"
    r"國|国|粵|粤|中|英|日|韓|韩|cantonese|mandarin|english|japanese|korean)"
)
_LANG_OR_VOCAL_TAG_RE = re.compile(
    rf"[\(\[（【]\s*(?:"
    rf"{_LANG_ATOM_PAT}(?:\s*[/／・,&＆+＋]\s*{_LANG_ATOM_PAT})*"
    rf"|rap|獨白|独白|念白|口白|和聲|和声|合聲|合声|間奏|间奏"
    rf")\s*[\)\]）】]",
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
    """Strip HTML tags/entities ('<b>...</b>', '&#39;'), Unicode replacement/object chars ('\ufffc'/'\ufffd'),
    CC accessibility stage cues ('[MALE VOICE]', '[Applause]'), music-note symbols ('♪'),
    unmatched orphan brackets, and '?'/'？'.
    """
    if not text:
        return ""
    s = html.unescape(str(text)) if ("&" in str(text) and ";" in str(text)) else str(text)
    if "\ufffc" in s or "\ufffd" in s:
        s = s.replace("\ufffc", "").replace("\ufffd", "")
    if "<" in s and ">" in s:
        s = _INLINE_HTML_TAG_RE.sub(" ", s)
    if any(b in s for b in "[【(（"):
        s = _CC_STAGE_CUE_RE.sub(" ", s)
        s = _LANG_OR_VOCAL_TAG_RE.sub(" ", s)
        # Strip YouTube CC accessibility speaker brackets preceding a music-note marker
        # (e.g. '[Aladdin] ♪ Now I'm...', '[Jasmine] ♪ Soaring...', '[together] ♪ Feeling ♪')
        s = re.sub(r"^\s*\[[^\[\]]{1,28}\]\s*(?=[♪♫♬♩🎵🎶])", "", s)
    s = re.sub(r"[♪♫♬♩🎵🎶]+", " ", s)
    if strip_unmatched:
        s = _strip_unmatched_brackets_on_line(s)
    s = _strip_lyric_question_marks(s)
    return re.sub(r"\s+", " ", s).strip()


def _sanitize_subtitle_lines(sub_lines: Optional[list[dict]]) -> Optional[list[dict]]:
    """Sanitize cached or downloaded YouTube subtitle lines BEFORE Stage-2 CTC tokenization so raw HTML tags
    (e.g. '<b>...</b>') or '[MALE VOICE]' cues in historical meta.json never turn into phantom CTC tokens!
    Runs structural edge credit-block closure BEFORE per-line CREDIT_LINE_RE filtering so unseen credit roles
    adjacent to confirmed credit anchors are stripped symmetrically with parse_lrc/clean_lyric_lines!
    """
    if not sub_lines:
        return sub_lines
    non_lyric_cue_re = re.compile(r"^[\[\(（【][^\]\)）】]{1,32}[\]\)）】]$")
    pre_staged: list[dict] = []
    pending_spk = ""
    for ln in sub_lines:
        raw_t = str(ln.get("text") or "").strip()
        if not raw_t:
            continue
        sp_only = _extract_standalone_speaker_prefix(raw_t)
        if sp_only:
            pending_spk = sp_only
            continue
        if non_lyric_cue_re.match(raw_t) and not DUET_PAREN_SPEAKER_LINE_RE.match(raw_t):
            continue
        clean_t = _clean_inline_lyric_markup(raw_t, strip_unmatched=True)
        if not clean_t:
            continue
        sp_only_c = _extract_standalone_speaker_prefix(clean_t)
        if sp_only_c:
            pending_spk = sp_only_c
            continue
        if non_lyric_cue_re.match(clean_t) and not DUET_PAREN_SPEAKER_LINE_RE.match(clean_t):
            continue
        if pending_spk and not DUET_LEAD_SPEAKER_RE.match(clean_t) and not CREDIT_LINE_RE.match(clean_t):
            clean_t = f"{pending_spk}{clean_t}"
        pending_spk = ""
        pre_staged.append({**ln, "text": clean_t})

    # Edge credit-block closure BEFORE dropping individual CREDIT_LINE_RE anchors!
    pre_staged = _drop_edge_credit_blocks(pre_staged, lambda x: x["text"])

    out: list[dict] = []
    for ln in pre_staged:
        clean_t = ln["text"]
        if (
            CREDIT_LINE_RE.match(clean_t)
            or LEGAL_BOILERPLATE_RE.search(clean_t)
            or HALLUCINATION_RE.search(clean_t)
            or SECTION_HEADER_RE.match(clean_t)
            or _is_instrumental_placeholder(clean_t)
        ):
            continue
        # Drop opening MV title card (e.g. '頑童MJ116《Y2K》', '陳奕迅 - 孤勇者', '周杰倫【晴天】') when non-recurring!
        if not out and (_OPENING_TITLE_ARTIST_RE.match(clean_t) or _OPENING_DUET_CREDIT_RE.match(clean_t)):
            norm_card = _norm_lyrics_cmp(clean_t)
            recurs_later = bool(norm_card) and any(
                _norm_lyrics_cmp(other["text"]) == norm_card
                for other in pre_staged
                if other is not ln
            )
            if not recurs_later:
                continue
        out.append(ln)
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


_OPENING_TITLE_ARTIST_RE = re.compile(
    r"^(?:"
    r".{1,36}\s[-—–]\s.{1,64}"
    r"|[^，。！？,.!?]{1,28}\s*(?:《[^《》]{1,48}》|『[^『』]{1,48}』|【[^【】]{1,48}】)(?:\s*[\(\[（【][^()\[\]（）【】]{1,32}[\)\]）】])?"
    r"|(?:《[^《》]{1,48}》|『[^『』]{1,48}』)(?:\s*[-—–/｜|]\s*.{1,36})?"
    r")$"
)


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
# Colon-less whitespace-delimited edge credit grammar (strictly applied ONLY at head/tail edge blocks, e.g. '製作人 舒文', '編曲 Pandora', '粵語填詞 ...', '粵語演唱 ...')
_SPACE_EDGE_CREDIT_RE = re.compile(
    r"^\s*(?:(?:粵語|粤语|廣東話|广东话|國語|国语|普通話|普通话|中文|日文|日語|韓文|英文|原|翻)?(?:填[詞词]|作[詞词]|作曲|演唱|翻唱|原唱|主唱)|"
    r"[編编]曲|[編编]程|[監监][製制]|[製制]作人|混音[師师]?|[縮缩]混|[錄录]音[師师室棚]?|"
    r"母[帶带](?:工程[師师])?|和[音聲声](?:[編编][寫写])?|吉他|結他|[貝贝]斯|[鍵键][盤盘]|合成器|弦[樂乐]|"
    r"出品|[發发]行|企[劃划]|策[劃划]|[統统][籌筹]|OP|SP)\s+\S.{0,36}$",
    re.IGNORECASE,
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
        if CREDIT_LINE_RE.match(t) or LEGAL_BOILERPLATE_RE.search(t) or _SPACE_EDGE_CREDIT_RE.match(t):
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
                # Structural prose-notice closure: a single head/tail 'Key：...' legal/platform prose paragraph
                # (>=32 Hanzi, >=95 chars, or >=40 chars containing sentence/parenthetical punctuation) is NEVER a lyric!
                is_long_prose_notice = (
                    len(t) >= 95
                    or len(re.findall(r"[\u4e00-\u9fff]", t)) >= 32
                    or (len(t) >= 40 and any(p in t for p in ("。", "（", "(")))
                )
                if is_long_prose_notice:
                    return (True, False, False)
                return (False, True, False)
        return (False, False, False)

    # 1) Head contiguous credit-block closure
    h_idx = 0
    h_conf = 0
    h_kv = 0
    while h_idx < n_it:
        t = texts[h_idx]
        c_ok, kv_ok, ign = _classify(t)
        is_open_hdr = (h_idx == 0) and bool(
            _OPENING_TITLE_ARTIST_RE.match(t)
            or _OPENING_DUET_CREDIT_RE.match(t)
            or (len(t) <= 36 and (PARODY_OR_ALT_LANG_RE.search(t) or VERSION_TAG_RE.search(t)))
        )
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
    # Strip non-speaker [brackets] (e.g. [00:12.34], [Chorus], [Verse 1]) while strictly PRESERVING canonical
    # bracketed duet speaker tags such as '[男]', '[女]', '[合]', '[Male]', '[Female]'!
    non_spk_sq_re = re.compile(rf"\[(?!\s*{_CANON_SPK_WORD_PAT}\s*\])[^\]]*\]", re.IGNORECASE)
    pre_norm: list[str] = []
    for raw in raw_lines:
        s0 = _clean_inline_lyric_markup(raw, strip_unmatched=False)
        s = re.sub(r"\s+", " ", non_spk_sq_re.sub("", s0).replace("\u3000", " ")).strip()
        s = _strip_unmatched_brackets_on_line(s)
        if s:
            pre_norm.append(s)
    # Structural edge credit-block closure BEFORE per-line filtering (catches ANY unseen credit role!)
    pre_norm = _drop_edge_credit_blocks(pre_norm, lambda x: x)

    staged: list[str] = []
    for s in pre_norm:
        if (
            CREDIT_LINE_RE.match(s)
            or LEGAL_BOILERPLATE_RE.search(s)
            or HALLUCINATION_RE.search(s)
            or SECTION_HEADER_RE.match(s)
            or _is_instrumental_placeholder(s)
        ):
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
    s = text or ""
    if re.search(r"[\u3040-\u30ff]", s):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", s):
        return "ko"
    if re.search(r"[\u4e00-\u9fff\U00020000-\U0002FA1F]", s):
        return "zh"
    if re.search(r"[\u0400-\u04FF]", s):
        return "ru"
    if re.search(r"[\u0E00-\u0E7F]", s):
        return "th"
    if re.search(r"[\u0600-\u06FF]", s):
        return "ar"
    if re.search(r"[\u0900-\u097F]", s):
        return "hi"
    if re.search(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]", s):
        return "en"
    return "other"


def _select_primary_bilingual_idx(
    group_texts: list[str],
    preferred_script: str = "",
    is_ja: bool = False,
    is_ko: bool = False,
    is_zh: bool = False,
) -> int:
    """Select the single original sung lyric from an N-line (N>=2) stacked/same-timestamp bilingual block
    (handles 3-line Hangul+Romaji+EN, JA+ZH translations, ZH+EN, KO+EN without concatenating translations!).
    """
    if len(group_texts) <= 1:
        return 0
    kinds = [_line_script_kind(t) for t in group_texts]
    pref = (preferred_script or "").lower()
    if pref == "ja" or is_ja:
        # Japanese Kana line strictly beats pure-Hanzi Chinese translation or English/Romaji!
        if "ja" in kinds:
            return kinds.index("ja")
        # Pure-Kanji Japanese line still beats English/Korean translation
        if "zh" in kinds and any(k not in ("ja", "zh") for k in kinds):
            return kinds.index("zh")
    elif pref == "ko" or is_ko:
        if "ko" in kinds:
            return kinds.index("ko")
    elif pref == "zh" or is_zh:
        if "zh" in kinds:
            return kinds.index("zh")
    elif pref == "en":
        if "en" in kinds:
            return kinds.index("en")
    return 0


def parse_lrc(lrc_text: str) -> list[dict]:
    raw_entries: list[dict] = []
    ts_re = re.compile(r"\[(\d+):(\d+(?:[.:]\d+)?)\]")
    inline_ts_re = re.compile(r"<\d+:\d+(?:[.:]\d+)?>")
    bracket_tag_re = re.compile(r"^\s*\[[^\]]{1,24}\]\s*")
    raw_all = ts_re.sub("", lrc_text or "")
    is_non_zh = _is_non_chinese_cjk(raw_all)
    song_has_ja = bool(re.search(r"[\u3040-\u30ff]", raw_all)) and is_non_zh
    song_has_ko = bool(re.search(r"[\uac00-\ud7af]", raw_all)) and is_non_zh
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
        and not LEGAL_BOILERPLATE_RE.search(x["text"])
        and not SECTION_HEADER_RE.match(x["text"])
        and not _is_instrumental_placeholder(x["text"])
    ]
    # Drop opening [00:00.00] "Title - Artist" / "Artist《Title》" header line common in NetEase LRC files
    if raw_entries and raw_entries[0]["start"] <= 0.5 and (
        _OPENING_TITLE_ARTIST_RE.match(raw_entries[0]["text"]) or re.search(r"\s[-—–]\s", raw_entries[0]["text"])
    ):
        if len(raw_entries) >= 2 and (raw_entries[1]["start"] - raw_entries[0]["start"]) >= 2.0:
            raw_entries.pop(0)

    def _belongs_to_bilingual_group(base_e: dict, cand_e: dict) -> bool:
        dt = abs(cand_e["start"] - base_e["start"])
        if dt < 0.05:
            return True
        # Staggered translation tracks (50-149ms offset) ONLY group across DIFFERENT scripts (never merge same-script duets!)
        if dt < 0.15 and _line_script_kind(cand_e["text"]) != _line_script_kind(base_e["text"]):
            return True
        return False

    # Deduplicate same-timestamp / staggered bilingual translation lines (prevents end == start 0.00s lines and EN/JA/KO + ZH pollution!)
    pair_scripts: dict[str, int] = {}
    i_p = 0
    while i_p < len(raw_entries):
        j_p = i_p + 1
        while j_p < len(raw_entries) and _belongs_to_bilingual_group(raw_entries[i_p], raw_entries[j_p]):
            j_p += 1
        if j_p - i_p >= 2:
            grp_ks = [_line_script_kind(e["text"]) for e in raw_entries[i_p:j_p]]
            if song_has_ja and "ja" in grp_ks:
                k0 = "ja"
            elif song_has_ko and "ko" in grp_ks:
                k0 = "ko"
            else:
                k0 = grp_ks[0]
            pair_scripts[k0] = pair_scripts.get(k0, 0) + 1
        i_p = j_p
    primary_bilingual = max(pair_scripts, key=pair_scripts.get) if pair_scripts else ""

    lines: list[dict] = []
    pending_spk_lrc = ""
    i_d = 0
    while i_d < len(raw_entries):
        j_d = i_d + 1
        while j_d < len(raw_entries) and _belongs_to_bilingual_group(raw_entries[i_d], raw_entries[j_d]):
            j_d += 1
        group = raw_entries[i_d:j_d]
        if len(group) == 1:
            chosen = group[0]
        else:
            pick_idx = _select_primary_bilingual_idx(
                [g["text"] for g in group],
                preferred_script=primary_bilingual,
                is_ja=song_has_ja,
                is_ko=song_has_ko,
                is_zh=(not is_non_zh and primary_bilingual == "zh"),
            )
            chosen = group[pick_idx]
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

    paces: list[float] = []
    for i, item in enumerate(lines):
        if i + 1 < len(lines):
            dur_i = min(8.0, max(0.35, lines[i + 1]["start"] - item["start"]))
            item["end"] = round(item["start"] + dur_i, 2)
            syl_i = estimate_syllable_units(item["text"])
            if syl_i >= 2.0:
                p_i = dur_i / syl_i
                if 0.10 <= p_i <= 0.90:
                    paces.append(p_i)
        else:
            pace = sorted(paces)[len(paces) // 2] if paces else 0.38
            last_syl = max(1.0, estimate_syllable_units(item["text"]))
            last_dur = min(6.0, max(1.2, last_syl * pace + 0.6))
            item["end"] = round(item["start"] + last_dur, 2)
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
    r"(?:(?<=\s)|^)(?:feat\.?|ft\.?|vs\.?|duet)(?=[\s.,)）\]】]|$)|合唱|對唱|对唱|デュエット",
    re.IGNORECASE,
)


DUET_ARTIST_SEP_RE = re.compile(
    r"(?:(?<=\s)|^)(?:x|×|with)(?=\s)|(?<![0-9])[×&＆、/]|(?<!\d)\s*&\s*(?!\d)",
    re.IGNORECASE,
)


_DUET_DRAMA_OR_SHOW_BRACKET_RE = re.compile(
    r"[\(（\[【][^()（）\[\]【】]*(?:主題曲|插曲|片尾曲|電視劇|劇集|OST|TVB|ViuTV|Live|Official|Video|MV|Lyric|Audio|Acoustic|Ver\.|Version|Concert|演唱會|風雲榜|FIRST\s+TAKE)[^()（）\[\]【】]*[\)）\]】]"
    r"|[《「『]\s*(?:歌詞|字幕|純享|官方\s*MV|MV|Live|Lyrics?|Subtitles?)\s*[》」』]",
    re.IGNORECASE,
)


def _is_collab_duet_title(title_hint: str, yt_artist: str = "", yt_channel: str = "") -> bool:
    """Detect explicit multi-artist collaboration metadata (2..5 singers) across CJK & Western titles
    (e.g. 'MC 張天賦 X Chantel 姚焯菲', '張學友 & 梅艷芳', 'Lady Gaga, Bruno Mars - Die With A Smile',
    '林家謙 x 鄧小巧 x 馮允謙', '陳奕迅+王菲'), strictly isolating artist clauses so solo titles like
    'Phil Lam – 高山低谷 / THE FIRST TAKE', '陳蕾 - 窮人的薔薇/ 以正義之名',
    '(TVB電視劇 洗冤錄1&2 主題曲)', or 'Sam Smith - Dancing With A Stranger' NEVER false-match!
    """
    def _norm_collab_glyphs(s: str) -> str:
        s_clean = re.sub(r"[\ufe0e\ufe0f]", "", s or "")
        s_clean = re.sub(r"[✖✕✗✘]", "×", s_clean)
        s_clean = re.sub(r"➕", "+", s_clean)
        return s_clean.strip()

    t_raw = _norm_collab_glyphs(title_hint)
    yt_artist = _norm_collab_glyphs(yt_artist)
    yt_channel = _norm_collab_glyphs(yt_channel)
    t_clean = _DUET_DRAMA_OR_SHOW_BRACKET_RE.sub(" ", t_raw).strip()
    if DUET_GLOBAL_COLLAB_RE.search(t_clean) or DUET_GLOBAL_COLLAB_RE.search(yt_artist or ""):
        return True
    # Parenthetical/bracketed '(with Artist)' collab credit (e.g. '周杰倫【說好不哭 (with 五月天阿信)】')
    # strictly excluding pronouns & orchestral/instrument credits so 'Dancing With A Stranger' / '(With You)' /
    # '(with Piano)' NEVER false-match!
    for m_pw in re.finditer(r"[\(（\[【]\s*with\s+([^()（）\[\]【】]{2,48})[\)）\]】]", t_clean, re.IGNORECASE):
        pw_body = m_pw.group(1).strip()
        if pw_body and not re.match(
            r"^(?:the|a|an|my|your|his|her|our|their|me|you|him|us|them)\b", pw_body, re.IGNORECASE
        ) and not re.search(
            r"\b(?:orchestra|philharmonic|symphony|band|choir|piano|guitar|strings|lyrics|subtitles)\b|管弦|交響|鋼琴|吉他|結他|字幕|歌詞",
            pw_body,
            re.IGNORECASE,
        ):
            return True

    def _clause_has_multi_artists(cl: str, allow_slash_comma: bool = True) -> bool:
        c = (cl or "").strip()
        if not c or len(c) < 3:
            return False
        # Reject R&B or digit-adjacent '&' / '+' (e.g. '1&2', 'A+B')
        c_no_rnb = re.sub(r"\bR\s*&\s*B\b|\d+\s*[&＆x×/+＋]\s*\d+", " ", c, flags=re.IGNORECASE)
        sep_pats = (
            (r"\s+(?:x|×|with)\s+", r"\s*[×&＆、/+＋]\s*", r"\s*[,，]\s*", r"(?<=[\u4e00-\u9fff])[xX](?=[\u4e00-\u9fff])")
            if allow_slash_comma
            else (r"\s+(?:x|×|with)\s+", r"\s*[×&＆、+＋]\s*", r"(?<=[\u4e00-\u9fff])[xX](?=[\u4e00-\u9fff])")
        )
        for sep_pat in sep_pats:
            parts = [p.strip() for p in re.split(sep_pat, c_no_rnb, flags=re.IGNORECASE) if p.strip()]
            if 2 <= len(parts) <= 5 and all(2 <= len(p) <= 48 for p in parts):
                # Deduplicate Topic-channel doubled artist credits (e.g. 'LUV TOWN, LUV TOWN')!
                norm_parts = {_norm_lyrics_cmp(p) for p in parts if _norm_lyrics_cmp(p)}
                if len(norm_parts) < 2:
                    continue
                if not any(VERSION_TAG_RE.search(p) for p in parts):
                    # Reject series/format suffixes such as 'THE FIRST TAKE' or 'Official MV'
                    if not any(re.search(r"\b(?:first\s+take|live|mv|official|concert|ost|karaoke)\b", p, re.I) for p in parts):
                        return True
        # Space-separated or '和'/'與' pair of distinct 2-3 char CJK artist names strictly inside an isolated artist clause
        # (e.g. '彭羚 容祖兒 - 心淡', '陳奕迅與王菲 - 因為愛情')!
        if allow_slash_comma:
            m_cjk_pair = re.fullmatch(r"([\u4e00-\u9fff]{2,3})(?:\s+|[和與与])([\u4e00-\u9fff]{2,3})", c)
            if m_cjk_pair:
                p1, p2 = m_cjk_pair.group(1), m_cjk_pair.group(2)
                if p1 != p2 and not any(
                    re.search(r"(?:官方|現場|歌手|音樂|電台|頻道|作品|精選|原唱|翻唱|伴奏|演唱|節目|推薦|專訪|特輯|劇集|主題|插曲|片尾)", p)
                    for p in (p1, p2)
                ):
                    return True
        return False

    artist_clauses: list[tuple[str, bool]] = []
    if yt_artist and yt_artist.strip():
        artist_clauses.append((yt_artist.strip(), True))
    if yt_channel and yt_channel.strip():
        ch_c = re.sub(r"\s*-\s*Topic\s*$", "", yt_channel.strip(), flags=re.IGNORECASE).strip()
        if ch_c and not re.search(r"(?:tvb|viutv|warner|universal|sony|eeg|records|music|channel|官方|頻道)", ch_c, re.IGNORECASE):
            artist_clauses.append((ch_c, False))

    # 1) Explicit 'by <artists>' clause (e.g. '《相愛很難》 by 梅艷芳、張學友 ( Anita Mui / Jacky Cheung )')
    m_by = re.search(r"\bby\s+([^()（）\[\]【】|｜]+)", t_clean, re.IGNORECASE)
    if m_by:
        artist_clauses.append((m_by.group(1).strip(), True))

    # 2) Leading artist clause before title delimiter (' - ', ' – ', ' — ', '《', '「', '『')
    m_head = re.split(r"\s[-—–]\s|[《「『]", t_clean, maxsplit=1)
    if len(m_head) >= 2 and m_head[0].strip():
        head_raw = m_head[0].strip()
        for pipe_seg in re.split(r"[|｜]+", head_raw):
            ps = pipe_seg.strip()
            if len(ps) >= 3:
                artist_clauses.append((ps, True))
        # Also inspect trailing dash-separated artist clauses (e.g. '... @Still A Live - Jay X Serrini X 鄧小巧')
        # strictly requiring explicit collab symbols (x/×/&/、/+, NEVER English prose 'with'!) so titles like
        # 'Sam Smith - Dancing With A Stranger' never false-match!
        dash_segs = re.split(r"\s[-—–]\s", t_clean)
        if len(dash_segs) >= 3:
            for tail_seg in dash_segs[1:]:
                ts_s = tail_seg.strip()
                if len(ts_s) >= 4 and re.search(r"(?:\s+[xX×&＆+＋]\s+|(?<=[\u4e00-\u9fff])[xX×](?=[\u4e00-\u9fff])|[×&＆、])", ts_s):
                    artist_clauses.append((ts_s, False))
    elif len(m_head) == 1:
        # Handle unspaced CJK hyphen titles like '滾-梁漢文,楊千嬅' without splitting English hyphenated words ('Merry-Go-Round')
        cjk_hyph = re.split(r"(?<=[\u4e00-\u9fff])-(?=[\u4e00-\u9fff])", t_clean, maxsplit=1)
        if len(cjk_hyph) == 2 and cjk_hyph[1].strip():
            artist_clauses.append((cjk_hyph[0].strip(), True))
            artist_clauses.append((cjk_hyph[1].strip(), True))
        # No explicit artist-title delimiter: inspect stripped title directly ONLY for explicit artist separators
        artist_clauses.append((t_clean, False))

    # 3) Post-bracket artist clauses (e.g. 'The Single《The Best Is Yet To Come》6號@RubberdBand & Alan 布志綸'
    #    or '《CHILL CLUB》小肥 X J.Arie《逼得寵物太緊》') — ONLY when title quotes exist, so song titles like
    #    'Sam Smith - Dancing With A Stranger' are never scanned as artist clauses!
    if re.search(r"[《》「」『』]", t_clean):
        for outside_seg in re.split(r"《[^《》]*》|「[^「」]*」|『[^『』]*』", t_clean):
            for sub_seg in re.split(r"[|｜]+", outside_seg):
                os_s = sub_seg.strip()
                if 4 <= len(os_s) <= 64:
                    # Allow '/' and ',' on clean short artist sub-segments outside book brackets (e.g. '《CHILL CLUB》A / B《歌名》')
                    allow_sc = (len(os_s) <= 44 and not re.search(r"[!！?？。；;]", os_s))
                    artist_clauses.append((os_s, allow_sc))

    return any(_clause_has_multi_artists(cl, allow_sc) for cl, allow_sc in artist_clauses)


# Narrative / discourse colon prefixes that are REAL SUNG LYRICS on solo songs, NEVER duet speaker tags!
_NARRATIVE_CJK_VERB_SUFFIX_RE = re.compile(
    r"(?:說|说|講|讲|問|问|答|道|唱|想|看|聽|听|笑|哭|喊|叫|寫|写|記|记|記得|记得|知道|明白|以為|以为|發覺|发觉|發現|发现|原來|原来|好像|其實|其实|可是|但是|因為|因为|所以|如果|若是)$"
)
_NARRATIVE_EN_DISCOURSE_WORDS = {
    "baby", "babe", "wait", "hey", "oh", "well", "listen", "look", "remember", "note", "warning",
    "yes", "no", "yeah", "now", "then", "because", "why", "what", "when", "where", "who", "how",
    "said", "says", "told", "asked", "like", "love", "stop", "come", "go", "please", "sorry",
    "thank", "thanks", "hello", "goodbye", "dear", "my", "your", "his", "her", "our", "their",
    "she", "he", "they", "we", "you", "i", "it", "this", "that", "here", "there", "one", "two",
    "three", "intro", "outro", "verse", "bridge", "hook", "rule", "step", "part", "chapter",
}


def _is_plausible_non_canon_speaker_key(key: str) -> bool:
    """True when a normalized non-canonical prefix key (`<label>:`) has singer-name/initial grammar rather than
    a solo narrative/discourse lyric clause (blocks '他說：', '你說：', '我記得：', 'Baby:', 'Wait:'!).
    """
    k = (key or "").strip().lower()
    if not k:
        return False
    if k in _DUET_MALE_KEYS or k in _DUET_FEMALE_KEYS or k in _DUET_ALL_KEYS:
        return True
    if re.search(r"[+&＆/／×,、]", k):
        parts = [p.strip() for p in re.split(r"[+&＆/／×,、]+", k) if p.strip()]
        return len(parts) >= 2 and all(p not in _NARRATIVE_EN_DISCOURSE_WORDS and not _NARRATIVE_CJK_VERB_SUFFIX_RE.search(p) for p in parts)
    if k in _NARRATIVE_EN_DISCOURSE_WORDS:
        return False
    if _NARRATIVE_CJK_VERB_SUFFIX_RE.search(k):
        return False
    return True


def _collect_song_speaker_keys(lines_or_texts: list) -> set[str]:
    """Song-level duet-tag structural invariant: returns the verified set of speaker keys present in a song.
    - Canonical keys ('男', '女', '合', 'Male', 'Female', 'Chorus', or 'm'/'f' pair) and compound keys ('J+T')
      are always accepted.
    - Non-canonical keys ('容', '克', '陳蕾', 'Jay') MUST pass `_is_plausible_non_canon_speaker_key()` AND either
      recur >=2 times across the song OR appear alongside another recurring/canonical speaker key.
    Guarantees a solo song with one-off narrative colons NEVER gets words deleted or fake duet colors!
    """
    key_counts: dict[str, int] = {}
    for item in (lines_or_texts or []):
        txt = (item.get("text") if isinstance(item, dict) else str(item or "")).strip()
        if not txt:
            continue
        sp_st = _extract_standalone_speaker_prefix(txt)
        lbls = [sp_st] if sp_st else [lbl for _, _, lbl in _iter_duet_spk_matches(txt)]
        for raw_lbl in lbls:
            k = _norm_speaker_key(raw_lbl)
            if k:
                key_counts[k] = key_counts.get(k, 0) + 1
    if not key_counts:
        return set()
    canon_set = _DUET_MALE_KEYS | _DUET_FEMALE_KEYS | _DUET_ALL_KEYS
    has_mf = ("m" in key_counts) and ("f" in key_counts)
    verified: set[str] = set()
    for k, cnt in key_counts.items():
        if k in canon_set or (has_mf and k in ("m", "f", "d", "t", "a", "c")):
            verified.add(k)
        elif re.search(r"[+&＆/／×,、]", k) and _is_plausible_non_canon_speaker_key(k):
            verified.add(k)
            for p in re.split(r"[+&＆/／×,、]+", k):
                ps = p.strip()
                if ps and _is_plausible_non_canon_speaker_key(ps):
                    verified.add(ps)
        elif cnt >= 2 and _is_plausible_non_canon_speaker_key(k):
            verified.add(k)
    # Also accept >=2 distinct plausible speaker keys when they are single-char singer initials ('C:', 'M:', 'D:', '容：', '克：')
    # OR cover a meaningful structural share (>=25%) of the song's lines!
    plausible_keys = [k for k in key_counts if _is_plausible_non_canon_speaker_key(k)]
    if not verified and len(plausible_keys) >= 2:
        n_total_lines = max(1, len(lines_or_texts or []))
        tagged_total = sum(key_counts[k] for k in plausible_keys)
        all_short_initials = all(len(k) == 1 for k in plausible_keys)
        if all_short_initials or (tagged_total >= max(2, int(n_total_lines * 0.25))):
            verified.update(plausible_keys)
    # Also accept a plausible 1-occurrence named singer ONLY if the song already has another verified speaker key!
    if verified:
        for k in key_counts:
            if k not in verified and _is_plausible_non_canon_speaker_key(k):
                verified.add(k)
    return verified


def _iter_duet_spk_matches(text: str) -> list[tuple[int, int, str]]:
    """Return list of (start, end, raw_tag_label) for both colon tags ('男：') and bracketed canonical tags ('（男）').

    Structural prose-colon guard:
    - Every speaker tag MUST precede actual lyric text (rejects trailing prose colons like 'MY FATHER SAID:').
    - Non-canonical tags (e.g. 'C:', 'M:', '容：', '克：') MUST appear at line start or immediately inside an opening
      paren/bracket AND pass `_is_plausible_non_canon_speaker_key()` — NEVER matching solo narrative colons
      like '他說：你別走', '我記得：那年', or 'Baby: come back'!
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
            if not _is_plausible_non_canon_speaker_key(k):
                continue
            before = s[: m.start()].strip()
            # Allow line-start ('C: ...') or immediately inside an opening counterpoint paren ('...（C: ...）')
            is_line_or_paren_start = (before == "") or before.endswith(("(", "（", "[", "【"))
            if not is_line_or_paren_start:
                continue
        out.append((m.start(), m.end(), lbl))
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
    pending_spk_yrc = ""
    for line_s, line_e, toks in parsed_rows:
        joined_raw = "".join(t[2] for t in toks)
        text = _clean_inline_lyric_markup(re.sub(r"\s+", " ", joined_raw).strip(), strip_unmatched=True)
        if (
            not text
            or CREDIT_LINE_RE.match(text)
            or LEGAL_BOILERPLATE_RE.search(text)
            or HALLUCINATION_RE.search(text)
            or SECTION_HEADER_RE.match(text)
            or _is_instrumental_placeholder(text)
        ):
            continue
        clean_text = _clean_inline_lyric_markup(text if is_non_zh else to_hk_traditional(text), strip_unmatched=True)
        if not clean_text:
            continue
        sp_only_yrc = _extract_standalone_speaker_prefix(clean_text)
        if sp_only_yrc:
            pending_spk_yrc = sp_only_yrc
            continue

        # Detect unsung duet speaker-label spans (e.g. '男' + '：', '女：', '合：', '張'+'敬'+'軒'+'：', '（'+'男'+'：')
        # NetEase YRC often places dummy 0.00s / silent-gap durations on these tags, which breaks audio-span gates
        # and shifts line start times! Snap them to [nxt_sung_start - 0.02, nxt_sung_start] as visual-width anchors.
        n_t = len(toks)
        spk_span_end: dict[int, tuple[int, str]] = {}
        spk_consumed: set[int] = set()
        _spk_name_re = re.compile(rf"^{_SPK_LABEL_PAT}$", re.IGNORECASE)
        _spk_full_re = re.compile(rf"^([\(（\[【]?)\s*({_SPK_LABEL_PAT}\s*[:：]|{_CANON_BRACKET_SPK_PAT})$", re.IGNORECASE)
        _open_bound_re = re.compile(r"[\s\(（\[【]$")
        _sung_char_re = re.compile(r"[\w\u4e00-\u9fff\U00020000-\U0002FA1F\u3105-\u312F\u3040-\u30ff\u3400-\u4dbf\uac00-\ud7af\u00C0-\u024F\u1E00-\u1EFF\u0400-\u04FF\u0E00-\u0E7F\u0600-\u06FF\u0900-\u097F]")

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
                if m_full and _is_plausible_non_canon_speaker_key(_norm_speaker_key(m_full.group(2))):
                    # Single token like '男：', '（男）', 'J+T:', or '（男：'
                    spk_span_end[i_sp] = (i_sp + 1, m_full.group(2))
                    spk_consumed.add(i_sp)
                    i_sp += 1
                    continue
                # Multi-token speaker name immediately followed by ':' or '：' (e.g. '男' + '：', '男'+'+'+'女'+'：')
                cand_name = ""
                matched_j = -1
                for j_sp in range(i_sp, min(n_t - 1, i_sp + 5)):
                    piece = toks[j_sp][2].strip()
                    if j_sp == i_sp and piece and piece[0] in ("(", "（", "[", "【"):
                        piece = piece[1:].strip()
                    if not piece:
                        break
                    cand_name += piece
                    if not _spk_name_re.match(cand_name):
                        # Allow intermediate connector like 'J+' before 'T'
                        if not re.match(rf"^{_SPK_ATOM_PAT}\s*[+&＆/／×]$", cand_name):
                            break
                        continue
                    nxt_raw = toks[j_sp + 1][2].strip()
                    if nxt_raw in (":", "：") and _is_plausible_non_canon_speaker_key(_norm_speaker_key(cand_name)):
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
        if pending_spk_yrc and not DUET_LEAD_SPEAKER_RE.match(clean_text):
            clean_text = f"{pending_spk_yrc}{clean_text}"
            tag_e0 = float(words_out[0]["start"])
            tag_s0 = max(0.0, tag_e0 - 0.02)
            words_out.insert(0, {"start": round(tag_s0, 3), "end": round(tag_e0, 3), "word": pending_spk_yrc})
        pending_spk_yrc = ""
        # Use actual word bounds (NOT NetEase's outer [line_start, line_dur] box, which often pads
        # the final line's line_dur across a 60s+ instrumental outro while words end right on the vocal!)
        ls = round(words_out[0]["start"], 2)
        le = round(max(ls + 0.25, words_out[-1]["end"]), 2)
        lines.append({"start": ls, "end": le, "text": clean_text, "words": words_out})

    lines.sort(key=lambda x: x["start"])
    # Deduplicate same-timestamp / staggered (<0.15s) cross-script bilingual YRC tracks (matches parse_lrc!)
    if len(lines) >= 2:
        yrc_dedup: list[dict] = []
        song_has_ja_y = bool(re.search(r"[\u3040-\u30ff]", "".join(raw_body_texts))) and is_non_zh
        song_has_ko_y = bool(re.search(r"[\uac00-\ud7af]", "".join(raw_body_texts))) and is_non_zh
        i_yd = 0
        while i_yd < len(lines):
            j_yd = i_yd + 1
            while (
                j_yd < len(lines)
                and abs(lines[j_yd]["start"] - lines[i_yd]["start"]) < 0.15
                and _line_script_kind(lines[j_yd]["text"]) != _line_script_kind(lines[i_yd]["text"])
            ):
                j_yd += 1
            grp_y = lines[i_yd:j_yd]
            if len(grp_y) == 1:
                yrc_dedup.append(grp_y[0])
            else:
                pick_y = _select_primary_bilingual_idx(
                    [g["text"] for g in grp_y],
                    is_ja=song_has_ja_y,
                    is_ko=song_has_ko_y,
                    is_zh=(not is_non_zh),
                )
                yrc_dedup.append(grp_y[pick_y])
            i_yd = j_yd
        lines = yrc_dedup
    # Drop opening [00:00.00] "Title - Artist" / "Artist《Title》" header line common in NetEase YRC/LRC files
    if lines and lines[0]["start"] <= 0.5 and (
        _OPENING_TITLE_ARTIST_RE.match(lines[0]["text"]) or re.search(r"\s[-—–]\s", lines[0]["text"])
    ):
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


# Colloquial Cantonese markers (excludes Mandarin particle '呢' so Mandopop is never misclassified as Cantonese!)
CANTONESE_MARKERS_RE = re.compile(r"[嘅唔係喺咗啲冇佢咁哋睇諗嗰乜嘢嚟㗎咩]")


def detect_lyrics_language(lines: list[str], sub_lang: str = "") -> str:
    """Detect lyrics language over non-whitespace/non-punctuation script ratios (correctly handles CJK, Japanese,
    Korean, Cyrillic, Thai, Arabic, Devanagari, Cantonese 'yue', and explicit Latin sub_lang ISO codes!).
    """
    joined = re.sub(r"[\s\W_]+", "", "".join(lines or ""))
    sl = (sub_lang or "").strip().lower().split("-")[0].split("_")[0]
    if not joined:
        return sl if sl in ("zh", "yue", "ja", "ko", "en", "es", "fr", "de", "it", "pt", "vi", "id", "ru", "uk", "th", "ar", "hi") else "zh"
    cjk = len(re.findall(r"[\u4e00-\u9fff\U00020000-\U0002FA1F]", joined))
    jp = len(re.findall(r"[\u3040-\u30ff]", joined))
    ko = len(re.findall(r"[\uac00-\ud7af]", joined))
    cyr = len(re.findall(r"[\u0400-\u04FF]", joined))
    thai = len(re.findall(r"[\u0E00-\u0E7F]", joined))
    arab = len(re.findall(r"[\u0600-\u06FF]", joined))
    deva = len(re.findall(r"[\u0900-\u097F]", joined))
    total = max(1, len(joined))
    if jp / total >= 0.03:
        return "ja"
    if ko / total >= 0.05:
        return "ko"
    if cyr / total >= 0.15:
        return sl if sl in ("ru", "uk", "bg", "sr") else "ru"
    if thai / total >= 0.15:
        return "th"
    if arab / total >= 0.15:
        return sl if sl in ("ar", "fa", "ur") else "ar"
    if deva / total >= 0.15:
        return "hi"
    if cjk / total >= 0.22:
        sl_full = (sub_lang or "").lower()
        if sl_full.startswith("yue") or "hk" in sl_full:
            return "yue"
        if len(CANTONESE_MARKERS_RE.findall(joined)) >= 2:
            return "yue"
        return "zh"
    if sl and sl not in ("zh", "yue", "ja", "ko", "cmn"):
        return sl
    return "en"


def _norm_lyrics_cmp(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", to_hk_traditional(s or "")).lower()


def _lyric_similarity(a: str, b: str) -> float:
    na, nb = _norm_lyrics_cmp(a), _norm_lyrics_cmp(b)
    if not na or not nb:
        return 0.0
    # Use Unicode word-level comparison for space-delimited Latin/Accented/Korean/Cyrillic/Arabic text so
    # small-alphabet overlap never inflates English/European scores while preserving accented & non-ASCII words!
    is_cjk = bool(re.search(r"[\u4e00-\u9fff\U00020000-\U0002FA1F\u3040-\u30ff\u0E00-\u0E7F]", a or "")) or bool(
        re.search(r"[\u4e00-\u9fff\U00020000-\U0002FA1F\u3040-\u30ff\u0E00-\u0E7F]", b or "")
    )
    if not is_cjk:
        wa = re.findall(r"[a-z0-9'\u00c0-\u024f\u1e00-\u1eff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff\u0900-\u097f]+", (a or "").lower())
        wb = re.findall(r"[a-z0-9'\u00c0-\u024f\u1e00-\u1eff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff\u0900-\u097f]+", (b or "").lower())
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


def _even_words_for_line(text: str, start_s: float, end_s: float) -> list[dict]:
    """Generate clean token timestamps across Chinese (Mandarin & Cantonese 'yue', incl. Ext-B & Bopomofo),
    Japanese, Korean, Accented Latin, Cyrillic, Thai, Arabic, Devanagari, and mixed-script lines.
    """
    lang = detect_lyrics_language([text])
    if lang in ("zh", "yue", "ja"):
        tokens = _CTC_TOKEN_RE.findall(text or "")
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


_CTC_TOKEN_RE = re.compile(
    r"[\u3040-\u30ff][\u3041\u3043\u3045\u3047\u3049\u3083\u3085\u3087\u3063\u30a1\u30a3\u30a5\u30a7\u30a9\u30e3\u30e5\u30e7\u30c3\u30fc]*"
    r"|[\u4e00-\u9fff\u3400-\u4dbf\U00020000-\U0002FA1F]"
    r"|[\u3105-\u312F]+"
    r"|[A-Za-z0-9'\u00C0-\u024F\u1E00-\u1EFF]+"
    r"|[\uac00-\ud7af]+"
    r"|[\u0400-\u04FF]+"
    r"|[\u0E00-\u0E7F]+"
    r"|[\u0600-\u06FF]+"
    r"|[\u0900-\u097F]+"
    r"|[\u0370-\u03FF]+"
    r"|[\u0590-\u05FF]+"
)


def _strip_verified_speaker_tags(text: str, valid_speaker_keys: Optional[set[str]] = None) -> str:
    """Strip ONLY verified speaker tags (never solo narrative colons like '他說：你別走' or 'Baby: come back'!)."""
    s = (text or "").strip()
    if not s:
        return ""
    sp_st = _extract_standalone_speaker_prefix(s)
    if sp_st:
        k_st = _norm_speaker_key(sp_st)
        if _is_plausible_non_canon_speaker_key(k_st) and (valid_speaker_keys is None or k_st in valid_speaker_keys):
            return ""
    matches = _iter_duet_spk_matches(s)
    if not matches:
        return s
    parts: list[str] = []
    cur = 0
    for ms, me, lbl in matches:
        k = _norm_speaker_key(lbl)
        if valid_speaker_keys is not None and k not in valid_speaker_keys:
            continue
        parts.append(s[cur:ms])
        cur = me
    parts.append(s[cur:])
    return "".join(parts)


def _tokenize_line_for_ctc(text: str, valid_speaker_keys: Optional[set[str]] = None) -> list[str]:
    """Tokenize a lyric line into alignable KTV units (per Hanzi/Kana-mora, per Unicode Latin/Hangul/Cyrillic word).
    Skips ONLY verified unsung duet speaker labels (preserving solo narrative colons like '他說：' / 'Baby:')
    and unsung language/vocal annotations (e.g. '（國）', '（粵）', '(國/粵)', '(Cantonese)').
    """
    body = _strip_verified_speaker_tags(text or "", valid_speaker_keys=valid_speaker_keys)
    if any(b in body for b in "[【(（"):
        body = _LANG_OR_VOCAL_TAG_RE.sub(" ", body)
    return _CTC_TOKEN_RE.findall(body)


_DUET_MALE_KEYS = {"男", "男聲", "男声", "male", "man", "boy", "先生"}


_DUET_FEMALE_KEYS = {"女", "女聲", "女声", "female", "woman", "girl", "小姐"}


_DUET_ALL_KEYS = {"合", "合唱", "齊", "齐", "男女", "男女合", "all", "both", "together", "chorus", "duet"}


def _norm_speaker_key(raw_label: str) -> str:
    return re.sub(r"[:：\s\(\)（）\[\]【】]+", "", str(raw_label or "")).strip().lower()

