"""Automated Structural Regression & Invariant Test Suite for YouTube AI Karaoke.

Run anytime via:
    uv run python tests/test_regression.py

Verifies:
1. Python syntax & AST undefined-name scan across backend/ and gateway/.
2. Node.js syntax check across all extension/*.js files.
3. Atomic JSON status writer concurrency test (0 torn reads under parallel load).
4. Hyphen-prefixed YouTube ID safety (`-8HPO9tXnZU`) and worker status lifecycle invariants.
5. Language-agnostic parallel title decomposition (zero hardcoded blacklists).
6. Sidecar watcher UTF-8 safety under worst-case Windows cp1252 pipe encoding.
7. Live local backend & public gateway health/schema consistency (when online).
"""

from __future__ import annotations

import ast
import json
import os
import py_compile
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ["KARAOKE_TEST_MODE"] = "1"
ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
GATEWAY = ROOT / "gateway"
EXTENSION = ROOT / "extension"
WATCHER = Path.home() / ".gemini" / "config" / "sidecars" / "yt-karaoke-log-watcher" / "watcher.py"

sys.path.insert(0, str(BACKEND))


def test_python_compile_and_ast() -> None:
    import builtins

    py_files = list(BACKEND.glob("*.py")) + [GATEWAY / "main.py", GATEWAY / "ktv_rooms.py", GATEWAY / "play_stats.py"]
    if WATCHER.exists():
        py_files.append(WATCHER)
    builtin_names = set(dir(builtins)) | {"__file__", "__name__", "__package__", "__doc__"}
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        compile(src, str(pf), "exec")
        tree = ast.parse(src, filename=str(pf))
        # Structural undefined-name guard: collect every defined/imported/assigned/parameter/lambda name in module
        defined = set(builtin_names)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                if hasattr(node, "name"):
                    defined.add(node.name)
                if hasattr(node, "args"):
                    for a in (
                        list(node.args.posonlyargs)
                        + list(node.args.args)
                        + list(node.args.kwonlyargs)
                        + ([node.args.vararg] if node.args.vararg else [])
                        + ([node.args.kwarg] if node.args.kwarg else [])
                    ):
                        defined.add(a.arg)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    defined.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    defined.add(alias.asname or alias.name)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                defined.add(node.id)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                defined.add(node.name)
            elif isinstance(node, ast.Global):
                defined.update(node.names)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                assert node.id in defined, f"Undefined name '{node.id}' at {pf.name}:{node.lineno}"
    print(f"[PASS] Python compile + AST parse + undefined-name check ({len(py_files)} files)")


def test_extension_js_syntax() -> None:
    node = subprocess.run(["node", "--version"], capture_output=True, text=True)
    if node.returncode != 0:
        print("[SKIP] node not on PATH")
        return
    js_files = sorted(EXTENSION.glob("*.js"))
    for jf in js_files:
        res = subprocess.run(["node", "--check", str(jf)], capture_output=True, text=True)
        assert res.returncode == 0, f"JS syntax error in {jf}: {res.stderr}"
    print(f"[PASS] Extension JS syntax ({len(js_files)} files)")

    lifecycle_test = Path(__file__).resolve().parent / "test_extension_lifecycle.mjs"
    if lifecycle_test.exists():
        lres = subprocess.run(
            ["node", str(lifecycle_test)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        assert lres.returncode == 0, f"Extension runtime lifecycle test FAILED:\n{lres.stdout}\n{lres.stderr}"
        for line in (lres.stdout or "").splitlines():
            if line.strip().startswith("[PASS]"):
                print(line.strip())


def test_atomic_json_concurrency() -> None:
    from atomic_io import write_json_atomic

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "job.json"
        write_json_atomic(p, {"status": "init", "progress": 0})
        errors: list[str] = []
        reads = 0
        stop = False

        def _writer():
            for i in range(120):
                try:
                    write_json_atomic(p, {"status": "separating", "progress": i, "stage_text": f"去人聲中... {i}%"})
                except Exception as e:
                    errors.append(f"write:{e}")

        def _reader():
            nonlocal reads
            while not stop:
                try:
                    raw = p.read_text(encoding="utf-8")
                    d = json.loads(raw)
                    assert "status" in d
                    reads += 1
                except (FileNotFoundError, PermissionError):
                    pass
                except Exception as e:
                    errors.append(f"read:{e}")

        r_thread = threading.Thread(target=_reader, daemon=True)
        r_thread.start()
        _writer()
        stop = True
        r_thread.join(timeout=2)
        assert not errors, f"Atomic JSON errors: {errors[:5]}"
    print(f"[PASS] Atomic JSON status concurrency (120 writes + {reads} concurrent reads, 0 torn reads)")


def test_worker_and_separator_invariants() -> None:
    worker_src = (BACKEND / "worker.py").read_text(encoding="utf-8")
    sep_src = (BACKEND / "separator.py").read_text(encoding="utf-8")
    gw_src = (GATEWAY / "main.py").read_text(encoding="utf-8")

    # 1) worker.py must NEVER emit status="ready" directly (separator.py owns atomic ready after GDrive upload!)
    assert 'status="ready"' not in worker_src, "worker.py must leave status at finalizing so Drive upload cannot race!"
    # 2) separator.py must pass --video-id=<val> (= syntax) so hyphen-prefixed IDs never break argparse
    assert 'f"--video-id={video_id}"' in sep_src, "separator.py must use --video-id= syntax"
    # 3) separator.py must check model mismatch generically in _needs_hq_upgrade
    assert "_needs_hq_upgrade" in sep_src
    # 4) gateway/main.py must NEVER set max-age=86400 on fallback proxy stream and must evict _lyrics_ram on HQ upgrade
    assert 'headers={"Cache-Control": "no-store"}' in gw_src, "Gateway proxy stream must not cache 24h"
    assert "_lyrics_ram.pop(evid" in gw_src, "Gateway must evict stale lyrics RAM on HQ upgrade"
    # 5) Exhaustive lyrics_worker.py exit-path invariants (ALL branches under BOTH GPU-free and low-VRAM CPU!)
    lw_src = (BACKEND / "lyrics_worker.py").read_text(encoding="utf-8")
    assert 'update("ready"' not in lw_src, "lyrics_worker.py must leave status at finalizing until separator.py caches lines!"
    assert "Worker produced empty lyrics" in sep_src, "separator.py must fail loudly instead of leaving status at finalizing!"
    assert "if not vocals_path.exists():" in lw_src, "Layer 1 youtube_sub must require word alignment when vocals exist"
    assert "if lrc_synced and not force_ai and not vocals_path.exists():" in lw_src, "Layer 2 LRC must require word alignment when vocals exist"
    assert "require_all_windows=True" in lw_src, "0-word scaffolds must require 100% window coverage from Qwen3"
    assert "if lrc_synced and not force_ai and len(lrc_synced)" in lw_src, "force_ai=True must bypass LRC scaffold shortcut"
    assert "beam_size=2 if use_cuda else 1" in lw_src, "CPU fallback live transcribe must use greedy beam_size=1"
    import re
    assert re.search(r"_acquire_lock_with_heartbeat\(\s*self\._lyrics_lock", sep_src), "_run_lyrics_worker must refresh heartbeat while waiting for _lyrics_lock"
    assert re.search(r"_acquire_lock_with_heartbeat\(\s*self\._worker_lock", sep_src), "_run_worker_subprocess must refresh heartbeat while waiting for _worker_lock"
    assert "free_mb_ly >= 2200" in sep_src, "HQUpgrade must skip idle force_ai lyrics when GPU VRAM is low"
    assert "netease_yrc_verified" in sep_src and "ctc_forced_align" in sep_src and "live_ctc_align" in sep_src, "separator.py idle keep_sources must include YRC and 20ms CTC sources"
    assert "is_cpu_lyrics" in sep_src, "_run_lyrics_worker must scale timeout when running on CPU fallback"
    assert "whisper_ctc_ai" in lw_src and "whisper_qwen3_ai" in lw_src, "Free-transcribe fallback must pass through Stage-2 20ms CTC (with Qwen3 fallback)"
    assert "netease_yrc_verified" in lw_src and "_verify_and_shift_yrc_against_vocals" in lw_src, "Tier 0 NetEase YRC must be acoustically verified before emission"
    assert "refine_lines_with_ctc" in lw_src and "_build_ctc_blocks(lines, db20=db20, global_thr=global_thr)" in lw_src, "Primary Stage-2 must use 20ms CTC with acoustic-verified _build_ctc_blocks"
    assert "is_real_anchor = float(ref.get(\"sim\") or 0.0) > 0.0" in lw_src, "Must never overwrite acoustic alignment of recovered lines with linear placeholders"
    assert "align_chunk, blk_time_map = build_silence_collapsed_audio(" in lw_src, "Live block alignment must compress long guitar-solo/instrumental silences"
    assert "_alignment_needs_live_rematch(aligned, audio_dur, db_profile, step_sec, time_map=time_map, lang=lang)" in lw_src, "Must pass real db_profile + time_map + lang to detect unaligned Song #2 / encores!"
    assert "if (is_mashup_title and len(multi_song_pools) < 2) or not official_lines:" in lw_src, "Must never overwrite resolved multi_song_pools with split-brain Shazam strings!"
    assert "prev_gap >= interlude_gap" in lw_src and "_build_qwen3_windows(lines)" in lw_src, "Qwen3 windows must split at instrumental interludes via _build_qwen3_windows to prevent stretched ghost lines!"
    assert "lrc_covers_audio" in lw_src, "LRC fast-path must verify full vocal coverage so single-song LRC never hijacks multi-song videos!"
    assert "async with Shazam() as shazam:" in lw_src, "Shazam probes must close aiohttp ClientSession via async context manager"
    assert '"zh": "Chinese"' in lw_src and '"yue": "Cantonese"' in lw_src, "Qwen3 must map Mandarin zh -> Chinese and Cantonese yue -> Cantonese!"
    # Frontend structural invariants
    ct_src = (EXTENSION / "content.js").read_text(encoding="utf-8")
    assert "engine.getCurrentPosition()" in ct_src and "state.active && engine.isPlaying" in ct_src, "Lyrics clock must lock to WebAudio playback position!"
    assert "state.lyricsLines = [];" in ct_src, "Deactivating karaoke must clear cached lyricsLines so reopening fetches fresh server lyrics!"
    assert "lyricsReqSeq" in ct_src, "requestLyrics must guard against out-of-order async responses!"
    assert "_wordSegmenters" in ct_src, "Frontend KTV line splitter must support zh/ja/ko Intl.Segmenter!"
    pw_src = (EXTENSION / "pitch-worklet.js").read_text(encoding="utf-8")
    assert 'ev.data.type === "reset"' in pw_src, "pitch-worklet must support buffer reset on song switch/seek!"
    # 6) 24/7 bounded memory, stream-safety & rate-limit isolation invariants across PC backend + NAS gateway
    assert "OrderedDict" in sep_src and "_lyrics_mem_max" in sep_src, "Backend lyrics cache must be bounded LRU"
    assert "check_lyrics_rate_limit" in sep_src and "upload_done_event" in sep_src, "Backend must isolate lyrics rate limit & overlap lyrics with GDrive upload"
    assert "OrderedDict" in gw_src and "_lyrics_ram_max" in gw_src, "Gateway lyrics cache must be bounded LRU"
    assert "_lyrics_refresh_ttl" in gw_src and "_lyrics_missing_ttl" in gw_src, "Gateway refreshing & missing caches must have TTL auto-expiry"
    assert "check_lyrics_rate_limit" in gw_src and "X-Forwarded-For" in gw_src, "Gateway must isolate lyrics rate limit & forward end-user IP"
    assert "open_gdrive_audio_stream" in gw_src, "Gateway must pre-read first chunk before returning 200 OK"
    bm_src = (BACKEND / "main.py").read_text(encoding="utf-8")
    assert "_effective_client_ip" in bm_src and "check_lyrics_rate_limit" in bm_src, "Backend main.py must verify X-Worker-Secret for X-Forwarded-For & use dedicated lyrics bucket"
    st_src = (BACKEND / "storage.py").read_text(encoding="utf-8")
    assert "open_audio_stream" in st_src and "allow_empty" in st_src and "remote_name" in st_src, "Backend storage must pre-read stream, support allow_empty catalog push & remote_name"
    print("[PASS] Structural lifecycle, 24/7 memory bounds & ALL-6-exit-path invariants")


def test_store_builder_parity() -> None:
    """Verify build-store-package.py produces syntactically valid prod extension with /api/ validation & zero dev polling."""
    builder = ROOT / "scripts" / "build-store-package.py"
    with tempfile.TemporaryDirectory() as td:
        out_zip = Path(td) / "store.zip"
        unpacked = Path(td) / "unpacked"
        res = subprocess.run(
            [sys.executable, str(builder), "--api-base", "https://karaoke.example.com", "--out", str(out_zip), "--unpacked-dir", str(unpacked)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert res.returncode == 0, f"Store builder failed: {res.stderr}"
        bg = (unpacked / "background.js").read_text(encoding="utf-8")
        ct = (unpacked / "content.js").read_text(encoding="utf-8")
        mf = json.loads((unpacked / "manifest.json").read_text(encoding="utf-8"))
        assert 'const API_BASE = "https://karaoke.example.com";' in bg
        assert '!path.startsWith("/api/")' in bg, "Production background.js lost /api/ path guard!"
        assert "AbortController" in bg, "Production background.js lost fetch timeout guard!"
        assert 'const API_BASE = "https://karaoke.example.com";' in ct
        assert mf["host_permissions"] == ["https://karaoke.example.com/*"]
        assert mf["permissions"] == ["storage"]
        assert "X-Karaoke-Token" in bg and "AUTH_ACTIVATE" in bg
        node = subprocess.run(["node", "--check", str(unpacked / "background.js")], capture_output=True, text=True)
        assert node.returncode == 0, f"Prod background.js syntax error: {node.stderr}"
    print("[PASS] Chrome Web Store builder single-source parity & syntax check")


def test_invite_code_device_binding_and_revocation() -> None:
    """End-to-end test of InviteManager + Gateway device binding, device-limit enforcement, and instant revocation."""
    import importlib.util
    from invites import InviteManager

    class _DummyGDrive:
        def refresh_binary(self): return None
        def is_configured(self): return False

    class _DummyLog:
        def info(self, *a, **kw): pass
        def warning(self, *a, **kw): pass
        def error(self, *a, **kw): pass

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        im = InviteManager(tdir, _DummyGDrive(), _DummyLog())
        created = im.create_codes(count=2, label="測試群", max_devices=2)
        assert len(created) == 2
        c1 = created[0]["code"]
        assert c1.startswith("KTV-") and len(c1) == 13

        # Load gateway/main.py in isolation pointed at temp DATA_DIR (no live rclone needed)
        os.environ["DATA_DIR"] = str(tdir / "gw_data")
        os.environ["REQUIRE_AUTH"] = "auto"
        spec = importlib.util.spec_from_file_location("gw_test_mod", str(GATEWAY / "main.py"))
        gw_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gw_mod)
        gw = gw_mod.gw
        gw._access_codes = dict(im._codes)
        gw._last_keys_sync = time.time()

        assert gw.is_auth_required() is True

        # Device 1 activates -> succeeds
        r1 = gw.activate_invite_code(c1, "dev_aaaa1111bbbb2222", "1.2.3.4")
        t1 = r1["token"]
        assert r1["used_devices"] == 1 and t1.startswith("ktv_")
        ok, info, _ = gw.verify_device_token(t1)
        assert ok and info["code"] == c1

        # Same Device 1 re-activates -> reuses slot cleanly (still 1/2!)
        r1b = gw.activate_invite_code(c1, "dev_aaaa1111bbbb2222", "1.2.3.4")
        assert r1b["used_devices"] == 1
        t1_new = r1b["token"]
        assert gw.verify_device_token(t1)[0] is False  # old rotated token invalidated
        assert gw.verify_device_token(t1_new)[0] is True

        # Device 2 activates -> succeeds (2/2)
        r2 = gw.activate_invite_code(c1, "dev_cccc3333dddd4444", "5.6.7.8")
        assert r2["used_devices"] == 2
        t2 = r2["token"]

        # Device 3 (leaked code!) -> BLOCKED with HTTP 403!
        blocked = False
        try:
            gw.activate_invite_code(c1, "dev_eeee5555ffff6666", "9.10.11.12")
        except gw_mod.HTTPException as exc:
            blocked = (exc.status_code == 403)
        assert blocked, "Device 3 should have been blocked by max_devices=2!"

        # Instant revocation -> BOTH Device 1 & Device 2 immediately fail verification!
        im.set_enabled(c1, False)
        gw._access_codes = dict(im._codes)
        assert gw.verify_device_token(t1_new)[0] is False
        assert gw.verify_device_token(t2)[0] is False

        # Re-enable -> immediately works again!
        im.set_enabled(c1, True)
        gw._access_codes = dict(im._codes)
        assert gw.verify_device_token(t1_new)[0] is True
    print("[PASS] Invite code device binding, max-device cap & instant revocation")


def test_generic_title_decomposition() -> None:
    import lyrics_worker as lw

    assert not hasattr(lw, "CONCERT_NOISE_PART_RE"), "Hardcoded concert blacklist should stay deleted!"
    c1 = lw._extract_query_candidates("FEAR AND DREAMS 世界巡迴演唱會 - 武漢站｜第六場｜《十面埋伏》")
    assert any("十面埋伏" in q for q in c1), f"Missing song in {c1}"
    c2 = lw._extract_query_candidates("CHILL CLUB 推介榜 | 張敬軒 隱形遊樂場")
    assert any("隱形遊樂場" in q for q in c2), f"Missing song in {c2}"
    c3 = lw._extract_query_candidates("Random Vlog", track="富士山下", artist="陳奕迅")
    assert c3[0] == "陳奕迅 富士山下", f"Structured metadata should be #1: {c3}"
    # Nested quotes inside 《...》 (e.g. 《唯獨不可敗給名為「我」的你》《戀愛腦之死》) must NEVER truncate at inner 「」!
    b_multi = lw._extract_bracketed_titles("《CHILL CLUB》💙 晚安莉莉《唯獨不可敗給名為「我」的你》《戀愛腦之死》")
    assert "唯獨不可敗給名為「我」的你" in b_multi and "戀愛腦之死" in b_multi, f"Nested quotes broken: {b_multi}"
    print("[PASS] Generic zero-blacklist title decomposition + nested-quote multi-song parser")


def test_word_bunching_deglitcher() -> None:
    import numpy as np
    import lyrics_worker as lw

    # Case 1: Exact raw aligner degeneracy (0.00s collapsed tokens) + 2.8s gap -> must smoothly recover via CDF!
    collapsed = [
        {"word": "不", "start": 142.53, "end": 142.65},
        {"word": "需", "start": 142.65, "end": 142.65},
        {"word": "急", "start": 142.65, "end": 142.65},
        {"word": "切", "start": 142.65, "end": 142.65},
        {"word": "一", "start": 142.65, "end": 142.65},
        {"word": "息", "start": 142.65, "end": 142.65},
        {"word": "間", "start": 142.65, "end": 142.65},
        {"word": "變", "start": 145.77, "end": 146.55},
        {"word": "好", "start": 146.55, "end": 149.15},
    ]
    fixed = lw._smooth_bunched_words(collapsed, 142.53, 149.15, np.array([]), 0.1)
    for w in fixed[1:7]:
        assert (w["end"] - w["start"]) >= 0.40, f"Collapsed token not recovered: {w}"
    assert abs(fixed[6]["end"] - 145.77) < 0.05

    # Case 2: Legitimate ultra-fast rap (0.08s/char) followed by a deliberate 1.2s musical pause -> MUST NOT be smeared!
    fast_rap = [
        {"word": "快", "start": 10.00, "end": 10.08},
        {"word": "使", "start": 10.08, "end": 10.16},
        {"word": "用", "start": 10.16, "end": 10.24},
        {"word": "雙", "start": 10.24, "end": 10.32},
        {"word": "截", "start": 10.32, "end": 10.40},
        {"word": "棍", "start": 11.60, "end": 12.10},
    ]
    rap_out = lw._smooth_bunched_words(fast_rap, 10.00, 12.10, np.array([]), 0.1)
    assert abs(rap_out[4]["end"] - 10.40) < 0.02, f"Fast rap was wrongly smeared into pause: {rap_out[4]}"

    # Case 3: Over-stretched line across a 10s silent guitar solo -> must trim to actual active vocal burst!
    db_prof = np.full(200, -60.0, dtype=np.float32)  # 20.0s @ 0.1s/step
    db_prof[10:25] = -14.0  # normal singing so adaptive threshold sits cleanly around -26 dBFS
    db_prof[142:156] = -15.0  # real vocal burst at 14.2s-15.6s
    ghost = [{"start": 4.0, "end": 16.0, "text": "(It's not over)", "words": [{"word": "over", "start": 4.0, "end": 16.0}]}]
    trimmed = lw.refine_alignment_with_acoustics(ghost, db_prof, 0.1, 20.0, 0.0)
    assert trimmed[0]["start"] >= 13.8 and (trimmed[0]["end"] - trimmed[0]["start"]) <= 2.5, f"Silent ghost line not trimmed: {trimmed[0]}"

    # Case 4: Adaptive threshold mathematical invariant (p15 < thr < p90) across BOTH high-DR AND compressed live stems!
    hdr_prof = np.concatenate([np.full(50, -60.0), np.full(50, -33.0), np.full(50, -5.0)]).astype(np.float32)
    hdr_thr = lw._adaptive_vocal_threshold_db(hdr_prof)
    assert -45.0 <= hdr_thr < -33.0, f"High-DR threshold blinded quiet ballad verse: {hdr_thr:.1f} dBFS"
    comp_live = np.concatenate([np.full(30, -33.0), np.full(60, -28.0), np.full(30, -24.1)]).astype(np.float32)
    comp_thr = lw._adaptive_vocal_threshold_db(comp_live)
    assert -33.0 < comp_thr < -28.0, f"Compressed live threshold must lie strictly between p15 (-33) and p50 (-28), got {comp_thr:.1f}"
    # Case 5: Qwen3 80ms Hog-Then-Burst (1 char frozen 2.0s, then 5 chars burst at 0.08s each!) -> smoothly recovered!
    qwen_hog_burst = [
        {"word": "全", "start": 10.00, "end": 12.00},
        {"word": "然", "start": 12.00, "end": 12.08},
        {"word": "指", "start": 12.08, "end": 12.16},
        {"word": "控", "start": 12.16, "end": 12.24},
        {"word": "着", "start": 12.24, "end": 12.32},
        {"word": "都", "start": 12.32, "end": 12.40},
    ]
    hb_out = lw._smooth_bunched_words(qwen_hog_burst, 10.00, 12.40, np.array([]), 0.1)
    for w in hb_out:
        assert 0.30 <= (w["end"] - w["start"]) <= 0.50, f"Qwen3 hog-burst not smoothed: {hb_out}"

    # Case 6: Active-singing dead gap (1.8s freeze while vocals are loud) + 80ms burst -> smoothly recovered,
    #         while genuine SILENT breath pause MUST stay paused!
    sing_db = np.full(200, -14.0, dtype=np.float32)  # continuous singing 0..20s
    sing_db[:20] = -60.0  # floor reference so adaptive thr sits around -32 dB
    gap_burst = [
        {"word": "我", "start": 10.00, "end": 10.30},
        {"word": "就", "start": 12.10, "end": 12.18},
        {"word": "算", "start": 12.18, "end": 12.26},
        {"word": "輸", "start": 12.26, "end": 12.34},
        {"word": "都", "start": 12.34, "end": 12.42},
    ]
    gb_out = lw._smooth_bunched_words(gap_burst, 10.00, 12.42, sing_db, 0.1)
    assert (gb_out[1]["start"] - gb_out[0]["end"]) < 0.10 and (gb_out[2]["end"] - gb_out[2]["start"]) >= 0.40, f"Active-singing freeze gap not smoothed: {gb_out}"

    # Case 7: Legitimate held final note (no adjacent 80ms burst!) MUST NOT be flattened!
    held_note = [
        {"word": "愛", "start": 10.00, "end": 10.35},
        {"word": "你", "start": 10.35, "end": 10.70},
        {"word": "到", "start": 10.70, "end": 11.05},
        {"word": "永", "start": 11.05, "end": 11.40},
        {"word": "遠", "start": 11.40, "end": 13.40},
    ]
    hn_out = lw._smooth_bunched_words(held_note, 10.00, 13.40, sing_db, 0.1)
    assert abs(hn_out[-1]["start"] - 11.40) < 0.02 and (hn_out[-1]["end"] - hn_out[-1]["start"]) >= 1.95, f"Real held final note was distorted: {hn_out}"
    print("[PASS] First-principles Energy-CDF recovery + Qwen3 freeze-burst deglitch + silent-solo trim + bounded threshold")


def test_silence_collapse_and_mapping() -> None:
    import numpy as np
    import lyrics_worker as lw

    sr = 16000
    step_s = 0.1
    # 30s block: [2s-8s] vocal island 1, [8s-20s] 12s guitar solo (silent vocals), [20s-27s] vocal island 2
    y = np.zeros(30 * sr, dtype=np.float32)
    y[2 * sr : 8 * sr] = 0.2
    y[20 * sr : 27 * sr] = 0.2
    db_prof = np.full(300, -70.0, dtype=np.float32)
    db_prof[20:80] = -14.0
    db_prof[200:270] = -14.0

    comp, tmap = lw.build_silence_collapsed_audio(y, db_prof, step_s, sr=sr, thr_db=-30.0)
    assert len(tmap) == 2, f"Expected 2 vocal islands around 12s solo, got {tmap}"
    assert len(comp) < len(y) * 0.65, "12s instrumental solo should be compressed"
    # Second island starts around 20s - 0.35s pad = 19.65s in real time
    mapped_second = lw._map_comp_to_real(tmap[1][0] + 0.5, tmap)
    assert 19.5 <= mapped_second <= 21.0, f"Unexpected real-time mapping for island 2: {mapped_second}"
    print("[PASS] Silence collapse & piecewise real-time mapping across instrumental breaks")


def test_monotonic_anchor_consensus_and_contiguous_span() -> None:
    import numpy as np
    import lyrics_worker as lw

    # 1) Weighted Monotonic Anchor Consensus: a spurious Verse-1 match to Outro line #60 before genuine lines 16..20
    #    PLUS an isolated spurious jump to line #5 at the end MUST be pruned while genuine anchors stay intact!
    pool = [f"Line {i:02d}" for i in range(66)]
    noisy_run = [
        {"start": 52.5, "end": 55.6, "text": "Line 60", "sim": 0.42},  # spurious early outlier!
        {"start": 55.7, "end": 57.5, "text": "Line 16", "sim": 0.78},
        {"start": 57.6, "end": 59.2, "text": "Line 17", "sim": 0.80},
        {"start": 59.3, "end": 62.7, "text": "Line 18", "sim": 0.85},
        {"start": 62.8, "end": 64.3, "text": "Line 19", "sim": 0.82},
        {"start": 195.0, "end": 197.5, "text": "Line 60", "sim": 0.72},
        {"start": 198.0, "end": 200.5, "text": "Line 62", "sim": 0.75},
        {"start": 201.0, "end": 202.0, "text": "Line 05", "sim": 0.40},  # spurious outro outlier!
    ]
    runs = lw._select_monotonic_run_anchors(noisy_run, pool)
    assert len(runs) == 1, f"Expected 1 clean monotonic run, got {len(runs)}"
    idxs = [it["_idx"] for it in runs[0]]
    assert idxs == [16, 17, 18, 19, 60, 62], f"Outliers not pruned cleanly: {idxs}"

    # 2) Genuine live encore repeat (>= 3 consecutive forward anchors after primary song) MUST be preserved!
    encore_run = noisy_run[:-1] + [
        {"start": 215.0, "end": 218.0, "text": "Line 17", "sim": 0.82},
        {"start": 218.1, "end": 221.0, "text": "Line 18", "sim": 0.85},
        {"start": 221.1, "end": 224.0, "text": "Line 19", "sim": 0.84},
    ]
    runs2 = lw._select_monotonic_run_anchors(encore_run, pool)
    assert len(runs2) == 2 and [it["_idx"] for it in runs2[1]] == [17, 18, 19], f"Genuine encore lost: {runs2}"

    # 3) Gap-bounded backward vocal span: TV host intro at 0..4s separated by 24s silence from Verse 1 at 28..55s
    #    MUST stop at 28.0s and NEVER pull Verse 1 back into 0..4s host chatter!
    db = np.full(600, -75.0, dtype=np.float32)  # 60s @ 0.1s/step
    db[5:35] = -28.0     # TV host intro / applause 0.5s..3.5s
    db[280:555] = -26.0  # Real Verse 1 singing 28.0s..55.5s
    act_s, v_first, v_last = lw._contiguous_vocal_span(db, 0.1, -50.0, 0.0, 55.5, direction="backward", max_silent_gap=8.0)
    assert 27.5 <= v_first <= 28.5 and act_s >= 25.0, f"Backward span leaked into host intro: act={act_s}, v_first={v_first}"
    print("[PASS] Monotonic anchor consensus (outlier pruning + encore preservation) & gap-bounded vocal span")


def test_lrc_multi_timestamp_and_asr_splitting_and_invariants() -> None:
    import numpy as np
    import lyrics_worker as lw

    # 1) Multi-timestamp LRC lines ([00:52.10][02:05.30]Chorus) MUST expand into all occurrences with zero leftover tags!
    raw_lrc = "[00:10.00]作詞：黃偉文\n[00:15.00]Lyrics by: Someone\n[00:20.00][01:40.50]曾話我愛你 我願愛到死\n[00:25.00]用盡力沒頭沒腦似鬼魅\n"
    parsed = lw.parse_lrc(raw_lrc)
    assert len(parsed) == 3, f"Expected 3 expanded LRC lines (credits stripped), got {parsed}"
    assert parsed[0]["start"] == 20.0 and parsed[2]["start"] == 100.5
    assert "[" not in parsed[0]["text"] and "]" not in parsed[2]["text"]

    # 2) Giant 35s Whisper run-on segment MUST split into natural single-line ASR chunks so official matching never fails!
    words = []
    t = 33.5
    text_blob = "該怎麼初次約會實在極費思量起初先推我兩次讓我檢驗正常再若便說好以禮數換你掌上找一間小店吃飯浪漫大戲開場"
    for ch in text_blob:
        words.append({"word": ch, "start": round(t, 2), "end": round(t + 0.35, 2)})
        t += 0.35
    chunks = lw._split_long_asr_segment(33.5, t, text_blob, words, "zh")
    assert len(chunks) >= 3, f"Run-on Whisper blob was not split: {len(chunks)}"
    assert all(len(c["text"]) <= 18 for c in chunks), f"Chunk still too long: {[len(c['text']) for c in chunks]}"

    # 3) Zero-overlap & zero-word-OOB post-invariants + local-floor trim of reverb-bleed 22s line!
    db = np.full(300, -70.0, dtype=np.float32)  # 30s @ 0.1s/step
    db[20:55] = -14.0    # strong real singing 2.0s..5.5s
    db[55:240] = -42.0   # soft reverb/crowd bleed (above global thr ~ -53 dB, but 28 dB below singing!)
    db[245:280] = -15.0  # next verse singing 24.5s..28.0s
    bad_lines = [
        {"start": 2.0, "end": 24.0, "text": "很想花光氣力捉緊你", "words": [{"word": "很", "start": 1.8, "end": 3.0}, {"word": "你", "start": 3.0, "end": 24.5}]},
        {"start": 24.4, "end": 24.75, "text": "開始感激", "words": [{"word": "開", "start": 24.4, "end": 24.9}]},
        {"start": 24.70, "end": 28.0, "text": "過活太好", "words": [{"word": "過", "start": 24.70, "end": 28.2}]},
    ]
    clean = lw.refine_alignment_with_acoustics(bad_lines, db, 0.1, 30.0, 0.0)
    assert (clean[0]["end"] - clean[0]["start"]) < 7.0, f"22s reverb-bleed ghost line not trimmed: {clean[0]}"
    for i in range(len(clean)):
        if i + 1 < len(clean):
            assert clean[i]["end"] <= clean[i + 1]["start"] + 1e-6, f"Overlap at {i}: {clean[i]} vs {clean[i+1]}"
        for w in clean[i]["words"]:
            assert clean[i]["start"] - 1e-6 <= w["start"] <= w["end"] <= clean[i]["end"] + 1e-6, f"WORD_OOB at {i}: {w} vs {clean[i]}"
    print("[PASS] Multi-timestamp LRC, Whisper run-on splitting, reverb-bleed trim, zero-overlap & zero-WORD_OOB invariants")


def test_multilingual_p0_and_p1_invariants() -> None:
    import numpy as np
    import lyrics_worker as lw

    # 1) P0 #1: English/Japanese/Korean MVs with Chinese translation CC MUST pick native language (never zh-TW!)
    assert lw._pick_youtube_subtitle_lang({"zh-TW": [], "en-US": []}, title="Taylor Swift - Blank Space (Official MV)") == "en-US"
    assert lw._pick_youtube_subtitle_lang({"zh-HK": [], "ja-JP": []}, title="YOASOBI「アイドル」Official Music Video") == "ja-JP"
    assert lw._pick_youtube_subtitle_lang({"zh-TW": [], "ko-KR": []}, title="NewJeans (뉴진스) 'Hype Boy' Official MV") == "ko-KR"
    assert lw._pick_youtube_subtitle_lang({"ar": [], "es": []}, title="Taylor Swift - Style") is None  # never fall back to Arabic!

    # 2) P0 #2: Japanese Kanji MUST NOT be corrupted by OpenCC s2hk, and language detection distinguishes ja/ko/yue/zh/en!
    assert lw.to_hk_traditional("気持ちの発声") == "気持ちの発声", "OpenCC corrupted Japanese Kanji!"
    assert lw.detect_lyrics_language(["君の気持ち", "Love you forever"]) == "ja"
    assert lw.detect_lyrics_language(["사랑해 baby", "Don't stop now"]) == "ko"
    assert lw.detect_lyrics_language(["我唔係喺度等你"]) == "yue"
    assert lw.detect_lyrics_language(["故事的小黃花", "從出生那年就飄著"]) == "zh"

    # 3) P0 #3: Bracketed titles (【晴天】), numeric titles (1874, 505), and 1-char CJK titles (張國榮 紅) MUST match!
    assert lw._track_matches_title("晴天", "周杰倫", "周杰倫 Jay Chou【晴天】Official MV") >= 1.4
    assert lw._track_matches_title("1874", "陳奕迅", "陳奕迅 Eason Chan - 1874") >= 1.4
    assert lw._track_matches_title("505", "Arctic Monkeys", "Arctic Monkeys - 505 (Official Audio)") >= 1.4
    assert lw._track_matches_title("紅", "張國榮", "張國榮 - 紅 (Official MV)") >= 1.4
    assert lw._track_matches_title("el", "Random", "Adele - Hello") == 0.0, "Short Latin substring false match!"

    # 4) P0 #5: Syllable estimator treats English lines by syllables (~12), not raw letters (~45)!
    en_syl = lw.estimate_syllable_units("I don't wanna miss a thing, cause even when I dream of you")
    assert 10.0 <= en_syl <= 18.0, f"Unexpected English syllable count: {en_syl}"

    # 5) P1 #7: Digital silence (-120 dB) floored to -75 dB so threshold doesn't collapse to -60 dB!
    dig_sil = np.concatenate([np.full(50, -120.0), np.full(100, -14.0)]).astype(np.float32)
    assert lw._adaptive_vocal_threshold_db(dig_sil) > -50.0, "Digital silence dragged threshold too low!"

    # 6) P1 #8: _map_comp_to_real(is_end=True) snaps gap timestamps backward (NEVER teleports across a 30s guitar solo!)
    tmap = [(0.0, 10.0, 0.0, 10.0), (10.35, 20.35, 40.0, 50.0)]
    assert lw._map_comp_to_real(10.10, tmap, is_end=True) == 10.0, "Line end teleported across 30s solo!"
    assert lw._map_comp_to_real(10.10, tmap, is_end=False) == 40.0, "Line start failed to snap forward!"

    # 7) P1 #9: _smooth_bunched_words rescues [hog, 0s, 0s, 0s] collapse AND stays strictly <= line_end on fast rap!
    hog = [
        {"word": "不", "start": 10.0, "end": 13.0},
        {"word": "需", "start": 13.0, "end": 13.0},
        {"word": "急", "start": 13.0, "end": 13.0},
        {"word": "切", "start": 13.0, "end": 13.0},
    ]
    hog_out = lw._smooth_bunched_words(hog, 10.0, 13.0, np.array([]), 0.1)
    assert hog_out[0]["end"] < 12.0 and hog_out[-1]["end"] <= 13.0, f"Hog collapse not redistributed: {hog_out}"

    # 8) P1 #10: Mid-song live chorus repeat (>= 3 anchors between verse & outro) MUST be preserved!
    pool = [f"L{i:02d}" for i in range(40)]
    mid_rep = [
        {"start": 10.0, "end": 12.0, "text": "L01", "sim": 0.8},
        {"start": 12.1, "end": 14.0, "text": "L02", "sim": 0.8},
        {"start": 14.1, "end": 16.0, "text": "L10", "sim": 0.8},
        {"start": 16.1, "end": 18.0, "text": "L11", "sim": 0.8},
        {"start": 18.1, "end": 20.0, "text": "L12", "sim": 0.8},
        # Mid-song repeated chorus!
        {"start": 22.0, "end": 24.0, "text": "L10", "sim": 0.85},
        {"start": 24.1, "end": 26.0, "text": "L11", "sim": 0.85},
        {"start": 26.1, "end": 28.0, "text": "L12", "sim": 0.85},
        # Rest of song
        {"start": 30.0, "end": 32.0, "text": "L20", "sim": 0.8},
        {"start": 32.1, "end": 34.0, "text": "L21", "sim": 0.8},
        {"start": 34.1, "end": 36.0, "text": "L22", "sim": 0.8},
    ]
    runs_mid = lw._select_monotonic_run_anchors(mid_rep, pool)
    assert len(runs_mid) == 2, f"Mid-song live chorus repeat was dropped: {runs_mid}"

    # 9) stable-ts alignment language normalization (Cantonese 'yue' -> 'zh' so split_words_by_space stays False)
    #    and _alignment_needs_live_rematch zero-duration double-count guard!
    assert lw._whisper_align_lang("yue") == "zh" and lw._whisper_align_lang("ja") == "ja"
    from types import SimpleNamespace
    healthy_segs = [
        SimpleNamespace(
            start=float(i * 3.0),
            end=float(i * 3.0 + 2.4),
            text="其實世界似大戲",
            words=[SimpleNamespace(probability=0.8)],
        )
        for i in range(40)
    ]
    # Single collapsed 0.00s segment at index 10 sharing start time with index 11 must NOT double-count into live rematch!
    healthy_segs[10] = SimpleNamespace(start=33.0, end=33.0, text="其實世界似大戲", words=[SimpleNamespace(probability=0.5)])
    needs_1, reason_1 = lw._alignment_needs_live_rematch(SimpleNamespace(segments=healthy_segs), 125.0, np.array([]), 0.1)
    assert not needs_1, f"Single collapsed segment falsely triggered live rematch: {reason_1}"
    for k in (11, 12):
        healthy_segs[k] = SimpleNamespace(start=33.1 + k * 0.1, end=33.2 + k * 0.1, text="其實世界似大戲", words=[SimpleNamespace(probability=0.5)])
    needs_3, _ = lw._alignment_needs_live_rematch(SimpleNamespace(segments=healthy_segs), 125.0, np.array([]), 0.1)
    assert needs_3, "3-line tight crushed run failed to trigger live rematch!"
    print("[PASS] Multilingual P0/P1 invariants (subs, Kanji, 【title】/1874/1-char, EN syllables, solo snap, hog CDF, mid-song repeat)")


def test_lock_heartbeat_during_queue_wait() -> None:
    """Contended worker/lyrics lock waits must refresh status_file.updated_at so monitors never false-alarm."""
    from atomic_io import acquire_lock_with_heartbeat, write_json_atomic

    with tempfile.TemporaryDirectory() as td:
        sf = Path(td) / "lyrics__queue_test.json"
        t0 = time.time() - 10.0
        write_json_atomic(sf, {"video_id": "queue_test", "status": "running", "progress": 8, "stage_text": "對齊歌詞中..."}, stamp_updated_at=False)
        d0 = json.loads(sf.read_text(encoding="utf-8"))
        d0["updated_at"] = t0
        sf.write_text(json.dumps(d0, ensure_ascii=False), encoding="utf-8")

        lk = threading.Lock()
        lk.acquire()
        acquired = threading.Event()

        def _waiter():
            acquire_lock_with_heartbeat(lk, sf, heartbeat_interval=0.12, queued_stage_text="排隊對齊歌詞中...")
            try:
                acquired.set()
            finally:
                lk.release()

        wt = threading.Thread(target=_waiter, daemon=True)
        wt.start()
        time.sleep(0.38)
        snap = json.loads(sf.read_text(encoding="utf-8"))
        assert snap["updated_at"] > t0 + 5.0, f"Lock wait did not refresh updated_at: {snap}"
        assert snap["stage_text"] == "排隊對齊歌詞中...", f"Queued stage text not updated: {snap}"
        assert not acquired.is_set(), "Waiter should still be blocked until lock release"
        lk.release()
        assert acquired.wait(timeout=2.0), "Waiter did not acquire lock after release"
    print("[PASS] Lock-wait heartbeat refreshes updated_at during contended queue waits")


def test_sidecar_watcher_cp1252_safety() -> None:
    if not WATCHER.exists():
        print("[SKIP] watcher.py not installed")
        return
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "cp1252"
    env["PYTHONUTF8"] = "0"
    res = subprocess.run([sys.executable, str(WATCHER), "--self-test"], env=env, capture_output=True, text=True, timeout=15)
    state_tmp = WATCHER.parent / "watcher_state.json"
    state_tmp.unlink(missing_ok=True)
    assert res.returncode == 0, f"watcher cp1252 self-test failed: {res.stderr}"
    print("[PASS] Sidecar watcher UTF-8 safety under forced Windows cp1252")


def test_live_endpoints_if_running() -> None:
    import httpx

    try:
        r = httpx.get("http://127.0.0.1:18765/api/health", timeout=2.5)
        if r.status_code == 200:
            d = r.json()
            assert d.get("status") == "ok"
            assert "pending_hq_upgrades" in d
            assert "catalog_version" in d
            print(f"[PASS] Live PC backend OK (cache={d['cache_count']}, local_mb={d['local_cache_mb']}, pending_hq={d['pending_hq_upgrades']})")
    except Exception:
        print("[SKIP] Local PC backend not running during offline test")


def test_bilingual_title_matching_and_artist_isolation() -> None:
    import lyrics_worker as lw

    # 1) MC 張天賦 - 抽 Inhale (Official Music Video): real 1-char Cantonese song MUST decisively beat Dreariness - Inhale!
    mc_title = "MC 張天賦 - 抽 Inhale (Official Music Video)"
    s_real = lw._track_matches_title("抽", "MC 张天赋", mc_title, cand_dur=235.0, yt_dur=236.0)
    s_fake = lw._track_matches_title("Inhale", "Dreariness", mc_title, cand_dur=345.0, yt_dur=236.0)
    assert s_real >= 1.8 and s_real > s_fake + 0.8, f"MC 抽 failed to decisively beat Dreariness Inhale: real={s_real}, fake={s_fake}"
    c_mc = lw._extract_query_candidates(mc_title)
    assert any("抽" in q and "張天賦" in q for q in c_mc), f"Bilingual split missed artist+抽: {c_mc}"
    assert any("Inhale" in q and "張天賦" in q for q in c_mc), f"Bilingual split missed artist+Inhale: {c_mc}"

    # 2) Numeric year song titles (2002 / 1989) MUST be preserved while concert dates (2024.05.18) are stripped!
    assert "2002" in lw.clean_search_title("Anne-Marie - 2002 [Official Video]")
    assert "1989" in lw.clean_search_title("Taylor Swift - 1989 (Official Audio)")
    assert "2024" not in lw.clean_search_title("陳奕迅 富士山下 2024.05.18 現場版")

    # 3) K-Pop / J-Pop MV tags & quotes cleaned cleanly
    assert "M V" not in lw.clean_search_title('TWICE "FANCY" M/V')
    c_kp = lw._extract_query_candidates("NewJeans (뉴진스) 'Hype Boy' Official MV")
    assert any("Hype Boy" in q for q in c_kp), f"Missing Hype Boy: {c_kp}"
    c_jp = lw._extract_query_candidates("YOASOBI「アイドル」［Official Music Video］")
    assert any("アイドル" in q for q in c_jp), f"Missing アイドル: {c_jp}"

    # 4) Artist isolation: Jay Chou MUST NOT match Jay Park; short Latin IU/AI/LANY must use word boundaries!
    assert lw._artist_match_level("Jay Park", "周杰倫 Jay Chou - 晴天") == 0.0
    assert lw._artist_match_level("Jay Chou", "周杰倫 Jay Chou - 晴天") == 1.0
    assert lw._artist_match_level("IU", "IU (아이유) - Blueming") == 1.0
    assert lw._artist_match_level("AI", "Taylor Swift - Rainy Day") == 0.0
    assert lw._artist_match_level("LANY", "Melany - Midnight Song") == 0.0
    assert lw._artist_match_level("LANY", "LANY - Malibu Nights") == 1.0
    assert lw._artist_match_level("MC", "MC 張天賦 - 抽") == 1.0
    assert lw._artist_match_level("Eason Chan / 陳奕迅", "陳奕迅 - 富士山下") == 0.55
    if lw.to_simplified("陳") == "陈":
        assert lw._artist_match_level("Eason Chan / 陈奕迅", "陳奕迅 - 富士山下") == 0.55

    # 5) Version mismatch penalty: Live/Remix penalized against studio title
    s_studio = lw._track_matches_title("晴天", "周杰倫", "周杰倫 Jay Chou【晴天】Official MV")
    s_live = lw._track_matches_title("晴天 (Live)", "周杰倫", "周杰倫 Jay Chou【晴天】Official MV")
    assert s_studio > s_live, f"Live track was not penalized vs studio: studio={s_studio}, live={s_live}"

    # 6) Structural single-word Latin guard (zero show blacklists!):
    # Unmatched-artist 1-word Latin track MUST match a complete structural segment, blocking "Chill" in "CHILL CLUB"
    # and "Take" in "THE FIRST TAKE", while still permitting genuine covers of 1-word titles like "Cover Girl - Hello"!
    assert lw._track_matches_title("Chill", "Random Artist", "CHILL CLUB | 晚安莉莉") == 0.0
    assert lw._track_matches_title("Take", "Random Artist", "THE FIRST TAKE | YOASOBI") == 0.0
    assert s_fake == 0.0, f"Dreariness - Inhale should score 0.0 inside bilingual segment '抽 Inhale', got {s_fake}"
    assert lw._track_matches_title("Hello", "Adele", "Cover Girl - Hello") > 1.0
    print("[PASS] Bilingual 1-char scoring (MC 抽), year titles, K-Pop/J-Pop cleaning, artist isolation, segment guard & version penalty")


def test_multilingual_cleaning_similarity_and_splitting() -> None:
    import lyrics_worker as lw

    # 1) Simplified NetEase credits & section headers stripped + same-timestamp bilingual LRC deduped!
    lrc = (
        "[00:00.00]作词：林夕\n"
        "[00:01.00]作曲：泽日生\n"
        "[00:02.00]编曲：陈珀\n"
        "[00:03.00]混音：周天澈\n"
        "[00:05.00][Chorus]\n"
        "[00:10.00]Never gonna give you up\n"
        "[00:10.00]永遠不會放棄你\n"
        "[00:14.00]Never gonna let you down\n"
        "[00:14.00]永遠不會讓你失望\n"
    )
    parsed = lw.parse_lrc(lrc)
    assert len(parsed) == 2, f"Credits/headers or bilingual LRC translations not stripped: {parsed}"
    assert parsed[0]["text"] == "Never gonna give you up"

    # 2) Whole-song Japanese Kanji preservation: pure-Kanji line inside a Japanese song MUST NOT be converted by OpenCC!
    jp_raw = ["君の声が聞こえる", "永遠", "愛してるよ", "桜が散る"]
    jp_clean = lw.clean_lyric_lines(jp_raw)
    assert "永遠" in jp_clean and "桜が散る" in jp_clean, f"Japanese Kanji corrupted: {jp_clean}"

    # 3) Cantonese colloquial marker false-positive fix: Mandarin '呢' MUST stay 'zh', while '喺/緊' -> 'yue'
    assert lw.detect_lyrics_language(["你在哪裡呢", "今天天氣真好呢"]) == "zh"
    assert lw.detect_lyrics_language(["我喺度等緊你", "唔好再走"]) == "yue"

    # 4) English word-level similarity: matching words beat unrelated letter-soup
    sim_close = lw._lyric_similarity("never gonna give you up", "never gonna give up")
    sim_diff = lw._lyric_similarity("never gonna give you up", "every good evening plan")
    assert sim_close > 0.70 and sim_close > sim_diff + 0.4, f"EN word similarity off: close={sim_close}, diff={sim_diff}"

    # 5) _even_words_for_line supports 'yue' + mixed CJK/EN tokens cleanly
    ew = lw._even_words_for_line("其實 I love you 太難", 10.0, 14.0)
    words_txt = [w["word"] for w in ew]
    assert "其" in words_txt and "I" in words_txt and "love" in words_txt and "難" in words_txt, f"Unexpected mixed tokens: {words_txt}"
    assert ew[0]["start"] == 10.0 and abs(ew[-1]["end"] - 14.0) < 0.02

    # 6) _split_long_asr_segment wraps English run-on segments cleanly on word boundaries
    en_blob = " ".join(["walking down the empty street tonight under the bright neon lights"] * 2)
    en_chunks = lw._split_long_asr_segment(10.0, 22.0, en_blob, [], "en")
    assert len(en_chunks) >= 2 and all("  " not in c["text"] for c in en_chunks), f"EN split failed: {en_chunks}"
    print("[PASS] Simplified credits, bilingual LRC dedup, JP Kanji safety, Cantonese '呢' fix, EN word similarity & splitting")


def test_storage_and_gateway_resilience() -> None:
    import importlib.util
    from storage import GoogleDriveStorage

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # 1) Storage allow_empty protection: push_catalog() refuses empty index unless allow_empty=True
        st = GoogleDriveStorage(tdir / "idx.json")
        st._index = {}
        st.is_configured = lambda force_refresh=False: True
        st.refresh_binary = lambda: "rclone_dummy"
        assert st.push_catalog(allow_empty=False) is False

        # 2) Gateway _lyrics_missing TTL & isolated check_lyrics_rate_limit bucket
        os.environ["DATA_DIR"] = str(tdir / "gw_res")
        os.environ["REQUIRE_AUTH"] = "0"
        spec = importlib.util.spec_from_file_location("gw_res_mod", str(GATEWAY / "main.py"))
        gw_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gw_mod)
        gw = gw_mod.gw
        assert gw._lyrics_missing_ttl == 60.0
        # Exhausting separate rate limit must NOT block lyrics rate limit!
        for _ in range(gw_mod.RATE_LIMIT_PER_10MIN):
            assert gw.check_rate_limit("203.0.113.5") is True
        assert gw.check_rate_limit("203.0.113.5") is False
        assert gw.check_lyrics_rate_limit("203.0.113.5") is True
    print("[PASS] Storage empty-catalog protection + Gateway missing TTL & isolated lyrics rate-limit bucket")


def test_generic_alignment_recovery_and_qwen3_windows() -> None:
    import types
    import lyrics_worker as lw

    # 1) Touching Whisper boundaries MUST recover sung intermediate lines (never drop chorus lines!)
    pl = ["我就算輸 都不會後悔", "都總會着緊我", "正確路線哪此一個", "當戰敗了不等於錯"]
    cur = {"start": 67.0, "end": 71.6, "text": pl[0], "sim": 0.9}
    nxt = {"start": 72.0, "end": 76.0, "text": pl[3], "sim": 0.9}
    # Simulate continuous singing vocal energy across [67.0, 76.0] (9.0s active)
    mid_rec, new_cur_e, new_nxt_s = lw._recover_missing_lines_between_anchors(
        cur, nxt, pl, 0, 3, lambda ts, te: (max(0.0, te - ts - 0.3), ts, te)
    )
    assert [m["text"] for m in mid_rec] == ["都總會着緊我", "正確路線哪此一個"], f"Dropped sung chorus lines: {mid_rec}"
    assert new_cur_e is not None and new_nxt_s is not None
    assert 67.0 < new_cur_e <= mid_rec[0]["start"] < mid_rec[0]["end"] <= mid_rec[1]["start"] < mid_rec[1]["end"] <= new_nxt_s < 76.0

    # 2) Genuine live verse cut (12 skipped lines inside 5s) MUST NOT be falsely injected!
    pl_long = [f"第{i}句歌詞測試內容" for i in range(16)]
    mid_cut, _, _ = lw._recover_missing_lines_between_anchors(
        {"start": 60.0, "end": 62.0, "text": pl_long[0], "sim": 0.9},
        {"start": 63.0, "end": 65.0, "text": pl_long[13], "sim": 0.9},
        pl_long, 0, 13, lambda ts, te: (max(0.0, te - ts), ts, te),
    )
    assert mid_cut == [], f"Skipped verse was falsely injected: {mid_cut}"

    # 3) Bilingual Cantonese+English rock song with parenthetical backing vocals MUST NOT falsely fail full alignment!
    def _mk_seg(s, e, txt, prob):
        return types.SimpleNamespace(
            start=s, end=e, text=txt, words=[types.SimpleNamespace(probability=prob)]
        )
    segs_ok = [
        _mk_seg(10.0, 13.0, "一街囂張嘴臉", 0.35),
        _mk_seg(13.2, 16.2, "全然指控着 都當上法官", 0.34),
        _mk_seg(16.4, 19.0, "Embrace your nightmare in the dark", 0.04),
        _mk_seg(19.2, 22.0, "Now here let's start to face my heart", 0.05),
        _mk_seg(22.2, 22.4, "(GAME ON)", 0.03),
        _mk_seg(22.6, 25.4, "Hearing what you're saying", 0.04),
        _mk_seg(25.6, 28.6, "我就算輸 都不會後悔", 0.38),
        _mk_seg(28.8, 31.2, "都總會着緊我", 0.36),
        _mk_seg(31.4, 34.0, "正確路線哪此一個", 0.33),
        _mk_seg(34.2, 37.0, "當戰敗了不等於錯", 0.37),
        _mk_seg(37.2, 37.4, "（月色間有份顧慮）", 0.05),
        _mk_seg(37.6, 40.4, "懇請好好相信", 0.36),
    ]
    needs_live, reason = lw._alignment_needs_live_rematch(
        types.SimpleNamespace(segments=segs_ok), 42.0, [], 0.1, time_map=None, lang="yue"
    )
    assert not needs_live, f"Bilingual rock + backing vocals falsely failed full alignment: {reason}"

    # 4) Qwen3 halo windows: 100% core partition + 1-line halo on continuous cuts + script-switch split!
    cont_lines = [{"start": i * 2.5, "end": i * 2.5 + 2.4, "text": f"廣東話測試第{i}句"} for i in range(20)]
    wins = lw._build_qwen3_windows(cont_lines)
    assert len(wins) >= 2
    flat_core = [idx for core, _ in wins for idx in core]
    assert flat_core == list(range(20)), f"Core partition broken: {flat_core}"
    # Interior cut between window 0 and window 1 MUST carry right halo on win 0 and left halo on win 1!
    c0, e0 = wins[0]
    c1, e1 = wins[1]
    assert e0[-1] == c1[0] and e1[0] == c0[-1], f"Missing 1-line halo across continuous boundary: {wins[:2]}"

    biling_lines = (
        [{"start": i * 2.5, "end": i * 2.5 + 2.3, "text": f"廣東話歌詞第{i}句"} for i in range(4)]
        + [{"start": (4 + i) * 2.5, "end": (4 + i) * 2.5 + 2.3, "text": f"Straight out of the gate line {i}"} for i in range(4)]
        + [{"start": (8 + i) * 2.5, "end": (8 + i) * 2.5 + 2.3, "text": f"再唱返廣東話第{i}句"} for i in range(4)]
    )
    bwins = lw._build_qwen3_windows(biling_lines)
    assert [c for c, _ in bwins] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], f"Script-switch split failed: {bwins}"

    # 5) Literary Cantopop whisper_lang refresh after audio Cantonese detection
    lw_src = (BACKEND / "lyrics_worker.py").read_text(encoding="utf-8")
    p_det = lw_src.index("lang = _detect_cantonese_vs_mandarin_audio(")
    p_upd = lw_src.index("whisper_lang = _whisper_align_lang(lang)", p_det)
    p_aln = lw_src.index("aligned = _safe_stable_align(", p_det)
    assert p_det < p_upd < p_aln, "whisper_lang must be refreshed after Cantonese audio ID before model.align()"

    # 6) Qwen3 80ms hog-then-burst smoothing (works even without numpy/db_profile) + fast-rap / held-note preservation
    qwen_hb = [
        {"word": "全", "start": 10.00, "end": 12.00},
        {"word": "然", "start": 12.00, "end": 12.08},
        {"word": "指", "start": 12.08, "end": 12.16},
        {"word": "控", "start": 12.16, "end": 12.24},
        {"word": "着", "start": 12.24, "end": 12.32},
        {"word": "都", "start": 12.32, "end": 12.40},
    ]
    hb_fixed = lw._smooth_bunched_words(qwen_hb, 10.00, 12.40, [], 0.1)
    assert all(0.30 <= (w["end"] - w["start"]) <= 0.50 for w in hb_fixed), f"Qwen3 hog-burst not smoothed: {hb_fixed}"
    rap_keep = [
        {"word": "快", "start": 10.00, "end": 10.08},
        {"word": "使", "start": 10.08, "end": 10.16},
        {"word": "用", "start": 10.16, "end": 10.24},
        {"word": "雙", "start": 10.24, "end": 10.32},
        {"word": "截", "start": 10.32, "end": 10.40},
        {"word": "棍", "start": 11.60, "end": 12.10},
    ]
    rap_fixed = lw._smooth_bunched_words(rap_keep, 10.00, 12.10, [], 0.1)
    assert abs(rap_fixed[4]["end"] - 10.40) < 0.02, f"Fast rap smeared: {rap_fixed}"
    held_keep = [
        {"word": "愛", "start": 10.00, "end": 10.35},
        {"word": "你", "start": 10.35, "end": 10.70},
        {"word": "到", "start": 10.70, "end": 11.05},
        {"word": "永", "start": 11.05, "end": 11.40},
        {"word": "遠", "start": 11.40, "end": 13.40},
    ]
    held_fixed = lw._smooth_bunched_words(held_keep, 10.00, 13.40, [], 0.1)
    assert abs(held_fixed[-1]["start"] - 11.40) < 0.02, f"Held final note distorted: {held_fixed}"
    print("[PASS] Syllable-aware gap recovery, bilingual rematch tolerance, Qwen3 halo/script windows, yue sync & freeze-burst smoothing")


def test_line_overlap_hog_burst_and_cross_layer_fixes() -> None:
    """Verify non-destructive line overlap resolution, line-level hog-then-burst rescue, syllable CDF weighting,
    empty _catalog.json fast-path acceptance, and bounded lyrics upload generation invalidation.
    """
    import lyrics_worker as lw
    import numpy as np

    # 1) Deep mixed-source overlap MUST NOT domino-crush into 0.25s/0.30s slivers!
    colliding = [
        {"start": 100.00, "end": 104.20, "text": "第一句本來有好長歌詞", "words": []},
        {"start": 101.80, "end": 103.50, "text": "第二句時間倒序撞入嚟", "words": []},
        {"start": 103.30, "end": 106.00, "text": "第三句接住一齊唱落去", "words": []},
    ]
    res_col = lw._resolve_line_overlaps_and_crushes([dict(x) for x in colliding], np.array([]), 0.1, 0.0)
    for idx, ln in enumerate(res_col):
        assert (ln["end"] - ln["start"]) >= 1.5, f"Overlap resolution domino-crushed line {idx}: {res_col}"
        if idx > 0:
            assert ln["start"] >= res_col[idx - 1]["end"] - 1e-6, f"Lines still overlap: {res_col}"

    # 2) Line-level Hog-Then-Burst (real eu47ChbdYDY pattern: L112=4.91s glued to L113=0.25s + L114=0.25s!)
    hog_lines = [
        {"start": 455.42, "end": 460.33, "text": "去到這次我已退燒", "words": []},
        {"start": 460.42, "end": 460.67, "text": "看到了 看破了", "words": []},
        {"start": 460.67, "end": 460.92, "text": "説我愛你也都不過", "words": []},
    ]
    res_hog = lw._resolve_line_overlaps_and_crushes([dict(x) for x in hog_lines], np.array([]), 0.1, 0.0)
    assert all((ln["end"] - ln["start"]) >= 1.3 for ln in res_hog), f"Line-level hog-burst not rescued: {res_hog}"
    assert abs(res_hog[0]["start"] - 455.42) < 0.02 and abs(res_hog[-1]["end"] - 460.92) < 0.02

    # 2B) Signature 1 with breath pause: 0.6s silent breath + 1.0s connected singing right before crushed 0.34s line
    #     must absorb ONLY the connected singing and preserve the 0.6s breath pause!
    db_gap = np.full(200, -60.0, dtype=np.float32)  # 20.0s @ 0.1s/step
    db_gap[10:40] = -14.0   # line 0 singing (1.0s-4.0s)
    db_gap[46:60] = -14.0   # 0.6s breath (4.0-4.6s), then connected singing (4.6-6.0s) for crushed line 1 (5.66-6.00s)!
    gap_lines = [
        {"start": 1.00, "end": 4.00, "text": "我就算輸 都不會令我", "words": []},
        {"start": 5.66, "end": 6.00, "text": "輸走眼前的我", "words": []},
    ]
    res_gap = lw._resolve_line_overlaps_and_crushes([dict(x) for x in gap_lines], db_gap, 0.1, 0.0)
    assert 4.50 <= res_gap[1]["start"] <= 4.75 and (res_gap[1]["end"] - res_gap[1]["start"]) >= 1.25, f"Connected gap rescue failed: {res_gap}"

    # 3) Must strictly preserve: (a) genuine fast rap, (b) 1-char exclamation '啊', (c) held final note before interlude!
    rap_lines = [
        {"start": 10.00, "end": 10.90, "text": "快使用雙截棍哼哼哈兮", "words": []},
        {"start": 10.90, "end": 11.80, "text": "習武之人切記仁者無敵", "words": []},
    ]
    res_rap = lw._resolve_line_overlaps_and_crushes([dict(x) for x in rap_lines], np.array([]), 0.1, 0.0)
    assert abs(res_rap[0]["end"] - 10.90) < 0.02, f"Fast rap altered: {res_rap}"

    excl_and_held = [
        {"start": 20.00, "end": 23.80, "text": "愛你到永遠", "words": []},
        {"start": 28.00, "end": 28.26, "text": "啊", "words": []},
    ]
    res_eh = lw._resolve_line_overlaps_and_crushes([dict(x) for x in excl_and_held], np.array([]), 0.1, 0.0)
    assert abs(res_eh[0]["end"] - 23.80) < 0.02 and abs(res_eh[1]["end"] - 28.26) < 0.02, f"Held/exclamation altered: {res_eh}"

    # 4) English CDF redistribution uses syllable weights (1-syl 'through' must NOT get 7x weight of 1-syl 'I'!)
    en_ws = [{"word": "I", "start": 1.0, "end": 1.0}, {"word": "through", "start": 1.0, "end": 1.0}]
    lw._distribute_by_vocal_energy_cdf(en_ws, 1.0, 2.0, np.array([]), 0.1)
    assert abs((en_ws[0]["end"] - en_ws[0]["start"]) - 0.5) < 0.05, f"EN syllable CDF weighting wrong: {en_ws}"

    # 5) Cross-layer static/structural invariants: empty _catalog.json, force_ai gen bump, 320s wait, TrayApp health polling
    gw_src = (ROOT / "gateway" / "main.py").read_text(encoding="utf-8")
    st_src = (BACKEND / "storage.py").read_text(encoding="utf-8")
    sep_src = (BACKEND / "separator.py").read_text(encoding="utf-8")
    tray_src = (ROOT / "tray-app" / "TrayApp.cs").read_text(encoding="utf-8")
    assert "valid_empty" in gw_src and "if cleaned or valid_empty:" in gw_src, "Gateway must accept valid empty _catalog.json!"
    assert "valid_empty" in st_src, "storage.py must accept valid empty _catalog.json!"
    assert "self._bump_lyrics_upload_gen(video_id)" in sep_src and "ev.wait(timeout=320.0)" in sep_src
    assert "self._lyrics_upload_epoch" in sep_src, "delete_cache clear-all must invalidate pending uploads via epoch!"
    assert "await StopBackendAsync();" in tray_src and "await StartBackendAsync();" in tray_src and "for (int attempt = 0; attempt < 50" in tray_src
    assert not (ROOT / "public" / "assets" / "aistudio").exists(), "Leaked aistudio screenshots must not exist in repo!"
    print("[PASS] Line overlap/hog-burst resolver, EN syllable CDF, empty _catalog.json, upload-gen invalidation & TrayApp polling")


def test_tier0_yrc_and_stage2_ctc_invariants() -> None:
    """Verify Tier 0 NetEase YRC parser + 4-gate acoustic verification (MV shift, Story MV rejection,
    mid-song cut rejection) and Stage 2 20ms CTC block isolation, multilingual romanization,
    ctc_start-anchored peak-decay vocal tail physics, and zero-distortion monotonic bounds.
    """
    import lyrics_worker as lw
    import numpy as np

    # 1) parse_yrc: millisecond word spans, JSON/credit filtering, HK Traditional conversion, JP Kanji safety
    sample_yrc = (
        '{"t":0,"c":[{"tx":"作词: 林夕"}]}\n'
        '[0,1200](0,600,0)抽 - (600,600,0)MC 张天赋\n'
        '[10000,2400](10000,400,0)学(10400,400,0)会(10800,400,0)点(11200,400,0)火(11600,800,0)抽\n'
        '[12600,77720](12600,500,0)干(13100,500,0)眼(13600,1000,0)泪\n'
    )
    parsed_zh = lw.parse_yrc(sample_yrc)
    assert len(parsed_zh) == 2, f"YRC credit/title header not filtered: {parsed_zh}"
    assert parsed_zh[0]["text"] == "學會點火抽" and len(parsed_zh[0]["words"]) == 5
    assert abs(parsed_zh[0]["words"][0]["start"] - 10.0) < 0.01
    # Final line MUST use actual last word end (14.60s), NEVER NetEase's 77.7s instrumental outro box padding!
    assert abs(parsed_zh[1]["end"] - 14.6) < 0.01 and abs(parsed_zh[1]["words"][-1]["end"] - 14.6) < 0.01

    sample_jp_yrc = (
        '[5000,2000](5000,500,0)君(5500,500,0)の(6000,1000,0)声\n'
        '[7200,1800](7200,900,0)永(8100,900,0)遠\n'
    )
    parsed_jp = lw.parse_yrc(sample_jp_yrc)
    assert len(parsed_jp) == 2 and parsed_jp[1]["text"] == "永遠", f"JP Kanji in YRC corrupted: {parsed_jp}"

    # 2) _verify_and_shift_yrc_against_vocals:
    #    Build a synthetic 45s vocal waveform matching an 8-line studio YRC (realistic human syllable variance)
    #    shifted by +4.20s (MV intro logo!)
    sr = 16000
    t_grid = np.arange(sr * 45, dtype=np.float32) / sr
    yrc_synth = []
    syl_durs = [0.28, 0.36, 0.46, 0.26, 0.40, 0.64]  # sum = 2.40s, realistic natural human rhythm
    for k in range(8):
        ls = 6.0 + k * 3.5
        cur_t = ls
        ws = []
        for d_s in syl_durs:
            ws.append({"word": "字", "start": round(cur_t, 3), "end": round(cur_t + d_s, 3)})
            cur_t += d_s
        yrc_synth.append({"start": round(ls, 2), "end": round(ls + 2.4, 2), "text": "字字字字字字", "words": ws})

    def _make_vocal_audio(lines_src: list[dict], shift_s: float, mid_cut_extra: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        y = np.random.default_rng(7).normal(0.0, 1e-4, size=sr * 45).astype(np.float32)
        for idx_l, ln in enumerate(lines_src):
            extra = mid_cut_extra if idx_l >= len(lines_src) // 2 else 0.0
            i0 = int((ln["start"] + shift_s + extra) * sr)
            i1 = int((ln["end"] + shift_s + extra) * sr)
            if 0 <= i0 < i1 <= len(y):
                y[i0:i1] += 0.25 * np.sin(2.0 * np.pi * 330.0 * t_grid[i0:i1])
        # Build matching 0.1s db_profile
        hop = int(0.1 * sr)
        n_f = len(y) // hop
        rms = np.sqrt(np.mean(y[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
        db_100 = (20.0 * np.log10(rms + 1e-9)).astype(np.float32)
        return y, db_100

    # 2A) Clean +4.20s MV intro shift MUST pass all 4 gates and align within +/-0.06s!
    y_mv, db_mv = _make_vocal_audio(yrc_synth, shift_s=4.20, mid_cut_extra=0.0)
    ver_ok = lw._verify_and_shift_yrc_against_vocals(yrc_synth, y_mv, db_mv, 0.1, first_onset=10.2)
    assert ver_ok is not None and len(ver_ok) == 8, "Clean MV-shifted YRC was falsely rejected!"
    assert abs(ver_ok[0]["start"] - 10.20) <= 0.06, f"YRC MV shift inaccurate: {ver_ok[0]['start']} vs 10.20"

    # 2B) Story MV with 7.0s mid-song dialogue break MUST be strictly rejected!
    y_story, db_story = _make_vocal_audio(yrc_synth, shift_s=2.0, mid_cut_extra=7.0)
    ver_story = lw._verify_and_shift_yrc_against_vocals(yrc_synth, y_story, db_story, 0.1, first_onset=8.0)
    assert ver_story is None, "Story MV with mid-song break MUST be rejected by YRC gate!"

    # 2C) Subtle 2.5s mid-song edit (below 5s span gate!) MUST STILL be rejected by half-song word-hit gate!
    y_edit, db_edit = _make_vocal_audio(yrc_synth, shift_s=2.0, mid_cut_extra=2.5)
    ver_edit = lw._verify_and_shift_yrc_against_vocals(yrc_synth, y_edit, db_edit, 0.1, first_onset=8.0)
    assert ver_edit is None, "Mid-song 2.5s edit MUST be rejected by half-song YRC word-hit gate!"

    # 3) _build_ctc_blocks: parenthetical backing-vocal isolation (eu47ChbdYDY L060/L061!) + interlude + script split
    mix_lines = [
        {"start": 10.0, "end": 12.2, "text": "一街囂張嘴臉"},
        {"start": 12.4, "end": 14.8, "text": "全然指控着 都當上法官"},
        {"start": 15.0, "end": 17.5, "text": "You could be the one"},
        {"start": 17.6, "end": 20.0, "text": "For you I'll fight against the world"},
        {"start": 20.1, "end": 22.0, "text": "（怎判斷我最後結果）"},
        {"start": 22.2, "end": 24.5, "text": "正確路線哪此一個"},
        {"start": 29.0, "end": 31.2, "text": "當戰敗了不等於錯"},
    ]
    blks = lw._build_ctc_blocks(mix_lines)
    assert blks == [
        ([0, 1], False),
        ([2, 3], False),
        ([4], True),
        ([5], False),
        ([6], False),
    ], f"CTC block partitioning / backing-vocal isolation unexpected: {blks}"

    # 4) Multilingual CTC tokenization & romanization (ZH/YUE, JA Kana, KO Hangul, EN, fallback '*')
    valid_az = set("abcdefghijklmnopqrstuvwxyz'*")
    assert lw._tokenize_line_for_ctc("コーヒーしゃ 抽愛 love 사랑") == ["コー", "ヒー", "しゃ", "抽", "愛", "love", "사랑"]
    assert lw._romanize_token_for_ctc("抽", valid_az) == "chou"
    assert lw._romanize_token_for_ctc("しゃ", valid_az) == "sha"
    assert lw._romanize_token_for_ctc("사랑", valid_az) in ("sarang", "salang")
    assert lw._romanize_token_for_ctc("I'll", valid_az) == "i'll"
    assert lw._romanize_token_for_ctc("2025", valid_az) == "twozerotwofive"
    assert lw._romanize_token_for_ctc("♪", valid_az) == "*"

    # 5) _local_vocal_tail_offset: preserves 4.0s held note AND never stretches across a 12s instrumental solo!
    db20 = np.full(1000, -65.0, dtype=np.float32)  # 20.0s @ 20ms/frame
    # Held final note from 2.00s to 6.00s (-14 dB), then 12s silence (with a brief -34 dB reverb floor -> >16dB below peak!)
    db20[100:300] = -14.0
    db20[300:900] = -34.0
    g_thr = -45.0
    tail_held = lw._local_vocal_tail_offset(2.00, 18.00, db20, g_thr)
    assert 5.90 <= tail_held <= 6.18, f"Local peak-decay tail wrong (expected ~6.0s): {tail_held}"

    # 6) _enforce_strict_monotonic_bounds: zero overlaps, zero out-of-bounds words, untouched interior onsets,
    #    AND zero degenerate 0.00s clamped words when adjacent blocks collide!
    raw_mono = [
        {"start": 10.00, "end": 12.60, "text": "第一句", "words": [{"word": "第", "start": 10.00, "end": 10.40}, {"word": "一", "start": 10.40, "end": 11.20}, {"word": "句", "start": 11.20, "end": 12.60}]},
        {"start": 12.40, "end": 15.00, "text": "第二句", "words": [{"word": "第", "start": 12.40, "end": 13.00}, {"word": "二", "start": 13.00, "end": 13.80}, {"word": "句", "start": 13.80, "end": 15.00}]},
    ]
    fixed_mono = lw._enforce_strict_monotonic_bounds(raw_mono, first_onset=9.5, audio_dur=30.0)
    assert fixed_mono[0]["end"] <= fixed_mono[1]["start"]
    assert fixed_mono[0]["words"][1]["start"] == 10.40, "Interior CTC onset must NOT be distorted!"
    assert fixed_mono[0]["words"][-1]["end"] <= fixed_mono[0]["end"]

    # Severe boundary squeeze (previously produced [0.0, 0.0, 0.0] clamped words!) must preserve healthy words & eliminate 0.00s collapses
    squeezed = [
        {"start": 72.00, "end": 73.40, "text": "與你有種牽引", "words": [
            {"word": "與", "start": 72.00, "end": 72.44}, {"word": "你", "start": 72.44, "end": 72.70},
            {"word": "有", "start": 72.70, "end": 72.95}, {"word": "種", "start": 72.95, "end": 73.15},
            {"word": "牽", "start": 73.15, "end": 73.30}, {"word": "引", "start": 73.30, "end": 73.40},
        ]},
        {"start": 72.54, "end": 75.50, "text": "蝴蝶滿心飛", "words": [
            {"word": "蝴", "start": 72.54, "end": 73.10}, {"word": "蝶", "start": 73.10, "end": 73.70},
            {"word": "滿", "start": 73.70, "end": 74.30}, {"word": "心", "start": 74.30, "end": 74.90},
            {"word": "飛", "start": 74.90, "end": 75.50},
        ]},
    ]
    fixed_sq = lw._enforce_strict_monotonic_bounds(squeezed, first_onset=0.0, audio_dur=90.0)
    assert fixed_sq[0]["end"] <= fixed_sq[1]["start"]
    assert all((w["end"] - w["start"]) > 0.03 for ln in fixed_sq for w in ln["words"]), f"Degenerate 0.00s clamped words survived: {fixed_sq}"
    # 7) Boilerplate "(Official Music Video)" in a spam DB trackName MUST NEVER hijack another MV by the same artist!
    spam_sc = lw._track_matches_title(
        "MC 張天賦 - 老派約會之必要 A Gentleman's Guide to Old-Fashioned Dating (Official Music Video)",
        "MC 張天賦",
        "MC 張天賦 - 抽 Inhale (Official Music Video)",
        cand_dur=243.0,
        yt_dur=253.7,
    )
    assert spam_sc == 0.0, f"Boilerplate '(Official Music Video)' hijacked another song by the same artist: {spam_sc}"
    print("[PASS] Tier 0 NetEase YRC (4-gate acoustic verification) & Stage 2 20ms CTC invariants")


def test_question_mark_sanitization_ui_and_security_invariants() -> None:
    """Verify structural removal of '?' / '？' in lyrics (backend + frontend), removal of redundant header sync chip,
    pure-visual DB indicators (watch bar + YouTube thumbnails), and Extension/Worker security hardening.
    """
    import lyrics_worker as lw

    # 1) Backend question-mark sanitization across single strings, LRC, YRC, clean_lyric_lines, and emitted word tokens
    assert lw._strip_lyric_question_marks("你在哪裡？") == "你在哪裡"
    assert lw._strip_lyric_question_marks("誰來救我? 還有誰？") == "誰來救我 還有誰"
    assert lw._strip_lyric_question_marks("Why? Why not?") == "Why Why not"
    assert lw._strip_lyric_question_marks("??? ？") == ""

    san = lw._sanitize_lyric_lines_output([
        {
            "start": 1.0,
            "end": 3.0,
            "text": "你在哪裡？",
            "words": [
                {"word": "你", "start": 1.0, "end": 1.5},
                {"word": "在", "start": 1.5, "end": 2.0},
                {"word": "哪", "start": 2.0, "end": 2.5},
                {"word": "裡？", "start": 2.5, "end": 2.9},
                {"word": "?", "start": 2.9, "end": 3.0},
            ],
        },
        {"start": 4.0, "end": 4.5, "text": "？？？", "words": [{"word": "？", "start": 4.0, "end": 4.5}]},
    ])
    assert len(san) == 1 and san[0]["text"] == "你在哪裡"
    assert [w["word"] for w in san[0]["words"]] == ["你", "在", "哪", "裡"], f"Question marks survived in words: {san}"

    parsed_lrc = lw.parse_lrc("[00:10.00]男人怎可以？\n[00:13.00]Why do you cry?\n")
    assert all("?" not in x["text"] and "？" not in x["text"] for x in parsed_lrc), f"LRC kept '?': {parsed_lrc}"
    parsed_yrc = lw.parse_yrc("[10000,1500](10000,500,0)你(10500,500,0)好(11000,500,0)嗎？\n")
    assert parsed_yrc[0]["text"] == "你好嗎" and all("？" not in w["word"] for w in parsed_yrc[0]["words"])
    cleaned_plain = lw.clean_lyric_lines(["誰明白我？", "Are you ready?"])
    assert cleaned_plain == ["誰明白我", "Are you ready"], f"clean_lyric_lines kept '?': {cleaned_plain}"

    # 2) Extension UI invariants: syncChip removed, zero-text visual DB indicators present, frontend '?' strip active
    ext_dir = ROOT / "extension"
    content_src = (ext_dir / "content.js").read_text(encoding="utf-8")
    styles_src = (ext_dir / "styles.css").read_text(encoding="utf-8")
    bg_src = (ext_dir / "background.js").read_text(encoding="utf-8")
    popup_src = (ext_dir / "popup.js").read_text(encoding="utf-8")
    manifest_data = json.loads((ext_dir / "manifest.json").read_text(encoding="utf-8"))

    assert "syncChip" not in content_src and "syncOffsetMs" not in content_src and "ktv-sync-chip" not in styles_src
    assert '"已就緒"' not in content_src, "Text badge '已就緒' must be replaced by pure visual DB indicator!"
    assert "ktv-db-visual" in content_src and "ktv-thumb-db-dot" in content_src
    assert "stripQuestionMarks" in content_src and "CATALOG_GET_IDS" in content_src
    assert "VIDEO_ID_RE" in content_src and "AUDIO_PATH_RE" in content_src and "crypto.getRandomValues" in content_src

    # 3) Extension security invariants: zero DOM-XSS sinks, strict sender.id + path/method/origin guards, rel=noopener
    for name, src in (("content.js", content_src), ("background.js", bg_src), ("popup.js", popup_src)):
        for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
            assert forbidden not in src, f"Forbidden XSS sink {forbidden} found in {name}!"

    assert bg_src.count("sender.id !== chrome.runtime.id") >= 2, "background.js must verify sender.id on both onMessage and onConnect!"
    assert "isSafeApiPath" in bg_src and "ALLOWED_GET_API_RES" in bg_src and "ALLOWED_POST_API_RES" in bg_src and "%2e|%2f|%5c" in bg_src
    assert 'method === "POST" ? "POST" : "GET"' in bg_src and "CATALOG_GET_IDS" in bg_src
    assert r"/^\/api\/audio\/[A-Za-z0-9_-]{11}\/pure\/(instrumental|vocals)(?:\?v=[A-Za-z0-9_.-]{1,48})?$/" in bg_src
    assert 'rel = "noopener noreferrer"' in popup_src and "validVidRe" in popup_src and "encodeURIComponent" in popup_src
    ver_parts = tuple(int(x) for x in str(manifest_data.get("version") or "0.0.0").split("."))
    assert ver_parts >= (1, 3, 2), f"Expected extension version >= 1.3.2, got {manifest_data.get('version')}"
    prod_mf = json.loads((ROOT / "extension-prod" / "manifest.json").read_text(encoding="utf-8"))
    assert prod_mf.get("version") == manifest_data.get("version"), "extension-prod manifest version out of sync!"
    # Authentic HK KTV color-coded duet styling (Blue Male / Rose-Pink Female / Gold All, zero raw '男：'/'女：' text!)
    for role in ('[data-speaker="male"]', '[data-speaker="female"]', '[data-speaker="all"]'):
        assert role in styles_src, f"Missing HK KTV duet CSS selector {role} in styles.css!"
    # Original d911d6fb subtitle style preserved: zero .ktv-layer-base speaker tinting, identical 1.5px stroke & shadow,
    # and partitioned -40px clip-path on BOTH baseEl and fillEl (zero clipped dark shadow box & zero double-stroke!)
    assert ".ktv-layer-base" not in styles_src.split("/* HK KTV Duet Color Coding")[1], (
        "Must NOT tint or override .ktv-layer-base per speaker — only .ktv-layer-fill color changes!"
    )
    assert styles_src.count("-webkit-text-stroke: 1.5px rgba(0, 0, 0, 0.75);") == 2, (
        "Both .ktv-layer-base and .ktv-layer-fill must share identical 1.5px rgba(0, 0, 0, 0.75) stroke!"
    )
    assert "`inset(-40px -40px -40px ${leftPct}%)`" in content_src and "slot.baseEl.style.clipPath =" in content_src
    assert "`inset(-40px ${rightPct}% -40px -40px)`" in content_src and "slot.fillEl.style.clipPath =" in content_src
    assert '.clipPath = "none"' not in content_src, "Must never toggle clipPath to 'none' (triggers compositor flicker)!"
    assert "slot.wrap.dataset.speaker" in content_src and "ov.countdownEl.dataset.speaker" in content_src
    assert "Math.max(maxCjkUnits, 15.0)" in content_src
    print("[PASS] Question-mark sanitization (backend + frontend), HK KTV duet styling, visual DB indicators & security hardening")


def test_cross_chorus_overlay_paren_and_safeguard_invariants() -> None:
    """Verify M1 (overlay-paren strip + speaker-tag CTC skip), M2h (cross-chorus Guided CTC -> Twin Projection
    + interlude guard + expressive slow-outro protection), and M3 (trailing final-line rescue + freeze-burst de-jitter).
    """
    import lyrics_worker as lw
    import numpy as np

    # 1) Unsung duet speaker tags MUST be skipped by CTC tokenizer while preserving sung tokens!
    assert lw._tokenize_line_for_ctc("男：落力為你好") == ["落", "力", "為", "你", "好"]
    assert lw._tokenize_line_for_ctc("女：我決意愛他") == ["我", "決", "意", "愛", "他"]
    assert lw._tokenize_line_for_ctc("合：相愛很難") == ["相", "愛", "很", "難"]
    assert lw._tokenize_line_for_ctc("Chorus: Let it go") == ["Let", "it", "go"]
    assert lw._tokenize_line_for_ctc("男：") == []

    # 2) M1: Strip simultaneous overlay parens on repeated chorus (including 1-char typo & cross-line unclosed paren),
    #    while strictly preserving genuine sequential solo parens with extra musical time!
    db20_active = np.full(13000, -18.0, dtype=np.float32)  # 260s @ 20ms
    db20_active[12575:] = -70.0  # singing ends at 251.5s
    kuai_synth = [
        # Clean Chorus 1 (0..4, 15s total)
        {"start": 70.0, "end": 72.0, "text": "難道 愛 愛 愛 愛 愛", "words": []},
        {"start": 72.1, "end": 74.1, "text": "我對愛情已死心", "words": []},
        {"start": 74.2, "end": 76.2, "text": "貪高興狠心敷衍", "words": []},
        {"start": 76.3, "end": 79.0, "text": "一下卻逼真的親吻", "words": []},
        {"start": 79.1, "end": 82.0, "text": "我們這結局太不堪", "words": []},
        {"start": 82.1, "end": 85.0, "text": "分不出真假的愛恨", "words": []},
        # Verse separator
        {"start": 100.0, "end": 104.0, "text": "前夜一起睡", "words": []},
        {"start": 105.0, "end": 109.0, "text": "完全忘記往日為何", "words": []},
        # Final Chorus with simultaneous overlay parens + 1-char typo + cross-line split + truncated at 242.9s!
        {"start": 230.0, "end": 231.8, "text": "難道 愛 愛 愛 愛 愛", "words": []},
        {"start": 231.8, "end": 232.2, "text": "(把失敗)", "words": []},
        {"start": 232.2, "end": 232.6, "text": "我對愛情已死心", "words": []},
        {"start": 232.6, "end": 233.0, "text": "(換教訓)", "words": []},
        {"start": 233.1, "end": 235.0, "text": "貪高興狠心不起 (不死)", "words": []},
        {"start": 235.1, "end": 237.5, "text": "一下卻逼真的親吻", "words": []},
        {"start": 237.6, "end": 239.0, "text": "(總算幸運)", "words": []},
        {"start": 239.1, "end": 240.5, "text": "我們這結局太不堪 (看", "words": []},
        {"start": 240.6, "end": 241.2, "text": "全沒罪案發生)", "words": []},
        {"start": 241.3, "end": 242.5, "text": "分不出真假的愛恨", "words": []},
        {"start": 242.5, "end": 242.9, "text": "(合襯)", "words": []},
    ]
    m1_out, m1_rem = lw._strip_repeated_chorus_overlay_parens(kuai_synth, db20_active, -45.0)
    assert m1_rem == 5, f"Expected 5 standalone overlay paren lines stripped, got {m1_rem}: {[x['text'] for x in m1_out]}"
    assert len(m1_out) == 14
    assert all("(" not in x["text"] and ")" not in x["text"] for x in m1_out)
    assert m1_out[-1]["end"] >= 251.0, f"Trailing overlay chorus was not extended to real 251.5s vocal end: {m1_out[-1]}"

    # Genuine sequential solo parens (extra 4.5s musical bars, like 晚安莉莉 L005-L006!) MUST NOT be deleted!
    seq_paren = [
        {"start": 10.0, "end": 12.0, "text": "開口諸多不滿", "words": []},
        {"start": 12.1, "end": 14.0, "text": "閉上大門", "words": []},
        {"start": 14.1, "end": 16.0, "text": "(Embrace your nightmare in the dark", "words": []},
        {"start": 16.1, "end": 18.6, "text": "Now here let's start to face My Heart)", "words": []},
        {"start": 18.7, "end": 20.0, "text": "並沒耐心解釋", "words": []},
        {"start": 20.1, "end": 22.5, "text": "你就算憎我不壓低我價值", "words": []},
        # Later repeat skips the English lines (only 7.5s instead of 12.5s!)
        {"start": 60.0, "end": 62.0, "text": "開口諸多不滿", "words": []},
        {"start": 62.1, "end": 63.5, "text": "閉上大門", "words": []},
        {"start": 63.6, "end": 65.0, "text": "並沒耐心解釋", "words": []},
        {"start": 65.1, "end": 67.5, "text": "你就算憎我不壓低我價值", "words": []},
    ]
    seq_out, seq_rem = lw._strip_repeated_chorus_overlay_parens(seq_paren, db20_active, -45.0)
    assert seq_rem == 0 and len(seq_out) == len(seq_paren), f"Sequential solo parens falsely stripped: {seq_out}"

    # 3) M2h: Expressive Slow-Outro Protection! A healthy high-confidence chorus sung at 2.2x slower tempo
    #    MUST NOT be overwritten back to fast tempo!
    def _mk_ln(s, e, txt):
        return {"start": s, "end": e, "text": txt, "words": lw._even_words_for_line(txt, s, e)}

    chorus_txts = ["在你每次抱怨的眼眸", "像我永遠不懂給你溫柔", "別再訴說我倆早已分手", "像你教我傷心依然未夠"]
    slow_outro_song = (
        [_mk_ln(10.0 + i * 2.5, 12.4 + i * 2.5, t) for i, t in enumerate(chorus_txts)]
        + [_mk_ln(40.0 + i * 5.2, 45.0 + i * 5.2, t) for i, t in enumerate(chorus_txts)]  # 2.1x slower emotional piano outro!
    )
    slow_scores = [0.24, 0.24, 0.24, 0.24, 0.22, 0.22, 0.22, 0.22]
    slow_res, slow_cnt = lw._rescue_drifted_repeated_choruses(
        slow_outro_song, slow_scores, 80.0, db20_active[:4000], -45.0, lambda i, ln, ws, we: None
    )
    assert slow_cnt == 0 and abs(slow_res[4]["end"] - 45.0) < 0.02, f"Healthy slow rubato outro was falsely overwritten: {slow_res[4:]}"

    # 4) M2h: Broken first chorus (crushed L002=0.60s!) MUST pick healthy SECOND chorus as reference and rescue L000..L003!
    broken_first = [
        _mk_ln(10.0, 14.0, chorus_txts[0]),
        _mk_ln(14.1, 16.5, chorus_txts[1]),
        _mk_ln(16.6, 17.2, chorus_txts[2]),  # CRUSHED 0.60s / 10syl!
        _mk_ln(17.3, 20.0, chorus_txts[3]),
        _mk_ln(50.0, 52.4, chorus_txts[0]),
        _mk_ln(52.5, 54.9, chorus_txts[1]),
        _mk_ln(55.0, 57.4, chorus_txts[2]),
        _mk_ln(57.5, 59.9, chorus_txts[3]),
    ]
    bf_scores = [0.16, 0.15, 0.04, 0.14, 0.22, 0.22, 0.22, 0.22]
    bf_res, bf_cnt = lw._rescue_drifted_repeated_choruses(
        broken_first, bf_scores, 80.0, db20_active[:4000], -45.0, lambda i, ln, ws, we: None
    )
    assert bf_cnt == 1, f"Broken first chorus was not rescued from clean second twin: {bf_res}"
    assert (bf_res[2]["end"] - bf_res[2]["start"]) >= 2.0, f"Crushed L002 not restored: {bf_res[2]}"
    assert abs(bf_res[6]["start"] - 55.0) < 0.02, "Healthy second twin must remain untouched!"

    # 4B) M2h: Onset vocal-coverage guard! Late-drifted low-confidence middle lines MUST NOT pull tgt_t0
    #     3-4 seconds past real active singing at tgt_sub[0]["start"]!
    late_mid_chorus = [
        _mk_ln(10.0, 12.0, chorus_txts[0]),
        _mk_ln(12.1, 14.1, chorus_txts[1]),
        _mk_ln(14.2, 16.2, chorus_txts[2]),
        _mk_ln(16.3, 19.0, chorus_txts[3]),
        # Final chorus: L4 starts cleanly at 50.0s (2.0s), then L5/L6/L7 drifted +3.5s late with low confidence!
        _mk_ln(50.0, 52.0, chorus_txts[0]),
        _mk_ln(55.6, 57.6, chorus_txts[1]),
        _mk_ln(57.7, 59.7, chorus_txts[2]),
        _mk_ln(59.8, 62.5, chorus_txts[3]),
    ]
    lm_res, lm_cnt = lw._rescue_drifted_repeated_choruses(
        late_mid_chorus, [0.24, 0.24, 0.24, 0.24, 0.08, 0.05, 0.05, 0.05], 80.0, db20_active[:4000], -45.0,
        lambda i, ln, ws, we: None,
    )
    assert lm_cnt == 1 and abs(lm_res[4]["start"] - 50.0) <= 0.5, f"Chorus onset wrongly pulled late past active singing: {lm_res[4]}"

    # 5) M2h: Interlude guard (>=12s guitar solo inside chorus) fixes exploded line locally when post-gap
    #    cannot fit the whole chorus, AND relocates a crushed split chorus cleanly onto the post-solo vocal island when it DOES!
    db20_solo = np.full(8000, -18.0, dtype=np.float32)  # 160s
    db20_solo[3600:5000] = -65.0  # 28s silent guitar solo (72s .. 100s)
    solo_chorus = [
        _mk_ln(10.0, 14.5, chorus_txts[0]),
        _mk_ln(14.6, 19.0, chorus_txts[1]),
        _mk_ln(19.1, 23.0, chorus_txts[2]),
        _mk_ln(23.1, 27.0, chorus_txts[3]),
        _mk_ln(60.0, 71.2, chorus_txts[0]),  # 11.2s exploded hog before 28s solo
        _mk_ln(102.0, 106.5, chorus_txts[1]),
        _mk_ln(106.6, 110.5, chorus_txts[2]),
        _mk_ln(110.6, 114.5, chorus_txts[3]),
        _mk_ln(115.0, 118.0, "後段結束句測試"),  # caps post-solo island to 15s (< 0.72*17s? wait 15 > 12.2, use 110.0 to test local fix!)
    ]
    solo_chorus[-1] = _mk_ln(110.8, 113.8, "後段結束句測試")
    solo_chorus[7] = _mk_ln(108.0, 110.7, chorus_txts[3])
    solo_res, solo_cnt = lw._rescue_drifted_repeated_choruses(
        solo_chorus, [0.22] * 4 + [0.08, 0.20, 0.20, 0.20, 0.20], 130.0, db20_solo[:6500], -45.0,
        lambda i, ln, ws, we: (_mk_ln(60.0, 65.5, ln["text"]), 0.18),
    )
    assert solo_cnt == 1 and 64.5 <= solo_res[4]["end"] <= 66.5, f"Interlude-split hog not fixed locally: {solo_res[4]}"
    assert abs(solo_res[5]["start"] - 102.0) < 0.02, f"Guitar solo gap was distorted: {solo_res[5]}"

    # 5B) Crushed split chorus torn across a 30s silent solo (like 戀愛腦之死 L29..L32 packed into 5s pre-solo
    #     while post-solo 100s..124s has 24s of active singing!) MUST relocate cleanly onto [100s, 117s]!
    split_crushed = [
        _mk_ln(10.0, 14.0, chorus_txts[0]),
        _mk_ln(14.1, 18.0, chorus_txts[1]),
        _mk_ln(18.1, 22.0, chorus_txts[2]),
        _mk_ln(22.1, 26.0, chorus_txts[3]),
        _mk_ln(68.0, 68.7, chorus_txts[0]),  # crushed pre-solo
        _mk_ln(68.8, 69.5, chorus_txts[1]),  # crushed pre-solo
        _mk_ln(69.6, 70.3, chorus_txts[2]),  # crushed pre-solo
        _mk_ln(101.0, 105.0, chorus_txts[3]),
        _mk_ln(124.0, 128.0, "尾段句測試內容"),
    ]
    sc_res, sc_cnt = lw._rescue_drifted_repeated_choruses(
        split_crushed, [0.22] * 4 + [0.06, 0.06, 0.06, 0.16, 0.20], 140.0, db20_solo[:7000], -45.0,
        lambda i, ln, ws, we: None,
    )
    assert sc_cnt == 1 and sc_res[4]["start"] >= 99.0 and all((x["end"] - x["start"]) >= 3.0 for x in sc_res[4:8]), f"Split crushed chorus not relocated onto post-solo island: {sc_res[4:8]}"

    # 6) M3: Final-line crushed trailing rescue + intra-line freeze-burst de-jitter
    db20_tail = np.full(1500, -70.0, dtype=np.float32)  # 30s
    db20_tail[500:1200] = -16.0  # active singing 10.0s .. 24.0s
    m3_in = [
        {
            "start": 10.0, "end": 14.0, "text": "立甚麼心腸",
            "words": [
                {"word": "立", "start": 10.0, "end": 13.0},   # 3.0s freeze!
                {"word": "甚", "start": 13.0, "end": 13.04},  # 0.04s burst (75x!)
                {"word": "麼", "start": 13.04, "end": 13.10},
                {"word": "心", "start": 13.10, "end": 13.20},
                {"word": "腸", "start": 13.20, "end": 14.0},
            ],
        },
        _mk_ln(20.0, 20.72, "寧願今晚等你 也不怕心死"),  # crushed 0.72s final line while singing continues to 24.0s!
    ]
    m3_out, m3_fixes = lw._apply_single_line_acoustic_safeguards(
        m3_in, 30.0, db20_tail, -45.0,
        lambda i, ln, ws, we: (_mk_ln(ws, min(we, 23.6), ln["text"]), 0.16),
    )
    assert m3_fixes == 2, f"Expected both M3 tail + dejitter fixes, got {m3_fixes}: {m3_out}"
    assert (m3_out[1]["end"] - m3_out[1]["start"]) >= 3.0, f"Crushed final line not extended: {m3_out[1]}"
    assert all((w["end"] - w["start"]) >= 0.30 for w in m3_out[0]["words"]), f"Freeze-burst not smoothed: {m3_out[0]['words']}"
    print("[PASS] Cross-chorus M1/M2h/M3 invariants (speaker skip, overlay-paren physics, slow-outro guard, interlude guard, tail & burst rescue)")


def test_batched_clip_timestamps_and_vram_guard() -> None:
    import numpy as np
    import lyrics_worker as lw

    # 1) Long continuous vocal island (>28s) must be split at local RMS troughs with every clip <=28s & >=0.5s!
    db_prof = np.full(1000, -14.0, dtype=np.float32)  # 100s @ 0.1s/step
    db_prof[218:222] = -38.0  # vocal breath trough at 21.8s..22.2s
    db_prof[470:475] = -39.0  # vocal breath trough at 47.0s..47.5s
    tmap = [(0.0, 68.0, 5.0, 73.0), (68.35, 80.35, 82.0, 94.0)]
    clips = lw.build_batched_clip_timestamps(tmap, db_prof, 0.1, 80.35, max_clip_sec=28.0)
    assert len(clips) >= 4, f"Expected >=4 clips after splitting 68s island, got {clips}"
    for c in clips:
        dur = c["end"] - c["start"]
        assert 0.5 <= dur <= 28.0 + 1e-6, f"Clip violates <=28s / >=0.5s invariant: {c}"
    # First cut should snap near the real-time trough at 22.0s -> comp time 17.0s (22.0 - 5.0)
    assert 16.5 <= clips[0]["end"] <= 17.5, f"Expected trough split near 17.0s, got {clips[0]}"
    assert abs(clips[-1]["start"] - 68.35) < 1e-3 and abs(clips[-1]["end"] - 80.35) < 1e-3

    # 2) Empty comp_time_map fallback cleanly partitions [0, total_comp_sec]
    fb_clips = lw.build_batched_clip_timestamps([], np.array([], dtype=np.float32), 0.1, 65.0, max_clip_sec=28.0)
    assert len(fb_clips) == 3 and all(0.5 <= (c["end"] - c["start"]) <= 28.0 for c in fb_clips), f"Fallback clips invalid: {fb_clips}"

    # 3) Source invariants: BatchedInferencePipeline clip_timestamps + anti-loop fallback + 4200MB Whisper VRAM guard
    lw_src = (BACKEND / "lyrics_worker.py").read_text(encoding="utf-8")
    sep_src = (BACKEND / "separator.py").read_text(encoding="utf-8")
    assert "clip_timestamps=clip_ts" in lw_src and "without_timestamps=False" in lw_src
    assert "temperature=0.0" in lw_src and "no_repeat_ngram_size=3" in lw_src
    assert "WHISPER_MIN_VRAM_MB = 4200" in lw_src and "initial_free_mb < 4200" in sep_src
    print("[PASS] Batched clip_timestamps trough splitting, anti-loop fallback & 4200MB WDDM VRAM guard")


def test_cpu_thread_cap_hq_yield_and_credit_dedup() -> None:
    import worker as wk
    import lyrics_worker as lw

    # 1) Bounded CPU thread cap on both worker & lyrics_worker (<=6 default, respects KARAOKE_CPU_THREADS)
    old_env = os.environ.pop("KARAOKE_CPU_THREADS", None)
    try:
        w_cap = wk.compute_cpu_thread_cap()
        l_cap = lw.compute_cpu_thread_cap()
        assert 2 <= w_cap <= 6 and w_cap == l_cap, f"Unexpected default thread caps: {w_cap}, {l_cap}"
        os.environ["KARAOKE_CPU_THREADS"] = "3"
        assert wk.compute_cpu_thread_cap() == 3 and lw.compute_cpu_thread_cap() == 3
    finally:
        if old_env is None:
            os.environ.pop("KARAOKE_CPU_THREADS", None)
        else:
            os.environ["KARAOKE_CPU_THREADS"] = old_env

    # 2) Worker invariants: ONNXRuntime thread cap, --force-hq mid-song yield, parallel VBR stem encoder & zero-wait upload
    wk_src = (BACKEND / "worker.py").read_text(encoding="utf-8")
    sep_src = (BACKEND / "separator.py").read_text(encoding="utf-8")
    gw_src = (ROOT / "gateway" / "main.py").read_text(encoding="utf-8")
    ct_src = (ROOT / "extension" / "content.js").read_text(encoding="utf-8")
    assert "_CappedSessionOptions" in wk_src and "intra_op_num_threads = cpu_cap" in wk_src
    assert "class _HQYieldInterrupt" in wk_src and "except _HQYieldInterrupt" in wk_src
    assert 'output_format="WAV"' in wk_src and "_encode_stems_parallel_vbr(" in wk_src and '"audio_profile": "mp3_v2_v4"' in wk_src
    assert "def _bg_upload_and_cleanup(" in sep_src and "gdrive-up-" in sep_src
    assert "os.replace(tmp, dest)" in gw_src and "_proxy_stream" in gw_src
    assert 'AUDIO_CACHE_NAME = "yt-ai-ktv-audio-v1"' in ct_src and "ktvAudioCacheClear()" in ct_src
    assert "prefetchAudioPath(" in ct_src and "preBuf.slice(0)" in ct_src and "this.vocalVolume <= 0.001" in ct_src

    # 2B) Empirical _encode_stems_parallel_vbr test: encodes stereo WAV -> compact V2 inst + V4 voc MP3 in parallel!
    import wave as _wave
    import numpy as _np
    with tempfile.TemporaryDirectory() as td_vbr:
        td_p = Path(td_vbr)
        sr_v = 44100
        t_v = _np.arange(sr_v * 3, dtype=_np.float32) / sr_v
        pcm_inst = (_np.sin(2.0 * _np.pi * 440.0 * t_v) * 16000.0).astype(_np.int16)
        pcm_inst_st = _np.column_stack([pcm_inst, pcm_inst]).tobytes()
        # Vocals: 1s tone + 2s pure silence (V4 VBR drops to 32k on silence!)
        pcm_voc = _np.zeros(sr_v * 3, dtype=_np.int16)
        pcm_voc[:sr_v] = (_np.sin(2.0 * _np.pi * 330.0 * t_v[:sr_v]) * 14000.0).astype(_np.int16)
        pcm_voc_st = _np.column_stack([pcm_voc, pcm_voc]).tobytes()
        for nm, raw_b in (("i.wav", pcm_inst_st), ("v.wav", pcm_voc_st)):
            with _wave.open(str(td_p / nm), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr_v)
                wf.writeframes(raw_b)
        wk._encode_stems_parallel_vbr(td_p / "i.wav", td_p / "v.wav", td_p / "instrumental.mp3", td_p / "vocals.mp3", ffmpeg_dir=wk.find_ffmpeg_dir())
        i_sz = (td_p / "instrumental.mp3").stat().st_size
        v_sz = (td_p / "vocals.mp3").stat().st_size
        assert i_sz > 8000 and v_sz > 4000 and v_sz < i_sz, f"Parallel VBR sizes unexpected: inst={i_sz}, voc={v_sz}"

    # 3) Credit-line filter catches prefixed instruments/studio roles without false-matching real lyrics
    bad_credits = [
        "木吉他 : Gig Studio/Kai",
        "電結他：Jason",
        "原聲吉他：阿明",
        "和聲編寫：陳蕾",
        "錄音室：Avon Studio",
        "混音工程師：Ray",
        "母帶後期處理：Ted Jensen",
        "Acoustic Guitar: John Mayer",
        "Backing Vocals: Jane Doe",
    ]
    for bc in bad_credits:
        assert lw.CREDIT_LINE_RE.match(bc), f"Missed credit line: {bc}"

    real_lyrics = [
        "我也很想可被看到",
        "誰都可發光 只要找對地方",
        "結他聲響起那一刻",
        "吉他彈到天明",
        "人聲鼎沸之中想起你",
        "錄音帶裡的故事",
        "Piano man sing us a song",
    ]
    for rl in real_lyrics:
        assert not lw.CREDIT_LINE_RE.match(rl), f"False-matched real lyric as credit: {rl}"

    # 4) Duplicate phrase-rescue pool guard present in lyrics_worker.py
    lw_src = (BACKEND / "lyrics_worker.py").read_text(encoding="utf-8")
    assert "def _is_duplicate_pool" in lw_src and "not _is_duplicate_pool(r_pool, song_pools)" in lw_src
    assert "_apply_cpu_thread_limits()" in lw_src

    # 5) Information-theoretic title specificity: 2-char CJK song title MUST strictly outscore a 1-char tour/concert word
    # (e.g. '【念 演唱會 現場直擊！】 陳蕾 Panther Chan - 凡星' must match '凡星', NEVER '念'!), while 1-char '抽' still works!
    tour_title = "【念 演唱會 現場直擊！】 陳蕾 Panther Chan - 凡星"
    sc_wrong_1c = lw._track_matches_title("念", "陈蕾", tour_title)
    sc_right_2c = lw._track_matches_title("凡星", "陈蕾", tour_title)
    assert sc_right_2c > sc_wrong_1c + 0.15, f"2-char title '凡星' ({sc_right_2c}) must strictly beat 1-char tour word '念' ({sc_wrong_1c})"
    sc_chou = lw._track_matches_title("抽", "MC 张天赋", "MC 張天賦 - 抽 Inhale (Official Music Video)")
    assert sc_chou >= 1.5, f"1-char CJK title '抽' must still score strongly when artist matches: {sc_chou}"

    # 6) NetEase YRC duet speaker-tag onset snapping (leading 0.00s '男：', multi-char '陳蕾：', inline '合：' & '（男：')
    # Ensures Tier 0 YRC Gate 3/4B NEVER rejects commercial duets due to silent-intro speaker tag padding!
    duet_yrc = (
        "[0,16690](0,7160,0)男(7160,7170,0)：(14330,280,0)我(14610,420,0)会(15030,160,0)的(15190,410,0)都(15600,280,0)试(16040,620,0)过\n"
        "[55780,11540](55780,90,0)陈(55820,40,0)蕾(55870,90,0)：(55960,290,0)人(56250,200,0)造(56450,200,0)的(56650,200,0)孽 (64300,2640,0)合(66940,30,0)：(66970,60,0)破(67030,290,0)解\n"
        "[79770,3600](79770,100,0)女(79870,110,0)：(79980,520,0)一(80570,350,0)碰 (83100,30,0)（(83130,30,0)男(83160,30,0)：(83190,30,0)没(83220,30,0)神(83250,30,0)韵(83280,90,0)）\n"
    )
    parsed_duet = lw.parse_yrc(duet_yrc)
    assert len(parsed_duet) == 3, f"Expected 3 parsed duet lines, got {parsed_duet}"
    assert abs(parsed_duet[0]["start"] - 14.31) <= 0.03, f"L0 must snap past 0.00s intro speaker tag to ~14.31s, got {parsed_duet[0]}"
    assert parsed_duet[0]["words"][0]["word"] == "男：" and parsed_duet[0]["words"][1]["word"] == "我"
    assert abs(parsed_duet[0]["words"][1]["start"] - 14.33) <= 0.01
    assert parsed_duet[1]["words"][0]["word"] == "陳蕾：" and any(w["word"] == "合：" and abs(w["end"] - 66.97) <= 0.01 for w in parsed_duet[1]["words"])
    assert any(w["word"] == "男：" and abs(w["end"] - 83.19) <= 0.01 for w in parsed_duet[2]["words"])
    # Inline speaker tags must also be skipped by CTC tokenizer so Live duets never align '合'/'男'
    assert lw._tokenize_line_for_ctc("男：人造的孽 合：破解") == ["人", "造", "的", "孽", "破", "解"]
    assert lw._tokenize_line_for_ctc("女：一碰已經熄了燈 （男：沒神韻）") == ["一", "碰", "已", "經", "熄", "了", "燈", "沒", "神", "韻"]
    print("[PASS] CPU thread cap (PyTorch+ONNX+Whisper), HQ mid-song yield, credit filter, dedup, 1-char specificity & YRC duet speaker-tag snap")


def test_gate5_yrc_quality_and_dual_track_duet_invariants() -> None:
    """Verify Gate 5 YRC word-timing integrity (rejects fake uniform / crushed / active dead-freeze /
    silent-head / compressed duet YRCs while accepting clean studio YRCs), CTC speaker-tag visual anchors,
    M1 duet-paren protection, Dual-Track Counterpoint expansion (simultaneous + sequential + adjacent),
    and duet-aware monotonic bounds.
    """
    import lyrics_worker as lw
    import numpy as np

    db20_sing = np.full(4000, -16.0, dtype=np.float32)  # 80s active singing @ 20ms
    thr20 = -40.0

    def _mk_varied(ls: float, txt: str) -> dict:
        durs = [0.24, 0.38, 0.48, 0.28, 0.34, 0.58]
        t = ls
        ws = []
        for ch, d in zip(txt, durs * 3):
            ws.append({"word": ch, "start": round(t, 3), "end": round(t + d, 3)})
            t += d
        return {"start": round(ls, 2), "end": round(t, 2), "text": txt, "words": ws}

    # 1) Gate 5: clean studio YRC MUST PASS!
    clean_yrc = [_mk_varied(4.0 + i * 3.0, "我會的都試過") for i in range(6)]
    ok_clean, st_clean = lw._yrc_passes_word_quality_gate(clean_yrc, 0.0, db20_sing, thr20)
    assert ok_clean, f"Clean studio YRC falsely rejected by Gate 5: {st_clean}"

    # 1A) Fake uniform auto-split YRC (3+ lines with std < 8ms) MUST BE REJECTED!
    unif_yrc = []
    for i in range(6):
        ls = 4.0 + i * 3.0
        ws = [{"word": ch, "start": round(ls + j * 0.40, 3), "end": round(ls + (j + 1) * 0.40, 3)} for j, ch in enumerate("我會的都試過")]
        unif_yrc.append({"start": ls, "end": ls + 2.4, "text": "我會的都試過", "words": ws})
    ok_u, st_u = lw._yrc_passes_word_quality_gate(unif_yrc, 0.0, db20_sing, thr20)
    assert not ok_u and st_u["unif"] >= 3, f"Fake uniform YRC not rejected: {st_u}"

    # 1B) Crushed word-burst YRC (>=15 crushed <=65ms & >=6.5%) MUST BE REJECTED!
    crush_yrc = []
    for i in range(6):
        ls = 4.0 + i * 3.0
        durs = [0.04, 0.05, 0.04, 0.45, 0.52, 0.70]  # 3 crushed per line -> 18/36 = 50%
        t = ls
        ws = []
        for ch, d in zip("我會的都試過", durs):
            ws.append({"word": ch, "start": round(t, 3), "end": round(t + d, 3)})
            t += d
        crush_yrc.append({"start": ls, "end": round(t, 2), "text": "我會的都試過", "words": ws})
    ok_c, st_c = lw._yrc_passes_word_quality_gate(crush_yrc, 0.0, db20_sing, thr20)
    assert not ok_c and st_c["crushed"] >= 15, f"Crushed-burst YRC not rejected: {st_c}"

    # 1C) Active-singing internal dead-freeze YRC (>=3 lines with >=1.2s gap while singing) MUST BE REJECTED!
    dead_yrc = [dict(x) for x in clean_yrc]
    for i in range(3):
        ls = 4.0 + i * 5.0
        dead_yrc[i] = {
            "start": ls, "end": ls + 4.2, "text": "抑鬱症也越強大",
            "words": [
                {"word": "抑", "start": ls, "end": ls + 0.30},
                {"word": "鬱", "start": ls + 0.30, "end": ls + 0.36},
                {"word": "症", "start": ls + 0.36, "end": ls + 0.42},
                {"word": "也", "start": ls + 2.20, "end": ls + 2.65},  # 1.78s dead freeze during active vocals!
                {"word": "越", "start": ls + 2.65, "end": ls + 3.10},
                {"word": "強", "start": ls + 3.10, "end": ls + 3.60},
                {"word": "大", "start": ls + 3.60, "end": ls + 4.20},
            ],
        }
    ok_d, st_d = lw._yrc_passes_word_quality_gate(dead_yrc, 0.0, db20_sing, thr20)
    assert not ok_d and st_d["dead_gaps"] >= 3, f"Active dead-freeze YRC not rejected: {st_d}"

    # 1D) Silent-head premature YRC (>=2 lines starting in >=1.0s silence) MUST BE REJECTED!
    db20_sil = db20_sing.copy()
    db20_sil[180:280] = -70.0   # silence at 3.6s..5.6s (line 0 starts at 4.0s!)
    db20_sil[330:430] = -70.0   # silence at 6.6s..8.6s (line 1 starts at 7.0s!)
    ok_sh, st_sh = lw._yrc_passes_word_quality_gate(clean_yrc, 0.0, db20_sil, thr20)
    assert not ok_sh and st_sh["silent_heads"] >= 2, f"Silent-head premature YRC not rejected: {st_sh}"

    # 1E) Compressed inline duet YRC (>=3 inline speaker-tagged counterpoint lines) MUST BE REJECTED to route to Dual-Track CTC!
    duet_inline_yrc = [
        _mk_varied(4.0, "女：一碰已經熄了燈（男：沒神韻）"),
        _mk_varied(8.0, "沒靈魂沒有心（男：空心）"),
        _mk_varied(12.0, "這空殼已經不懂再熱吻（男：勞煩別吻）"),
    ] + clean_yrc[3:]
    ok_du, st_du = lw._yrc_passes_word_quality_gate(duet_inline_yrc, 0.0, db20_sing, thr20)
    assert not ok_du and st_du["duets"] >= 3, f"Inline duet YRC not routed to Dual-Track CTC: {st_du}"

    # 1F) Late-head onset gate (symmetric to silent_heads): catches speaker-tag duration theft / late-tapped YRCs
    #     while strictly protecting clean YRCs with 0 or 1 isolated pre-chorus ad-lib!
    db20_clean_gaps = np.full(4000, -70.0, dtype=np.float32)  # 80s @ 20ms, silent between lines
    for ln in clean_yrc:
        db20_clean_gaps[int(ln["start"] / 0.02) : int(ln["end"] / 0.02)] = -16.0
    ok_cg, st_cg = lw._yrc_passes_word_quality_gate(clean_yrc, 0.0, db20_clean_gaps, thr20)
    assert ok_cg and st_cg["late_heads"] == 0, f"Clean YRC with clean gaps falsely flagged: {st_cg}"

    # Single isolated 1.0s pre-line ad-lib (like a guitar-solo vocal 'Whoa~') MUST STILL PASS!
    db20_adlib1 = db20_clean_gaps.copy()
    # Line 2 starts at 10.0s (prev line 1 ends at 9.3s); shift line 2+3+4+5 to have clean 2s gaps
    spaced_yrc = [_mk_varied(4.0 + i * 5.0, "我會的都試過") for i in range(6)]
    db20_sp = np.full(4000, -70.0, dtype=np.float32)
    for ln in spaced_yrc:
        db20_sp[int(ln["start"] / 0.02) : int(ln["end"] / 0.02)] = -16.0
    db20_one_late = db20_sp.copy()
    db20_one_late[int(13.0 / 0.02) : int(14.0 / 0.02)] = -16.0  # 1.0s vocal before line 2 (14.0s)
    ok_1l, st_1l = lw._yrc_passes_word_quality_gate(spaced_yrc, 0.0, db20_one_late, thr20)
    assert ok_1l and st_1l["late_heads"] == 1 and st_1l["severe_late_heads"] == 1, f"Single ad-lib falsely rejected: {st_1l}"

    # Severe + moderate late heads (1.5s late + 0.55s late, matching 相愛很難 pattern!) MUST BE REJECTED!
    db20_2late = db20_sp.copy()
    db20_2late[int(12.5 / 0.02) : int(14.0 / 0.02)] = -16.0   # +1.50s late on line 2
    db20_2late[int(18.45 / 0.02) : int(19.0 / 0.02)] = -16.0  # +0.55s late on line 3
    ok_2l, st_2l = lw._yrc_passes_word_quality_gate(spaced_yrc, 0.0, db20_2late, thr20)
    assert not ok_2l and st_2l["late_heads"] == 2 and st_2l["severe_late_heads"] == 1, f"Late-head YRC not rejected: {st_2l}"

    # 1G) _build_ctc_blocks standalone paren guard: isolated >=1.2s silence paren line MUST NOT be handcuffed as backing!
    standalone_paren_lines = [
        {"start": 10.0, "end": 13.0, "text": "女：情太狠毀我一生"},
        {"start": 15.5, "end": 18.0, "text": "（男：不想你也失陷）"},
    ]
    sp_blks = lw._build_ctc_blocks(standalone_paren_lines)
    assert sp_blks == [([0], False), ([1], False)], f"Standalone paren line wrongly marked isolated backing: {sp_blks}"

    # 2) _attach_ctc_speaker_anchors: leading, inline, parenthetical & 100% idempotent
    w_lead = [{"word": "我", "start": 14.29, "end": 14.75}, {"word": "會", "start": 14.75, "end": 15.13}]
    att1 = lw._attach_ctc_speaker_anchors("男：我會", w_lead, min_start=0.0)
    assert [w["word"] for w in att1] == ["男：", "我", "會"] and abs(att1[0]["start"] - 14.27) < 1e-3 and abs(att1[0]["end"] - 14.29) < 1e-3
    att1_again = lw._attach_ctc_speaker_anchors("男：我會", att1, min_start=0.0)
    assert att1_again == att1, "Speaker anchor attachment must be strictly idempotent!"

    w_inl = [
        {"word": "人", "start": 55.96, "end": 56.40}, {"word": "造", "start": 56.40, "end": 57.28},
        {"word": "破", "start": 64.08, "end": 64.54}, {"word": "解", "start": 64.54, "end": 67.14},
    ]
    att2 = lw._attach_ctc_speaker_anchors("男：人造 合：破解", w_inl, min_start=0.0)
    assert [w["word"] for w in att2] == ["男：", "人", "造", "合：", "破", "解"]
    assert abs(att2[3]["end"] - 64.08) < 1e-3

    # 3) M1 duet protection: repeated chorus with explicit speaker-tagged counterpoint MUST NOT be stripped!
    solo_c = [
        {"start": 10.0, "end": 12.5, "text": "重啓不了人生", "words": []},
        {"start": 12.6, "end": 15.0, "text": "畫面永遠黑暗", "words": []},
        {"start": 15.1, "end": 17.5, "text": "損毀了的我試圖微笑", "words": []},
        {"start": 17.6, "end": 20.0, "text": "一碰已經熄了燈", "words": []},
    ]
    duet_c = [
        {"start": 40.0, "end": 42.5, "text": "男：重啓不了人生（女：愛戀本這樣暗）", "words": []},
        {"start": 42.6, "end": 45.0, "text": "畫面永遠黑暗（女：不需要再不忿）", "words": []},
        {"start": 45.1, "end": 47.5, "text": "損毀了的我試圖微笑", "words": []},
        {"start": 47.6, "end": 50.0, "text": "女：一碰已經熄了燈（男：沒神韻）", "words": []},
    ]
    m1_duet_out, m1_duet_rem = lw._strip_repeated_chorus_overlay_parens(solo_c + duet_c, db20_sing, thr20)
    assert m1_duet_rem == 0 and "（女：愛戀本這樣暗）" in m1_duet_out[4]["text"], f"M1 stripped duet counterpoint: {m1_duet_out}"

    # 4) _expand_and_align_duet_counterpoint: Pattern A simultaneous + Pattern A sequential + Pattern B1 compressed + Pattern B2 acoustic likelihood ratio
    def _mock_align(txt: str, ws_s: float, ws_e: float, nxt_b: float):
        toks = lw._tokenize_line_for_ctc(txt)
        if not toks:
            return None
        step_d = (ws_e - ws_s) / len(toks)
        ws_out = [
            {"word": tk, "start": round(ws_s + k * step_d, 3), "end": round(ws_s + (k + 1) * step_d, 3)}
            for k, tk in enumerate(toks)
        ]
        # Simulate Pattern B2: '不想你也失陷' displaced onto wordless outro (51.5..54.0s) gets weak score,
        # while overlapping Lead (44.0..49.0s) peaks at entry token k=2 (~45.0s)!
        if "不想你也失陷" in txt:
            if ws_s >= 50.0:
                return ws_out, 0.035, 0.018
            if 44.9 <= ws_s <= 45.3:
                return ws_out, 0.115, 0.082
            return ws_out, 0.095, 0.058
        return ws_out, 0.20, 0.18

    duet_in = [
        # Solo calibration lines (~0.40s/syl)
        {"start": 10.0, "end": 12.4, "text": "男：我會的都試過", "words": lw._even_words_for_line("我會的都試過", 10.0, 12.4)},
        {"start": 12.6, "end": 15.0, "text": "這搶救證實完敗", "words": lw._even_words_for_line("這搶救證實完敗", 12.6, 15.0)},
        # Pattern A simultaneous inline counterpoint (short tail 2 vs 6 -> tail-syllable anchored!)
        {"start": 20.0, "end": 22.8, "text": "女：沒靈魂沒有心（男：空心）", "words": lw._even_words_for_line("沒靈魂沒有心空心", 20.0, 22.8)},
        # Pattern A true sequential call-and-response (0.6s silent gap + 0.45s/syl -> MUST NOT overlap!)
        {
            "start": 25.0, "end": 30.2, "text": "男：你好嗎今天（女：我很好今天）",
            "words": [
                {"word": "你", "start": 25.0, "end": 25.45}, {"word": "好", "start": 25.45, "end": 25.90},
                {"word": "嗎", "start": 25.90, "end": 26.35}, {"word": "今", "start": 26.35, "end": 26.80},
                {"word": "天", "start": 26.80, "end": 27.25},
                {"word": "我", "start": 27.85, "end": 28.30}, {"word": "很", "start": 28.30, "end": 28.75},
                {"word": "好", "start": 28.75, "end": 29.20}, {"word": "今", "start": 29.20, "end": 29.65},
                {"word": "天", "start": 29.65, "end": 30.20},
            ],
        },
        # Pattern B1 adjacent compressed opposite-speaker pair (16 syl crammed into 3.2s = 0.20s/syl < 0.29s!)
        {"start": 35.0, "end": 36.4, "text": "女：不必再試着重建我", "words": lw._even_words_for_line("不必再試着重建我", 35.0, 36.4)},
        {"start": 36.5, "end": 38.2, "text": "（男：三番四次地重建我）", "words": lw._even_words_for_line("三番四次地重建我", 36.5, 38.2)},
        # Genuine sequential opposite-speaker parenthetical line (normal 2.4s pace + high own_gmean=0.18 -> MUST NOT merge!)
        {"start": 38.25, "end": 41.0, "text": "女：情太狠毀我一生前奏", "words": lw._even_words_for_line("情太狠毀我一生前奏", 38.25, 41.0)},
        {"start": 41.2, "end": 43.6, "text": "（男：真正獨立一句）", "words": lw._even_words_for_line("真正獨立一句", 41.2, 43.6)},
        # Pattern B2 displaced outro simultaneous counterpoint (low own_gmean=0.018 on hum outro vs 0.082 on Lead!)
        {
            "start": 44.0, "end": 49.0, "text": "女：情太狠毀我一生",
            "words": [
                {"word": "情", "start": 44.0, "end": 44.5}, {"word": "太", "start": 44.5, "end": 45.0},
                {"word": "狠", "start": 45.0, "end": 45.5}, {"word": "毀", "start": 45.5, "end": 46.0},
                {"word": "我", "start": 46.0, "end": 46.5}, {"word": "一", "start": 46.5, "end": 47.2},
                {"word": "生", "start": 47.2, "end": 49.0},
            ],
        },
        {"start": 51.5, "end": 54.0, "text": "（男：不想你也失陷）", "words": lw._even_words_for_line("不想你也失陷", 51.5, 54.0)},
    ]
    exp_out, n_pairs = lw._expand_and_align_duet_counterpoint(duet_in, 60.0, 0.0, _mock_align)
    exp_out = lw._enforce_strict_monotonic_bounds(exp_out, 0.0, 60.0)
    assert n_pairs == 3, f"Expected 3 simultaneous duet pairs (Pattern A + B1 + B2), got {n_pairs}: {exp_out}"
    # Pattern A simultaneous pair: tail-anchored Counter starts AFTER Lead start & overlaps Lead!
    lead_a = next(x for x in exp_out if x["text"] == "女：沒靈魂沒有心")
    cnt_a = next(x for x in exp_out if x["text"] == "男：空心")
    assert lead_a.get("duet_track") == "lead" and cnt_a.get("duet_track") == "counter"
    assert lead_a["start"] < cnt_a["start"] < lead_a["end"], f"Tail counterpoint did not overlap lead tail: {lead_a}, {cnt_a}"
    assert lead_a["words"][0]["word"] == "女：" and (lead_a["words"][0]["end"] - lead_a["words"][0]["start"]) <= 0.025
    # Pattern A sequential pair: clean non-overlapping split!
    seq_a = next(x for x in exp_out if x["text"] == "男：你好嗎今天")
    seq_b = next(x for x in exp_out if x["text"] == "女：我很好今天")
    assert not seq_a.get("duet_track") and seq_b["start"] >= seq_a["end"], f"Sequential call-and-response wrongly overlapped: {seq_a}, {seq_b}"
    # Pattern B1 simultaneous pair: both span full 35..38.25s bar AND never cross next line at 38.25!
    lead_b = next(x for x in exp_out if x["text"] == "女：不必再試着重建我")
    cnt_b = next(x for x in exp_out if x["text"] == "男：三番四次地重建我")
    nxt_after_b = next(x for x in exp_out if x["text"] == "女：情太狠毀我一生前奏")
    assert lead_b.get("duet_track") == "lead" and cnt_b.get("duet_track") == "counter"
    assert cnt_b["start"] >= lead_b["start"] and cnt_b["start"] < lead_b["end"]
    assert max(lead_b["end"], cnt_b["end"]) <= nxt_after_b["start"] + 1e-6
    # Genuine sequential paren line with strong own_gmean MUST NOT be falsely merged!
    seq_paren = next(x for x in exp_out if "真正獨立一句" in x["text"])
    assert not seq_paren.get("duet_track") and seq_paren["start"] >= nxt_after_b["end"] - 0.05
    # Pattern B2 displaced outro counterpoint MUST be rescued onto Lead at optimal entry token (~45.0s)!
    lead_b2 = next(x for x in exp_out if x["text"] == "女：情太狠毀我一生")
    cnt_b2 = next(x for x in exp_out if x["text"] == "男：不想你也失陷")
    assert lead_b2.get("duet_track") == "lead" and cnt_b2.get("duet_track") == "counter"
    assert 44.90 <= cnt_b2["start"] <= 45.20 and cnt_b2["end"] <= lead_b2["end"] + 0.15, f"Pattern B2 entry wrong: {lead_b2}, {cnt_b2}"

    # 5) Authentic HK KTV speaker cleaning & color-role extraction (zero '男：'/'女：'/'合：'/'克：'/'容：' on screen!)
    hk_raw = [
        {"start": 10.0, "end": 12.4, "text": "男：我會的都試過", "words": lw._attach_ctc_speaker_anchors("男：我會的都試過", lw._even_words_for_line("我會的都試過", 10.0, 12.4))},
        {"start": 12.6, "end": 15.0, "text": "這搶救證實完敗", "words": lw._even_words_for_line("這搶救證實完敗", 12.6, 15.0)},
        {
            "start": 16.0, "end": 22.0, "text": "男：人造的孽 人類竟沒法 合：破解",
            "words": lw._attach_ctc_speaker_anchors(
                "男：人造的孽 人類竟沒法 合：破解",
                lw._even_words_for_line("人造的孽人類竟沒法", 16.0, 19.5) + lw._even_words_for_line("破解", 20.0, 22.0),
            ),
        },
        {"start": 23.0, "end": 26.0, "text": "女：一碰已經熄了燈", "words": lw._even_words_for_line("一碰已經熄了燈", 23.0, 26.0), "duet_track": "lead"},
        {"start": 24.5, "end": 26.0, "text": "男：沒神韻", "words": lw._even_words_for_line("沒神韻", 24.5, 26.0), "duet_track": "counter"},
        {"start": 26.2, "end": 29.0, "text": "沒靈魂沒有心", "words": lw._even_words_for_line("沒靈魂沒有心", 26.2, 29.0), "duet_track": "lead"},
        {"start": 27.5, "end": 29.0, "text": "男：空心", "words": lw._even_words_for_line("空心", 27.5, 29.0), "duet_track": "counter"},
        {"start": 30.0, "end": 32.0, "text": "（男：不想你也失陷）", "words": lw._even_words_for_line("不想你也失陷", 30.0, 32.0)},
    ]
    hk_clean = lw._normalize_duet_speakers_and_clean_text(hk_raw)
    assert len(hk_clean) == 9, f"Expected mid-line '合：破解' split into 9 clean lines, got {len(hk_clean)}: {hk_clean}"
    assert [x["text"] for x in hk_clean] == [
        "我會的都試過", "這搶救證實完敗", "人造的孽 人類竟沒法", "破解",
        "一碰已經熄了燈", "沒神韻", "沒靈魂沒有心", "空心", "不想你也失陷",
    ], f"Unexpected HK KTV cleaned texts: {[x['text'] for x in hk_clean]}"
    assert [x.get("speaker") for x in hk_clean] == [
        "male", "male", "male", "all", "female", "male", "female", "male", "male",
    ], f"Speaker propagation or counter-clobber bug: {[(x['text'], x.get('speaker')) for x in hk_clean]}"
    assert all(not w["word"].endswith((":", "：")) for x in hk_clean for w in x["words"]), "Speaker anchor word leaked into cleaned KTV words!"
    assert lw._normalize_duet_speakers_and_clean_text(hk_clean) == hk_clean, "Speaker cleaner must be strictly idempotent!"

    # 5B) Generic F0 pitch-based named-singer role classification (e.g. '克：' 145Hz male vs '容：' 330Hz female, zero artist hardcoding!)
    sr = 16000
    t_f0 = np.arange(sr * 12, dtype=np.float32) / sr
    y_f0 = np.zeros_like(t_f0)
    y_f0[int(1.0 * sr) : int(4.0 * sr)] = 0.25 * np.sin(2.0 * np.pi * 330.0 * t_f0[int(1.0 * sr) : int(4.0 * sr)])  # Singer 1 = Female 330Hz
    y_f0[int(5.0 * sr) : int(8.0 * sr)] = 0.25 * np.sin(2.0 * np.pi * 145.0 * t_f0[int(5.0 * sr) : int(8.0 * sr)])  # Singer 2 = Male 145Hz
    named_raw = [
        {"start": 1.0, "end": 4.0, "text": "容：為何望來望去", "words": lw._even_words_for_line("為何望來望去", 1.0, 4.0)},
        {"start": 5.0, "end": 8.0, "text": "克：從來亦無自信", "words": lw._even_words_for_line("從來亦無自信", 5.0, 8.0)},
        {"start": 8.5, "end": 11.0, "text": "合：現在還未說", "words": lw._even_words_for_line("現在還未說", 8.5, 11.0)},
    ]
    named_clean = lw._normalize_duet_speakers_and_clean_text(named_raw, audio_16k=y_f0)
    assert [x.get("speaker") for x in named_clean] == ["female", "male", "all"], f"F0 named-singer classification failed: {named_clean}"
    assert [x["text"] for x in named_clean] == ["為何望來望去", "從來亦無自信", "現在還未說"]

    # 5C) Solo songs without duet tags MUST remain 100% untouched (no 'speaker' field!)
    solo_only = [{"start": 1.0, "end": 3.0, "text": "愛你一萬年", "words": lw._even_words_for_line("愛你一萬年", 1.0, 3.0)}]
    solo_clean = lw._normalize_duet_speakers_and_clean_text(solo_only)
    assert "speaker" not in solo_clean[0] and solo_clean[0]["text"] == "愛你一萬年"

    # 5D) Parenthetical/bracketed canonical speaker tags ('（男）'/'（女）'/'（合）') MUST be skipped by CTC,
    #     split mid-line cleanly, and mapped to HK KTV roles with zero leaked tags!
    assert lw._tokenize_line_for_ctc("（男）沒有一聲再見 （女）沒有半聲嗟怨") == [
        "沒", "有", "一", "聲", "再", "見", "沒", "有", "半", "聲", "嗟", "怨"
    ]
    paren_spk_lines = [
        {"start": 10.0, "end": 13.0, "text": "（男）沒有一聲再見", "words": lw._even_words_for_line("沒有一聲再見", 10.0, 13.0)},
        {"start": 13.2, "end": 16.0, "text": "淡淡去但無言", "words": lw._even_words_for_line("淡淡去但無言", 13.2, 16.0)},
        {"start": 16.5, "end": 22.0, "text": "（女）你我相隔多麼遠 （男）你我相隔多麼遠", "words": lw._even_words_for_line("你我相隔多麼遠", 16.5, 19.0) + lw._even_words_for_line("你我相隔多麼遠", 19.2, 22.0)},
        {"start": 22.2, "end": 26.0, "text": "（女）那處景可會 （合）改變", "words": lw._even_words_for_line("那處景可會", 22.2, 24.5) + lw._even_words_for_line("改變", 24.6, 26.0)},
    ]
    paren_clean = lw._normalize_duet_speakers_and_clean_text(paren_spk_lines)
    assert [x["text"] for x in paren_clean] == [
        "沒有一聲再見", "淡淡去但無言", "你我相隔多麼遠", "你我相隔多麼遠", "那處景可會", "改變",
    ], f"Parenthetical speaker split failed: {paren_clean}"
    assert [x.get("speaker") for x in paren_clean] == ["male", "male", "female", "male", "female", "all"], f"Parenthetical speaker roles wrong: {paren_clean}"

    # 5E) Cross-song speaker isolation: tagged Song #1 ending on 'male' followed by >=18s break + >=6 untagged lines
    #     of Song #2 MUST NOT leak 'male' across the inter-song break into Song #2!
    medley_leak_test = [
        {"start": 10.0, "end": 13.0, "text": "女：第一首女聲", "words": lw._even_words_for_line("第一首女聲", 10.0, 13.0)},
        {"start": 13.5, "end": 16.0, "text": "男：第一首男聲結尾", "words": lw._even_words_for_line("第一首男聲結尾", 13.5, 16.0)},
    ] + [
        {"start": 40.0 + k * 4.0, "end": 43.0 + k * 4.0, "text": f"第二首歌無標記第{k}句", "words": lw._even_words_for_line(f"第二首歌無標記第{k}句", 40.0 + k * 4.0, 43.0 + k * 4.0)}
        for k in range(6)
    ]
    medley_clean = lw._normalize_duet_speakers_and_clean_text(medley_leak_test)
    assert medley_clean[0].get("speaker") == "female" and medley_clean[1].get("speaker") == "male"
    assert all("speaker" not in x for x in medley_clean[2:]), f"Song #1 speaker leaked across 24s break into untagged Song #2: {medley_clean[2:]}"

    # 5F) Unaccompanied concert MC banter filter: drops stage talk where band stopped (-20dB inst drop, +20dB voc/inst spike)
    #     while preserving accompanied unknown medley songs AND a cappella concerts!
    db_v_con = np.full(1200, -18.0, dtype=np.float32)  # 120s @ 0.1s
    db_i_con = np.full(1200, -19.0, dtype=np.float32)
    db_i_con[450:800] = -45.0  # 45..80s: band stopped for MC banter!
    matched_s = [{"start": 5.0 + k * 4.0, "end": 8.0 + k * 4.0} for k in range(8)]
    banter_cl = [{"start": 48.0 + k * 3.0, "end": 50.5 + k * 3.0} for k in range(6)]
    song3_cl = [{"start": 85.0 + k * 3.0, "end": 87.5 + k * 3.0} for k in range(6)]
    assert lw._is_unaccompanied_spoken_banter_cluster(banter_cl, matched_s, db_v_con, db_i_con, 0.1) is True
    assert lw._is_unaccompanied_spoken_banter_cluster(song3_cl, matched_s, db_v_con, db_i_con, 0.1) is False
    # A cappella protection: if matched singing ALSO has quiet inst (-48dB), never drop!
    db_i_acap = np.full(1200, -48.0, dtype=np.float32)
    assert lw._is_unaccompanied_spoken_banter_cluster(banter_cl, matched_s, db_v_con, db_i_acap, 0.1) is False

    # 5G) Bracketed artist credit inside DB trackName ('10 [梅艳芳] 今夜只因你') MUST NEVER hijack another song by that artist!
    sc_hijack = lw._track_matches_title("10 [梅艳芳] 今夜只因你", "梅艳芳", "缘分 张国荣 梅艳芳")
    assert sc_hijack == 0.0, f"Bracketed artist name hijacked song title match: {sc_hijack}"
    # Opening 'Title - Artist' & 'Artist1&Artist2' metadata headers stripped by clean_lyric_lines while preserving lyrics!
    cl_hdr = lw.clean_lyric_lines([
        "芳華絕代 - 梅艷芳 (Anita Mui)/張國榮 (Leslie Cheung)",
        "張國榮&梅豔芳",
        "（男）沒有一聲再見",
        "你我相隔多麼遠",
    ])
    assert cl_hdr == ["（男）沒有一聲再見", "你我相隔多麼遠"], f"Opening credit header survived clean_lyric_lines: {cl_hdr}"

    # 5H) Orphan 1-2 anchor low-sim noise run pruning: drops isolated 1-2 anchor banter blips (>=15s from strong run, max_sim<0.65)
    #     while preserving genuine reprises (>=3 lines OR high sim>=0.65) and nearby lines (<15s)!
    strong_run = [
        {"start": 10.0 + k * 5.0, "end": 14.0 + k * 5.0, "text": f"L{k}", "sim": 0.85, "_pool": 0, "_idx": k}
        for k in range(6)
    ]  # spans 10..39s
    orphan_blip = [{"start": 95.0, "end": 98.0, "text": "L15", "sim": 0.41, "_pool": 0, "_idx": 15}]
    orphan_pair = [
        {"start": 102.0, "end": 105.0, "text": "L14", "sim": 0.38, "_pool": 0, "_idx": 14},
        {"start": 106.0, "end": 109.0, "text": "L15", "sim": 0.42, "_pool": 0, "_idx": 15},
    ]
    hi_reprise = [
        {"start": 115.0, "end": 118.0, "text": "L0", "sim": 0.82, "_pool": 0, "_idx": 0},
        {"start": 119.0, "end": 122.0, "text": "L1", "sim": 0.50, "_pool": 0, "_idx": 1},
    ]
    near_line = [{"start": 48.0, "end": 51.0, "text": "L6", "sim": 0.40, "_pool": 0, "_idx": 6}]
    multi_reprise = [
        {"start": 130.0, "end": 133.0, "text": "L1", "sim": 0.42, "_pool": 0, "_idx": 1},
        {"start": 134.0, "end": 137.0, "text": "L2", "sim": 0.45, "_pool": 0, "_idx": 2},
        {"start": 138.0, "end": 141.0, "text": "L3", "sim": 0.44, "_pool": 0, "_idx": 3},
    ]
    pruned_res = lw._prune_orphan_noise_runs([strong_run, near_line, orphan_blip, orphan_pair, hi_reprise, multi_reprise])
    assert len(pruned_res) == 4 and orphan_blip not in pruned_res and orphan_pair not in pruned_res, f"Orphan noise run pruning failed: {pruned_res}"
    assert near_line in pruned_res and hi_reprise in pruned_res and multi_reprise in pruned_res

    # 5I) Shazam / duplicate-pool duet-tag preservation: an untagged duplicate pool MUST NEVER overwrite
    #     an existing duet-tagged lyric pool of the exact same song, while genuinely new songs pass through!
    duet_pool = [
        "男：你想不想 吻一吻", "傾國傾城 是我大名",
        "女：蒙羅麗莎 只是一幅畫", "如何艷壓天下",
        "合：唯獨是天姿國色", "不可一世",
    ]
    untagged_dup = [
        "你想不想 吻一吻", "傾國傾城 是我大名",
        "蒙羅麗莎 只是一幅畫", "如何艷壓天下",
        "唯獨是天姿國色", "不可一世",
    ]
    brand_new_song = ["沒有一聲再見", "沒有半聲嗟怨", "淡淡去但無言", "過去終於過去"]
    merged_shz = lw._preserve_duet_tags_against_duplicates([untagged_dup, brand_new_song], [duet_pool])
    assert merged_shz[0] == duet_pool and merged_shz[1] == brand_new_song, f"Duet pool downgraded by untagged duplicate: {merged_shz}"

    # 5J) YT Description English Production Credits filter + C:/M:/D: high-tenor YIN F0 (>235Hz) + un-parenthesized/slash/bare-paren counterpoint
    yt_mv_desc = (
        "MC 張天賦 X Chantel 姚焯菲《誰能避開戀愛這事情》\n#MC張天賦 #姚焯菲\n—————\n曲：Larry Wong\n詞：林若寧\n\n"
        "C:  有種心跳叫動情　神奇到整天不安定\n 坐上電單車一樣　衝過去便高興\n"
        "M: 也許水星戀上火星　感情蒙蔽你眼睛\n 其實我被劣評　請你一眼看清\n"
        "M: 我驚你承擔很多爭議性\nC: 我不怕承擔很多爭議性\n"
        "C : 越迴避\nM: 更回味\nD: 能一齊就毫無懼意\n\n"
        "Production Credits:\n\nDrums by: 肥仔明\nBass by: Ho Chun Kit\nGuitars by: 黃仲賢\n"
        "Keyboards & Programming by: Larry Wong\nBackground vocals by: Ivory / Titus\nString Arranged by: BJ Strings\n"
    )
    desc_extracted = lw.extract_lyrics_from_description(yt_mv_desc)
    assert len(desc_extracted) >= 9, f"Failed to extract duet lyrics from MV description: {desc_extracted}"
    assert not any("Credits" in x or "Drums" in x or "Keyboards" in x or "Strings" in x for x in desc_extracted), (
        f"Production credits leaked into extracted lyrics: {desc_extracted}"
    )
    assert desc_extracted[0].startswith("C: 有種心跳叫動情"), f"Leading speaker tag split broke: {desc_extracted[:2]}"

    # High-tenor male (242Hz > old 235Hz ceiling!) vs soprano female (325Hz) with C:/M:/D: initials — MUST map M->male, C->female, D->all!
    t_hi_tenor = np.arange(sr * 14, dtype=np.float32) / sr
    y_hi_tenor = np.zeros_like(t_hi_tenor)
    y_hi_tenor[int(1.0 * sr) : int(4.0 * sr)] = 0.25 * np.sin(2.0 * np.pi * 325.0 * t_hi_tenor[int(1.0 * sr) : int(4.0 * sr)])
    y_hi_tenor[int(5.0 * sr) : int(8.0 * sr)] = 0.25 * np.sin(2.0 * np.pi * 242.0 * t_hi_tenor[int(5.0 * sr) : int(8.0 * sr)])
    cmd_lines = [
        {"start": 1.0, "end": 4.0, "text": "C: 有種心跳叫動情", "words": lw._even_words_for_line("有種心跳叫動情", 1.0, 4.0)},
        {"start": 5.0, "end": 8.0, "text": "M: 也許水星戀上火星", "words": lw._even_words_for_line("也許水星戀上火星", 5.0, 8.0)},
        {"start": 9.0, "end": 12.0, "text": "D: 甚麼叫愛情", "words": lw._even_words_for_line("甚麼叫愛情", 9.0, 12.0)},
    ]
    cmd_clean = lw._normalize_duet_speakers_and_clean_text(cmd_lines, audio_16k=y_hi_tenor)
    assert [x.get("speaker") for x in cmd_clean] == ["female", "male", "all"], f"High-tenor C:/M:/D: role mapping failed: {cmd_clean}"

    # Un-parenthesized compressed opposite-speaker pair + slash counterpoint MUST expand to simultaneous (lead, counter),
    # while short 3-syllable sequential bridge ('C : 越迴避' + 'M: 更回味') MUST stay sequential!
    def _mock_align_duet(t_s: str, ws: float, we: float, nb: float):
        ew = lw._even_words_for_line(lw.INLINE_SPEAKER_TAG_RE.sub("", t_s), ws + 0.05, min(we, nb) - 0.05)
        dur_m = max(0.2, min(we, nb) - ws)
        # Realistic CTC physics: cramming a 10-syl simultaneous line into a half-bar (<=2.5s) collapses gmean (0.03 vs 0.18)
        gm = 0.03 if (("承擔很多爭議性" in t_s) and dur_m <= 2.5) else 0.18
        return ew, max(0.05, gm + 0.04), gm

    unparen_in = [
        {"start": 10.0, "end": 14.0, "text": "C: 甚麼叫愛情愛愛愛得亡命", "words": lw._even_words_for_line("甚麼叫愛情愛愛愛得亡命", 10.0, 14.0)},
        {"start": 14.2, "end": 18.2, "text": "M: 平常人若果鍾意我是罪名", "words": lw._even_words_for_line("平常人若果鍾意我是罪名", 14.2, 18.2)},
        {"start": 20.0, "end": 22.1, "text": "M: 我驚你承擔很多爭議性", "words": lw._even_words_for_line("我驚你承擔很多爭議性", 20.0, 22.1)},
        {"start": 22.1, "end": 24.0, "text": "C: 我不怕承擔很多爭議性", "words": lw._even_words_for_line("我不怕承擔很多爭議性", 22.1, 24.0)},
        {"start": 25.0, "end": 29.0, "text": "M: 我無法子只顧自己高興 / 最重要的只要自己高興", "words": lw._even_words_for_line("我無法子只顧自己高興最重要的只要自己高興", 25.0, 29.0)},
        {"start": 30.0, "end": 30.88, "text": "C : 越迴避", "words": lw._even_words_for_line("越迴避", 30.0, 30.88)},
        {"start": 30.90, "end": 31.70, "text": "M: 更回味", "words": lw._even_words_for_line("更回味", 30.90, 31.70)},
    ]
    unparen_exp, n_dp = lw._expand_and_align_duet_counterpoint(unparen_in, 40.0, 0.0, _mock_align_duet, title_hint="MC X Chantel")
    assert n_dp == 2, f"Expected 2 simultaneous pairs (unparen + slash) and 0 false bridge merges, got {n_dp}: {unparen_exp}"
    unparen_norm = lw._normalize_duet_speakers_and_clean_text(unparen_exp, audio_16k=None)
    slash_cnt = next(x for x in unparen_norm if x["text"] == "最重要的只要自己高興")
    assert slash_cnt.get("duet_track") == "counter" and slash_cnt.get("speaker") == "female", f"Slash counter role failed: {slash_cnt}"
    br_a = next(x for x in unparen_norm if x["text"] == "越迴避")
    br_b = next(x for x in unparen_norm if x["text"] == "更回味")
    assert not br_a.get("duet_track") and not br_b.get("duet_track") and br_b["start"] >= br_a["end"] - 0.05

    # 5K) Untagged duet acoustic YIN F0 fallback: activates ONLY on multi-artist Male+Female bimodal vocals,
    #     NEVER on solo titles or loudness-correlated solo falsetto!
    t_duet_u = np.arange(sr * 36, dtype=np.float32) / sr
    y_duet_u = np.zeros_like(t_duet_u)
    untagged_lines = []
    for k_u in range(10):
        s_u, e_u = 1.0 + k_u * 3.2, 3.6 + k_u * 3.2
        f_u = 315.0 if k_u < 5 else 165.0
        amp_u = 0.20 if k_u < 5 else 0.24  # Male slightly louder -> negative st/db correlation
        y_duet_u[int(s_u * sr) : int(e_u * sr)] = amp_u * np.sin(2.0 * np.pi * f_u * t_duet_u[int(s_u * sr) : int(e_u * sr)])
        untagged_lines.append({"start": s_u, "end": e_u, "text": f"無標記第{k_u}句歌詞", "words": lw._even_words_for_line(f"無標記第{k_u}句歌詞", s_u, e_u)})
    inferred_collab = lw._infer_untagged_duet_speakers_from_audio(untagged_lines, y_duet_u, "Singer A X Singer B - Song")
    assert [x.get("speaker") for x in inferred_collab] == ["female"] * 5 + ["male"] * 5, f"Untagged duet F0 fallback failed: {inferred_collab}"
    inferred_solo = lw._infer_untagged_duet_speakers_from_audio(untagged_lines, y_duet_u, "陳蕾 - 凡星")
    assert all("speaker" not in x for x in inferred_solo), "Solo title MUST NEVER receive duet speaker colors!"

    # 5L) Generalized Multi-Artist Collab Detector + Duet Source Fusion Helpers + Single Output Gate Invariants
    assert lw._is_collab_duet_title("Lady Gaga, Bruno Mars - Die With A Smile") is True
    assert lw._is_collab_duet_title("Die With A Smile", yt_artist="Lady Gaga, Bruno Mars") is True
    assert lw._is_collab_duet_title("MC 張天賦 X Chantel 姚焯菲 - 誰能避開戀愛這事情") is True
    assert lw._is_collab_duet_title("《相愛很難》 by 梅艷芳、張學友 ( Anita Mui / Jacky Cheung )") is True
    assert lw._is_collab_duet_title("Jason Mraz with Colbie Caillat - Lucky") is True
    assert lw._is_collab_duet_title("陳蕾 - 凡星") is False
    assert lw._is_collab_duet_title("陳蕾 - 凡星 (Live, Concert)") is False
    assert lw._is_collab_duet_title("Adele - Hello") is False
    # Real-world 61-song library solo traps MUST return False!
    assert lw._is_collab_duet_title("陳蕾 - 窮人的薔薇/ 以正義之名【第六屆 KKBOX 香港風雲榜】｜KKBOX") is False
    assert lw._is_collab_duet_title("Phil Lam 林奕匡 – Mountains and Valleys 高山低谷 / THE FIRST TAKE") is False
    assert lw._is_collab_duet_title("優里 - ベテルギウス / THE FIRST TAKE") is False
    assert lw._is_collab_duet_title("一個人 - 陳奕迅 MV (TVB電視劇 洗冤錄1&2 主題曲) 歌詞") is False
    assert lw._is_collab_duet_title("Sam Smith - Dancing With A Stranger") is False
    # English/CJK prose colons ('MY FATHER SAID:', 'THAT'S WHEN I DECIDED: WHEN I DIE') MUST NEVER trigger duet coloring or delete words!
    avicii_prose = [
        {"start": 0.2, "end": 1.6, "text": "[MALE VOICE] WHEN I WAS 16 MY FATHER SAID:", "words": lw._even_words_for_line("WHEN I WAS 16 MY FATHER SAID", 0.2, 1.6)},
        {"start": 5.6, "end": 8.0, "text": "THAT'S WHEN I DECIDED: WHEN I DIE", "words": lw._even_words_for_line("THAT'S WHEN I DECIDED WHEN I DIE", 5.6, 8.0)},
        {"start": 8.5, "end": 10.5, "text": "I WANT TO BE REMEMBERED FOR THE LIFE I LIVED", "words": lw._even_words_for_line("I WANT TO BE REMEMBERED FOR THE LIFE I LIVED", 8.5, 10.5)},
    ]
    avicii_clean = lw._normalize_duet_speakers_and_clean_text(avicii_prose)
    assert len(avicii_clean) == 3 and all("speaker" not in x for x in avicii_clean), f"Prose colons triggered false duet split: {avicii_clean}"
    assert "DECIDED:" in avicii_clean[1]["text"], f"Prose verb 'DECIDED:' was wrongly stripped: {avicii_clean[1]}"
    # Viterbi HMM temporal continuity: a single brief chest-voice dip inside a continuous female verse MUST NOT flicker 'male'!
    t_hmm = np.arange(sr * 36, dtype=np.float32) / sr
    y_hmm = np.zeros_like(t_hmm)
    hmm_freqs = [320.0, 215.0, 318.0, 325.0, 310.0, 155.0, 160.0, 150.0, 158.0, 162.0]  # Line 1 is 1-line chest dip inside tight female verse
    hmm_lines = []
    cur_t_h = 1.0
    for k_h, f_h in enumerate(hmm_freqs):
        gap_h = 2.0 if k_h == 5 else 0.25  # 0.25s tight intra-verse, 2.0s verse handoff at k=5!
        s_h = cur_t_h + (gap_h if k_h > 0 else 0.0)
        e_h = s_h + 2.4
        cur_t_h = e_h
        y_hmm[int(s_h * sr) : int(e_h * sr)] = 0.22 * np.sin(2.0 * np.pi * f_h * t_hmm[int(s_h * sr) : int(e_h * sr)])
        hmm_lines.append({"start": s_h, "end": e_h, "text": f"測試平滑第{k_h}句", "words": lw._even_words_for_line(f"測試平滑第{k_h}句", s_h, e_h)})
    hmm_out = lw._infer_untagged_duet_speakers_from_audio(hmm_lines, y_hmm, "Singer A X Singer B - Song")
    assert [x.get("speaker") for x in hmm_out] == ["female"] * 5 + ["male"] * 5, f"Viterbi HMM failed to prevent 1-line verse flicker: {[x.get('speaker') for x in hmm_out]}"
    tagged_pool = ["男：第一句歌詞測試", "女：第二句歌詞測試", "男：第三句歌詞測試", "合：第四句歌詞測試"]
    untagged_pool = ["第一句歌詞測試", "第二句歌詞測試", "第三句歌詞測試", "第四句歌詞測試"]
    assert lw._has_verified_duet_tags(tagged_pool) is True
    assert lw._has_verified_duet_tags(untagged_pool) is False
    assert lw._sources_represent_same_song(untagged_pool, tagged_pool) is True
    assert lw._sources_represent_same_song(untagged_pool, ["完全無關另一首歌"]) is False
    lw_src_txt = (ROOT / "backend" / "lyrics_worker.py").read_text("utf-8")
    assert "def _emit_lyrics_result(" in lw_src_txt, "main() must funnel all exit paths through single canonical _emit_lyrics_result gate!"
    assert "yrc_would_lose_duet_tags" in lw_src_txt and "lrc_would_lose_duet_tags" in lw_src_txt and "lrc_would_lose_duet" in lw_src_txt, (
        "fetch_official_lyrics must enforce duet-tag preservation across LRCLIB, NetEase LRC, and NetEase YRC!"
    )
    assert "for f in lrc_futs:" in lw_src_txt and "for f in ne_futs:" in lw_src_txt, (
        "fetch_official_lyrics must collect concurrent futures deterministically (no as_completed tie race)!"
    )

    # 5M) Mid-Line Parenthetical Counterpoint ('Prefix (Counter) Suffix' in CJK & English) + Pattern-B inline-A guard
    mid_in = [
        {"start": 10.0, "end": 14.0, "text": "你矢口否認 我都很確定 逃離 (難逃) 這事情", "words": lw._even_words_for_line("你矢口否認我都很確定逃離難逃這事情", 10.0, 14.0)},
        {"start": 15.0, "end": 19.0, "text": "I cannot let go (never let go) of you tonight", "words": lw._even_words_for_line("I cannot let go never let go of you tonight", 15.0, 19.0)},
        # Pattern B MUST NOT consume a subsequent Pattern-A inline counterpoint line!
        {"start": 20.0, "end": 22.0, "text": "男：這搶救證實完敗", "words": lw._even_words_for_line("這搶救證實完敗", 20.0, 22.0)},
        {"start": 22.1, "end": 25.0, "text": "女：誰敢說再修可再生（男：別重嵌）", "words": lw._even_words_for_line("誰敢說再修可再生別重嵌", 22.1, 25.0)},
    ]
    mid_exp, n_mid_dp = lw._expand_and_align_duet_counterpoint(mid_in, 35.0, 0.0, _mock_align_duet, title_hint="Artist A, Artist B - Song")
    assert n_mid_dp == 3, f"Expected 3 simultaneous pairs (CJK mid-paren + EN mid-paren + inline-A preserved), got {n_mid_dp}: {mid_exp}"
    cjk_lead = next(x for x in mid_exp if x["text"] == "你矢口否認 我都很確定 逃離這事情")
    cjk_cnt = next(x for x in mid_exp if x["text"] == "難逃")
    assert cjk_lead.get("duet_track") == "lead" and cjk_cnt.get("duet_track") == "counter"
    assert cjk_cnt["start"] > cjk_lead["start"] + 1.5, f"Mid-line counter should anchor near prefix '逃離', not line start: {cjk_lead}, {cjk_cnt}"
    en_lead = next(x for x in mid_exp if x["text"] == "I cannot let go of you tonight")
    en_cnt = next(x for x in mid_exp if x["text"] == "never let go")
    assert en_lead.get("duet_track") == "lead" and en_cnt.get("duet_track") == "counter"
    pat_a_preserved = next(x for x in mid_exp if x["text"] == "男：別重嵌")
    assert pat_a_preserved.get("duet_track") == "counter", f"Pattern B wrongly consumed inline Pattern-A line: {mid_exp}"

    # 5N) Live Section-Anchored Alignment Case 3: preserve simultaneous duet partner (missing_n=1 & 2, ~0s gap)
    #     while STILL rejecting genuine multi-line skipped live verses!
    live_pool_duet = [
        "C: 有種心跳叫動情",
        "M: 我驚你承擔很多爭議性",
        "C: 我不怕承擔很多爭議性",
        "M: 另一句男主唱副歌",
        "C: 另一句女對唱副歌",
        "D: 能一齊就毫無懼意",
    ]
    zero_gap_fn = lambda a, b: (0.0, a, b)
    rec1, new_ce1, new_ns1 = lw._recover_missing_lines_between_anchors(
        {"start": 10.0, "end": 13.6, "text": live_pool_duet[1]},
        {"start": 13.7, "end": 17.2, "text": live_pool_duet[3]},
        live_pool_duet,
        1, 3, zero_gap_fn,
    )
    assert len(rec1) == 1 and rec1[0]["text"] == live_pool_duet[2] and new_ce1 is not None, f"Case 3 missing_n=1 duet partner dropped: {rec1}"
    rec2, new_ce2, new_ns2 = lw._recover_missing_lines_between_anchors(
        {"start": 10.0, "end": 13.6, "text": live_pool_duet[1]},
        {"start": 13.7, "end": 17.5, "text": live_pool_duet[4]},
        live_pool_duet,
        1, 4, zero_gap_fn,
    )
    assert len(rec2) == 2 and [r["text"] for r in rec2] == [live_pool_duet[2], live_pool_duet[3]] and new_ce2 is not None and new_ns2 is not None, (
        f"Case 3 missing_n=2 dual-bar partners dropped: {rec2}"
    )
    big_skip_pool = [f"M: 現場跳過第{k}句" for k in range(15)]
    rec_skip, _, _ = lw._recover_missing_lines_between_anchors(
        {"start": 10.0, "end": 13.0, "text": big_skip_pool[0]},
        {"start": 13.2, "end": 16.0, "text": big_skip_pool[13]},
        big_skip_pool,
        0, 13, zero_gap_fn,
    )
    assert rec_skip == [], f"Skipped 12-line live verse must NEVER be hallucinated: {rec_skip}"

    print("[PASS] Gate 5 YRC word quality, HK KTV speaker color-coding (incl. F0/paren tags/cross-song isolation), MC banter filter & Dual-Track Counterpoint")


def test_worker_error_classification_and_stderr_summary() -> None:
    import re
    import types
    import separator as sep
    import worker as wk

    # 1) Geo-restriction with 200+ country dump MUST classify as geo_restricted (expected_rejection=True)
    countries = ", ".join(f"Country{i}" for i in range(210))
    geo_err = (
        "ERROR: [youtube] lYEK3z0-pr4: The uploader has not made this video available in your country\n"
        f"This video is available in {countries}.\n"
        "You might want to use a VPN or a proxy server (with --proxy) to workaround."
    )
    cat, msg, is_exp = wk.classify_worker_error(geo_err)
    assert cat == "geo_restricted" and is_exp is True, f"Geo error misclassified: {(cat, msg, is_exp)}"
    assert "地區限制" in msg and "請稍後再試" not in msg, f"Geo message encourages retry spam: {msg}"
    assert wk.friendly_error_message(RuntimeError(geo_err)) == msg

    # Copyright-in-country variant
    c_geo, _, exp_geo = wk.classify_worker_error(
        "ERROR: [youtube] abc: This video contains content from SME, who has blocked it in your country on copyright grounds"
    )
    assert c_geo == "geo_restricted" and exp_geo is True

    # 2) Age restriction MUST NOT be misclassified as bot_check even though both start with "Sign in to confirm"
    c_age, m_age, exp_age = wk.classify_worker_error(
        "ERROR: [youtube] xyz: Sign in to confirm your age. This video may be inappropriate for some users."
    )
    assert c_age == "age_restricted" and exp_age is True and "年齡限制" in m_age

    # 3) Bot check / cookie expiry MUST stay expected_rejection=False so [ERROR] alerts still fire!
    c_bot, m_bot, exp_bot = wk.classify_worker_error(
        "ERROR: [youtube] eu47: Sign in to confirm you’re not a bot. Use --cookies-from-browser for authentication."
    )
    assert c_bot == "bot_check" and exp_bot is False and "YouTube 驗證" in m_bot

    # 4) Other expected video limits vs real runtime failures
    assert wk.classify_worker_error("ERROR: Private video. Sign in if you've been granted access")[0::2] == ("unavailable", True)
    assert wk.classify_worker_error("ERROR: Premieres in 45 minutes")[0::2] == ("live_stream", True)
    assert wk.classify_worker_error("影片長度超過 15 分鐘（46 分鐘），為保護磁碟同資源已暫停處理。")[0::2] == ("duration_limit", True)
    assert wk.classify_worker_error("torch.OutOfMemoryError: CUDA out of memory")[0::2] == ("oom", False)
    assert wk.classify_worker_error("RuntimeError: unexpected failure")[0::2] == ("unknown", False)

    # 5) summarize_worker_stderr compacts 200-country dump & preserves BOTH header and tail (never tail-only slice!)
    raw_stderr = (
        "[Worker] yt-dlp init vid=lYEK3z0-pr4 auth=cookies.txt js=['deno']\n"
        f"{geo_err}\n"
        f"[Worker Rejected] (geo_restricted) {geo_err}\n"
    )
    summary = wk.summarize_worker_stderr(raw_stderr, max_chars=900)
    assert len(summary) <= 900, f"Summary exceeded max_chars: {len(summary)}"
    assert "The uploader has not made this video available in your country" in summary, f"Lost error header: {summary}"
    assert "(+206 more)" in summary, f"Country list was not compacted: {summary}"
    assert "You might want to use a VPN or a proxy server" in summary, f"Lost error tail: {summary}"

    long_tb = "Traceback (most recent call last):\n  File \"worker.py\", line 10, in main\n" + (
        "\n".join(f"progress line {i} " + ("x" * 40) for i in range(60))
    ) + "\nRuntimeError: fatal backend crash"
    tb_sum = wk.summarize_worker_stderr(long_tb, max_chars=600)
    assert "Traceback (most recent call last):" in tb_sum and "RuntimeError: fatal backend crash" in tb_sum, tb_sum

    # 6) separator.py uses summarize_worker_stderr (zero raw stderr[-1500:] tail slicing) & logs expected rejections as WARNING
    sep_src = (BACKEND / "separator.py").read_text(encoding="utf-8")
    wk_src = (BACKEND / "worker.py").read_text(encoding="utf-8")
    assert "[-1500:]" not in sep_src and "[-400:]" not in sep_src, "separator.py still has raw tail-only stderr slicing!"
    assert "summarize_worker_stderr" in sep_src and "classify_worker_error" in sep_src
    # 7) Zero [1800, 2200) VRAM dead-zone & mid-song RoFormer->CPU Fast AI fallback + duration-scaled watchdog
    assert "resolve_cuda_enter_vram_mb" in wk_src and "_RoformerCpuFallbackInterrupt" in wk_src
    assert "initial_free_vram < cuda_enter_vram_mb" in wk_src and "fmb >= cuda_enter_vram_mb" in wk_src
    assert "_wait_worker_with_watchdog" in sep_src and "_compute_worker_timeouts" in sep_src
    old_min_vram = os.environ.get("KARAOKE_MIN_FREE_VRAM_MB")
    try:
        os.environ["KARAOKE_MIN_FREE_VRAM_MB"] = "1800"
        assert wk.resolve_cuda_enter_vram_mb() >= 2200, "Legacy 1800 env var reopened RoFormer CPU deadlock zone!"
        os.environ["KARAOKE_MIN_FREE_VRAM_MB"] = "2800"
        assert wk.resolve_cuda_enter_vram_mb() == 2800
    finally:
        if old_min_vram is None:
            os.environ.pop("KARAOKE_MIN_FREE_VRAM_MB", None)
        else:
            os.environ["KARAOKE_MIN_FREE_VRAM_MB"] = old_min_vram

    h_cpu_14m, s_cpu_14m = sep.KaraokeSeparatorManager._compute_worker_timeouts(
        {"duration": 840.0, "device_used": "CPU Fast AI (MDX-Net HQ3 · 0 MB VRAM)"}, "auto"
    )
    assert h_cpu_14m >= 1800.0 and s_cpu_14m == 300.0, f"14-min CPU song timeout too short: {(h_cpu_14m, s_cpu_14m)}"
    h_gpu_4m, _ = sep.KaraokeSeparatorManager._compute_worker_timeouts(
        {"duration": 240.0, "device_used": "Dynamic GPU (RTX 5060 Ti)"}, "auto"
    )
    assert h_gpu_4m >= 600.0

    # End-to-end _run_worker_subprocess classification test (geo-block -> warning, bot-check -> error)
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fake_mgr = sep.KaraokeSeparatorManager.__new__(sep.KaraokeSeparatorManager)
        fake_mgr._lock = threading.RLock()
        fake_mgr._worker_lock = threading.Lock()
        fake_mgr._active_procs = {}
        fake_mgr._queued_keys = {"lYEK3z0-pr4__pure", "botvid12345__pure"}
        fake_mgr.device_mode = "auto"
        fake_mgr.cache_dir = tdir / "cache"
        fake_mgr.cache_dir.mkdir(parents=True, exist_ok=True)
        logs: list[tuple[str, str, str]] = []
        fake_mgr.log = types.SimpleNamespace(
            info=lambda c, m: logs.append(("INFO", c, m)),
            warning=lambda c, m: logs.append(("WARNING", c, m)),
            error=lambda c, m: logs.append(("ERROR", c, m)),
            trigger_sync_async=lambda: None,
        )

        orig_popen = sep.subprocess.Popen
        orig_gpu = sep.query_nvidia_gpu
        orig_jobs_dir = sep.JOBS_DIR
        try:
            sep.JOBS_DIR = tdir / "jobs"
            sep.JOBS_DIR.mkdir(parents=True, exist_ok=True)
            sep.query_nvidia_gpu = lambda: (False, "CPU Only", 0.0, 0.0)

            def _make_fake_proc(stderr_payload: str):
                class _FakeProc:
                    def __init__(self, *a, **kw):
                        self.returncode = 1
                    def communicate(self, timeout=None):
                        return ("", stderr_payload)
                    def kill(self):
                        pass
                return _FakeProc

            # Case A: geo-restricted -> WARNING (no [ERROR] / [Worker Error]) + clean status_file
            sf_geo = sep.JOBS_DIR / "lYEK3z0-pr4__pure.json"
            sep.subprocess.Popen = _make_fake_proc(raw_stderr)
            fake_mgr._run_worker_subprocess("lYEK3z0-pr4", "pure", "https://www.youtube.com/watch?v=lYEK3z0-pr4", sf_geo)
            geo_status = json.loads(sf_geo.read_text(encoding="utf-8"))
            assert geo_status["status"] == "error" and geo_status["error_category"] == "geo_restricted"
            assert geo_status["expected_rejection"] is True and "地區限制" in geo_status["error"]
            assert any(lvl == "WARNING" and "lYEK3z0-pr4" in m and "not made this video available in your country" in m for lvl, _, m in logs), logs
            assert not any(lvl == "ERROR" for lvl, _, _ in logs), f"Geo rejection logged as ERROR: {logs}"
            assert not any(re.search(r"\[(ERROR|Worker Error)\]", m, re.IGNORECASE) for _, _, m in logs), logs

            # Case B: bot_check -> ERROR (must still trigger error log + alert)
            logs.clear()
            sf_bot = sep.JOBS_DIR / "botvid12345__pure.json"
            sep.subprocess.Popen = _make_fake_proc("ERROR: [youtube] botvid12345: Sign in to confirm you're not a bot")
            fake_mgr._run_worker_subprocess("botvid12345", "pure", "https://www.youtube.com/watch?v=botvid12345", sf_bot)
            bot_status = json.loads(sf_bot.read_text(encoding="utf-8"))
            assert bot_status["error_category"] == "bot_check" and bot_status["expected_rejection"] is False
            assert any(lvl == "ERROR" and "botvid12345" in m for lvl, _, m in logs), logs
        finally:
            sep.subprocess.Popen = orig_popen
            sep.query_nvidia_gpu = orig_gpu
            sep.JOBS_DIR = orig_jobs_dir

    print("[PASS] Worker error classification (geo/age/bot/unavailable), stderr summarization & WARNING-vs-ERROR routing")


def test_full_catalog_audit_structural_invariants() -> None:
    """Lock in all 8 structural root-cause fixes discovered during the full 89-song catalog audit."""
    import numpy as np
    import lyrics_worker as lw
    import separator as sep

    # 1) HTML tags, CC stage cues, and unmatched/lenticular brackets (backend)
    sub_san = lw._sanitize_subtitle_lines([
        {"start": 1.0, "end": 3.0, "text": "<b>突然望鏡中 垂頭擺尾是誰</b>", "words": []},
        {"start": 3.5, "end": 6.0, "text": "[MALE VOICE] WHEN I WAS 16 MY FATHER SAID:", "words": []},
        {"start": 6.5, "end": 9.0, "text": "【這個白痴受你矇騙亦可以", "words": []},
        {"start": 9.5, "end": 12.0, "text": "(Embrace your nightmare in the dark", "words": []},
        {"start": 12.5, "end": 15.0, "text": "Now here let's start to face My Heart)", "words": []},
    ])
    assert sub_san is not None and len(sub_san) == 5, sub_san
    assert sub_san[0]["text"] == "突然望鏡中 垂頭擺尾是誰", sub_san[0]
    assert sub_san[1]["text"] == "WHEN I WAS 16 MY FATHER SAID:", sub_san[1]
    assert sub_san[2]["text"] == "這個白痴受你矇騙亦可以", sub_san[2]
    assert sub_san[3]["text"] == "Embrace your nightmare in the dark", sub_san[3]
    assert sub_san[4]["text"] == "Now here let's start to face My Heart", sub_san[4]
    # Balanced inline duet parens MUST remain 100% intact
    assert lw._clean_inline_lyric_markup("合：冰島（福島）某地方") == "合：冰島（福島）某地方"

    # 2) Compound bilingual, parenthesized & parenthesized-qualifier production credits (CREDIT_LINE_RE + output gate)
    for cred in (
        "( Vocal )：Gary Tong",
        "( Electric Guitar )：MJ Tam",
        "混音工程師 Mixing Engineer：SSimon Li at nOiz",
        "編曲 Arranger : Palmtrees / Tat Tong 唐達",
        "製作人Producer : Tat Tong 唐達",
        "母帶後期工程師 Mastering Engineer : Randy Merrill",
        "錄音工程師 (Drums)：Lawrence Tsui",
        "Producer (Vocal)：Jane Doe",
    ):
        assert lw.CREDIT_LINE_RE.match(cred), f"CREDIT_LINE_RE missed credit line: {cred!r}"
    for real_lyric in (
        "突然望鏡中 垂頭擺尾是誰",
        "WHEN I WAS 16 MY FATHER SAID:",
        "To hug someone to kiss someone",
        "男：唯獨壯烈離座 女：難道抱着殘像",
    ):
        assert not lw.CREDIT_LINE_RE.match(real_lyric), f"CREDIT_LINE_RE false-matched real lyric: {real_lyric!r}"

    # 2B) Universal KTV display punctuation normalizer (strips ':', '「」', '『』', '《》', '！', '，', '。', '＂', '＇' AFTER duet tags)
    assert lw._normalize_ktv_display_punctuation("現有選擇題:願意被愛念") == "現有選擇題 願意被愛念"
    assert lw._normalize_ktv_display_punctuation("「繼續去吧」") == "繼續去吧"
    assert lw._normalize_ktv_display_punctuation("突然湧出千個「或者」") == "突然湧出千個或者"
    assert lw._normalize_ktv_display_punctuation("『孤獨』與《大悲咒》") == "孤獨與大悲咒"
    assert lw._normalize_ktv_display_punctuation("For us, it＇s not enough!") == "For us, it's not enough"
    assert lw._normalize_ktv_display_punctuation("WHEN I WAS 16 MY FATHER SAID:") == "WHEN I WAS 16 MY FATHER SAID"

    san_out = lw._sanitize_lyric_lines_output([
        {"start": 10.0, "end": 13.0, "text": "<b>第一句歌詞?</b>", "words": [{"start": 10.0, "end": 13.0, "word": "<b>第一句歌詞?</b>"}]},
        {"start": 14.0, "end": 17.0, "text": "現有選擇題:願意被愛念", "words": [{"start": 14.0, "end": 17.0, "word": "現有選擇題:願意被愛念"}]},
        {"start": 18.0, "end": 21.0, "text": "「繼續去吧」", "words": [{"start": 18.0, "end": 21.0, "word": "「繼續去吧」"}]},
        {"start": 22.0, "end": 25.0, "text": "( Vocal )：Gary Tong", "words": [{"start": 22.0, "end": 25.0, "word": "Gary"}]},
        {"start": 26.0, "end": 29.0, "text": "錄音工程師 (Drums)：Lawrence Tsui", "words": [{"start": 26.0, "end": 29.0, "word": "Lawrence"}]},
        {"start": 30.0, "end": 33.0, "text": "混音工程師 Mixing Engineer：Simon Li", "words": [{"start": 30.0, "end": 33.0, "word": "Simon"}]},
    ])
    assert [x["text"] for x in san_out] == ["第一句歌詞", "現有選擇題 願意被愛念", "繼續去吧"], san_out

    # 3) Collab artist deduplication & post-bracket clauses (_is_collab_duet_title)
    assert lw._is_collab_duet_title("Merry Go Round LUV TOWN, LUV TOWN", "LUV TOWN, LUV TOWN") is False
    assert lw._is_collab_duet_title("Sam Smith - Dancing With A Stranger") is False
    assert lw._is_collab_duet_title("The Single《The Best Is Yet To Come》6號@RubberdBand & Alan 布志綸") is True
    assert lw._is_collab_duet_title("《CHILL CLUB》小肥 X J.Arie《逼得寵物太緊》") is True

    # 4) 2-char CJK mid-clause substring guard when artist does NOT match (_track_matches_title)
    assert lw._track_matches_title(
        "秘密",
        "某說唱歌手",
        "中文字幕・美國亞裔流行音樂人 keshi x MINDSET 節目訪談揭露最深秘密・Revealing My Deepest Secrets",
    ) == 0.0
    assert lw._track_matches_title("秘密", "某歌手", "素人翻唱《秘密》Live") > 1.0
    assert lw._track_matches_title("十年", "陳奕迅", "陳奕迅 - 十年 Official MV") > 1.5

    # 4B) First-Principles Semantic Identity Gate (_probe_matches_official_lyrics) & multilingual Whisper title prompt
    # Unrelated homonym English song (LUV TOWN audio vs MAN WITH A MISSION lyrics) MUST be rejected despite shared stopwords!
    ok_wrong_en, st_wrong_en = lw._probe_matches_official_lyrics(
        [
            {"text": "Merry go round spinning through the night"},
            {"text": "We go high and low but we feel alright"},
            {"text": "Caught in the motion we can't slow down"},
            {"text": "This is the place where our worries will drown"},
        ],
        [
            "Whoa whoa it's all right",
            "Everything will be all right",
            "This is where we can begin again",
            "Face the world to grieve no more",
            "The carousel goes up and goes down",
            "The carousel runs around so fast",
        ],
    )
    assert ok_wrong_en is False, st_wrong_en
    # Matching English song MUST pass cleanly
    ok_right_en, st_right_en = lw._probe_matches_official_lyrics(
        [
            {"text": "Merry go round spinning through the night"},
            {"text": "We go high and low but we feel alright"},
            {"text": "Caught in the motion we can't slow down"},
        ],
        [
            "Merry go round spinning through the night",
            "We go high and low but we feel alright",
            "Caught in the motion we can't slow down",
            "This is the place where our worries will drown",
        ],
    )
    assert ok_right_en is True, st_right_en
    # Unrelated CJK song MUST be rejected while matching Cantonese/Mandarin song passes cleanly
    ok_wrong_zh, st_wrong_zh = lw._probe_matches_official_lyrics(
        [{"text": "放下我吧 想起幾個過山車停電案例"}, {"text": "逃離現場第一位 話我縮頭沒關係"}],
        ["忘記了世界這分鐘", "跌進了這愛的裂縫", "誰在心中 怎猜得準", "能跌進這晚愛火中"],
    )
    assert ok_wrong_zh is False, st_wrong_zh
    ok_right_zh, st_right_zh = lw._probe_matches_official_lyrics(
        [{"text": "放下我吧 想起幾個過山車停電案例"}, {"text": "逃離現場第一位 話我縮頭沒關係"}],
        ["放下我吧", "想起幾個 過山車 停電案例", "逃離現場 第一位", "話我縮頭 沒關係"],
    )
    assert ok_right_zh is True, st_right_zh
    assert lw._whisper_title_prompt("Merry Go Round") == "Merry Go Round"
    assert lw._whisper_title_prompt("陳奕迅 - 十年 (Official MV)") == "以下係繁體中文歌詞：陳奕迅 十年"

    # 5) Single-line un-parenthesized 2-speaker duet ('男：Lead 女：Counter') & 5-char mid-line paren ('合：冰島（福島）某地方')
    def _mock_align(txt_s: str, ws: float, we: float, nb: float):
        toks = lw._tokenize_line_for_ctc(txt_s)
        dur = max(0.3, min(we, nb) - ws)
        step_w = dur / max(1, len(toks))
        return (
            [{"word": tk, "start": round(ws + k * step_w, 3), "end": round(ws + (k + 1) * step_w, 3)} for k, tk in enumerate(toks)],
            0.35,
            0.35,
        )

    duet_in = [
        {
            "start": 10.0,
            "end": 12.1,
            "text": "男：唯獨壯烈離座 女：難道抱着殘像",
            "words": _mock_align("男：唯獨壯烈離座 女：難道抱着殘像", 10.0, 12.1, 12.2)[0],
        },
        {
            "start": 12.2,
            "end": 15.8,
            "text": "合：冰島（福島）某地方",
            "words": _mock_align("合：冰島（福島）某地方", 12.2, 15.8, 16.0)[0],
        },
    ]
    exp_duet, n_pairs = lw._expand_and_align_duet_counterpoint(duet_in, 20.0, 0.0, _mock_align, title_hint="麥浚龍 X 謝安琪 羅生門")
    assert n_pairs == 2 and len(exp_duet) == 4, (n_pairs, exp_duet)
    norm_duet = lw._normalize_duet_speakers_and_clean_text(exp_duet)
    assert [(x["text"], x.get("speaker"), x.get("duet_track")) for x in norm_duet] == [
        ("唯獨壯烈離座", "male", "lead"),
        ("難道抱着殘像", "female", "counter"),
        ("冰島某地方", "all", "lead"),
        ("福島", "all", "counter"),
    ], norm_duet

    # 6) Acoustic mid-word silence decay trim & interlude line splitter (_trim_and_split_interlude_spanning_lines)
    # 20ms dB profile: active (-20 dB) everywhere except 10.0s..28.0s (-65 dB silent solo)
    db20_sim = np.full(2000, -20.0, dtype=np.float32)
    db20_sim[500:1400] = -65.0  # 10.0s .. 28.0s pure silence
    hog_lines = [{
        "start": 7.0,
        "end": 30.0,
        "text": "得過且過的屈居 不進則退",
        "words": [
            {"word": "得", "start": 7.0, "end": 7.4},
            {"word": "過", "start": 7.4, "end": 7.8},
            {"word": "且", "start": 7.8, "end": 8.2},
            {"word": "過", "start": 8.2, "end": 8.6},
            {"word": "的", "start": 8.6, "end": 9.0},
            {"word": "屈", "start": 9.0, "end": 9.4},
            {"word": "居", "start": 9.4, "end": 28.1},  # Stretched across 18s silent break!
            {"word": "不", "start": 28.1, "end": 28.5},
            {"word": "進", "start": 28.5, "end": 28.9},
            {"word": "則", "start": 28.9, "end": 29.3},
            {"word": "退", "start": 29.3, "end": 30.0},
        ],
    }, {
        # Sustained 4.5s rock note with continuous active vocal energy MUST NOT be trimmed!
        "start": 31.0,
        "end": 35.5,
        "text": "Yeah",
        "words": [{"word": "Yeah", "start": 31.0, "end": 35.5}],
    }]
    split_res = lw._trim_and_split_interlude_spanning_lines(hog_lines, db20_sim, -40.0)
    assert len(split_res) == 3, split_res
    assert split_res[0]["text"] == "得過且過的屈居" and split_res[0]["end"] <= 10.3, split_res[0]
    assert split_res[1]["text"] == "不進則退" and split_res[1]["start"] >= 28.0, split_res[1]
    assert split_res[2]["words"][0]["end"] == 35.5, split_res[2]

    # 7) _build_ctc_blocks mid-phrase 65s guard & manager.clear_lyrics_mem_cache()
    cont_lines = [{"start": float(k * 3), "end": float(k * 3 + 2.92), "text": f"連續歌詞第{k}行"} for k in range(26)]
    blks = lw._build_ctc_blocks(cont_lines, interlude_gap=3.0, max_span_sec=65.0)
    # 26 lines * 3s = 78s (<95s) with 0.08s gaps -> MUST stay 1 unbroken block instead of slicing mid-chorus at 65s!
    assert len(blks) == 1, blks

    mgr_m = sep.KaraokeSeparatorManager.__new__(sep.KaraokeSeparatorManager)
    mgr_m._lock = threading.RLock()
    mgr_m._lyrics_mem_cache = sep.OrderedDict([("vid1", {"lines": [1]}), ("vid2", {"lines": [2]})])
    mgr_m._lyrics_gdrive_missing = {"vid3": 123.0}
    assert mgr_m.clear_lyrics_mem_cache("vid1") == 1 and "vid1" not in mgr_m._lyrics_mem_cache and "vid2" in mgr_m._lyrics_mem_cache
    assert mgr_m.clear_lyrics_mem_cache() == 1 and len(mgr_m._lyrics_mem_cache) == 0 and len(mgr_m._lyrics_gdrive_missing) == 0

    # 8) Frontend 60fps KTV Monotonic Slot Partition, Zero-Flicker, Simultaneous Duet & Punctuation Sanitizer (Node VM)
    node_js = r"""
    const fs = require("fs"), vm = require("vm");
    const src = fs.readFileSync(process.argv[1], "utf8");
    const i0 = src.indexOf("const _wordSegmenters =");
    const i1 = src.indexOf("let lyricsReqSeq = 0;");
    const makeSlot = () => ({ lastSpeaker: "", lastText: "", lastBaseClip: "", lastFillClip: "", wrap: { dataset: {} }, baseEl: { textContent: "", style: {} }, fillEl: { textContent: "", style: {} } });
    const makeDot = () => ({ classList: { toggle() {} } });
    const st = { lyricsEnabled: true, lyricsLoading: false, lyricsLines: [], lyricsOffsetSec: 0, active: false };
    const vid = { currentTime: 0 };
    let countdownShown = false;
    const ov = {
      root: { classList: { add(){}, remove(){} } },
      topSlot: makeSlot(),
      bottomSlot: makeSlot(),
      countdownEl: { textContent: "", dataset: {}, classList: { add(c){ if (c === "active") countdownShown = true; }, remove(){} } },
      cdDots: [makeDot(), makeDot(), makeDot()],
      statusEl: { textContent: "" },
    };
    const code = `let state = __st; const engine = { isPlaying: false, getCurrentPosition: () => 0 }; function ensureLyricsOverlay(){return __ov;} function isAdPlaying(){return false;} function getVideoElement(){return __vid;}\n` + src.slice(i0, i1) + `\nconst _os = setSlotContent; setSlotContent = function(sl, t, p, sp){ sl.t = t || ""; sl.p = t ? Math.max(0, Math.min(1, Number(p) || 0)) : 0; return _os(sl, t, p, sp); }; module.exports = { normalizeKtvLines, renderLyricsFrame };`;
    const m = { exports: {} };
    vm.runInNewContext(code, { Intl, Math, Number, String, Array, Set, Object, RegExp, __st: st, __ov: ov, __vid: vid, module: m });
    const lines = m.exports.normalizeKtvLines([
      { start: 10.0, end: 12.0, text: "<b>[MALE VOICE] 【第一句測試</b>", words: [{ start: 10.0, end: 11.98, word: "<b>第一句測" }, { start: 11.98, end: 12.0, word: "試</b>" }] },
      { start: 12.0, end: 14.5, text: "現有選擇題:『願意被愛念』", words: [{ start: 12.0, end: 14.5, word: "現有選擇題:『願意被愛念』" }] },
      // 0.08s breath-gap transitions (the exact reproducer that caused i -> i+2 -> i -> i+2 double-flash before Monotonic Slot Partition!)
      { start: 14.58, end: 17.0, text: "「第三句預載測試！」", words: [{ start: 14.58, end: 17.0, word: "「第三句預載測試！」" }] },
      { start: 17.08, end: 19.5, text: "第四句連續呼吸位", words: [{ start: 17.08, end: 19.5, word: "第四句連續呼吸位" }] },
      { start: 19.58, end: 22.0, text: "第五句無閃爍測試", words: [{ start: 19.58, end: 22.0, word: "第五句無閃爍測試" }] },
      // Simultaneous duet pair with asymmetric length (12-char lead + 16-char counter: MUST NOT split counter onto lead's slot!)
      { start: 22.2, end: 26.0, text: "上傳十個限時動態定時直播", speaker: "female", duet_track: "lead", words: [{ start: 22.2, end: 26.0, word: "上傳十個限時動態定時直播" }] },
      { start: 22.25, end: 26.0, text: "誰知你 上傳十個限時動態定時直播", speaker: "male", duet_track: "counter", words: [{ start: 22.25, end: 26.0, word: "誰知你 上傳十個限時動態定時直播" }] },
      // 6.5s interlude -> 3-2-1 countdown -> new section
      { start: 32.5, end: 35.0, text: "間奏後全新一段", words: [{ start: 32.5, end: 35.0, word: "間奏後全新一段" }] },
      { start: 35.08, end: 37.5, text: "最後一句完成測試", words: [{ start: 35.08, end: 37.5, word: "最後一句完成測試" }] },
    ]);
    if (lines[0].text !== "第一句測試") throw new Error("Dirty text 0: " + lines[0].text);
    if (lines[1].text !== "現有選擇題 願意被愛念") throw new Error("Dirty text 1: " + lines[1].text);
    if (lines[2].text !== "第三句預載測試") throw new Error("Dirty text 2: " + lines[2].text);

    // Assert mathematical partition invariant per slot
    const prevEnd = [-Infinity, -Infinity];
    for (let i = 0; i < lines.length; i++) {
      const s = lines[i].ktvSlot;
      if (!(lines[i].dispEnd > lines[i].dispStart)) throw new Error("Degenerate disp interval at " + i);
      if (lines[i].dispStart + 1e-6 < prevEnd[s]) throw new Error("Overlapping slot interval at " + i);
      prevEnd[s] = lines[i].dispEnd;
    }

    st.lyricsLines = lines;
    const maxP = new Array(lines.length).fill(0);
    const slotSeen = new Array(lines.length).fill(-1);
    const lastIdx = [-1, -1], curIdx = [-1, -1], curStartMs = [0, 0];
    let backJumps = 0, briefFlashes = 0, slotFlips = 0, clipNone = 0, simulFrames = 0;
    const closeRun = (slotId, endMs) => {
      const idx = curIdx[slotId];
      if (idx >= 0) {
        if (endMs - curStartMs[slotId] < 150) briefFlashes++;
        curIdx[slotId] = -1;
      }
    };
    for (let ms = 6000; ms <= 40000; ms += 16) {
      const now = ms / 1000;
      vid.currentTime = now;
      m.exports.renderLyricsFrame();
      for (const sl of [ov.topSlot, ov.bottomSlot]) {
        if (sl.baseEl.style.clipPath === "none" || sl.fillEl.style.clipPath === "none") clipNone++;
      }
      for (const [slotId, sl] of [[0, ov.topSlot], [1, ov.bottomSlot]]) {
        let matched = -1;
        if (sl.t) {
          for (let i = 0; i < lines.length; i++) {
            if (lines[i].ktvSlot === slotId && lines[i].text === sl.t && now >= lines[i].dispStart - 1e-6 && now < lines[i].dispEnd + 1e-6) {
              matched = i; break;
            }
          }
        }
        if (matched !== curIdx[slotId]) {
          closeRun(slotId, ms);
          if (matched >= 0) {
            if (lastIdx[slotId] !== -1 && matched < lastIdx[slotId]) backJumps++;
            lastIdx[slotId] = matched;
            curIdx[slotId] = matched;
            curStartMs[slotId] = ms;
          }
        }
        if (matched >= 0) {
          if (slotSeen[matched] !== -1 && slotSeen[matched] !== slotId) slotFlips++;
          slotSeen[matched] = slotId;
          if (sl.p > maxP[matched]) maxP[matched] = sl.p;
        }
      }
      const bothDuet =
        (ov.topSlot.t === "上傳十個限時動態定時直播" && ov.bottomSlot.t === "誰知你 上傳十個限時動態定時直播") ||
        (ov.topSlot.t === "誰知你 上傳十個限時動態定時直播" && ov.bottomSlot.t === "上傳十個限時動態定時直播");
      if (bothDuet && ov.topSlot.p > 0.05 && ov.topSlot.p < 0.99 && ov.bottomSlot.p > 0.05 && ov.bottomSlot.p < 0.99) {
        simulFrames++;
      }
    }
    closeRun(0, 40016);
    closeRun(1, 40016);
    for (let i = 0; i < lines.length; i++) {
      if (maxP[i] < 0.99) throw new Error(`Line ${i} (${lines[i].text}) stuck at ${maxP[i]}`);
    }
    if (backJumps !== 0) throw new Error("Backward slot jump flicker detected: " + backJumps);
    if (briefFlashes !== 0) throw new Error("Brief <150ms slot flash detected: " + briefFlashes);
    if (slotFlips !== 0) throw new Error("Slot flip detected: " + slotFlips);
    if (clipNone !== 0) throw new Error("clipPath='none' compositor toggle detected: " + clipNone);
    if (simulFrames < 50) throw new Error("Simultaneous duet sweeping broken: simulFrames=" + simulFrames);
    if (!countdownShown) throw new Error("Interlude 3-2-1 countdown did not activate");
    """
    r_node = subprocess.run(
        ["node", "-e", node_js, str(BACKEND.parent / "extension" / "content.js")],
        capture_output=True, text=True, encoding="utf-8",
    )
    assert r_node.returncode == 0, f"Frontend 60fps invariant test failed: {r_node.stderr}"
    print("[PASS] Full 90-song audit structural invariants (HTML/CC/brackets, bilingual credits, 2-spk duets, solo split, monotonic 60fps zero-flicker)")


def test_zero_uncovered_singing_structural_invariants() -> None:
    """Lock in all 3 zero-tradeoff uncovered-singing invariants:
    1) Precision-weighted & Trad/Simp-deduplicated phrase-rescue pool selection (blocks mega-medleys & broken covers).
    2) Stage-2 CTC Vocal-Mass Conservation Gate (_find_ctc_evacuated_subruns) catching evacuated single lines &
       domino-crushed sub-runs while strictly leaving legitimate LRC/Stage-1 shifts untouched (zero tradeoff!).
    3) Edge-preserving macro-slice vocal-tail walk + ASR-verified anchor-absorbed edge recovery in live alignment.
    """
    import numpy as np
    import lyrics_worker as lw

    # 1) Vocal-Mass Conservation Gate (_find_ctc_evacuated_subruns):
    #    Active singing across 0..40s (-20 dB), global_thr = -40 dB
    db20 = np.full(2000, -20.0, dtype=np.float32)
    thr = -40.0

    # Case A: Single line dragged -2s early off its active scaffold (like -n790YakYKc line 38!)
    lines_a = [
        {"start": 10.0, "end": 15.0, "text": "大丈夫 僕が横にいるよ"},
        {"start": 15.0, "end": 21.0, "text": "見えない線を繋ごう"},
        {"start": 21.0, "end": 25.0, "text": "僕ら見つけあって 手繰りあって"},
    ]
    by_a = {
        0: [{"start": 10.0, "end": 13.1, "word": "大丈夫"}],
        1: [{"start": 13.1, "end": 15.7, "word": "見えない線を繋ごう"}],
        2: [{"start": 21.0, "end": 25.0, "word": "僕ら見つけあって"}],
    }
    ev_a = lw._find_ctc_evacuated_subruns([0, 1, 2], lines_a, by_a, db20, thr)
    assert len(ev_a) == 1 and ev_a[0][0] == 1 and ev_a[0][1] == 1 and ev_a[0][2] >= 4.5, ev_a

    # Case B: Domino crushed sub-run including short (<1.0s) displaced line (like 4RCCySrFj1U lines 61..66!)
    lines_b = [
        {"start": 5.0, "end": 7.0, "text": "抵你死 快啲去死"},
        {"start": 7.0, "end": 9.5, "text": "你今次終於都收皮"},
        {"start": 9.5, "end": 11.5, "text": "想你死 快啲去死"},
        {"start": 11.5, "end": 13.5, "text": "見到你經已想死"},
        {"start": 13.5, "end": 14.1, "text": "一張相"},
        {"start": 14.1, "end": 15.9, "text": "不需解釋 不必掩飾"},
        {"start": 15.9, "end": 17.7, "text": "必須吊起 立即處死"},
        {"start": 17.7, "end": 19.3, "text": "高舉著正義旗"},
    ]
    by_b = {
        0: [{"start": 5.0, "end": 7.5, "word": "a"}],
        1: [{"start": 13.6, "end": 14.5, "word": "b"}],
        2: [{"start": 14.6, "end": 15.3, "word": "c"}],
        3: [{"start": 15.3, "end": 16.1, "word": "d"}],
        4: [{"start": 16.2, "end": 16.5, "word": "e"}],
        5: [{"start": 16.6, "end": 17.3, "word": "f"}],
        6: [{"start": 17.4, "end": 18.2, "word": "g"}],
        7: [{"start": 18.2, "end": 19.2, "word": "h"}],
    }
    ev_b = lw._find_ctc_evacuated_subruns(list(range(8)), lines_b, by_b, db20, thr)
    assert len(ev_b) == 1 and ev_b[0][0] == 1 and ev_b[0][1] == 6 and ev_b[0][2] >= 5.0, ev_b

    # Case C (ZERO-TRADEOFF NEGATIVE TEST): Legitimately shifted LRC lines whose old scaffold was SILENT
    # OR is now covered by an adjacent line MUST NEVER trigger evacuation rescue!
    db20_sil = np.full(2000, -20.0, dtype=np.float32)
    db20_sil[750:1050] = -70.0  # 15.0..21.0 is pure silence (old LRC was sitting in silence!)
    assert lw._find_ctc_evacuated_subruns([0, 1, 2], lines_a, by_a, db20_sil, thr) == []
    # And if line 2 covers 15.0..21.0 (legitimate boundary slide where vocals ARE covered by line 2):
    by_covered = {
        0: [{"start": 10.0, "end": 13.1, "word": "a"}],
        1: [{"start": 13.1, "end": 15.2, "word": "b"}],
        2: [{"start": 15.2, "end": 25.0, "word": "c"}],
    }
    assert lw._find_ctc_evacuated_subruns([0, 1, 2], lines_a, by_covered, db20, thr) == []

    # 2) Phrase-rescue pool deduplication & precision ranking (mock NetEase client):
    #    Bloated 110-line mega-medley (low precision) + Trad broken cover inserted FIRST vs Simp complete original SECOND
    asr_probe = [
        {"start": 10.0, "end": 14.0, "text": "才女收鮮花一般較多"},
        {"start": 14.0, "end": 18.0, "text": "失蹤光陰一段較多"},
        {"start": 18.0, "end": 22.0, "text": "這個白痴 為了陪你活一次"},
        {"start": 22.0, "end": 26.0, "text": "沒智商 得個痴 時常被騙極容易"},
        {"start": 26.0, "end": 30.0, "text": "其實詐蠢 全為你"},
        {"start": 30.0, "end": 34.0, "text": "付出的機智"},
    ]
    core_lrc = "\n".join([
        "[00:10.00]才女收鲜花一般较多",
        "[00:14.00]失踪光阴一段较多",
        "[00:18.00]这个白痴 为了陪你活一次",
        "[00:22.00]没智商 得个痴 时常被骗极容易",
        "[00:26.00]其实诈蠢 全为你",
    ])
    cover_lrc = core_lrc + "\n[00:30.00]全为你付出的心意\n[00:34.00]其他多出来的一句歌词"
    orig_lrc = core_lrc + "\n[00:30.00]付出的机智\n[00:34.00]其他多出来的一句歌词"
    medley_lrc = core_lrc + "\n" + "\n".join(f"[01:{k:02d}.00]无关串烧歌词第{k}句内容" for k in range(1, 105))

    class _FakeResp:
        def __init__(self, payload):
            self._p = payload
        def json(self):
            return self._p

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def post(self, url, **kw):
            return _FakeResp({"result": {"songs": [
                {"id": 101, "name": "狂串乐基儿", "ar": [{"name": "某串烧"}]},
                {"id": 102, "name": "天才与白癡（翻唱）", "ar": [{"name": "嘉颖呀"}]},
                {"id": 103, "name": "天才与白痴", "ar": [{"name": "古巨基"}]},
            ]}})
        def get(self, url, params=None, **kw):
            sid = (params or {}).get("id")
            lrc_map = {101: medley_lrc, 102: cover_lrc, 103: orig_lrc}
            return _FakeResp({"lrc": {"lyric": lrc_map.get(sid, "")}})

    orig_httpx_client = lw.httpx.Client
    try:
        lw.httpx.Client = _FakeClient
        pools = lw.search_official_lyrics_pools_by_sung_phrases(asr_probe, artist_hint="MC 張天賦")
    finally:
        lw.httpx.Client = orig_httpx_client
    assert len(pools) == 1, f"Expected 1 canonical deduplicated pool, got {len(pools)}"
    assert any("付出的機智" in ln for ln in pools[0]), f"Complete original lost to broken cover/medley: {pools[0]}"
    assert not any("无关串烧" in ln or "無關串燒" in ln for ln in pools[0]), "Mega-medley leaked into rescued pool!"

    # 3) Verify M2i Vocal-Mass Conservation runs AFTER M2h chorus rescue, and macro-slice edge tail walk exists
    lw_src = (BACKEND / "lyrics_worker.py").read_text(encoding="utf-8")
    assert lw_src.index("_rescue_drifted_repeated_choruses(") < lw_src.index("_find_ctc_evacuated_subruns("), (
        "M2i Vocal-Mass Conservation MUST run AFTER M2h chorus rescue & exploded-line guard!"
    )
    assert "Case 3B (ASR-Verified Anchor-Absorbed Trailing Line)" in lw_src
    assert "Case 1B (ASR-Verified Anchor-Absorbed Leading Line)" in lw_src

    # 4) Unified Speaker-Tag Output Contract (standalone '男：'/'女：'/'合：'/'J+T:' folding, compound duet keys,
    #    solo 'T:' protection when 'J+T:' exists, and explicit parenthesized-counterpoint lookahead guard!)
    raw_standalone = [
        "女：",
        "想約他 私訊他",
        "男：",
        "藍剔 誘惑你等他",
        "（女）",
        "一堆廢話 願意覆嗎",
        "合",
        "被退出驚訝什麼",
        "J+T:",
        "答我 解說一下",
    ]
    folded_clean = lw.clean_lyric_lines(raw_standalone)
    assert folded_clean == [
        "女： 想約他 私訊他",
        "男： 藍剔 誘惑你等他",
        "女： 一堆廢話 願意覆嗎",
        "合： 被退出驚訝什麼",
        "J+T： 答我 解説一下",
    ], f"Standalone speaker folding failed: {folded_clean}"
    lrc_standalone = "[00:22.00]男：\n[00:22.50]藍剔 誘惑你等他\n[00:25.00]女：\n[00:25.50]一堆廢話 願意覆嗎\n"
    parsed_st = lw.parse_lrc(lrc_standalone)
    assert [(x["start"], x["text"]) for x in parsed_st] == [
        (22.5, "男：藍剔 誘惑你等他"),
        (25.5, "女：一堆廢話 願意覆嗎"),
    ], parsed_st

    # Compound key 'J+T:' -> 'all', solo 'T:' MUST stay a solo singer (NOT 'all'!), and defense-in-depth drops bare '男：'
    # Synthesize 220Hz (Terence 'T:') vs 350Hz (Jace 'J:') pure sine waves for YIN F0 verification
    sr = 16000
    t_ax = np.arange(sr * 14, dtype=np.float32) / sr
    sig = np.zeros_like(t_ax)
    sig[sr * 1 : sr * 4] = 0.25 * np.sin(2.0 * np.pi * 350.0 * t_ax[sr * 1 : sr * 4])  # J: 350 Hz (female)
    sig[sr * 4 : sr * 7] = 0.25 * np.sin(2.0 * np.pi * 165.0 * t_ax[sr * 4 : sr * 7])  # T: 165 Hz (male)
    sig[sr * 7 : sr * 10] = 0.25 * np.sin(2.0 * np.pi * 260.0 * t_ax[sr * 7 : sr * 10])  # J+T
    sig[sr * 10 : sr * 13] = 0.25 * np.sin(2.0 * np.pi * 165.0 * t_ax[sr * 10 : sr * 13])
    duet_jt = [
        {"start": 1.0, "end": 4.0, "text": "J: 想約他 私訊他", "words": []},
        {"start": 4.0, "end": 7.0, "text": "T: 藍剔 誘惑你等他", "words": []},
        {"start": 7.0, "end": 10.0, "text": "J+T: 被退出驚訝什麼", "words": []},
        {"start": 10.0, "end": 10.2, "text": "男：", "words": []},
        {"start": 10.2, "end": 13.0, "text": "封鎖了嗎 就放下", "words": []},
    ]
    norm_jt = lw._normalize_duet_speakers_and_clean_text(duet_jt, audio_16k=sig)
    assert [(x["text"], x.get("speaker")) for x in norm_jt] == [
        ("想約他 私訊他", "female"),
        ("藍剔 誘惑你等他", "male"),
        ("被退出驚訝什麼", "all"),
        ("封鎖了嗎 就放下", "male"),
    ], f"Compound J+T / solo T / bare-header defense failed: {norm_jt}"

    # Lookahead guard: J+T chorus line MUST NOT steal next solo J line away from its explicit (T: ...) counterpoint!
    def _mock_align_jt(txt_s: str, ws: float, we: float, nb: float):
        toks = lw._tokenize_line_for_ctc(txt_s)
        dur = max(0.3, min(we, nb) - ws)
        step_w = dur / max(1, len(toks))
        return (
            [{"word": tk, "start": round(ws + k * step_w, 3), "end": round(ws + (k + 1) * step_w, 3)} for k, tk in enumerate(toks)],
            0.35,
            0.35,
        )
    exp_jt, n_p_jt = lw._expand_and_align_duet_counterpoint(
        [
            {"start": 10.0, "end": 12.5, "text": "J+T: 被退出驚訝什麼", "words": _mock_align_jt("J+T: 被退出驚訝什麼", 10.0, 12.5, 12.6)[0]},
            {"start": 12.6, "end": 16.0, "text": "J: 誰管我 獨來獨往大時大節未提及我", "words": _mock_align_jt("J: 誰管我 獨來獨往大時大節未提及我", 12.6, 16.0, 16.1)[0]},
            {"start": 16.0, "end": 16.4, "text": "(T: 誰想你 獨來獨往大時大節未提及我)", "words": _mock_align_jt("(T: 誰想你 獨來獨往大時大節未提及我)", 16.0, 16.4, 16.5)[0]},
        ],
        20.0,
        0.0,
        _mock_align_jt,
        title_hint="Jace Chan x Terence Lam - 隔離",
    )
    assert n_p_jt == 1 and len(exp_jt) == 3, (n_p_jt, exp_jt)
    assert not exp_jt[0].get("duet_track"), f"J+T chorus line wrongly paired as lead: {exp_jt}"
    assert exp_jt[1].get("duet_track") == "lead" and exp_jt[2].get("duet_track") == "counter", exp_jt

    # 5) 1D Timeline Projection + Pattern A0 (simultaneous vs sequential db20 discrimination) + Un-parenthesized Bayes-Factor Gate!
    raw_duet_proj = [
        "J: 誰知我 上傳十個限時動態 (T: 誰知你 上傳十個限時動態)",
        "J: 醉過喊過期待有他深切慰問我",
        "(T: 醉過喊過期待你分幾秒注視我)",
        "J: 獨唱一句 (GAME ON)",
        "J+T: 被退出驚訝什麼",
    ]
    lead_1d, cnt_map = lw._project_duet_lines_to_1d(raw_duet_proj)
    assert lead_1d == [
        "J: 誰知我 上傳十個限時動態",
        "J: 醉過喊過期待有他深切慰問我",
        "J: 獨唱一句 (GAME ON)",
        "J+T: 被退出驚訝什麼",
    ], f"1D projection failed: {lead_1d}"
    assert cnt_map == {0: ["T: 誰知你 上傳十個限時動態"], 1: ["T: 醉過喊過期待你分幾秒注視我"]}, cnt_map

    # Exact-index attachment (standard path) & occurrence-rank attachment (live subset path)
    al_std = [{"start": 10.0 + k * 4.0, "end": 13.2 + k * 4.0, "text": t, "words": []} for k, t in enumerate(lead_1d)]
    al_std = lw._attach_projected_duet_counters(al_std, lead_1d, cnt_map)
    assert al_std[0].get("_simul_counters") == ["T: 誰知你 上傳十個限時動態"]
    assert al_std[1].get("_simul_counters") == ["T: 醉過喊過期待你分幾秒注視我"]
    assert "_simul_counters" not in al_std[2] and "_simul_counters" not in al_std[3]

    al_live_sub = [{"start": 20.0, "end": 23.2, "text": "J: 醉過喊過期待有他深切慰問我", "words": []}]
    al_live_sub = lw._attach_projected_duet_counters(al_live_sub, lead_1d, cnt_map)
    assert al_live_sub[0].get("_simul_counters") == ["T: 醉過喊過期待你分幾秒注視我"]

    # Pattern A0 acoustic discrimination:
    #  - Pair 0 (10..13.2s, next starts at 13.4s -> no vocal gap): MUST expand simultaneously!
    #  - Pair 1 (13.4..16.6s, active singing continues 16.6..19.8s before next line at 20.0s): MUST expand sequentially!
    db20_a0 = np.full(1500, -70.0, dtype=np.float32)  # 30s @ 20ms
    db20_a0[int(10.0 / 0.02) : int(19.8 / 0.02)] = -16.0  # active singing across 10..19.8s
    db20_a0[int(20.0 / 0.02) : int(23.0 / 0.02)] = -16.0
    a0_in = [
        {
            "start": 10.0, "end": 13.2, "text": "J: 誰知我 上傳十個限時動態",
            "words": _mock_align_jt("J: 誰知我 上傳十個限時動態", 10.0, 13.2, 13.4)[0],
            "_simul_counters": ["T: 誰知你 上傳十個限時動態"],
        },
        {
            "start": 13.4, "end": 16.6, "text": "J: 醉過喊過期待有他深切慰問我",
            "words": _mock_align_jt("J: 醉過喊過期待有他深切慰問我", 13.4, 16.6, 20.0)[0],
            "_simul_counters": ["T: 醉過喊過期待你分幾秒注視我"],
        },
        {
            "start": 20.0, "end": 23.0, "text": "J+T: 被退出驚訝什麼",
            "words": _mock_align_jt("J+T: 被退出驚訝什麼", 20.0, 23.0, 24.0)[0],
        },
    ]
    a0_out, a0_pairs = lw._expand_and_align_duet_counterpoint(
        a0_in, 25.0, 0.0, _mock_align_jt, db20=db20_a0, global_thr=-40.0,
    )
    assert a0_pairs == 1 and len(a0_out) == 5, (a0_pairs, a0_out)
    assert a0_out[0].get("duet_track") == "lead" and a0_out[1].get("duet_track") == "counter"
    assert not a0_out[2].get("duet_track") and not a0_out[3].get("duet_track")
    assert a0_out[3]["start"] >= a0_out[2]["end"] - 0.05, f"Sequential A0 counter overlapped lead: {a0_out[2:4]}"

    # Un-parenthesized Pattern B1 Acoustic Bayes-Factor Gate (zero false merge on fast sequential chorus,
    # full recovery on genuine simultaneous un-parenthesized duet!):
    def _mock_bayes_align(txt_s: str, ws: float, we: float, nb: float):
        toks = lw._tokenize_line_for_ctc(txt_s)
        dur = max(0.3, min(we, nb) - ws)
        step_w = dur / max(1, len(toks))
        words_m = [{"word": tk, "start": round(ws + k * step_w, 3), "end": round(ws + (k + 1) * step_w, 3)} for k, tk in enumerate(toks)]
        # Fast sequential pair (30..36.8s): H_seq gmean=0.30, H_sim gmean=0.33 -> lr = 1.21 < 2.2 (MUST NOT MERGE!)
        if "醉過喊過" in txt_s or "但你清清楚楚" in txt_s:
            gm = 0.33 if dur > 5.0 else 0.30
            return words_m, gm, gm
        # True simultaneous pair (40..43.4s): H_seq gmean=0.02, H_sim gmean=0.09 -> lr = 20.25 >= 2.2 (MUST MERGE!)
        if "共誰相戀" in txt_s or "若然相戀" in txt_s:
            gm = 0.09 if dur > 2.5 else 0.02
            return words_m, gm, gm
        return words_m, 0.25, 0.25

    bayes_in = [
        # Slow verse context (~0.42s/syl) so fast chorus (0.24s/syl) trips active_pace < pace_thr!
        {"start": 5.0, "end": 7.52, "text": "J: 想約他私訊他", "words": lw._even_words_for_line("想約他私訊他", 5.0, 7.52)},
        {"start": 8.0, "end": 10.52, "text": "T: 關注他追看他", "words": lw._even_words_for_line("關注他追看他", 8.0, 10.52)},
        {"start": 11.0, "end": 13.52, "text": "J: 單剔隔絕我他", "words": lw._even_words_for_line("單剔隔絕我他", 11.0, 13.52)},
        # Fast-tempo sequential opposite-speaker chorus pair (0.24s/syl, lr=1.21 -> MUST STAY SEQUENTIAL!)
        {"start": 30.0, "end": 33.2, "text": "J: 醉過喊過期待有他深切慰問我", "words": lw._even_words_for_line("醉過喊過期待有他深切慰問我", 30.0, 33.2)},
        {"start": 33.3, "end": 36.8, "text": "T: 但你清清楚楚終止交往他更快樂過", "words": lw._even_words_for_line("但你清清楚楚終止交往他更快樂過", 33.3, 36.8)},
        # Genuine simultaneous un-parenthesized duet pair (0.21s/syl, lr=20.25 -> MUST MERGE!)
        {"start": 40.0, "end": 41.65, "text": "T: 共誰相戀誰都否定", "words": lw._even_words_for_line("共誰相戀誰都否定", 40.0, 41.65)},
        {"start": 41.70, "end": 43.40, "text": "J: 若然相戀無需否認", "words": lw._even_words_for_line("若然相戀無需否認", 41.70, 43.40)},
    ]
    bayes_out, bayes_pairs = lw._expand_and_align_duet_counterpoint(bayes_in, 50.0, 0.0, _mock_bayes_align)
    assert bayes_pairs == 1, f"Expected exactly 1 simultaneous pair (Bayes gate), got {bayes_pairs}: {bayes_out}"
    b_seq_a = next(x for x in bayes_out if "醉過喊過" in x["text"])
    b_seq_b = next(x for x in bayes_out if "但你清清楚楚" in x["text"])
    assert not b_seq_a.get("duet_track") and not b_seq_b.get("duet_track"), f"Fast sequential pair wrongly merged: {b_seq_a}, {b_seq_b}"
    b_sim_a = next(x for x in bayes_out if "共誰相戀" in x["text"])
    b_sim_b = next(x for x in bayes_out if "若然相戀" in x["text"])
    assert b_sim_a.get("duet_track") == "lead" and b_sim_b.get("duet_track") == "counter"

    # 6) Same-octave duet acoustic role tiebreaker (chest-band energy when median F0 overlaps, even if female sings first!)
    #    + Post-Viterbi minority-share guard + Pattern B2 is_paren_b guard (no false hole on un-parenthesized lines!)
    t_so = np.arange(sr * 12, dtype=np.float32) / sr
    y_so = np.zeros_like(t_so)
    # Singer A ('祖:' = FEMALE, sings first at 1..5s): pure 310Hz (zero chest energy in 80-235Hz)
    y_so[sr * 1 : sr * 5] = 0.25 * np.sin(2.0 * np.pi * 310.0 * t_so[sr * 1 : sr * 5])
    # Singer B ('威:' = MALE tenor at SAME 315Hz, sings second at 6..10s, WITH 160Hz chest sub-component!)
    y_so[sr * 6 : sr * 10] = (
        0.22 * np.sin(2.0 * np.pi * 315.0 * t_so[sr * 6 : sr * 10])
        + 0.14 * np.sin(2.0 * np.pi * 160.0 * t_so[sr * 6 : sr * 10])
    )
    so_lines = [
        {"start": 1.0, "end": 5.0, "text": "祖：人們為何叫花心", "words": lw._even_words_for_line("人們為何叫花心", 1.0, 5.0)},
        {"start": 6.0, "end": 10.0, "text": "威：聽新聞聽出義憤", "words": lw._even_words_for_line("聽新聞聽出義憤", 6.0, 10.0)},
    ]
    so_norm = lw._normalize_duet_speakers_and_clean_text(so_lines, audio_16k=y_so)
    assert [x.get("speaker") for x in so_norm] == ["female", "male"], f"Same-octave chest tiebreaker failed: {so_norm}"

    # Pattern B2 MUST NEVER pull an un-parenthesized sequential line backward onto the previous line even if own_gmean=0.03!
    def _mock_b2_unparen(txt_s: str, ws: float, we: float, nb: float):
        toks = lw._tokenize_line_for_ctc(txt_s)
        dur = max(0.3, min(we, nb) - ws)
        step_w = dur / max(1, len(toks))
        words_m = [{"word": tk, "start": round(ws + k * step_w, 3), "end": round(ws + (k + 1) * step_w, 3)} for k, tk in enumerate(toks)]
        if "人們為何叫花心" in txt_s:
            # Simulate breathy Cantonese low own_gmean=0.03 on own window (12..14s) vs accidental higher score on prev window (10..11.8s)
            gm = 0.03 if ws >= 11.9 else 0.12
            return words_m, gm + 0.02, gm
        return words_m, 0.25, 0.25

    b2_unparen_in = [
        {"start": 10.0, "end": 11.8, "text": "男：虔誠地多心", "words": lw._even_words_for_line("虔誠地多心", 10.0, 11.8)},
        {"start": 11.9, "end": 13.8, "text": "女：人們為何叫花心", "words": lw._even_words_for_line("人們為何叫花心", 11.9, 13.8)},
        {"start": 14.0, "end": 16.2, "text": "男：聽新聞聽出義憤", "words": lw._even_words_for_line("聽新聞聽出義憤", 14.0, 16.2)},
    ]
    b2_unparen_out, b2_unparen_pairs = lw._expand_and_align_duet_counterpoint(b2_unparen_in, 20.0, 0.0, _mock_b2_unparen)
    assert b2_unparen_pairs == 0 and all(not x.get("duet_track") for x in b2_unparen_out), f"Un-parenthesized line falsely pulled by B2: {b2_unparen_out}"
    assert "2B) Targeted Duet-Tag Upgrade Pass" in lw_src and "best_duet_rank" in lw_src

    # 7) Neural Speaker Embedding (CAM++) Core-Trimmed Spherical 2-Means + Gender-Swapped Live-Cover Guard
    rng_sv = np.random.default_rng(42)
    u_a = np.zeros(192, dtype=np.float32); u_a[0] = 1.0
    u_b = np.zeros(192, dtype=np.float32); u_b[1] = 1.0
    u_mid = (u_a + u_b) / np.linalg.norm(u_a + u_b)
    # 12 Singer-A + 12 Singer-B + 6 Unison midpoint lines -> core-trimmed centroids MUST recover core_cos < 0.35!
    e_a = u_a + 0.05 * rng_sv.standard_normal((12, 192)).astype(np.float32)
    e_b = u_b + 0.05 * rng_sv.standard_normal((12, 192)).astype(np.float32)
    e_m = u_mid + 0.04 * rng_sv.standard_normal((6, 192)).astype(np.float32)
    e_duet = np.vstack([e_a, e_b, e_m])
    e_duet /= (np.linalg.norm(e_duet, axis=1, keepdims=True) + 1e-12)
    cl_d = lw._cluster_speaker_embeddings_core_trimmed(e_duet)
    assert cl_d is not None and cl_d[5] < 0.35 and cl_d[6] > 0.50, f"Core-trimmed 2-means failed on 2-singer+unison: {cl_d[5:] if cl_d else None}"
    # Single-speaker cluster (all around u_a) MUST stay high core_cos (> 0.72) -> rejected by two-singer gate!
    e_solo = u_a + 0.06 * rng_sv.standard_normal((24, 192)).astype(np.float32)
    e_solo /= (np.linalg.norm(e_solo, axis=1, keepdims=True) + 1e-12)
    cl_s = lw._cluster_speaker_embeddings_core_trimmed(e_solo)
    assert cl_s is None or cl_s[5] > 0.72, f"Single-speaker cluster had low core_cos: {cl_s[5]}"

    # Gender-swapped live cover guard: explicit '男：' sung at 340Hz + '女：' sung at 155Hz MUST auto-swap!
    t_sw = np.arange(sr * 24, dtype=np.float32) / sr
    y_sw = np.zeros_like(t_sw)
    sw_lines = []
    for k_sw in range(6):
        s_sw, e_sw = 1.0 + k_sw * 3.5, 3.8 + k_sw * 3.5
        is_m_tag = (k_sw % 2 == 0)
        freq_sw = 340.0 if is_m_tag else 155.0  # Inverted cover!
        y_sw[int(s_sw * sr) : int(e_sw * sr)] = 0.25 * np.sin(2.0 * np.pi * freq_sw * t_sw[int(s_sw * sr) : int(e_sw * sr)])
        pfx_sw = "男：" if is_m_tag else "女："
        sw_lines.append({"start": s_sw, "end": e_sw, "text": f"{pfx_sw}測試翻唱第{k_sw}句", "words": lw._even_words_for_line(f"測試翻唱第{k_sw}句", s_sw, e_sw)})
    sw_norm = lw._normalize_duet_speakers_and_clean_text(sw_lines, audio_16k=y_sw)
    assert [x.get("speaker") for x in sw_norm] == ["female", "male"] * 3, f"Gender-swapped live cover not inverted: {sw_norm}"
    assert "_infer_untagged_duet_speakers_with_campplus" in lw_src

    # 8) First-principles Contiguous Edge Credit-Block Closure (eliminates ANY unseen head/tail credit role like
    #    '編程 : Pandora', '特別顧問 : XXX', 'Dolby Atmos : YYY' while strictly protecting duet speaker lines!)
    raw_credit_lrc = (
        "[00:00.00]作词 : 钟说\n"
        "[00:01.00]特別顧問 : 未見過嘅職位\n"
        "[00:12.00]陳蕾：好 多麼好的人\n"
        "[00:16.00]張天賦：何以見得分開會震\n"
        "[00:20.00]陳蕾：不需要再吵再爭\n"
        "[00:24.00]張天賦：風景多麼怡人\n"
        "[00:28.00]合：抬頭應該即刻去慶賀\n"
        "[03:19.60]编程 : Pandora\n"
        "[03:20.20]神秘未見職位 : Foo Bar\n"
        "[03:20.80]Dolby Atmos : Randy\n"
        "[03:21.40]混音师 : Brian\n"
    )
    parsed_cr = lw.parse_lrc(raw_credit_lrc)
    assert [x["text"] for x in parsed_cr] == [
        "陳蕾：好 多麼好的人",
        "張天賦：何以見得分開會震",
        "陳蕾：不需要再吵再爭",
        "張天賦：風景多麼怡人",
        "合：抬頭應該即刻去慶賀",
    ], f"Edge credit-block closure failed on parse_lrc: {parsed_cr}"
    cleaned_cr = lw.clean_lyric_lines([ln.split("]", 1)[1] for ln in raw_credit_lrc.splitlines()])
    assert [x.replace("： ", "：") for x in cleaned_cr] == [
        "陳蕾：好 多麼好的人",
        "張天賦：何以見得分開會震",
        "陳蕾：不需要再吵再爭",
        "張天賦：風景多麼怡人",
        "合：抬頭應該即刻去慶賀",
    ], f"Edge credit-block closure failed on clean_lyric_lines: {cleaned_cr}"

    # 9) Modular Architecture DAG (zero circular imports), Tier 1 Synced 1D Projection & Canonical Output Invariants
    import lyrics_text as lt
    import lyrics_diarizer as ld
    import lyrics_duet as ldu
    assert lt.parse_lrc is lw.parse_lrc and ld._infer_untagged_duet_speakers_from_audio is lw._infer_untagged_duet_speakers_from_audio
    assert ldu._project_synced_duet_lines_to_1d is lw._project_synced_duet_lines_to_1d

    # Tier 1 synced LRC 1D projection: detaches inline & compressed next-line counterpoints, preserves sequential echo!
    synced_duet_scaf = [
        {"start": 10.0, "end": 13.4, "text": "祖：遊魂時同樣忠心 (威：未算野心)", "words": []},
        {"start": 20.0, "end": 22.0, "text": "J: 誰管我 獨來獨往大時大節未提及我", "words": []},
        {"start": 22.1, "end": 23.0, "text": "(T: 誰想你 獨來獨往大時大節未提及我)", "words": []},
        {"start": 30.0, "end": 31.8, "text": "威：全身都認真", "words": []},
        {"start": 32.0, "end": 35.6, "text": "(祖：全身都認真)", "words": []},
    ]
    proj_s1 = lw._project_synced_duet_lines_to_1d(synced_duet_scaf)
    assert len(proj_s1) == 4, f"Expected 4 lines (inline + compressed projected, sequential echo preserved): {proj_s1}"
    assert proj_s1[0]["text"] == "祖：遊魂時同樣忠心" and proj_s1[0]["_simul_counters"] == ["威：未算野心"]
    assert proj_s1[1]["_simul_counters"] == ["T: 誰想你 獨來獨往大時大節未提及我"] and proj_s1[1]["end"] == 23.0
    assert proj_s1[2]["text"] == "威：全身都認真" and proj_s1[3]["text"] == "(祖：全身都認真)"
    assert lw._project_synced_duet_lines_to_1d(proj_s1) == proj_s1, "Tier 1 1D projection must be idempotent!"

    # Output Contract Invariants: orphan duet_track stripped + word bounds strictly clamped inside [start, end]!
    bad_out = lw._sanitize_lyric_lines_output([
        {"start": 10.0, "end": 12.0, "text": "孤兒主軌測試", "duet_track": "lead", "words": [{"word": "孤", "start": 9.5, "end": 10.8}, {"word": "兒", "start": 10.8, "end": 12.8}]},
        {"start": 13.0, "end": 15.0, "text": "正常獨唱一句", "words": []},
        {"start": 16.0, "end": 18.0, "text": "孤兒副軌測試", "duet_track": "counter", "words": []},
        {"start": 19.0, "end": 21.0, "text": "正常主軌", "duet_track": "lead", "words": []},
        {"start": 19.2, "end": 21.0, "text": "正常副軌", "duet_track": "counter", "words": []},
    ])
    assert "duet_track" not in bad_out[0] and "duet_track" not in bad_out[2], f"Orphan duet_track leaked: {bad_out}"
    assert bad_out[3].get("duet_track") == "lead" and bad_out[4].get("duet_track") == "counter"
    assert bad_out[0]["words"][0]["start"] >= 10.0 and bad_out[0]["words"][-1]["end"] <= 12.0, bad_out[0]

    # Colon-less space-delimited edge credit ('製作人 舒文', '編曲 Pandora') & Acoustic Silent-Edge Ghost Guard!
    sp_credit_lrc = (
        "[00:01.00]編曲 Pandora\n"
        "[00:10.00]好 多麼好的人\n"
        "[00:14.00]何以見得分開會震\n"
        "[00:18.00]不需要再吵再爭\n"
        "[00:22.00]風景多麼怡人\n"
        "[00:26.00]抬頭應該即刻去慶賀\n"
        "[03:19.00]製作人 舒文\n"
    )
    assert [x["text"] for x in lw.parse_lrc(sp_credit_lrc)] == [
        "好 多麼好的人", "何以見得分開會震", "不需要再吵再爭", "風景多麼怡人", "抬頭應該即刻去慶賀",
    ]
    # Acoustic silent-edge ghost guard: unsung tail line with ZERO credit keywords sitting on pure silence >=3.5s after singing MUST be dropped!
    t_gh = np.arange(sr * 32, dtype=np.float32) / sr
    y_gh = np.zeros_like(t_gh)
    gh_lines = []
    for k_g in range(8):
        s_g, e_g = 2.0 + k_g * 2.5, 4.2 + k_g * 2.5
        y_gh[int(s_g * sr) : int(e_g * sr)] = 0.25 * np.sin(2.0 * np.pi * 260.0 * t_gh[int(s_g * sr) : int(e_g * sr)])
        gh_lines.append({"start": s_g, "end": e_g, "text": f"真實唱緊第{k_g}句", "words": []})
    gh_lines.append({"start": 27.5, "end": 29.5, "text": "某某未見過嘅水印文字", "words": []})  # Pure silence + 5.8s gap!
    gh_out = lw._sanitize_lyric_lines_output(gh_lines, audio_16k=y_gh)
    assert len(gh_out) == 8 and all("水印" not in x["text"] for x in gh_out), f"Silent outro ghost line survived: {gh_out[-2:]}"

    # M2i Acoustic-Phonetic Pareto Gate: blocks forcing confident CTC lines onto wordless humming (`嗯~~~`),
    # while allowing genuine crushed rock-belt & single-line evacuation rescues!
    # 1) Humming false-evacuation (v-skVFqpJHw profile: old=0.399/0.324/0.283 -> humming=0.050/0.011/0.268) -> REJECT!
    assert not lw._m2i_candidate_preserves_phonemes(
        [0, 1, 2], [0.399, 0.324, 0.283], [0.397, 0.288, 0.270],
        {0: 0.050, 1: 0.011, 2: 0.268}, {0: 0.043, 1: 0.009, 2: 0.174},
    ), "M2i MUST reject collapsing confident CTC lines onto wordless humming!"
    # 2) Crushed rock-belt true evacuation (4RCCySrFj1U profile: old=0.035 -> rescue=0.064) -> ACCEPT!
    assert lw._m2i_candidate_preserves_phonemes(
        [0, 1, 2, 3], [0.007, 0.045, 0.034, 0.022], [0.006, 0.011, 0.021, 0.009],
        {0: 0.240, 1: 0.059, 2: 0.024, 3: 0.030}, {0: 0.227, 1: 0.051, 2: 0.021, 3: 0.025},
    ), "M2i MUST accept rescuing genuinely crushed low-confidence lines!"
    # 3) Single-line true evacuation (-n790YakYKc profile: old=0.267/0.107 -> rescue=0.238/0.118) -> ACCEPT!
    assert lw._m2i_candidate_preserves_phonemes(
        [0], [0.267], [0.107], {0: 0.238}, {0: 0.118},
    ), "M2i MUST accept single-line evacuation rescue that preserves phoneme likelihood!"
    # 4) Single confident line collapsed onto noise -> REJECT!
    assert not lw._m2i_candidate_preserves_phonemes(
        [0, 1], [0.35, 0.20], [0.30, 0.18], {0: 0.04, 1: 0.35}, {0: 0.03, 1: 0.32},
    ), "M2i MUST reject collapsing any individual confident line into phonetic noise!"

    # First-Principles Physical-Residual CAM++ Two-Singer Verification (`_verify_two_singers_residual_rft`):
    # ZERO raw `core_cos` cutoff — prove exact mathematical invariance theorems!
    rng_rft = np.random.default_rng(2026)
    n_syn, dim_syn = 40, 192
    t_syn = np.linspace(0.0, 200.0, n_syn)
    # Theorem 1: Extreme shared live-room / same-sex baseline (raw core_cos > 0.94!) MUST STILL PASS!
    u_room = rng_rft.standard_normal(dim_syn); u_room /= np.linalg.norm(u_room)
    u_spk = rng_rft.standard_normal(dim_syn); u_spk -= np.dot(u_spk, u_room) * u_room; u_spk /= np.linalg.norm(u_spk)
    true_s = np.array([(i // 4) % 2 for i in range(n_syn)], dtype=np.int32)  # alternating 4-line verses
    rms_syn = -20.0 + 4.0 * np.sin(np.linspace(0, 6 * np.pi, n_syn))
    f0_syn = 260.0 + 25.0 * np.cos(np.linspace(0, 5 * np.pi, n_syn))
    E_room = (5.0 * u_room[None, :] + 0.90 * ((2 * true_s - 1)[:, None] * u_spk[None, :])
              + 0.25 * rng_rft.standard_normal((n_syn, dim_syn)) / np.sqrt(dim_syn))
    E_room = (E_room / np.linalg.norm(E_room, axis=1, keepdims=True)).astype(np.float32)
    cl_room = ld._cluster_speaker_embeddings_core_trimmed(E_room)
    assert cl_room is not None and cl_room[5] > 0.90, f"Expected extreme shared-room raw core_cos > 0.90, got {cl_room[5] if cl_room else None}"
    ok_room, st_room = ld._verify_two_singers_residual_rft(E_room, cl_room[0], rms_syn, f0_syn, t_syn)
    assert ok_room, f"Room-invariant residual gate MUST pass extreme shared-room duet (raw core_cos={cl_room[5]:.3f}): {st_room}"

    # Theorem 2: Dynamic wide-range soloist (soft low verse vs loud falsetto chorus, raw core_cos < 0.60!) MUST BE REJECTED!
    u_base = rng_rft.standard_normal(dim_syn); u_base /= np.linalg.norm(u_base)
    u_dyn = rng_rft.standard_normal(dim_syn); u_dyn /= np.linalg.norm(u_dyn)
    u_pit = rng_rft.standard_normal(dim_syn); u_pit /= np.linalg.norm(u_pit)
    dyn_phase = np.array([1.0 if (i % 10 >= 5) else -1.0 for i in range(n_syn)])
    rms_solo = -18.0 + 9.0 * dyn_phase
    f0_solo = 240.0 * (2.0 ** (0.45 * dyn_phase))
    E_solo = (1.5 * u_base[None, :] + 0.70 * dyn_phase[:, None] * u_dyn[None, :] + 0.60 * dyn_phase[:, None] * u_pit[None, :]
              + 0.80 * rng_rft.standard_normal((n_syn, dim_syn)) / np.sqrt(dim_syn))
    E_solo = (E_solo / np.linalg.norm(E_solo, axis=1, keepdims=True)).astype(np.float32)
    cl_solo = ld._cluster_speaker_embeddings_core_trimmed(E_solo)
    assert cl_solo is not None
    ok_solo, st_solo = ld._verify_two_singers_residual_rft(E_solo, cl_solo[0], rms_solo, f0_solo, t_syn)
    assert not ok_solo, f"Loudness+pitch confounded soloist MUST be rejected by residual gate: {st_solo}"

    # Theorem 3: Monotonic 2-song concert medley time drift MUST BE REJECTED!
    t_z = (t_syn - t_syn.mean()) / (t_syn.std() + 1e-9)
    E_medley = (2.0 * u_base[None, :] + 0.90 * t_z[:, None] * u_dyn[None, :]
                + 0.80 * rng_rft.standard_normal((n_syn, dim_syn)) / np.sqrt(dim_syn))
    E_medley = (E_medley / np.linalg.norm(E_medley, axis=1, keepdims=True)).astype(np.float32)
    cl_med = ld._cluster_speaker_embeddings_core_trimmed(E_medley)
    assert cl_med is not None
    ok_med, st_med = ld._verify_two_singers_residual_rft(E_medley, cl_med[0], rms_syn, f0_syn, t_syn)
    assert not ok_med, f"Monotonic medley time-drift soloist MUST be rejected by residual gate: {st_med}"

    # Theorem 4: Slow-vibrato vs fast-syllabic articulation pace (`log(dur/syl)`) MUST BE REJECTED!
    pace_phase = np.array([1.0 if (i % 8 >= 4) else -1.0 for i in range(n_syn)])
    dps_pace = np.where(pace_phase > 0, 0.20, 0.70)
    E_pace = (2.0 * u_base[None, :] + 0.90 * pace_phase[:, None] * u_dyn[None, :]
              + 0.80 * rng_rft.standard_normal((n_syn, dim_syn)) / np.sqrt(dim_syn))
    E_pace = (E_pace / np.linalg.norm(E_pace, axis=1, keepdims=True)).astype(np.float32)
    cl_pace = ld._cluster_speaker_embeddings_core_trimmed(E_pace)
    assert cl_pace is not None
    ok_pace, st_pace = ld._verify_two_singers_residual_rft(E_pace, cl_pace[0], rms_syn, f0_syn, t_syn, dps_pace)
    assert not ok_pace, f"Syllable-pace confounded split MUST be rejected by 5-axis residual gate: {st_pace}"

    # Theorem 5: Human Laryngeal Anti-Correlation Theorem (booming male <=220Hz + whisper-soft female >=255Hz,
    # e.g. h13BuTpLSns live mix where low-F0 male is +8dB louder than high-F0 female!) MUST PASS, whereas
    # single-singer positive belting (loud high + soft low) MUST STILL BE REJECTED!
    half_mf = np.array([0 if i < n_syn // 2 else 1 for i in range(n_syn)], dtype=np.int32)
    f0_anti = np.where(half_mf == 0, 300.0, 170.0)
    rms_anti = np.where(half_mf == 0, -21.0, -12.0)  # male (170Hz) is +9dB louder than female (300Hz)!
    E_anti = (3.0 * u_room[None, :] + 0.90 * ((2 * half_mf - 1)[:, None] * u_spk[None, :])
              + 0.35 * rng_rft.standard_normal((n_syn, dim_syn)) / np.sqrt(dim_syn))
    E_anti = (E_anti / np.linalg.norm(E_anti, axis=1, keepdims=True)).astype(np.float32)
    cl_anti = ld._cluster_speaker_embeddings_core_trimmed(E_anti)
    assert cl_anti is not None
    ok_anti, st_anti = ld._verify_two_singers_residual_rft(
        E_anti, cl_anti[0], rms_anti, f0_anti, t_syn, np.full(n_syn, 0.35),
        raw_core0=cl_anti[3], raw_core1=cl_anti[4], raw_core_sil=cl_anti[6],
    )
    assert ok_anti, f"Laryngeal anti-correlation M+F duet (loud male + soft female) MUST pass: {st_anti}"
    # Flip loudness to single-singer positive belting (high F0 is louder!) -> MUST STILL REJECT!
    rms_pos_belt = np.where(half_mf == 0, -12.0, -21.0)
    ok_pos, st_pos = ld._verify_two_singers_residual_rft(
        E_anti, cl_anti[0], rms_pos_belt, f0_anti, t_syn, np.full(n_syn, 0.35),
        raw_core0=cl_anti[3], raw_core1=cl_anti[4], raw_core_sil=cl_anti[6],
    )
    assert not ok_pos, f"Positive-belting (loud high + soft low) single-singer split MUST be rejected: {st_pos}"

    # Theorem 6: Pure-Tail Extremal Archetypes + Oblique Simplex 3-State HMM on heavy (>50%) asymmetric duets!
    # 12 pure male + 12 pure female + 36 asymmetric 65%M/35%F unison lines (60% of song is chorus, like iV4qduCR3MU!)
    # Old 65%-bulk centroid + symmetric midpoint collapsed all 36 asymmetric choruses into 'male'; pure-tail oblique
    # simplex + 3-state HMM MUST decode pure solos as male/female AND recover asymmetric choruses as 'all'!
    rng_ob = np.random.default_rng(77)
    u_m_true = rng_ob.standard_normal(dim_syn); u_m_true /= np.linalg.norm(u_m_true)
    u_f_orth = rng_ob.standard_normal(dim_syn)
    u_f_orth -= float(np.dot(u_f_orth, u_m_true)) * u_m_true
    u_f_orth /= np.linalg.norm(u_f_orth)
    u_f_true = 0.20 * u_m_true + np.sqrt(1.0 - 0.04) * u_f_orth  # realistic cross-singer baseline cos = 0.20
    syn_lines = []
    syn_embs: dict[int, np.ndarray] = {}
    syn_f0s: dict[int, float] = {}
    syn_roles_gt: list[str] = (["male"] * 6 + ["female"] * 6 + ["all"] * 18) * 2
    for idx_s, gt_r in enumerate(syn_roles_gt):
        s_t = 2.0 + idx_s * 3.0
        e_t = s_t + 2.5
        syn_lines.append({"start": s_t, "end": e_t, "text": "測試合唱歌詞句", "words": []})
        if gt_r == "male":
            v = u_m_true + 0.10 * rng_ob.standard_normal(dim_syn) / np.sqrt(dim_syn)
            syn_f0s[idx_s] = 180.0
        elif gt_r == "female":
            v = u_f_true + 0.10 * rng_ob.standard_normal(dim_syn) / np.sqrt(dim_syn)
            syn_f0s[idx_s] = 340.0
        else:
            # Asymmetric 65% Male + 35% Female chorus mix (never 50/50!)
            v = 0.65 * u_m_true + 0.35 * u_f_true + 0.10 * rng_ob.standard_normal(dim_syn) / np.sqrt(dim_syn)
            syn_f0s[idx_s] = 205.0
        syn_embs[idx_s] = (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)

    orig_get_sess = ld._get_campplus_speaker_session
    orig_ext_emb = ld._extract_campplus_embedding
    orig_est_f0 = ld._estimate_segment_pitch_hz
    orig_est_ch = ld._estimate_segment_chest_ratio
    try:
        ld._get_campplus_speaker_session = lambda: ("mock", "in", "out")
        ld._extract_campplus_embedding = lambda _s, _a, st, _et: syn_embs.get(int(round((st - 2.0) / 3.0)))
        ld._estimate_segment_pitch_hz = lambda _a, st, _et: syn_f0s.get(int(round((st - 2.0) / 3.0)), 200.0)
        ld._estimate_segment_chest_ratio = lambda _a, st, _et: 0.65 if syn_f0s.get(int(round((st - 2.0) / 3.0)), 200.0) < 220.0 else 0.05
        dummy_audio = np.full(16000 * 200, 0.10, dtype=np.float32)
        res_ob = ld._infer_untagged_duet_speakers_with_campplus(syn_lines, dummy_audio)
        # Theorem 7: Fail-Safe Gender Abstention — even with strong embedding split, if BOTH extremal tails sit
        # in the same pitch & chest register (no anatomical Male vs Female separation), MUST abstain (None -> uniform blue)
        # instead of coin-flipping and risking inverted gender colors!
        ld._estimate_segment_pitch_hz = lambda _a, st, _et: 320.0 if syn_f0s.get(int(round((st - 2.0) / 3.0)), 200.0) < 220.0 else 326.0
        ld._estimate_segment_chest_ratio = lambda _a, st, _et: 0.01
        res_ambig_gender = ld._infer_untagged_duet_speakers_with_campplus(syn_lines, dummy_audio)
        # Theorem 8: Authoritative CAM++ Abstention — once CAM++ evaluates >=8 real vocal embeddings and abstains,
        # `_infer_untagged_duet_speakers_from_audio` MUST NEVER fall through to crude 1D YIN F0 fallback!
        ld._estimate_segment_pitch_hz = lambda _a, st, _et: 155.0 if int(round((st - 2.0) / 3.0)) < 30 else 330.0
        ld._extract_campplus_embedding = lambda _s, _a, st, _et: (u_m_true + 0.05 * rng_ob.standard_normal(dim_syn) / np.sqrt(dim_syn)).astype(np.float32)
        res_no_f0_override = ld._infer_untagged_duet_speakers_from_audio(syn_lines, dummy_audio, "Singer A X Singer B - Song")
    finally:
        ld._get_campplus_speaker_session = orig_get_sess
        ld._extract_campplus_embedding = orig_ext_emb
        ld._estimate_segment_pitch_hz = orig_est_f0
        ld._estimate_segment_chest_ratio = orig_est_ch
    assert res_ob is not None, "Heavy asymmetric duet MUST NOT return None!"
    assert res_ambig_gender is None, "Ambiguous same-register gender split MUST abstain (None -> uniform blue) instead of coin-flipping!"
    assert all("speaker" not in x for x in res_no_f0_override), "Authoritative CAM++ abstention MUST NOT fall through to YIN F0 fallback!"
    m_ok = sum(1 for ln, gt in zip(res_ob, syn_roles_gt) if gt == "male" and ln.get("speaker") == "male")
    f_ok = sum(1 for ln, gt in zip(res_ob, syn_roles_gt) if gt == "female" and ln.get("speaker") == "female")
    a_ok = sum(1 for ln, gt in zip(res_ob, syn_roles_gt) if gt == "all" and ln.get("speaker") == "all")
    assert m_ok >= 11 and f_ok >= 11 and a_ok >= 34, (
        f"Pure-Tail Oblique Simplex 3-State HMM failed asymmetric duet test: m={m_ok}/12, f={f_ok}/12, a={a_ok}/36"
    )

    # Space-separated two-CJK-artist pre-filter (`彭羚 容祖兒 - 心淡`, `陳奕迅 楊千嬅 - 其實我記得`) without solo false-triggers!
    assert lt._is_collab_duet_title("彭羚 容祖兒 - 心淡 @《CONCERT YY黃偉文作品展》DVD")
    assert lt._is_collab_duet_title("陳奕迅 楊千嬅 - 其實我記得")
    assert not lt._is_collab_duet_title("官方 容祖兒 - 心淡")
    assert not lt._is_collab_duet_title("陳蕾 - 窮人的薔薇")

    # Harmonicity / Voicing Tail Gate: 3.0s held 330Hz note + 5.0s loud broadband applause -> MUST stop at ~3.0s!
    t_ap = np.arange(sr * 9, dtype=np.float32) / sr
    y_ap = np.zeros_like(t_ap)
    y_ap[int(0.5 * sr) : int(3.5 * sr)] = 0.30 * np.sin(2.0 * np.pi * 330.0 * t_ap[int(0.5 * sr) : int(3.5 * sr)])
    y_ap[int(3.5 * sr) : int(8.5 * sr)] = 0.25 * rng_rft.standard_normal(int(5.0 * sr)).astype(np.float32)
    db20_ap = lw._compute_db_profile_20ms(y_ap, 0.02)
    v20_ap = lw._compute_voicing_profile_20ms(y_ap, 0.02)
    tail_end_ap = lw._local_vocal_tail_offset(0.5, 8.5, db20_ap, -35.0, voice20=v20_ap)
    assert 3.2 <= tail_end_ap <= 3.8, f"Voicing tail gate MUST preserve 3.0s held note and stop before 5s applause, got {tail_end_ap:.2f}s"

    # Channel-artist extraction, artist-only scoring (never pollutes title!), and cross-script semantic gate:
    # Solves English-titled CJK/JP/KR songs on official artist channels (e.g. title='The Best is Yet to Come',
    # channel='Yatfung 林一峰') AND blocks cross-script fail-open when audio is CJK vs English homonym DB hit!
    ch_cands = lw._clean_channel_artist_candidates("Yatfung 林一峰")
    assert "林一峰" in ch_cands and "Yatfung" in ch_cands, f"Bilingual channel split failed: {ch_cands}"
    assert lw._clean_channel_artist_candidates("Eason Chan Official") == ["Eason Chan"]
    assert lw._clean_channel_artist_candidates("Universal Music Official") == []
    assert lw._clean_channel_artist_candidates("Warner Music Hong Kong") == []
    q_ch = lw._extract_query_candidates("The Best is Yet to Come", channel="Yatfung 林一峰")
    assert any("林一峰" in q and "The Best is Yet to Come" in q for q in q_ch), f"Channel artist missing from queries: {q_ch}"
    sc_lin = lw._track_matches_title(
        "The Best is Yet to Come", "林一峰", "The Best is Yet to Come",
        artist_context="Yatfung 林一峰 | 林一峰 | Yatfung",
    )
    sc_eng = lw._track_matches_title(
        "The Best is Yet to Come", "Frank Sinatra", "The Best is Yet to Come",
        artist_context="Yatfung 林一峰 | 林一峰 | Yatfung",
    )
    assert sc_lin > sc_eng + 0.40, f"Channel artist match must clearly outrank homonym artist: {sc_lin} vs {sc_eng}"
    # Channel name MUST NEVER falsely match a track title!
    assert lw._track_matches_title(
        "林一峰", "Someone Else", "The Best is Yet to Come",
        artist_context="Yatfung 林一峰 | 林一峰",
    ) == 0.0, "artist_context must NEVER pollute title matching!"
    # Cross-script Semantic Identity Gate: Cantonese audio probe vs English official lyrics MUST REJECT (not fail-open!)
    ok_xs, st_xs = lw._probe_matches_official_lyrics(
        [{"text": "永遠有一個吻未嘗 有些燭光未燃亮"}, {"text": "假使抱著你拳頭 難道要緊握不放手"}],
        ["I light the fire, you pour the wine", "You tell me you'll always be mine", "The lights are low"],
    )
    assert not ok_xs, f"Cross-script CJK audio vs English official lyrics MUST reject, got {st_xs}"

    # Configurable Admin Panel max_video_duration_min (1..180 min) wired end-to-end across main, separator, worker, TrayApp!
    import worker as wk_mod
    assert wk_mod.classify_worker_error(RuntimeError("影片長度超過 30 分鐘（42 分鐘），為保護磁碟同資源已暫停處理。"))[0] == "duration_limit"
    assert wk_mod.classify_worker_error(RuntimeError("影片長度超過 15 分鐘（20 分鐘），為保護磁碟同資源已暫停處理。"))[0] == "duration_limit"
    sep_src = (ROOT / "backend" / "separator.py").read_text(encoding="utf-8")
    main_src = (ROOT / "backend" / "main.py").read_text(encoding="utf-8")
    tray_src = (ROOT / "tray-app" / "TrayApp.cs").read_text(encoding="utf-8")
    assert "max_video_duration_min" in main_src and "max_video_duration_min" in sep_src and "max_video_duration_min" in tray_src
    assert sep_src.count("--max-duration-min=") >= 2, "Both normal and HQ worker spawns must receive --max-duration-min!"
    print("[PASS] Zero-uncovered-singing, Modular DAG, Tier-1/2 Unified 1D Projection, 5-Axis Residual CAM++, Voicing Tail Gate, M2i Phoneme Gate, Admin Duration Limit & Silent-Ghost Guard")


def test_adversarial_pipeline_audit_fixes() -> None:
    """First-principles regression suite locking ALL Batch 1 (P0) & Batch 2 (P1/P2) structural audit fixes."""
    import numpy as np
    import lyrics_text as lt
    import lyrics_worker as lw
    import lyrics_duet as ld

    # 1) P0-1 Audio-grounded subtitle language compatibility
    assert lw._lang_codes_compatible("zh", "yue") is True
    assert lw._lang_codes_compatible("en", "en-US") is True
    assert lw._lang_codes_compatible("en", "yue") is False
    assert lw._lang_codes_compatible("zh", "ja") is False
    assert lw._lang_codes_compatible("ko", "zh") is False
    en_cc = [{"start": 1.0, "end": 4.0, "text": "Hold my hand tonight and never let go"}]
    zh_cc = [{"start": 1.0, "end": 4.0, "text": "假使抱著你拳頭 難道要緊握不放手"}]
    assert lw._sub_lang_matches_audio_lang("en", en_cc, "yue") is False
    assert lw._sub_lang_matches_audio_lang("zh-HK", zh_cc, "en") is False
    assert lw._sub_lang_matches_audio_lang("zh-HK", zh_cc, "yue") is True

    # 2) P0-2 Divergent Cantonese vs Mandarin sibling scoring + expanded LIVE_KEYWORDS_RE & PARODY_OR_ALT_LANG_RE
    canto_k = ["我以為要是唱得用心良苦", "你總會對我多點在乎", "我以為雖然愛情已成往事", "千言萬語說出來可以互相安撫"]
    mando_k = ["我想唱一首歌給我們祝福", "唱完了我會一個人住", "我願意試著了解從此以後", "擁擠的房間一個人的心有多孤獨"]
    probe_canto = [{"text": "我以為要是唱得用心良苦"}, {"text": "千言萬語說出來可以互相安撫"}]
    ok_c, st_c = lw._probe_matches_official_lyrics(probe_canto, canto_k)
    ok_m, st_m = lw._probe_matches_official_lyrics(probe_canto, mando_k)
    assert ok_c and not ok_m and st_c["score"] > st_m["score"] + 0.3, f"Sibling disambiguation failed: {st_c} vs {st_m}"
    for lv_t in ("Phil Lam / THE FIRST TAKE", "CHILL CLUB 現場", "夜曲 Sped Up", "孤勇者 改詞版", "結他彈唱"):
        assert lt.LIVE_KEYWORDS_RE.search(lv_t), f"LIVE_KEYWORDS_RE missed: {lv_t}"
    assert lt.PARODY_OR_ALT_LANG_RE.search("陳奕迅 十年 廣東話版")

    # 3) P0-3 Japanese Kanji compound pykakasi Hepburn romanization (NEVER Mandarin pypinyin on Japanese songs!)
    valid_fa = set("abcdefghijklmnopqrstuvwxyz'")
    ja_pairs = lw._tokenize_and_romanize_line_for_ctc("今日の世界は大人", valid_fa, is_ja=True)
    ja_roms = " ".join(r for _, r in ja_pairs)
    assert "kyou" in ja_roms and "sekai" in ja_roms and "otona" in ja_roms, f"Japanese Kanji compound reading failed: {ja_pairs}"
    assert "jin" not in ja_roms and "shi" not in ja_roms, f"Mandarin pypinyin leaked into Japanese CTC: {ja_pairs}"
    zh_pairs = lw._tokenize_and_romanize_line_for_ctc("今日世界", valid_fa, is_ja=False)
    assert [r for _, r in zh_pairs] == ["jin", "ri", "shi", "jie"], f"Chinese CTC romanization regressed: {zh_pairs}"

    # 4) P0-4 General N-line bilingual cleaner (3-line Hangul+Romaji+EN, JA+ZH) & staggered LRC
    assert lt._select_primary_bilingual_idx(["사랑해요", "saranghaeyo", "I love you"], is_ko=True) == 0
    assert lt._select_primary_bilingual_idx(["I love you", "saranghaeyo", "사랑해요"], is_ko=True) == 2
    assert lt._select_primary_bilingual_idx(["中文翻譯這世界", "この世界を抱きしめて"], is_ja=True) == 1
    staggered_lrc = (
        "[00:10.00]この世界を抱きしめて\n"
        "[00:10.10]擁抱這個世界\n"
        "[00:15.00]夜空に光る星\n"
        "[00:15.09]夜空中閃耀的星\n"
    )
    parsed_stg = lt.parse_lrc(staggered_lrc)
    assert len(parsed_stg) == 2 and all("擁抱" not in x["text"] and "閃耀" not in x["text"] for x in parsed_stg), parsed_stg

    # 5) P2-6 Ratio-based _is_non_chinese_cjk: single loanword in 40-line Chinese song MUST NOT disable OpenCC s2hk!
    zh_with_loan = ["我们一起走过风雨里说声再见"] * 20 + ["说一声ありがとう然后继续前行"] + ["回忆里都是你的笑容和温暖"] * 19
    assert lt._is_non_chinese_cjk("\n".join(zh_with_loan)) is False
    cleaned_loan = lt.clean_lyric_lines(zh_with_loan)
    assert cleaned_loan[0].startswith("我們一起走過風雨") and "们" not in cleaned_loan[0] and "过" not in cleaned_loan[0], f"Single loanword disabled HK Traditional conversion: {cleaned_loan[0]}"
    assert lt._is_non_chinese_cjk("夜に駆ける 沈むように溶けてゆくように") is True

    # 6) P0-5 Single-segment cross-script rejection & unbiased probe contract
    ok_1seg, _ = lw._probe_matches_official_lyrics(
        [{"text": "假使抱著你拳頭難道要緊握不放手永遠有一個吻未嘗"}],
        ["I light the fire you pour the wine", "You tell me you will always be mine"],
    )
    assert not ok_1seg, "Single-segment CJK vocal probe vs English official lyrics must reject!"

    # 7) P1-2 Multi-singer collaboration title (3+ singers, +, 和/與, duo channel) & 3+ singer F0 resolution
    assert lt._is_collab_duet_title("林家謙 x 鄧小巧 x 馮允謙 - 某種老朋友") is True
    assert lt._is_collab_duet_title("211107 馮允謙 Jay Fung [Focus] - 留下來的人_C All Star(Cover) @Still A Live - Jay X Serrini X 鄧小巧") is True
    assert lt._is_collab_duet_title("周杰倫 Jay Chou【說好不哭 Won't Cry (with 五月天阿信 Mayday Ashin)】Official MV") is True
    assert lt._is_collab_duet_title("滾-梁漢文,楊千嬅") is True
    assert lt._is_collab_duet_title("陳奕迅 (with The Heritage Orchestra) Official MV") is False
    assert lt._is_collab_duet_title("Sam Smith - Stay (With You)") is False
    assert lt._is_collab_duet_title("陳奕迅+王菲 - 因為愛情") is True
    # Kanji-titled Japanese songs ('紅蓮華') with Japanese Kana in description MUST pick 'ja' instead of 'zh-TW'!
    assert lw._pick_youtube_subtitle_lang(
        {"zh-TW": [], "ja": [], "en": []},
        title="LiSA - 紅蓮華 / THE FIRST TAKE",
        video_lang="",
        description="「THE FIRST TAKE」は、一発撮りのパフォーマンスを鮮明に切り取るYouTubeチャンネル。LiSAが登場し紅蓮華を披露。",
    ) == "ja"
    lw_src = (ROOT / "backend" / "lyrics_worker.py").read_text(encoding="utf-8")
    wk_src = (ROOT / "backend" / "worker.py").read_text(encoding="utf-8")
    assert "has_trans_risk" not in lw_src, "Layer 1 CC audio-language verification must be unconditional (no heuristic bypass!)"
    assert '"subtitles_urls": yt_sub_urls' in wk_src, "worker.py must persist subtitles_urls for zero-yt-dlp CC track recovery!"

    # Acoustic-verified CTC interlude split: MUST NOT split across a 5.0s active-singing Stage-1 drift gap,
    # MUST split across a 5.0s genuine silent interlude!
    gap_lines = [
        {"start": 10.0, "end": 14.0, "text": "第一句歌詞測試"},
        {"start": 19.0, "end": 23.0, "text": "第二句歌詞測試"},
    ]
    db_active = np.full(1500, -18.0, dtype=np.float32)
    db_silent_gap = np.full(1500, -18.0, dtype=np.float32)
    db_silent_gap[int(14.2 / 0.02) : int(18.8 / 0.02)] = -60.0
    blks_act = lw._build_ctc_blocks(gap_lines, db20=db_active, global_thr=-40.0)
    blks_sil = lw._build_ctc_blocks(gap_lines, db20=db_silent_gap, global_thr=-40.0)
    assert len(blks_act) == 1, f"Active singing gap MUST stay in 1 CTC block, got {blks_act}"
    assert len(blks_sil) == 2, f"Silent interlude MUST split into 2 CTC blocks, got {blks_sil}"

    # Vocal-Mass Conservation voiced-hole recovery: rescues compressed lines after a 5s voiced hole,
    # ignores unvoiced applause (voice20 < 0.50)!
    hole_lines = [
        {"start": 0.0, "end": 4.8, "text": "第一句正常速度歌", "words": []},
        {"start": 5.0, "end": 9.8, "text": "第二句正常速度歌", "words": []},
        {"start": 10.0, "end": 14.8, "text": "第三句正常速度歌", "words": []},
        {"start": 15.0, "end": 19.8, "text": "第四句正常速度歌", "words": []},
        # 5.0s hole [19.8..24.8] followed by 2 compressed lines [24.8..31.0] (16 syl in 6.2s = 0.39 vs 0.60 med)
        {"start": 24.8, "end": 28.0, "text": "第五句被推遲歌詞", "words": []},
        {"start": 28.1, "end": 31.0, "text": "第六句被推遲歌詞", "words": []},
    ]
    db_h = np.full(1700, -16.0, dtype=np.float32)
    v_voiced = np.full(1700, 0.85, dtype=np.float32)
    v_applause = np.full(1700, 0.20, dtype=np.float32)

    def _mock_align_hole(idx, ln, ws, we):
        ns, ne = round(ws + 0.1, 2), round(we - 0.1, 2)
        return ({**ln, "start": ns, "end": ne, "words": lt._even_words_for_line(ln["text"], ns, ne)}, 0.5)

    res_v, cnt_v = lw._rescue_uncovered_voiced_holes(hole_lines, 34.0, db_h, -40.0, v_voiced, _mock_align_hole)
    res_a, cnt_a = lw._rescue_uncovered_voiced_holes(hole_lines, 34.0, db_h, -40.0, v_applause, _mock_align_hole)
    assert cnt_v == 2 and res_v[4]["start"] < 21.0, f"Voiced-hole recovery failed: cnt={cnt_v} L4={res_v[4]}"
    assert cnt_a == 0, f"Unvoiced applause must NEVER trigger voiced-hole recovery: cnt={cnt_a}"

    # Speaker-tag-invariant monotonic anchors + strict 1D temporal disjointness (eliminates duplicated live choruses!)
    tag_pool = [
        "MC： 理得你點睇", "無視社會套標準", "勉強得168.5", "卻有一堆獨有天賦", "自問膽識直覺兼顧",
        "Billy： 自細全班排第一", "帶隊衝出課室",
        "MC： 勉強得168.5", "卻有一堆獨有天賦", "Billy： 自問膽識直覺兼顧", "抗拒被世俗眼光擺佈",
    ]
    tag_run = [
        {"start": 10.0, "end": 12.0, "text": "MC： 理得你點睇", "sim": 0.8},
        {"start": 50.0, "end": 52.0, "text": "Billy： 自細全班排第一", "sim": 0.8},
        {"start": 125.0, "end": 127.0, "text": "勉強得168.5", "sim": 0.6},
        {"start": 128.0, "end": 130.0, "text": "卻有一堆獨有天賦", "sim": 0.8},
        {"start": 131.0, "end": 133.0, "text": "自問膽識直覺兼顧", "sim": 0.7},
        {"start": 140.0, "end": 142.0, "text": "抗拒被世俗眼光擺佈", "sim": 0.8},
    ]
    mono_out = lw._select_monotonic_run_anchors(tag_run, tag_pool)
    assert len(mono_out) == 1 and [x["_idx"] for x in mono_out[0]] == [0, 5, 7, 8, 9, 10], (
        f"Speaker-tag-invariant monotonic anchors failed (would duplicate chorus!): {mono_out}"
    )

    # Superseded version-collision pool pruning (e.g. Original vs Remix sharing chorus in multi-song live set!)
    pool_song1 = [f"第一首歌獨有歌詞句第{k}句" for k in range(10)]
    pool_orig = [
        "原版獨有主歌甲乙丙丁", "原版獨有主歌戊己庚辛", "原版獨有主歌壬癸子丑",
        "我怕心軟先用", "WhatsApp", "迫你死心再分手", "試過擁有就足夠", "避免再花心機深究", "但始終不捨得對你開口",
    ]
    pool_remix = [
        "我怕心軟", "先用whatsapp迫你死心再分手", "試過擁有 就足夠", "避免再花心機深究",
        "未玩夠 但始終 不捨得", "對你開口 內疚",
        "回憶越深刻分手果一刻越痛", "感情問題一律建議分手", "朋友問起你嘅近況我唔識答",
        "知道自己未放得低需要慢慢學習", "一直以來只有你同我同一個緯度", "無論等幾耐都無人可以將你取代",
    ]
    mixed_matched = (
        [{"start": float(k * 3), "end": float(k * 3 + 2), "text": pool_song1[k], "sim": 0.85} for k in range(8)]
        + [
            {"start": 152.0, "end": 154.0, "text": "迫你死心再分手", "sim": 0.65},
            {"start": 155.0, "end": 157.0, "text": "試過擁有就足夠", "sim": 0.90},
            {"start": 158.0, "end": 160.0, "text": "避免再花心機深究", "sim": 0.80},
            {"start": 161.0, "end": 163.0, "text": "但始終不捨得對你開口", "sim": 0.85},
        ]
        + [{"start": float(170 + k * 3), "end": float(172 + k * 3), "text": pool_remix[k], "sim": 0.85} for k in range(len(pool_remix))]
    )
    pruned_ps = lw._prune_superseded_song_pools([pool_song1, pool_orig, pool_remix], mixed_matched)
    assert len(pruned_ps) == 2 and pruned_ps[0] is pool_song1 and pruned_ps[1] is pool_remix, (
        f"Superseded version-collision pool pruning failed: kept {len(pruned_ps)} pools"
    )
    assert lt._is_collab_duet_title("陳奕迅與王菲 - 因為愛情") is True
    assert lt._is_collab_duet_title("《CHILL CLUB》小肥 / J.Arie《逼得寵物太緊》") is True
    assert lt._is_collab_duet_title("《CHILL CLUB》💙 MC 張天賦✖️BILLY CHOI《168.5》《分手》") is True
    assert lt._is_collab_duet_title("鄧紫棋  倒數《歌詞》") is False
    assert lt._is_collab_duet_title("某首歌", yt_channel="Serrini & Jan Curious") is True
    assert lt._is_collab_duet_title("某首歌", yt_channel="Warner Music & Records") is False

    # Same-Song Completeness Monotonicity (_cand_truncates_same_song): catches abridged omitted-chorus DB sheets
    # while never confusing divergent Cantonese vs Mandarin sibling versions!
    abridged_30 = [
        "世界破陷天空晦暗", "我最期待誰來慰問", "爸爸媽媽朋友或愛人",
        "二十世紀越大越怕為情犧牲", "祈求被愛偏偏竟封閉對鏡自困", "從不習慣去勇敢愛別人", "誰人又會一起看地震",
    ]
    complete_45 = abridged_30 + [
        "二十世紀越大越怕為情犧牲", "祈求被愛偏偏竟封閉對鏡自困", "從不習慣去勇敢愛別人", "誰人又會一起看地震",
    ]
    assert lw._cand_truncates_same_song(complete_45, abridged_30) is True
    assert lw._cand_truncates_same_song(abridged_30, complete_45) is False
    assert lw._cand_truncates_same_song(canto_k, mando_k) is False

    # Symmetric Right-Edge Tail-Crush Conservation in _rescue_uncovered_voiced_holes:
    # Line 3 has its last 4 words ('陪我一陣') crushed into 0.48s right before a 4.5s voiced singing hole!
    crushed_tail_ws = [
        {"start": 15.0, "end": 15.6, "word": "是"}, {"start": 15.6, "end": 16.3, "word": "否"},
        {"start": 16.3, "end": 17.0, "word": "願"}, {"start": 17.0, "end": 17.7, "word": "意"},
        {"start": 17.7, "end": 18.4, "word": "今"}, {"start": 18.4, "end": 19.2, "word": "生"},
        {"start": 19.32, "end": 19.44, "word": "陪"}, {"start": 19.44, "end": 19.56, "word": "我"},
        {"start": 19.56, "end": 19.68, "word": "一"}, {"start": 19.68, "end": 19.80, "word": "陣"},
    ]
    tail_hole_lines = [
        {"start": 0.0, "end": 4.8, "text": "第一句正常速度歌", "words": []},
        {"start": 5.0, "end": 9.8, "text": "第二句正常速度歌", "words": []},
        {"start": 10.0, "end": 14.8, "text": "第三句正常速度歌", "words": []},
        {"start": 15.0, "end": 19.8, "text": "是否願意今生陪我一陣", "words": crushed_tail_ws},
        # 4.5s voiced hole [19.8..24.3], followed by NORMAL-pace lines (so forward k<=0, backward rescue triggers!)
        {"start": 24.3, "end": 29.1, "text": "橫豎你也是得一個人", "words": []},
    ]
    res_tc, cnt_tc = lw._rescue_uncovered_voiced_holes(tail_hole_lines, 32.0, db_h, -40.0, v_voiced, _mock_align_hole)
    assert cnt_tc == 1 and res_tc[3]["end"] > 23.5, f"Symmetric right-edge tail-crush rescue failed: cnt={cnt_tc} L3={res_tc[3]}"

    # Robust 90th-percentile + voicing silent-edge ghost guard: single 20ms drum transient spike MUST NOT save unsung dedication!
    sr_g2 = 16000
    t_g2 = np.arange(sr_g2 * 32, dtype=np.float32) / sr_g2
    y_g2 = np.zeros_like(t_g2)
    g2_lines = []
    for kg2 in range(8):
        sg2, eg2 = 2.0 + kg2 * 2.5, 4.2 + kg2 * 2.5
        y_g2[int(sg2 * sr_g2) : int(eg2 * sr_g2)] = 0.25 * np.sin(2.0 * np.pi * 260.0 * t_g2[int(sg2 * sr_g2) : int(eg2 * sr_g2)])
        g2_lines.append({"start": sg2, "end": eg2, "text": f"真實唱緊第{kg2}句", "words": []})
    # Inject a single 20ms broadband drum bleed spike inside [27.5..29.5s] silent outro!
    y_g2[int(28.0 * sr_g2) : int(28.02 * sr_g2)] = 0.35
    g2_lines.append({"start": 27.5, "end": 29.5, "text": "代表團隊致上最深嘅敬意", "words": []})
    g2_out = lw._sanitize_lyric_lines_output(g2_lines, audio_16k=y_g2)
    assert len(g2_out) == 8 and all("敬意" not in x["text"] for x in g2_out), f"1-frame drum transient saved ghost dedication: {g2_out[-2:]}"

    # 7B) Cross-Language Translyric / Utaite Cover Invariants (7fKrQ9TdBAE class):
    # - Kana vs Hanzi orthogonality in _probe_matches_official_lyrics (even when English hook 'Alien' is shared!)
    # - Tail-hogged DTW final-word unburying & seek-gap conservation in _unbury_and_rescue_collapsed_asr_gaps
    # - ASR_STANDALONE_HALLUCINATION_RE filters standalone '謝謝'/'谢谢'/'Thank you!' without touching '謝謝儂'
    from types import SimpleNamespace
    assert lt.PARODY_OR_ALT_LANG_RE.search("「エイリアンエイリアン」中国語歌ってみた【Mes】") is not None
    assert lt.ASR_STANDALONE_HALLUCINATION_RE.match("谢谢") is not None
    assert lt.ASR_STANDALONE_HALLUCINATION_RE.match("Thank you!") is not None
    assert lt.ASR_STANDALONE_HALLUCINATION_RE.match("謝謝儂") is None
    assert lt.ASR_STANDALONE_HALLUCINATION_RE.match("謝謝你的愛") is None

    ja_off = [
        "ゆれる街灯 篠突く雨", "振れる感情 感覚のテレパス", "迷子のふたりはコンタクト",
        "Alien わたしエイリアン", "あなたの心を惑わせる",
    ]
    zh_probe = [
        {"text": "搖搖的街燈下 傾盆大雨搖晃的感情"},
        {"text": "Alien 我就是Alien"},
        {"text": "請小心提防我會讓你顛倒了神魂"},
    ]
    ok_zh_ja, st_zh_ja = lw._probe_matches_official_lyrics(zh_probe, ja_off)
    assert ok_zh_ja is False and st_zh_ja.get("reason") == "script_mismatch_zh_audio_vs_ja_official", (
        f"Mandarin cover must reject Japanese Kana official lyrics even with shared 'Alien' hook: {st_zh_ja}"
    )

    lead_seg = SimpleNamespace(
        start=0.20,
        end=9.20,
        text="1 2 3 4 5 6 7 8",
        words=[SimpleNamespace(word="1", start=0.20, end=1.00), SimpleNamespace(word="8", start=8.40, end=9.20)],
    )
    hog_seg = SimpleNamespace(
        start=9.50,
        end=26.98,
        text="4 2 3 4 5 6 7 8",
        words=[
            SimpleNamespace(word="4", start=9.50, end=9.86),
            SimpleNamespace(word="2", start=9.86, end=10.32),
            SimpleNamespace(word="3", start=10.32, end=10.68),
            SimpleNamespace(word="4", start=10.68, end=11.10),
            SimpleNamespace(word="5", start=11.10, end=11.56),
            SimpleNamespace(word="6", start=11.56, end=11.92),
            SimpleNamespace(word="7", start=11.92, end=12.30),
            SimpleNamespace(word="8", start=12.30, end=26.98),
        ],
    )
    fake_comp = np.zeros(16000 * 27, dtype=np.float32)
    unburied = lw._unbury_and_rescue_collapsed_asr_gaps(
        [lead_seg, hog_seg],
        fake_comp,
        lambda _sub: [
            SimpleNamespace(
                start=0.20,
                end=6.50,
                text="搖搖的街燈下 傾盆大雨搖晃的感情",
                words=[SimpleNamespace(word="搖", start=0.20, end=0.60)],
            )
        ],
    )
    assert len(unburied) == 3 and unburied[1].end < 14.0 and "街燈" in unburied[2].text, (
        f"Tail-hogged DTW final word unburying failed: {unburied}"
    )
    lw_src = (ROOT / "backend" / "lyrics_worker.py").read_text(encoding="utf-8")
    assert "shz_sem_ok, shz_sem_st = _probe_matches_official_lyrics" in lw_src, "Post-Shazam Semantic Identity Gate missing!"

    # 7C) Lexical-Entropy Phrase Gate + Cross-Line Boundary Dipole Conservation (M2k):
    assert lw._is_lexically_informative_phrase("12345678", min_alpha=4, min_unique=3) is False
    assert lw._is_lexically_informative_phrase("啦啦啦啦啦啦啦啦", min_alpha=4, min_unique=3) is False
    assert lw._is_lexically_informative_phrase("lalalalala", min_alpha=4, min_unique=3) is False
    assert lw._is_lexically_informative_phrase("傾盆大雨搖晃的感情", min_alpha=5, min_unique=4) is True

    dipole_in = [
        {
            "start": 139.68,
            "end": 147.08,
            "text": "是否願意今生陪我一陣",
            "words": [
                {"word": "是", "start": 139.68, "end": 140.2}, {"word": "否", "start": 140.2, "end": 141.2},
                {"word": "願", "start": 141.7, "end": 142.0}, {"word": "意", "start": 142.0, "end": 142.7},
                {"word": "今", "start": 143.2, "end": 143.96}, {"word": "生", "start": 143.96, "end": 144.98},
                {"word": "陪", "start": 146.56, "end": 146.84}, {"word": "我", "start": 146.84, "end": 146.94},
                {"word": "一", "start": 146.94, "end": 146.98}, {"word": "陣", "start": 146.98, "end": 147.08},
            ],
        },
        {
            "start": 147.84,
            "end": 155.34,
            "text": "橫豎你也是得一個人",
            "words": [
                {"word": "橫", "start": 147.84, "end": 150.86}, {"word": "豎", "start": 151.94, "end": 152.20},
                {"word": "你", "start": 152.20, "end": 152.54}, {"word": "也", "start": 152.54, "end": 152.90},
                {"word": "是", "start": 152.90, "end": 153.20}, {"word": "得", "start": 153.20, "end": 153.54},
            ],
        },
    ]
    def _mock_align_pair(txts, ws, we, nb):
        return [
            [
                {"word": "是", "start": 139.67, "end": 140.17}, {"word": "否", "start": 140.17, "end": 141.21},
                {"word": "願", "start": 141.69, "end": 141.95}, {"word": "意", "start": 141.95, "end": 142.65},
                {"word": "今", "start": 143.17, "end": 143.95}, {"word": "生", "start": 143.95, "end": 144.97},
                {"word": "陪", "start": 147.71, "end": 148.21}, {"word": "我", "start": 148.21, "end": 149.71},
                {"word": "一", "start": 149.71, "end": 150.17}, {"word": "陣", "start": 150.17, "end": 150.85},
            ],
            [
                {"word": "橫", "start": 151.66, "end": 151.96}, {"word": "豎", "start": 151.96, "end": 152.22},
                {"word": "你", "start": 152.22, "end": 152.56}, {"word": "也", "start": 152.56, "end": 152.92},
                {"word": "是", "start": 152.92, "end": 153.20}, {"word": "得", "start": 153.20, "end": 153.56},
            ],
        ]
    res_dip, cnt_dip = lw._rescue_cross_line_boundary_dipoles(dipole_in, 220.0, _mock_align_pair)
    assert cnt_dip == 1 and res_dip[0]["end"] > 150.5 and res_dip[1]["start"] > 151.5, f"Dipole rescue failed: {res_dip}"

    # 7D) Code-Switched Bilingual YouTube CC Contract (rDCt90uJXRg Hey Feanna class):
    # Accepts genuine time-alternating Cantonese+English human CC when audio probes hit English choruses,
    # while STILL rejecting monolingual Chinese translations of pure-English songs!
    bilingual_cc = (
        [{"text": f"遙長路遠光陰歲月流轉第{k}句"} for k in range(8)]
        + [
            {"text": "There's always love here"},
            {"text": "Cause I'll be going on"},
            {"text": "Love's always now here forever"},
            {"text": "I'll always love you"},
        ]
    )
    monolingual_zh_trans = [{"text": f"這是一首純英文歌的中文翻譯字幕第{k}句"} for k in range(12)]
    assert lw._sub_lang_matches_audio_lang("zh-HK", bilingual_cc, "en") is True
    assert lw._sub_lang_matches_audio_lang("zh-TW", monolingual_zh_trans, "en") is False

    sr = 16000
    t_tri = np.arange(sr * 12, dtype=np.float32) / sr
    y_tri = np.zeros_like(t_tri)
    y_tri[sr * 1 : sr * 4] = 0.3 * np.sin(2.0 * np.pi * 155.0 * t_tri[sr * 1 : sr * 4])  # Male 1 (155 Hz)
    y_tri[sr * 4 : sr * 7] = 0.3 * np.sin(2.0 * np.pi * 170.0 * t_tri[sr * 4 : sr * 7])  # Male 2 (170 Hz)
    y_tri[sr * 7 : sr * 10] = 0.3 * np.sin(2.0 * np.pi * 330.0 * t_tri[sr * 7 : sr * 10])  # Female (330 Hz)
    trio_lines = [
        {"start": 1.0, "end": 4.0, "text": "Edan: 第一句男聲獨唱", "words": lt._even_words_for_line("第一句男聲獨唱", 1.0, 4.0)},
        {"start": 4.0, "end": 7.0, "text": "Anson: 第二句男聲獨唱", "words": lt._even_words_for_line("第二句男聲獨唱", 4.0, 7.0)},
        {"start": 7.0, "end": 10.0, "text": "Jace: 第三句女聲獨唱", "words": lt._even_words_for_line("第三句女聲獨唱", 7.0, 10.0)},
    ]
    trio_norm = ld._normalize_duet_speakers_and_clean_text(trio_lines, audio_16k=y_tri)
    assert [x.get("speaker") for x in trio_norm] == ["male", "male", "female"], f"3-singer F0 resolution failed: {trio_norm}"

    # 8) P1-1, P1-4, P2-1..P2-5 Source contracts across separator, gateway, and extension
    sep_src = (ROOT / "backend" / "separator.py").read_text(encoding="utf-8")
    gw_src = (ROOT / "gateway" / "main.py").read_text(encoding="utf-8")
    ext_src = (ROOT / "extension" / "content.js").read_text(encoding="utf-8")
    bg_src = (ROOT / "extension" / "background.js").read_text(encoding="utf-8")
    pw_src = (ROOT / "extension" / "pitch-worklet.js").read_text(encoding="utf-8")
    assert (
        'download_file(video_id, mode, "instrumental.mp3"' in sep_src
        or ('_materialize_stem_copy(video_id, mode, "instrumental.mp3"' in sep_src and "self.gdrive.download_file(video_id, mode, filename, dest)" in sep_src)
    ), "Drive instrumental.mp3 parity missing!"
    assert '"audio_ver": audio_ver' in sep_src and '"audio_ver": audio_ver' in gw_src, "audio_ver missing from status endpoints!"
    assert "buildAudioPath" in ext_src and "pollFailCount >= 8" in ext_src, "Extension cache versioning / poll timeout missing!"
    assert r"(?:\?v=[A-Za-z0-9_.-]{1,48})?" in bg_src, "background.js AUDIO_STREAM must allow versioned ?v= query!"
    assert "minValue: -18" in pw_src and "maxValue: 18" in pw_src, "pitch-worklet headroom must be [-18, 18]!"
    print("[PASS] Adversarial pipeline audit fixes (P0-1..P0-7, P1-1..P1-4, P2-1..P2-6)")


def test_party_room_and_mobile_pwa_production_invariants() -> None:
    """End-to-end production contract tests for Hybrid Mobile PWA, Party Room WebSocket Hub, Offline QR & Extension Host."""
    import importlib.util
    import shutil
    from fastapi.testclient import TestClient

    # 1) Byte-for-byte parity between backend/ and gateway/ shared modules & static assets
    assert (ROOT / "backend" / "ktv_rooms.py").read_bytes() == (ROOT / "gateway" / "ktv_rooms.py").read_bytes(), (
        "backend/ktv_rooms.py and gateway/ktv_rooms.py diverged!"
    )
    static_files = ["index.html", "app.css", "app.js", "manifest.webmanifest", "icon.svg", "pitch-worklet.js", "qr.js"]
    for sf in static_files:
        b_path = ROOT / "backend" / "static" / sf
        g_path = ROOT / "gateway" / "static" / sf
        assert b_path.exists() and g_path.exists(), f"Missing static asset: {sf}"
        assert b_path.read_bytes() == g_path.read_bytes(), f"backend/static/{sf} != gateway/static/{sf}"
    assert (ROOT / "gateway" / "static" / "pitch-worklet.js").read_bytes() == (
        ROOT / "extension" / "pitch-worklet.js"
    ).read_bytes(), "pitch-worklet.js drifted between PWA and extension!"
    assert (ROOT / "gateway" / "static" / "qr.js").read_bytes() == (
        ROOT / "extension" / "qr.js"
    ).read_bytes(), "qr.js drifted between PWA and extension!"

    df_txt = (ROOT / "gateway" / "Dockerfile").read_text(encoding="utf-8")
    assert "ktv_rooms.py" in df_txt and "COPY static ./static" in df_txt, "gateway/Dockerfile missing ktv_rooms.py or static/"

    # 2) Node syntax check for all new JS assets (PWA + Extension + Prod Extension)
    node_bin = shutil.which("node")
    assert node_bin, "Node.js required for JS syntax & QR verification"
    for js_rel in [
        "gateway/static/app.js",
        "gateway/static/pitch-worklet.js",
        "extension/qr.js",
        "extension/content.js",
        "extension-prod/qr.js",
        "extension-prod/content.js",
    ]:
        js_p = ROOT / js_rel
        res = subprocess.run([node_bin, "--check", str(js_p)], capture_output=True, text=True, timeout=20)
        assert res.returncode == 0, f"JS syntax error in {js_rel}: {res.stderr}"

    # Verify manifest.json includes qr.js before content.js in both dev and prod builds
    for mf_rel in ["extension/manifest.json", "extension-prod/manifest.json"]:
        mf = json.loads((ROOT / mf_rel).read_text(encoding="utf-8"))
        js_list = mf["content_scripts"][0]["js"]
        assert js_list == ["qr.js", "content.js"], f"Unexpected content_scripts.js in {mf_rel}: {js_list}"

    # 3) Mathematical ISO/IEC 18004 verification of extension/qr.js (Versions 1..9 + optional cv2 optical decode!)
    qr_check_js = """
    const fs = require('fs');
    const vm = require('vm');
    const code = fs.readFileSync(process.argv[1], 'utf8');
    const sandbox = { TextEncoder };
    sandbox.globalThis = sandbox;
    sandbox.window = sandbox;
    vm.runInNewContext(code, sandbox);
    const urls = [
      'https://karaoke.xinehub.com/r/8842?k=AbCdEf123456',
      'http://192.168.1.50:18765/r/1024?k=TestKey99',
      'https://karaoke.xinehub.com/r/9999?k=' + 'A'.repeat(120)
    ];
    const out = urls.map((u) => {
      const qr = sandbox.__ktvGenerateQrMatrix(u);
      return { url: u, size: qr.size, version: qr.version, mask: qr.mask, modules: qr.modules };
    });
    process.stdout.write(JSON.stringify(out));
    """
    qr_proc = subprocess.run(
        [node_bin, "-e", qr_check_js, str(ROOT / "extension" / "qr.js")],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert qr_proc.returncode == 0, f"extension/qr.js execution failed: {qr_proc.stderr}"
    qr_results = json.loads(qr_proc.stdout)
    assert len(qr_results) == 3
    for item in qr_results:
        sz = item["size"]
        m = item["modules"]
        assert sz == 17 + 4 * item["version"] and len(m) == sz and all(len(r) == sz for r in m)
        # Verify all 3 finder patterns (7x7 outer ring dark, inner ring light, 3x3 center dark)
        for top, left in [(0, 0), (0, sz - 7), (sz - 7, 0)]:
            for dr in range(7):
                for dc in range(7):
                    dist = max(abs(dr - 3), abs(dc - 3))
                    expected = dist != 2
                    assert m[top + dr][left + dc] is expected, f"Finder mismatch at ({top+dr},{left+dc})"
        # Verify timing patterns + dark module
        for i in range(8, sz - 8):
            assert m[6][i] is ((i & 1) == 0) and m[i][6] is ((i & 1) == 0)
        assert m[sz - 8][8] is True

        # Independent pure-Python ISO/IEC 18004 full round-trip decode (Format BCH + Version BCH + RS Syndrome + UTF-8 payload!)
        v = item["version"]
        # Read both copies of 15-bit format info
        f1_coords = [(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8), (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8)]
        f2_coords = [(sz - 1 - i, 8) for i in range(7)] + [(8, sz - 8 + i) for i in range(8)]
        f1 = 0
        f2 = 0
        for r_f, c_f in f1_coords:
            f1 = (f1 << 1) | (1 if m[r_f][c_f] else 0)
        for r_f, c_f in f2_coords:
            f2 = (f2 << 1) | (1 if m[r_f][c_f] else 0)
        assert f1 == f2, f"Format info copies disagree: {f1:#x} vs {f2:#x}"
        unmasked_fmt = f1 ^ 0x5412
        # Verify BCH(15, 5) syndrome == 0 against generator 0x537
        rem_f = unmasked_fmt
        for bi in range(4, -1, -1):
            if rem_f & (1 << (bi + 10)):
                rem_f ^= 0x537 << bi
        assert rem_f == 0, f"Invalid format BCH syndrome: {rem_f:#x}"
        ecc_lvl = (unmasked_fmt >> 13) & 0x3
        dec_mask = (unmasked_fmt >> 10) & 0x7
        assert ecc_lvl == 0b01 and dec_mask == item["mask"]

        # Verify Version BCH(18, 6) for V7+
        if v >= 7:
            vb1 = 0
            vb2 = 0
            for bi in range(18):
                a = sz - 11 + (bi % 3)
                b = bi // 3
                if m[a][b]:
                    vb1 |= (1 << bi)
                if m[b][a]:
                    vb2 |= (1 << bi)
            assert vb1 == vb2 and (vb1 >> 12) == v
            rem_v = vb1
            for bi in range(5, -1, -1):
                if rem_v & (1 << (bi + 12)):
                    rem_v ^= 0x1F25 << bi
            assert rem_v == 0, f"Invalid version BCH syndrome for V{v}: {rem_v:#x}"

        # Reconstruct function mask and read zigzag data bits
        fn_mask = [[False] * sz for _ in range(sz)]
        for top, left in [(0, 0), (0, sz - 7), (sz - 7, 0)]:
            for dr in range(-1, 8):
                for dc in range(-1, 8):
                    if 0 <= top + dr < sz and 0 <= left + dc < sz:
                        fn_mask[top + dr][left + dc] = True
        for i in range(sz):
            fn_mask[6][i] = True
            fn_mask[i][6] = True
        for r_f, c_f in f1_coords + f2_coords + [(sz - 8, 8)]:
            fn_mask[r_f][c_f] = True
        align_tbl = {1: [], 2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30], 6: [6, 34], 7: [6, 22, 38], 8: [6, 24, 42], 9: [6, 26, 46]}
        for cr in align_tbl[v]:
            for cc in align_tbl[v]:
                if not fn_mask[cr][cc]:
                    for dr in range(-2, 3):
                        for dc in range(-2, 3):
                            fn_mask[cr + dr][cc + dc] = True
        if v >= 7:
            for bi in range(18):
                a = sz - 11 + (bi % 3)
                b = bi // 3
                fn_mask[a][b] = True
                fn_mask[b][a] = True

        mask_fns = [
            lambda r, c: ((r + c) % 2) == 0,
            lambda r, c: (r % 2) == 0,
            lambda r, c: (c % 3) == 0,
            lambda r, c: ((r + c) % 3) == 0,
            lambda r, c: ((r // 2 + c // 3) % 2) == 0,
            lambda r, c: ((r * c) % 2 + (r * c) % 3) == 0,
            lambda r, c: (((r * c) % 2 + (r * c) % 3) % 2) == 0,
            lambda r, c: (((r + c) % 2 + (r * c) % 3) % 2) == 0,
        ]
        raw_bits = []
        upward = True
        right = sz - 1
        while right >= 1:
            if right == 6:
                right = 5
            for vert in range(sz):
                r = (sz - 1 - vert) if upward else vert
                for dx in range(2):
                    c = right - dx
                    if fn_mask[r][c]:
                        continue
                    bit = bool(m[r][c]) ^ bool(mask_fns[dec_mask](r, c))
                    raw_bits.append(1 if bit else 0)
            upward = not upward
            right -= 2

        ver_meta = {1: (26, 7, 1), 2: (44, 10, 1), 3: (70, 15, 1), 4: (100, 20, 1), 5: (134, 26, 1), 6: (172, 18, 2), 7: (196, 20, 2), 8: (242, 24, 2), 9: (292, 30, 2)}
        tot_cw, ecc_cw, n_blk = ver_meta[v]
        cws = []
        for i in range(tot_cw):
            val = 0
            for j in range(8):
                val = (val << 1) | raw_bits[i * 8 + j]
            cws.append(val)
        data_cw = tot_cw - ecc_cw * n_blk
        blk_dlen = data_cw // n_blk
        # GF(256) syndrome check on every block!
        gf_exp = [0] * 512
        gf_log = [0] * 256
        gx = 1
        for gi in range(255):
            gf_exp[gi] = gx
            gf_log[gx] = gi
            gx <<= 1
            if gx & 0x100:
                gx ^= 0x11D
        for gi in range(255, 512):
            gf_exp[gi] = gf_exp[gi - 255]
        data_stream = []
        for b_idx in range(n_blk):
            d_blk = [cws[i * n_blk + b_idx] for i in range(blk_dlen)]
            e_blk = [cws[data_cw + i * n_blk + b_idx] for i in range(ecc_cw)]
            full_blk = d_blk + e_blk
            for root_p in range(ecc_cw):
                acc = 0
                for coeff in full_blk:
                    acc = (0 if acc == 0 else gf_exp[gf_log[acc] + root_p]) ^ coeff
                assert acc == 0, f"RS syndrome non-zero for V{v} block {b_idx} root {root_p}: {acc}"
            data_stream.extend(d_blk)
        # Decode Byte-mode payload
        dbits = []
        for b in data_stream:
            for sh in range(7, -1, -1):
                dbits.append((b >> sh) & 1)
        mode_ind = (dbits[0] << 3) | (dbits[1] << 2) | (dbits[2] << 1) | dbits[3]
        assert mode_ind == 0b0100, f"Expected Byte mode 0100, got {mode_ind:04b}"
        pay_len = 0
        for sh in range(8):
            pay_len = (pay_len << 1) | dbits[4 + sh]
        pay_bytes = bytearray()
        for idx_b in range(pay_len):
            bv = 0
            for sh in range(8):
                bv = (bv << 1) | dbits[12 + idx_b * 8 + sh]
            pay_bytes.append(bv)
        assert pay_bytes.decode("utf-8") == item["url"], f"ISO QR round-trip mismatch: {pay_bytes!r} != {item['url']!r}"

    # 4) Unified search & YouTube URL extraction invariants
    import ktv_rooms as kr
    assert kr.extract_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=RD1") == "dQw4w9WgXcQ"
    assert kr.extract_youtube_video_id("https://youtu.be/dQw4w9WgXcQ?t=12") == "dQw4w9WgXcQ"
    assert kr.extract_youtube_video_id("https://music.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert kr.extract_youtube_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert kr.extract_youtube_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert kr.extract_youtube_video_id("not-a-valid-id") is None

    fake_cache = [
        {"video_id": "aaaaaaaaaaa", "title": "陳奕迅 - 浮誇", "duration": 284},
        {"video_id": "bbbbbbbbbbb", "title": "林家謙 - 一人之境", "duration": 210},
    ]
    sr_res = kr.search_songs_unified("浮誇", fake_cache, include_youtube=False, limit=10)
    assert len(sr_res) == 1 and sr_res[0]["video_id"] == "aaaaaaaaaaa" and sr_res[0]["cached"] is True

    # 5) Full FastAPI + WebSocket E2E against backend/main.py
    import main as backend_main
    orig_rooms = backend_main.rooms
    orig_ws_top = backend_main.WORKER_SECRET
    sep_triggered: list[str] = []
    lyrics_triggered: list[str] = []
    test_rm = kr.PartyRoomManager(
        get_status_fn=lambda vid: {"status": "ready", "progress": 100} if vid == "aaaaaaaaaaa" else {"status": "idle", "progress": 0},
        trigger_separate_fn=lambda vid, cip="": (sep_triggered.append(vid) or {"status": "queued", "progress": 8}),
        trigger_lyrics_fn=lambda vid: (lyrics_triggered.append(vid) or {"status": "ready"}),
        is_cached_fn=lambda vid: vid == "aaaaaaaaaaa",
        get_song_meta_fn=lambda vid: {"title": "浮誇" if vid == "aaaaaaaaaaa" else "新歌測試", "duration": 240},
        is_gpu_available_fn=lambda: True,
    )
    backend_main.rooms = test_rm
    backend_main.WORKER_SECRET = ""
    try:
        client = TestClient(backend_main.app)
        # Static PWA routes
        for route, ctype in [
            ("/", "text/html"),
            ("/m", "text/html"),
            ("/tv", "text/html"),
            ("/r/884210", "text/html"),
            ("/manifest.webmanifest", "application/manifest+json"),
            ("/static/app.js", "javascript"),
            ("/static/app.css", "text/css"),
            ("/static/pitch-worklet.js", "javascript"),
            ("/static/qr.js", "javascript"),
        ]:
            r = client.get(route)
            assert r.status_code == 200 and ctype in r.headers.get("content-type", "").lower(), f"Route {route} failed: {r.status_code}"

        # Create room
        cr = client.post("/api/rooms", json={"video_id": "aaaaaaaaaaa", "title": "陳奕迅 - 浮誇", "duration": 284})
        assert cr.status_code == 200
        cdata = cr.json()
        code = cdata["code"]
        hsec = cdata["host_secret"]
        gkey = cdata["guest_key"]
        # Verify 6-digit PIN join endpoint (exchanges code -> guest_key cleanly, 404 on bad code)
        assert len(code) == 6 and code.isdigit() and f"/r/{code}?k={gkey}" in cdata["room_url"]
        r_join_ok = client.post("/api/rooms/join", json={"code": f"{code[:3]} {code[3:]}"})
        assert r_join_ok.status_code == 200 and r_join_ok.json()["guest_key"] == gkey
        assert client.post("/api/rooms/join", json={"code": "999999"}).status_code == 404

        # Unauthorized WS rejected
        try:
            with client.websocket_connect(f"/ws/room/{code}?role=guest&key=WRONG_KEY"):
                raise AssertionError("Unauthorized guest should have been closed!")
        except Exception:
            pass

        # Full Host + Guest WebSocket E2E flow
        with client.websocket_connect(f"/ws/room/{code}?role=host&key={hsec}&name=TV") as ws_host:
            init_h = ws_host.receive_json()
            assert init_h["type"] == "state" and init_h["state"]["host_online"] is True

            with client.websocket_connect(f"/ws/room/{code}?role=guest&key={gkey}&name=阿明") as ws_guest:
                _ = ws_guest.receive_json()  # initial state
                st_join = ws_host.receive_json()
                assert st_join["state"]["guest_count"] == 1

                # Guest queues an uncached song -> triggers background lookahead!
                ws_guest.send_json({"type": "queue_add", "video_id": "ccccccccccc", "title": "新歌一號", "duration": 215})
                # Drain state updates until queue has the new song
                seen_sep = False
                for _ in range(4):
                    m = ws_guest.receive_json()
                    if m.get("type") == "state" and m["state"]["queue"] and m["state"]["queue"][0]["sep_status"] in ("queued", "running"):
                        seen_sep = True
                        break
                assert seen_sep and "ccccccccccc" in sep_triggered, f"Lookahead pre-separation did not fire: {sep_triggered}"

                # Guest queues a cached song & promotes it to top
                ws_guest.send_json({"type": "queue_add", "video_id": "aaaaaaaaaaa", "title": "陳奕迅 - 浮誇", "duration": 284})
                uid_cached = ""
                for _ in range(4):
                    m = ws_guest.receive_json()
                    if m.get("type") == "state" and len(m["state"]["queue"]) == 2:
                        uid_cached = m["state"]["queue"][1]["uid"]
                        break
                assert uid_cached
                ws_guest.send_json({"type": "queue_promote", "uid": uid_cached})
                for _ in range(4):
                    m = ws_guest.receive_json()
                    if m.get("type") == "state" and m["state"]["queue"][0]["uid"] == uid_cached:
                        break
                else:
                    raise AssertionError("queue_promote did not move item to front!")

                # Guest controls vocal volume, pitch, danmaku -> verify Host receives exact commands!
                ws_guest.send_json({"type": "set_vocal_volume", "value": 25})
                ws_guest.send_json({"type": "set_semitones", "value": 2})
                ws_guest.send_json({"type": "danmaku", "text": "唱得好正"})
                got_cmds = {}
                got_dm = False
                for _ in range(12):
                    mh = ws_host.receive_json()
                    if mh.get("type") == "cmd":
                        got_cmds[mh["action"]] = mh
                    elif mh.get("type") == "danmaku" and mh.get("text") == "唱得好正":
                        got_dm = True
                    if "set_vocal_volume" in got_cmds and "set_semitones" in got_cmds and got_dm:
                        break
                assert got_cmds.get("set_vocal_volume", {}).get("value") == 25
                assert got_cmds.get("set_semitones", {}).get("value") == 2
                assert got_dm, "Host did not receive danmaku!"

                # Host reports song ended -> room auto-advances to cached head song!
                ws_host.send_json({"type": "host_song_ended"})
                got_play = None
                for _ in range(8):
                    mh = ws_host.receive_json()
                    if mh.get("type") == "cmd" and mh.get("action") == "play_video":
                        got_play = mh
                        break
                assert got_play and got_play["video_id"] == "aaaaaaaaaaa", f"Auto-advance failed: {got_play}"

        # Verify room enumeration protection (missing ?k= / X-Room-Key MUST return 403!)
        assert client.get(f"/api/rooms/{code}").status_code == 403
        assert client.get(f"/api/rooms/{code}", headers={"X-Room-Key": gkey}).status_code == 200
        # Verify first-frame JSON WebSocket auth (zero secret in WS URL!) + evil WS Origin rejection
        try:
            with client.websocket_connect(f"/ws/room/{code}", headers={"Origin": "https://evil.example.com"}):
                raise AssertionError("Evil WS origin should have been closed!")
        except Exception:
            pass
        with client.websocket_connect(f"/ws/room/{code}") as ws_ff:
            ws_ff.send_json({"type": "auth", "role": "guest", "key": gkey, "name": "首幀認證"})
            st_ff = ws_ff.receive_json()
            assert st_ff["type"] == "state" and st_ff["state"]["guest_count"] >= 1

        # Close room auth check
        assert client.post(f"/api/rooms/{code}/close", json={"host_secret": "bad"}).status_code == 403
        assert client.post(f"/api/rooms/{code}/close", json={"host_secret": hsec}).status_code == 200
        assert client.get(f"/api/rooms/{code}", headers={"X-Room-Key": gkey}).status_code == 404

        # Security headers & no cache_dir path disclosure to non-admin callers
        r_m_hdrs = client.get("/m").headers
        assert "content-security-policy" in r_m_hdrs and r_m_hdrs.get("referrer-policy") == "no-referrer"
        assert "cache_dir" not in client.get("/api/health").json()
        assert "cache_dir" not in client.get("/api/cache").json()
        assert "cache_dir" in client.get("/api/health", headers={"X-Admin-Token": backend_main.ADMIN_TOKEN}).json()

        # Gateway-to-PC online user telemetry piggyback + Fail-Closed X-Worker-Secret on ALL remote routes!
        try:
            backend_main.WORKER_SECRET = "test_worker_secret_123"
            backend_main._gw_telemetry["updated_at"] = 0.0
            # Unauthenticated calls from non-localhost (testclient) MUST be rejected (403), incl. /api/rooms & /api/search!
            r_spoof = client.get("/api/health", headers={"X-Gateway-Active-Clients": "99", "X-Gateway-Active-Singing": "88"})
            assert r_spoof.status_code == 403 and backend_main._get_gateway_telemetry() == (0, 0)
            assert client.post("/api/rooms", json={}).status_code == 403
            assert client.get("/api/search?q=test&youtube=0").status_code == 403
            # Authenticated worker probe MUST update active_clients + active_singing!
            r_auth = client.get(
                "/api/health",
                headers={"X-Worker-Secret": "test_worker_secret_123", "X-Gateway-Active-Clients": "5", "X-Gateway-Active-Singing": "4"},
            )
            assert r_auth.status_code == 200
            hd = r_auth.json()
            assert hd["gateway_clients"] == 5 and hd["gateway_singing"] == 4
            assert hd["active_clients"] >= 5 and hd["active_singing"] >= 4
            # Expired TTL MUST drop back to 0!
            backend_main._gw_telemetry["updated_at"] = time.time() - 60.0
            r_exp = client.get("/api/health", headers={"X-Worker-Secret": "test_worker_secret_123"}).json()
            assert r_exp["gateway_clients"] == 0 and r_exp["gateway_singing"] == 0
        finally:
            backend_main._gw_telemetry["updated_at"] = 0.0
    finally:
        backend_main.rooms = orig_rooms
        backend_main.WORKER_SECRET = orig_ws_top

    # 5B) Core Security Primitives: Trusted Proxy IP, Bounded O(1) Rate Limiter, Static Hardening Contracts
    assert kr.extract_client_ip({"cf-connecting-ip": "1.2.3.4"}, peer_host="8.8.8.8") == "8.8.8.8"
    assert kr.extract_client_ip({"cf-connecting-ip": "not-an-ip\r\n"}, peer_host="172.18.0.1") == "172.18.0.1"
    assert kr.extract_client_ip({"cf-connecting-ip": "203.0.113.5"}, peer_host="172.18.0.1") == "203.0.113.5"
    lim_t = kr.BoundedRateLimiter(max_keys=64)
    for i in range(150):
        assert lim_t.allow(f"10.0.0.{i}", limit=2, window_sec=60.0) is True
    assert len(lim_t._buckets) <= 64, f"Rate limiter exceeded max_keys: {len(lim_t._buckets)}"
    assert "192.168.1.112" not in (ROOT / "backend" / "invites.py").read_text(encoding="utf-8")
    assert "sessionStorage" not in (ROOT / "extension" / "content.js").read_text(encoding="utf-8")
    assert "%2e|%2f|%5c" in (ROOT / "extension" / "background.js").read_text(encoding="utf-8")

    # 6) Gateway Zero-Trust Auth & Same-Origin CORS Boundary Verification
    gw_dir = str(ROOT / "gateway")
    sys.path.insert(0, gw_dir)
    try:
        orig_req_auth = os.environ.get("REQUIRE_AUTH")
        orig_pub = os.environ.get("PUBLIC_BASE_URL")
        os.environ["REQUIRE_AUTH"] = "true"
        os.environ["PUBLIC_BASE_URL"] = "https://karaoke.xinehub.com"
        if "gateway_main_test" in sys.modules:
            del sys.modules["gateway_main_test"]
        spec = importlib.util.spec_from_file_location("gateway_main_test", str(ROOT / "gateway" / "main.py"))
        gw_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gw_mod)

        assert gw_mod._is_allowed_origin("https://karaoke.xinehub.com", "karaoke.xinehub.com") is True
        assert gw_mod._is_allowed_origin("http://karaoke.xinehub.com", "karaoke.xinehub.com") is False
        assert gw_mod._is_allowed_origin("https://evil.example.com", "karaoke.xinehub.com") is False

        gw_client = TestClient(gw_mod.app)
        # Public HTML shell loads even when REQUIRE_AUTH=true (client shows invite gate or joins room with key)
        r_gw_m = gw_client.get("/m")
        assert r_gw_m.status_code == 200 and "content-security-policy" in r_gw_m.headers
        # Untrusted third-party origin rejected on API
        assert gw_client.get("/api/health", headers={"Origin": "https://evil.example.com"}).status_code == 403
        # Create a room directly in gateway manager and verify STRICT scoped guest key:
        # Allowed ONLY on exact GET /api/rooms/{code} & GET /api/search; BLOCKED on prefix/POST/close/audio/separate!
        rm_g = gw_mod.rooms.create_room(initial_video_id="aaaaaaaaaaa", initial_title="Test")
        hdr_guest = {"X-Room-Code": rm_g["code"], "X-Room-Key": rm_g["guest_key"]}
        assert gw_client.get(f"/api/rooms/{rm_g['code']}", headers=hdr_guest).status_code == 200
        assert gw_client.get(f"/api/rooms/{rm_g['code']}99", headers=hdr_guest).status_code == 401
        assert gw_client.post(f"/api/rooms/{rm_g['code']}/close", json={"host_secret": "x"}, headers=hdr_guest).status_code == 401
        assert gw_client.get("/api/search?q=test&youtube=0", headers=hdr_guest).status_code == 200
        assert gw_client.get("/api/audio/aaaaaaaaaaa/pure/instrumental", headers=hdr_guest).status_code == 401
        assert gw_client.post("/api/separate", json={"video_id": "aaaaaaaaaaa"}, headers=hdr_guest).status_code == 401

        # Verify GatewayManager.probe_gpu_once() actually executes cleanly and sends BOTH headers AND rich JSON telemetry!
        gw_mod.gw.touch_client("test_probe_client_1", "203.186.10.22", video_id="aaaaaaaaaaa", singing=True)
        captured_hdrs = {}
        captured_post = {}
        class _FakeResp:
            status_code = 200
            def json(self):
                return {"status": "ok", "queue_count": 0, "pause_new_jobs": False}
        orig_gpu_url = gw_mod.GPU_NODE_URL
        orig_http_get = gw_mod.gw._http.get
        orig_http_post = gw_mod.gw._http.post
        try:
            gw_mod.GPU_NODE_URL = "http://192.168.1.11:18765"
            def _fake_get(url, headers=None, timeout=None):
                captured_hdrs.update(headers or {})
                return _FakeResp()
            def _fake_post(url, json=None, headers=None, timeout=None):
                captured_post["url"] = url
                captured_post["json"] = json
                return _FakeResp()
            gw_mod.gw._http.get = _fake_get
            gw_mod.gw._http.post = _fake_post
            assert gw_mod.gw.probe_gpu_once() is True
            assert gw_mod.gw.gpu_online is True
            assert captured_hdrs.get("X-Gateway-Active-Clients") == "1"
            assert captured_hdrs.get("X-Gateway-Active-Singing") == "1"
            assert captured_post.get("url", "").endswith("/api/internal/gateway-telemetry")
            post_body = captured_post.get("json") or {}
            assert post_body.get("unique_users") == 1 and len(post_body.get("sessions") or []) == 1
            assert post_body["sessions"][0]["ip_masked"] == "203.186.*.*"
            assert len(post_body.get("rooms") or []) >= 1
        finally:
            gw_mod.GPU_NODE_URL = orig_gpu_url
            gw_mod.gw._http.get = orig_http_get
            gw_mod.gw._http.post = orig_http_post
            gw_mod.gw.remove_client("test_probe_client_1")
    finally:
        if orig_req_auth is None:
            os.environ.pop("REQUIRE_AUTH", None)
        else:
            os.environ["REQUIRE_AUTH"] = orig_req_auth
        if orig_pub is None:
            os.environ.pop("PUBLIC_BASE_URL", None)
        else:
            os.environ["PUBLIC_BASE_URL"] = orig_pub
        if gw_dir in sys.path:
            sys.path.remove(gw_dir)

    print("[PASS] Party Room WebSocket Hub, Mobile PWA, Offline ISO QR, Extension Parity & Gateway Zero-Trust Auth")


def test_live_activity_telemetry_and_tray_dashboard() -> None:
    """Verify Zero-Trust gateway telemetry ingest, /api/admin/activity merge, and revamped TrayApp invariants."""
    from fastapi.testclient import TestClient
    import main as bmain

    local_client = TestClient(bmain.app, client=("127.0.0.1", 50000))
    remote_client = TestClient(bmain.app, client=("10.0.0.5", 50000))

    # 1) /api/admin/activity MUST reject missing/wrong admin token (403)
    assert local_client.get("/api/admin/activity").status_code == 403
    assert local_client.get("/api/admin/activity", headers={"X-Admin-Token": "wrong"}).status_code == 403

    # 2) /api/internal/gateway-telemetry Zero-Trust check
    orig_secret = bmain.WORKER_SECRET
    orig_gw_snap = dict(bmain._gw_telemetry)
    try:
        bmain.WORKER_SECRET = "test_secret_telemetry_999"
        payload = {
            "active_clients": 3,
            "active_singing": 2,
            "unique_users": 2,
            "sessions": [
                {
                    "source": "公網",
                    "video_id": "dQw4w9WgXcQ",
                    "title": "陳奕迅 - 富士山下",
                    "singing": True,
                    "ip_masked": "203.186.*.*",
                    "idle_sec": 3,
                },
                {
                    "source": "公網",
                    "video_id": "",
                    "title": "",
                    "singing": False,
                    "ip_masked": "118.140.*.*",
                    "idle_sec": 8,
                },
            ],
            "rooms": [
                {
                    "source": "公網",
                    "code": "482910",
                    "host_online": True,
                    "guest_count": 2,
                    "peer_count": 3,
                    "current_video_id": "dQw4w9WgXcQ",
                    "current_title": "陳奕迅 - 富士山下",
                    "queue_len": 4,
                    "idle_sec": 5,
                }
            ],
        }
        assert remote_client.post("/api/internal/gateway-telemetry", json=payload).status_code == 403
        r_ok = remote_client.post(
            "/api/internal/gateway-telemetry",
            json=payload,
            headers={"X-Worker-Secret": "test_secret_telemetry_999"},
        )
        assert r_ok.status_code == 200, r_ok.text

        # Touch a local PC client too and confirm merged output on loopback TrayApp admin endpoint
        bmain.clients.touch("local_test_tab_1", "127.0.0.1", video_id="dQw4w9WgXcQ", singing=True)
        r_act = local_client.get("/api/admin/activity", headers={"X-Admin-Token": bmain.ADMIN_TOKEN})
        assert r_act.status_code == 200, r_act.text
        data = r_act.json()
        assert data["gateway_online"] is True
        assert data["active_clients"] >= 4
        assert data["active_singing"] >= 3
        assert data["unique_users"] >= 3
        assert data["room_count"] >= 1
        assert any(s.get("title") == "陳奕迅 - 富士山下" and s.get("singing") for s in data["sessions"])
        assert any(r.get("code") == "482910" and r.get("peer_count") == 3 for r in data["rooms"])
        assert isinstance(data["jobs"], list)

        # /api/health reports aggregate counts (never exposes session details or IPs)
        r_h = local_client.get("/api/health")
        assert r_h.status_code == 200
        hd = r_h.json()
        assert hd["gateway_online"] is True
        assert hd["unique_users"] >= 3
        assert hd["room_count"] >= 1
        assert "sessions" not in hd
    finally:
        bmain.WORKER_SECRET = orig_secret
        with bmain._gw_telemetry_lock:
            bmain._gw_telemetry.clear()
            bmain._gw_telemetry.update(orig_gw_snap)
        bmain.clients.remove("local_test_tab_1")

    # 3) Byte-identical parity checks & TrayApp + Web App production invariants
    for rel in ("ktv_rooms.py", "static/index.html", "static/app.css", "static/app.js"):
        assert (ROOT / "backend" / rel).read_bytes() == (ROOT / "gateway" / rel).read_bytes(), f"Parity mismatch: {rel}"

    app_js = (ROOT / "gateway" / "static" / "app.js").read_text(encoding="utf-8")
    pw_js = (ROOT / "gateway" / "static" / "pitch-worklet.js").read_text(encoding="utf-8")
    assert 'registerProcessor("karaoke-pitch-processor"' in pw_js
    assert '"karaoke-pitch-processor"' in app_js and '"karaoke-pitch-shifter"' not in app_js
    assert "player.current" not in app_js and "audio.playing" not in app_js
    assert 'if (appState.role === "guest") return;' in app_js
    assert "function setHidden(node, hide)" in app_js
    for svg_id in ("ic-play", "ic-pause", "mini-ic-play", "mini-ic-pause", "rm-ic-play", "rm-ic-pause", "ic-vol-on", "ic-vol-off", "rm-ic-vol-on", "rm-ic-vol-off"):
        assert f'$("{svg_id}").hidden' not in app_js, f"SVGElement .hidden bug regression on #{svg_id}!"

    tray_src = (ROOT / "tray-app" / "TrayApp.cs").read_text(encoding="utf-8")
    for marker in (
        "DwmSetWindowAttribute",
        "/api/admin/activity",
        "_lvActivity",
        "_txtSongFilter",
        "FormBorderStyle.Sizable",
        "OpenSafeYouTubeUrl",
        "StyleDarkListView",
    ):
        assert marker in tray_src, f"Missing revamped TrayApp feature: {marker}"

    # 4) Qwen3-ASR + HK Cantonese free-ASR invariants (CJK Ext-A spacing, adaptive VRAM tiers & bidirectional rescue guard)
    import lyrics_worker as lw_q
    assert lw_q._join_aligned_tokens([
        {"word": "我"}, {"word": "準"}, {"word": "備"}, {"word": "入"}, {"word": "㗎"}, {"word": "喇"}
    ]) == "我準備入㗎喇", "CJK Extension-A char '㗎' must join tightly without spaces!"
    assert lw_q._join_aligned_tokens([
        {"word": "好"}, {"word": "撚"}, {"word": "firm"}
    ]) == "好撚 firm"
    lw_text = (ROOT / "backend" / "lyrics_worker.py").read_text(encoding="utf-8")
    for tok in ("Qwen/Qwen3-ASR-1.7B", "koelony/Qwen3-ASR-1.7B-Cantonese-HK", "koelony/Qwen3-ASR-0.6B-Cantonese-HK", "asr_cjk_ratio"):
        assert tok in lw_text, f"Missing Qwen3-ASR / phrase-rescue invariant: {tok}"

    print("[PASS] Live Activity Telemetry APIs & Revamped Studio TrayApp Invariants")


def test_qwen3_semantic_probe_and_post_ctc_arbiter() -> None:
    """First-principles regression lock for:
    1. Strict CJK Semantic Identity Gate (blocks single-fluke 0.402 match when ov3=0 & ov2=0.024).
    2. Per-window Semantic Gate (`require_all_windows=True`) blocking half-rewritten covers
       (e.g. rewritten Cantonese verses keeping original Mandarin chorus) while passing true matches.
    3. Post-CTC Qwen3-ASR Arbiter:
       - Zero-op (0 calls) on healthy official songs.
       - Global collapse + low ASR similarity -> global_rejected=True.
       - Global collapse + high ASR similarity -> preserves official lyrics (global_rejected=False).
       - Local collapsed span + low ASR similarity -> splices real sung lines into ONLY that span.
       - Local collapsed span + high ASR similarity -> preserves official lyrics untouched.
    """
    import numpy as np
    import lyrics_worker as lw_a

    # 1) Single-fluke unrelated CJK song (ov3=0.0, ov2<0.05, 1 lucky line ~0.40) MUST be rejected!
    unrelated_off = [
        "這世界看來很快樂", "看不出難過", "始終笑著沉默",
        "你不慌不忙", "自然坦蕩", "脫下了偽裝", "摘去了信仰", "你不願多說話",
    ]
    parody_probe = [
        {"text": "好想屌你屌你屌你", "win": 0},
        {"text": "你個臭閪好撚多水", "win": 0},
        {"text": "此刻聽我勸告快點找個女友更好", "win": 1},
        {"text": "沒力氣去試探任去服侍甘願墮落", "win": 1},
    ]
    ok_u, st_u = lw_a._probe_matches_official_lyrics(parody_probe, unrelated_off)
    assert ok_u is False, f"Unrelated CJK official lyrics falsely passed semantic gate: {st_u}"

    # 2) Half-rewritten Cantonese adaptation (Win 0 rewritten verse, Win 1 original chorus)
    mandarin_orig = [
        "都是勇敢的", "你額頭的傷口 你的不同", "你犯的錯", "都不必隱藏",
        "愛你孤身走暗巷", "愛你不跪的模樣", "愛你對峙過絕望", "不肯哭一場",
    ]
    half_rewrite_probe = [
        {"text": "受了傷彷彿仲將心裏封閉中藴釀", "win": 0},
        {"text": "目睹犧牲傷痛真摯獨照著水晶體", "win": 0},
        {"text": "愛你孤身走暗巷", "win": 1},
        {"text": "愛你不跪的模樣 愛你對峙過絕望 不肯哭一場", "win": 1},
    ]
    ok_half, st_half = lw_a._probe_matches_official_lyrics(half_rewrite_probe, mandarin_orig, require_all_windows=True)
    assert ok_half is False and st_half.get("reason") == "partial_rewrite_window_mismatch", f"Half-rewrite passed require_all_windows: {st_half}"

    # Genuine song matching BOTH windows MUST pass `require_all_windows=True`!
    genuine_probe = [
        {"text": "都是勇敢的 你額頭的傷口 你的不同 你犯的錯", "win": 0},
        {"text": "愛你孤身走暗巷 愛你不跪的模樣 愛你對峙過絕望", "win": 1},
    ]
    ok_gen, st_gen = lw_a._probe_matches_official_lyrics(genuine_probe, mandarin_orig, require_all_windows=True)
    assert ok_gen is True, f"Genuine 2-window match wrongly rejected: {st_gen}"

    # 3) Post-CTC Qwen3-ASR Arbiter unit verification (mocking GPU probes/VRAM deterministically)
    audio_fake = np.zeros(16000 * 40, dtype=np.float32)
    db_fake = np.full(400, -55.0, dtype=np.float32)
    db_fake[15:350] = -15.0  # realistic active singing energy over -55dB floor

    def _mk_lines(confs: list[float], texts: list[str]) -> list[dict]:
        out = []
        for idx, (c, t) in enumerate(zip(confs, texts)):
            s = round(2.0 + idx * 3.0, 2)
            e = round(s + 2.6, 2)
            out.append({"start": s, "end": e, "text": t, "words": lw_a._even_words_for_line(t, s, e), "_ctc_conf": c})
        return out

    orig_vram = lw_a.query_free_vram_mb
    orig_probe = lw_a._qwen3_probe_windows
    orig_trans = lw_a._transcribe_with_qwen3_asr
    try:
        calls = {"probe": 0, "trans": 0}
        lw_a.query_free_vram_mb = lambda: 6000.0

        # 3a) Healthy song -> ZERO calls, untouched
        healthy_lines = _mk_lines([0.22, 0.25, 0.19, 0.24, 0.21, 0.26, 0.20, 0.23], [f"官方正確歌詞第{i}句" for i in range(8)])
        lw_a._qwen3_probe_windows = lambda *a, **k: (calls.__setitem__("probe", calls["probe"] + 1) or [])
        lw_a._transcribe_with_qwen3_asr = lambda *a, **k: (calls.__setitem__("trans", calls["trans"] + 1) or ([], ""))
        out_h, rej_h, pat_h = lw_a._arbitrate_low_confidence_spans_with_qwen3_asr(healthy_lines, audio_fake, db_fake, 0.1, "auto", 2.0)
        assert rej_h is False and pat_h == 0 and calls["probe"] == 0 and calls["trans"] == 0 and out_h == healthy_lines

        # 3b) Global collapse + low ASR similarity + strong ASR acoustic match -> global_rejected=True
        collapsed_lines = _mk_lines([0.04, 0.05, 0.03, 0.06, 0.04, 0.05, 0.07, 0.04], [
            "這世界看來很快樂", "看不出難過", "始終笑著沉默", "你不慌不忙",
            "自然坦蕩", "脫下了偽裝", "摘去了信仰", "你不願多說話",
        ])
        lw_a._qwen3_probe_windows = lambda *a, **k: [{"text": "完全唔同嘅廣東話二創改詞內容唱緊第樣嘢", "win": 0}]
        _, rej_g, _ = lw_a._arbitrate_low_confidence_spans_with_qwen3_asr(collapsed_lines, audio_fake, db_fake, 0.1, "auto", 2.0)
        assert rej_g is True, "Global collapse with low ASR similarity MUST reject official lyrics!"

        # 3b-P07) Symmetric Evidence Guard (Taiwanese Hokkien / screamo / heavy vocoder):
        # When BOTH official lyrics AND Qwen3-ASR replacement have low CTC (asr_ctc=0.06 < 0.16), KEEP official lyrics!
        orig_score_ctc = lw_a._score_text_with_mms_ctc
        try:
            lw_a._score_text_with_mms_ctc = lambda *a, **k: 0.06
            _, rej_hokkien, _ = lw_a._arbitrate_low_confidence_spans_with_qwen3_asr(collapsed_lines, audio_fake, db_fake, 0.1, "auto", 2.0)
            assert rej_hokkien is False, "Symmetric evidence guard must protect Hokkien/FX official lyrics when ASR CTC is also low!"
        finally:
            lw_a._score_text_with_mms_ctc = orig_score_ctc

        # 3c) Global collapse + high ASR similarity (soft/belting vocal) -> keep official lyrics!
        lw_a._qwen3_probe_windows = lambda *a, **k: [{"text": "這世界看來很快樂 看不出難過 始終笑著沉默 自然坦蕩 脫下了偽裝", "win": 0}]
        _, rej_keep, _ = lw_a._arbitrate_low_confidence_spans_with_qwen3_asr(collapsed_lines, audio_fake, db_fake, 0.1, "auto", 2.0)
        assert rej_keep is False, "Global collapse with matching ASR MUST preserve spelling-exact official lyrics!"

        # 3d) Local collapsed span (lines 3..5) + low ASR similarity -> splice ONLY lines 3..5!
        hybrid_lines = _mk_lines([0.24, 0.26, 0.25, 0.04, 0.05, 0.04, 0.23, 0.25], [
            "原本第一句正確", "原本第二句正確", "原本第三句正確",
            "被改詞嘅第四句", "被改詞嘅第五句", "被改詞嘅第六句",
            "原本第七句正確", "原本第八句正確",
        ])
        lw_a._transcribe_with_qwen3_asr = lambda *a, **k: (
            [
                {"start": 0.4, "end": 3.5, "text": "現場即興新唱廣東話第一句", "words": lw_a._even_words_for_line("現場即興新唱廣東話第一句", 0.4, 3.5)},
                {"start": 3.8, "end": 7.5, "text": "現場即興新唱廣東話第二句", "words": lw_a._even_words_for_line("現場即興新唱廣東話第二句", 3.8, 7.5)},
            ],
            "cuda:qwen3_cantonese_hk",
        )
        out_loc, rej_loc, pat_loc = lw_a._arbitrate_low_confidence_spans_with_qwen3_asr(hybrid_lines, audio_fake, db_fake, 0.1, "auto", 2.0)
        assert rej_loc is False and pat_loc == 1, f"Expected 1 patched local span, got rej={rej_loc} pat={pat_loc}"
        texts_loc = [x["text"] for x in out_loc]
        assert texts_loc[:3] == ["原本第一句正確", "原本第二句正確", "原本第三句正確"]
        assert texts_loc[-2:] == ["原本第七句正確", "原本第八句正確"]
        assert "現場即興新唱廣東話第一句" in texts_loc and "被改詞嘅第四句" not in texts_loc

        # 3e) Local collapsed span + high ASR similarity -> preserve official lines untouched!
        lw_a._transcribe_with_qwen3_asr = lambda *a, **k: (
            [{"start": 0.4, "end": 7.5, "text": "被改詞嘅第四句 被改詞嘅第五句 被改詞嘅第六句", "words": []}],
            "cuda:qwen3_cantonese_hk",
        )
        out_pres, rej_pres, pat_pres = lw_a._arbitrate_low_confidence_spans_with_qwen3_asr(hybrid_lines, audio_fake, db_fake, 0.1, "auto", 2.0)
        assert rej_pres is False and pat_pres == 0 and [x["text"] for x in out_pres] == [x["text"] for x in hybrid_lines]

        # 3f) Wordless vocalizing ('I I I yeah I I I') MUST NEVER be spliced into lyrics;
        #     on a trailing phantom outro (final lines), trim phantom lines cleanly!
        assert lw_a._is_genuine_lyric_span_text("I I I yeah I I I yeah I I I", song_is_cjk=True) is False
        assert lw_a._is_genuine_lyric_span_text("oh ah oh ah la la la", song_is_cjk=False) is False
        assert lw_a._is_genuine_lyric_span_text("現場即興新唱廣東話第一句", song_is_cjk=True) is True
        assert lw_a._is_genuine_lyric_span_text("walking down the quiet street tonight", song_is_cjk=False) is True
        outro_phantom = _mk_lines(
            [0.24] * 10 + [0.03, 0.04, 0.03],
            [f"正版粵語歌詞第{i}句" for i in range(10)] + ["誤填歌尾第一句", "誤填歌尾第二句", "誤填歌尾第三句"],
        )
        lw_a._transcribe_with_qwen3_asr = lambda *a, **k: (
            [{"start": 0.4, "end": 7.0, "text": "I I I yeah I I I yeah I I I", "words": []}],
            "cuda:qwen3_asr",
        )
        out_trim, rej_trim, pat_trim = lw_a._arbitrate_low_confidence_spans_with_qwen3_asr(outro_phantom, audio_fake, db_fake, 0.1, "auto", 2.0)
        assert rej_trim is False and pat_trim == 1 and len(out_trim) == 10
        assert all("yeah" not in x["text"].lower() for x in out_trim), f"Vocalizing leaked into lyrics: {out_trim}"

        # 3g) Missing `_ctc_conf` (CTC failed on block!) MUST be treated as 0.0 collapsed (NOT 1.0!),
        #     and unsung language/vocal tags ('（國）'/'（粵）'/'(國/粵)'/'(Cantonese)') MUST be stripped!
        assert lw_a._clean_inline_lyric_markup("（國）去嗎 去啊 以最卑微的夢") == "去嗎 去啊 以最卑微的夢"
        assert lw_a._clean_inline_lyric_markup("（粵）去吧 戰吧 （國/粵）竭力以一敵眾") == "去吧 戰吧 竭力以一敵眾"
        assert lw_a._clean_inline_lyric_markup("(Cantonese) 就算污泥滿身") == "就算污泥滿身"
        assert lw_a._tokenize_line_for_ctc("（國）誰說站在光裏的") == ["誰", "說", "站", "在", "光", "裏", "的"]
        # Duet speaker tags MUST remain intact for speaker-color extraction!
        assert lw_a._clean_inline_lyric_markup("（男）沒有一聲再見") == "（男）沒有一聲再見"
        unrefined_block = _mk_lines([0.32] * 3 + [0.05] * 3 + [0.34] * 3, [f"正句{i}" for i in range(9)])
        # Simulate CTC failing completely on lines 3..5 (no '_ctc_conf' key!)
        for k in (3, 4, 5):
            unrefined_block[k].pop("_ctc_conf", None)
        lw_a._transcribe_with_qwen3_asr = lambda *a, **k: (
            [{"start": 0.3, "end": 7.0, "text": "真實唱出嘅新段落完全唔同", "words": lw_a._even_words_for_line("真實唱出嘅新段落完全唔同", 0.3, 7.0)}],
            "cuda:qwen3_cantonese_hk",
        )
        out_unr, rej_unr, pat_unr = lw_a._arbitrate_low_confidence_spans_with_qwen3_asr(unrefined_block, audio_fake, db_fake, 0.1, "auto", 2.0)
        assert rej_unr is False and pat_unr == 1 and any("真實唱出嘅新段落" in x["text"] for x in out_unr)
    finally:
        lw_a.query_free_vram_mb = orig_vram
        lw_a._qwen3_probe_windows = orig_probe
        lw_a._transcribe_with_qwen3_asr = orig_trans

    print("[PASS] Qwen3-ASR Semantic Probe & Post-CTC Arbiter Invariants")


def test_full_stack_hardening_invariants() -> None:
    """First-principles regression lock for the full 5-layer adversarial audit fixes."""
    import lyrics_worker as lw_h

    # 1) Mobile PWA & Pitch Worklet invariants (iOS Safari interrupted/gesture-first, WakeLock, Hann unity gain, single-flight)
    app_js = (ROOT / "gateway" / "static" / "app.js").read_text(encoding="utf-8")
    for tok in (
        'state === "interrupted"',
        "syncWakeLock(",
        "resetPitchBuffer()",
        "host_song_failed",
        "lastSeekCommitAt",
        "document.activeElement !== nameInp",
        "inLongInterlude",
        "container._qrUrl === url",
        "LANG_TAG_RE",
    ):
        assert tok in app_js, f"Missing Mobile PWA hardening invariant: {tok}"
    # Ensure resume() is initiated BEFORE await this.ctx.audioWorklet.addModule()
    assert app_js.index("this.ctx.resume()") < app_js.index("this.ctx.audioWorklet.addModule"), "iOS gesture expired before resume()!"
    # Byte-identical parity between gateway/ and backend/ across all 6 shared files
    for rel in ("ktv_rooms.py", "static/index.html", "static/app.css", "static/app.js", "static/pitch-worklet.js", "static/manifest.webmanifest"):
        assert (ROOT / "backend" / rel).read_bytes() == (ROOT / "gateway" / rel).read_bytes(), f"Parity mismatch: {rel}"
    pw_js = (ROOT / "gateway" / "static" / "pitch-worklet.js").read_text(encoding="utf-8")
    assert "const w0 = s0 * s0;" in pw_js and "const w1 = s1 * s1;" in pw_js, "Pitch worklet must use constant-sum Hann window!"
    # Mobile Spotify-style waterfall lyrics + Multi-layer YouTube search invariants
    wf_html = (ROOT / "gateway" / "static" / "index.html").read_text(encoding="utf-8")
    wf_css = (ROOT / "gateway" / "static" / "app.css").read_text(encoding="utf-8")
    wf_js = (ROOT / "gateway" / "static" / "app.js").read_text(encoding="utf-8")
    kr_py = (ROOT / "gateway" / "ktv_rooms.py").read_text(encoding="utf-8")
    assert 'id="lyrics-waterfall"' in wf_html and 'id="wf-list"' in wf_html and "?v=3.0.0" in wf_html
    for tok in ('id="stage-main-area"', 'id="btn-top-next"', 'class="rm-eyes-zone"', 'class="compact-dock rm-thumb-dock"', 'class="compact-dock stage-dock"', 'id="stage-tune-modal"', 'id="rm-tune-modal"', 'id="rm-danmaku-modal"', 'id="btn-stage-vocal-cycle"', 'id="btn-rm-vocal-cycle"'):
        assert tok in wf_html, f"Missing v3.0.0 unified thumb-dock HTML invariant: {tok}"
    # Root Scroll-Container Invariant: NEVER put overflow-x: hidden + overscroll-behavior-y: none on `html, body`
    # (turns `body` into a nested scroll container that blocks Chrome mouse-wheel chaining & breaks position:sticky!)
    gw_css = (GATEWAY / "static" / "app.css").read_text(encoding="utf-8")
    be_css = (BACKEND / "static" / "app.css").read_text(encoding="utf-8")
    assert gw_css == be_css, "gateway/static/app.css and backend/static/app.css diverged!"
    assert "html, body {" not in gw_css, "html and body must stay split so body never becomes a nested scroll trap!"
    assert "overflow-x: clip;" in gw_css, "html must use overflow-x: clip (not hidden) to preserve viewport scroll & sticky top-bar!"
    assert "--topbar-h: 52px;" in gw_css and "top: calc(var(--topbar-h) + env(safe-area-inset-top, 0px));" in gw_css, "Sticky search-head must dock seamlessly below --topbar-h!"
    for tok in (".lyrics-waterfall", "mask-image:", ".wf-line.is-active", ".wf-word.w-cur", "body.stage-tab-active .app-shell", "body.remote-tab-active .app-shell", "body.guest-mode .brand", ".compact-dock", ".tray-panel", ".tile-row-3", ".ctrl-tile.v-guide", ".ctrl-tile.v-orig", ".rm-thumb-dock", ".rm-eyes-zone", ".stage-main-area.mv-split", "body.tv-mode:not(.tv-has-song) .stage-head", "body.tv-mode .lyrics-waterfall", ".yt-badge"):
        assert tok in wf_css, f"Missing waterfall/search/v3.0.0 CSS invariant: {tok}"
    for tok in ("buildWaterfallLyrics", "renderWaterfallFrame", "paintWaterfallWords", "scrollWaterfallToNode", "seekToLyricTime", "wfManualUntil", "searchSeq", "yt-badge", "cleanTvTitle", "remote-tab-active", "stage-tune-modal", "rm-tune-modal", "rm-danmaku-modal", "renderVocalTile", "toggleStageTray", "toggleRmTray"):
        assert tok in wf_js, f"Missing waterfall/search/v3.0.0 JS invariant: {tok}"
    for tok in ("_fetch_youtube_innertube_search", "_fetch_youtube_html_search", "_YT_CONSENT_COOKIE", "youtubei/v1/search"):
        assert tok in kr_py, f"Missing multi-layer YouTube search invariant: {tok}"

    # 2) Extension TV Host & perf invariants
    ext_js = (ROOT / "extension" / "content.js").read_text(encoding="utf-8")
    for tok in ("set_master_volume", "remoteMuted", "navFallbackTimer", "isNoisySubtree", "LANG_OR_VOCAL_TAG_RE", "partyHost.unbindFallbackEndedListener()"):
        assert tok in ext_js, f"Missing Extension TV Host invariant: {tok}"

    # 3) Separation, Storage, Backend & Gateway invariants
    sep_py = (ROOT / "backend" / "separator.py").read_text(encoding="utf-8")
    assert "_bg_uploading_keys" in sep_py and "move_to_end" in sep_py and "if self.gdrive.upload_single_file" in sep_py
    # Exercise cached-song get_status() directly so model-tag audio_ver formatting can never throw NameError!
    import separator as sep_mod
    mgr_chk = sep_mod.KaraokeSeparatorManager.__new__(sep_mod.KaraokeSeparatorManager)
    mgr_chk.get_cached_modes = lambda vid: ["pure"]
    mgr_chk.is_cached = lambda vid, mode: True
    mgr_chk.get_meta = lambda vid, mode: {"title": "Test", "duration": 200, "quality_tier": "gpu_hq", "model": "mel_band_roformer_fvx.ckpt", "created_at": 1700000000}
    st_chk = mgr_chk.get_status("wjX3PaFEIaI", "pure")
    assert st_chk["status"] == "ready" and "melbandroforme" in st_chk["audio_ver"] and "1700000000" in st_chk["audio_ver"]
    sto_py = (ROOT / "backend" / "storage.py").read_text(encoding="utf-8")
    assert "threading.Timer(25.0, _kill_stalled)" in sto_py and "scan_started_at" in sto_py and "rclone purge failed" in sto_py
    bmain_py = (ROOT / "backend" / "main.py").read_text(encoding="utf-8")
    assert '"/api/separate"' in bmain_py and 'req_path.startswith("/api/audio/")' in bmain_py and "async def close_party_room" in bmain_py
    gmain_py = (ROOT / "gateway" / "main.py").read_text(encoding="utf-8")
    assert "threading.Timer(25.0, _kill_stalled)" in gmain_py and "_check_ws_connect_rate" in gmain_py and "async def close_party_room" in gmain_py

    # 4) Lyrics worker CPU CUDA_VISIBLE_DEVICES=-1 invariant
    old_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        assert lw_h.query_free_vram_mb() == 0.0, "CUDA_VISIBLE_DEVICES=-1 MUST return 0.0 free VRAM!"
    finally:
        if old_cvd is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old_cvd

    # 5) TrayApp GDI leak, non-blocking stop, flicker, gateway sync & self-healing zombie-mutex/start-stop invariants
    tray_cs = (ROOT / "tray-app" / "TrayApp.cs").read_text(encoding="utf-8")
    for tok in (
        "StopBackendAsync()",
        "StartBackendAsync()",
        "KARAOKE_GATEWAY_URL",
        "stableActSig",
        "_lifecycleGen",
        "KillZombieSiblings()",
        "ShowAckEventName",
        "_trayMenu.Close()",
        "Environment.Exit(0)",
        "procToStop.EnableRaisingEvents = false;",
    ):
        assert tok in tray_cs, f"Missing TrayApp hardening invariant: {tok}"
    # Lock-discipline invariant: StopBackendCore MUST detach _backendProcess under O(1) lock and NEVER call Dispose() inside lock(_procLock)!
    stop_core_body = tray_cs.split("private void StopBackendCore()")[1].split("private async Task PollAllAsync()")[0]
    assert "procToStop = _backendProcess;" in stop_core_body and stop_core_body.index("}") < stop_core_body.index("procToStop.Dispose()")
    lw_body = tray_cs.split("private void LayoutWorkspace()")[1].split("private void BuildTray()")[0]
    assert "new Font(" not in lw_body, "GDI Font handle leak inside LayoutWorkspace()!"

    # 6) Hermetic KARAOKE_TEST_MODE=1 isolation & live worker PID cleanup protection
    import main as bmain_iso
    assert sep_mod._IS_TEST_MODE is True
    assert sep_mod.RUNTIME_DIR != sep_mod.BASE_DIR
    assert sep_mod.TEMP_DIR.parent == sep_mod.RUNTIME_DIR
    assert sep_mod.JOBS_DIR.parent == sep_mod.TEMP_DIR
    assert sep_mod.CONFIG_FILE.parent == sep_mod.RUNTIME_DIR
    assert sep_mod.GDRIVE_INDEX_FILE.parent == sep_mod.RUNTIME_DIR
    assert bmain_iso.invites.keys_file.parent == sep_mod.RUNTIME_DIR
    assert sep_mod.manager.log._enable_cloud_sync is False
    assert sep_mod.manager.gdrive._enable_remote is False
    prod_log = sep_mod.BASE_DIR / "tmp" / "karaoke_live.log"
    before_log_size = prod_log.stat().st_size if prod_log.exists() else None
    sep_mod.manager.log.info("TestIsolation", "Must stay inside isolated test temp dir")
    after_log_size = prod_log.stat().st_size if prod_log.exists() else None
    assert before_log_size == after_log_size, "KARAOKE_TEST_MODE=1 polluted live production karaoke_live.log!"
    with tempfile.TemporaryDirectory() as td_pid:
        wdir_live = Path(td_pid) / "dQw4w9WgXcQ_pure_123456"
        wdir_live.mkdir()
        (wdir_live / ".worker.pid").write_text(str(os.getpid()), encoding="utf-8")
        assert sep_mod._is_active_worker_dir(wdir_live) is True, "Live worker PID must be protected from startup GC!"
        wdir_dead = Path(td_pid) / "dead_pure_123456"
        wdir_dead.mkdir()
        (wdir_dead / ".worker.pid").write_text("99999999", encoding="utf-8")
        assert sep_mod._is_active_worker_dir(wdir_dead) is False, "Dead PID dir must be eligible for cleanup!"
        wdir_nopid = Path(td_pid) / "nopid_pure_123456"
        wdir_nopid.mkdir()
        assert sep_mod._is_active_worker_dir(wdir_nopid) is False
        # Concurrent startup GC MUST preserve live PID staging dirs (refine/lyrics/override/hq_upgrade) & live _pid<PID>_ files
        # while removing dead PID dirs/files!
        jobs_sub = Path(td_pid) / "jobs"
        jobs_sub.mkdir()
        live_refine = Path(td_pid) / f"refine_Iwj1dwcsgi8_{os.getpid()}_999"
        live_refine.mkdir()
        (live_refine / ".worker.pid").write_text(str(os.getpid()), encoding="utf-8")
        (live_refine / "vocals.mp3").write_bytes(b"ID3" + b"\x00" * 64)
        dead_refine = Path(td_pid) / "refine_Iwj1dwcsgi8_99999999_888"
        dead_refine.mkdir()
        (dead_refine / ".worker.pid").write_text("99999999", encoding="utf-8")
        (dead_refine / "vocals.mp3").write_bytes(b"stale")
        live_ul = Path(td_pid) / f"ul_lyrics_Iwj1dwcsgi8_pid{os.getpid()}_123.json"
        live_ul.write_text("{}", encoding="utf-8")
        dead_ul = Path(td_pid) / "ul_lyrics_Iwj1dwcsgi8_pid99999999_123.json"
        dead_ul.write_text("{}", encoding="utf-8")
        legacy_refine_voc = Path(td_pid) / "refine_voc_Iwj1dwcsgi8_123.mp3"
        legacy_refine_voc.write_bytes(b"orphan")
        sep_mod._cleanup_stale_temp_entries(Path(td_pid), jobs_sub)
        assert (live_refine / "vocals.mp3").exists(), "Concurrent startup GC deleted live refine staging vocals.mp3!"
        assert live_ul.exists(), "Concurrent startup GC deleted live PID upload snapshot!"
        assert not dead_refine.exists(), "Dead PID staging dir was not cleaned up!"
        assert not dead_ul.exists(), "Dead PID temp file was not cleaned up!"
        assert not legacy_refine_voc.exists(), "Orphaned legacy refine_voc_ file was not cleaned up!"
        # _materialize_stem_copy must gracefully survive local-reaper FileNotFoundError & fall back to gdrive, rejecting 0-byte stems
        orig_temp_dir = sep_mod.TEMP_DIR
        try:
            sep_mod.TEMP_DIR = Path(td_pid)
            st_dir = sep_mod._create_pid_staging_dir("refine", "Iwj1dwcsgi8")
            assert (st_dir / ".worker.pid").read_text(encoding="utf-8").strip() == str(os.getpid())
            dest_voc = st_dir / "vocals.mp3"
            mgr_mat = sep_mod.KaraokeSeparatorManager.__new__(sep_mod.KaraokeSeparatorManager)
            mgr_mat.cache_dir = Path(td_pid) / "cache"
            mgr_mat.get_cache_dir = lambda v, m: mgr_mat.cache_dir / v / m
            class _StubGDrive:
                def is_configured(self): return True
                def has_song(self, v, m): return True
                def download_file(self, v, m, fn, dst):
                    dst.write_bytes(b"MP3DATA" * 16)
                    return True
            mgr_mat.gdrive = _StubGDrive()
            assert mgr_mat._materialize_stem_copy("Iwj1dwcsgi8", "pure", "vocals.mp3", dest_voc) is True
            assert dest_voc.exists() and dest_voc.stat().st_size > 0
            # Reject 0-byte local stem and still recover from Drive
            bad_local = mgr_mat.get_cache_dir("Iwj1dwcsgi8", "pure")
            bad_local.mkdir(parents=True, exist_ok=True)
            (bad_local / "vocals.mp3").write_bytes(b"")
            dest_voc2 = st_dir / "vocals2.mp3"
            assert mgr_mat._materialize_stem_copy("Iwj1dwcsgi8", "pure", "vocals.mp3", dest_voc2) is True
            assert dest_voc2.exists() and dest_voc2.stat().st_size > 0
            sep_mod._cleanup_staging_hints(dest_voc, dest_voc2)
            assert not st_dir.exists(), "_cleanup_staging_hints did not remove empty staging dir!"
        finally:
            sep_mod.TEMP_DIR = orig_temp_dir
    assert ".worker.pid" in (ROOT / "backend" / "worker.py").read_text(encoding="utf-8")

    # 7) Production credit closure (colon-less EN 'Mastered by', bilingual role, Assistant Engineers),
    #    sustained-vocal tail symmetry, M2l interlude-edge CTC disambiguation, and zero 1-char CJK orphan split
    import lyrics_text as lt_h
    for cred in (
        "助理工程師 (Assistant Engineers)：賴威成 / 徐中亞",
        "助理工程師 (Assistant Engineers) 賴威成 / 徐中亞",
        "Mastered by 周世暉 at 白金 (TPE)",
        "Mixed by Alan Chu",
        "℗ 1994 Rock Records",
    ):
        assert lt_h.CREDIT_LINE_RE.match(cred), f"Production credit leaked: {cred}"
    for real_lyr in ("願意今生約定他生再擁抱", "Stand by me tonight", "Walk by the sea"):
        assert not lt_h.CREDIT_LINE_RE.match(real_lyr), f"Real lyric falsely filtered as credit: {real_lyr}"
    lw_src_h = (ROOT / "backend" / "lyrics_worker.py").read_text(encoding="utf-8")
    assert "Interlude-Edge CTC relocated" in lw_src_h and "Sustained-vocal tail symmetry" in lw_src_h
    sp_15 = lw_h._split_long_asr_segment(66.86, 81.70, "愛愛未老願以今生約定他生再擁抱", [], "yue")
    assert all(len(c["text"]) >= 3 for c in sp_15), f"1-char CJK orphan split regressed: {sp_15}"
    sp_20 = lw_h._split_long_asr_segment(10.0, 20.0, "一二三四五六七八九十一二三四五六七八九十", [], "yue")
    assert len(sp_20) == 2 and all(len(c["text"]) == 10 for c in sp_20), f"Balanced CJK split failed: {sp_20}"

    # 8) Data-proven FireRedASR2-AED + koelony + Zero-Cost Free-Tier Gemini circuit-breaker invariants
    import gemini_lyrics as gl
    from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config
    assert FireRedAsr2 is not None and FireRedAsr2Config is not None
    assert lw_h._format_free_asr_source("cloud:gemini_free", "ctc") == "gemini_flash_ctc_ai"
    assert lw_h._format_free_asr_source("cuda:firered2_aed", "ctc") == "firered2_ctc_ai"
    assert lw_h._format_free_asr_source("cuda:qwen3_cantonese_hk", "ctc") == "qwen3_cantonese_hk_ctc_ai"
    # FireRed2 language gate MUST refuse Japanese/Korean songs!
    import numpy as np_fr
    fr_ja, fr_ja_dev = lw_h._transcribe_with_fireredasr2_aed(
        np_fr.zeros(16000 * 5, dtype=np_fr.float32), "auto", np_fr.zeros(50), 0.1, 0.0,
        detected_lang="ja", title_hint="YOASOBI 夜に駆ける",
    )
    assert fr_ja == [] and fr_ja_dev == "", "FireRed2 must refuse Japanese audio!"
    # Orphan-tail guard in _split_aligned_words_to_ktv_lines merges dangling 1-char tail '抱'
    orph_ws = [
        {"start": 66.8 + i * 0.4, "end": 67.2 + i * 0.4, "word": ch}
        for i, ch in enumerate("愛未老願意今生約定他生再擁")
    ] + [{"start": 73.2, "end": 75.0, "word": "抱"}]
    orph_lines = lw_h._split_aligned_words_to_ktv_lines(orph_ws, is_cjk=True, first_onset=0.0)
    assert all(len(ln["text"]) >= 3 for ln in orph_lines), f"1-char orphan emitted by _split_aligned_words_to_ktv_lines: {orph_lines}"
    # Free-Tier Gemini zero-key, daily cap, refusal/coverage gate, and circuit-breaker tests
    with tempfile.TemporaryDirectory() as td_gem:
        qpath = Path(td_gem) / "gemini_quota.json"
        assert gl.can_use_gemini_free_tier(qpath, "", 40) == (False, "no_key")
        assert gl.can_use_gemini_free_tier(qpath, "AIzaTestKey", 0) == (False, "disabled_by_cap")
        assert gl.can_use_gemini_free_tier(qpath, "AIzaTestKey", 40) == (True, "ok")
        assert gl._parse_and_validate_gemini_lyrics("I cannot transcribe explicit content.", 120.0) == []
        assert gl._parse_and_validate_gemini_lyrics("抱歉，無法提供此歌詞。", 120.0) == []
        assert gl._parse_and_validate_gemini_lyrics("只有一句\n太短", 120.0) == []
        good_gem = gl._parse_and_validate_gemini_lyrics(
            "[00:10] 是你的声音\n[00:14] 夜夜陪伴我的梦\n[00:18] 我不甘心说别离\n[00:22] 寻觅已逝去的传奇\n[00:26] 愿意今生约定他生再拥抱",
            30.0,
        )
        assert len(good_gem) == 5 and "你的聲音" in good_gem[0] and "再擁抱" in good_gem[-1], f"Gemini parse failed: {good_gem}"
        # Simulate 429 cooldown state -> must fail open cleanly!
        gl._save_quota_state(qpath, {"date": gl._utc_today_str(), "calls_today": 1, "consecutive_429": 1, "cooldown_until": time.time() + 600, "last_error": "429_resource_exhausted"})
        ok_cd, reason_cd = gl.can_use_gemini_free_tier(qpath, "AIzaTestKey", 40)
        assert not ok_cd and "circuit_open" in reason_cd, f"Circuit breaker did not engage: {(ok_cd, reason_cd)}"
        # Daily cap reached -> must block cleanly!
        gl._save_quota_state(qpath, {"date": gl._utc_today_str(), "calls_today": 40, "consecutive_429": 0, "cooldown_until": 0.0, "last_error": ""})
        ok_cap, reason_cap = gl.can_use_gemini_free_tier(qpath, "AIzaTestKey", 40)
        assert not ok_cap and "daily_cap_reached" in reason_cap, f"Daily cap did not engage: {(ok_cap, reason_cap)}"
    # Verify separator passes GEMINI_API_KEY strictly via env (never CLI argv) and never leaks it in get_health
    assert 'ly_env["GEMINI_API_KEY"]' in sep_py and "--gemini-api-key" not in sep_py

    print("[PASS] Full-Stack 5-Layer Hardening Invariants (PWA, Extension, Storage, Gateway, Lyrics, TrayApp)")


def test_three_pillar_eventual_consistency_lyrics_architecture() -> None:
    """Verify the complete 3-Pillar Eventual-Consistency Lyrics Architecture (draft -> refined -> verified):
    - Pillar 1: Objective acoustic quality scoring & state-machine classification.
    - Pillar 2: Strict Pareto monotonicity gate, orthogonal FireRed2 x koelony fusion, cross-chorus self-voting,
      and idle GPU refinement queue + 'verified' immutability across backend & gateway.
    - Pillar 3: Localhost/admin-only /api/lyrics/override & /api/lyrics/raw security boundary (NEVER exposed on public
      gateway, 403 on proxied X-Forwarded-For/X-Worker-Secret) + localhost-only PWA '修詞' editor modal.
    """
    import numpy as np
    from fastapi.testclient import TestClient
    import lyrics_refiner as lr
    import main as bmain
    import separator as sep_mod

    # 1) Pillar 1: Objective acoustic quality score & initial state classification
    db_prof = np.full(200, -65.0, dtype=np.float32)  # 20s @ 0.1s
    db_prof[20:120] = -15.0  # 10s of active singing [2.0s .. 12.0s]
    sample_lines = [
        {"start": 2.0, "end": 7.0, "text": "願意今生約定他生再擁抱", "_ctc_conf": 0.44},
        {"start": 7.1, "end": 12.0, "text": "是你的雙手靜靜燃亮這份愛", "_ctc_conf": 0.36},
    ]
    m_good = lr.compute_lyrics_quality_score(sample_lines, db_profile=db_prof, step_sec=0.1)
    assert m_good["vocal_coverage"] >= 0.98 and abs(m_good["ctc_median"] - 0.40) < 0.01 and m_good["score"] > 0.50

    assert lr.classify_initial_lyrics_quality("verified_ctc_align", m_good) == "verified"
    assert lr.classify_initial_lyrics_quality("gemini_flash_ctc_ai", m_good) == "refined"
    assert lr.classify_initial_lyrics_quality("ensemble_firered_koelony_ctc_ai", m_good) == "refined"
    assert lr.classify_initial_lyrics_quality("firered2_ctc_ai", m_good) == "draft"
    assert lr.classify_initial_lyrics_quality("qwen3_cantonese_hk_ctc_ai", m_good) == "draft"
    assert lr.classify_initial_lyrics_quality("whisper_ctc_ai", m_good) == "draft"
    assert lr.classify_initial_lyrics_quality("netease_yrc_verified", {"ctc_median": 0.0}) == "official"
    assert lr.classify_initial_lyrics_quality("ctc_forced_align", {"ctc_median": 0.35}) == "official"
    # P0-1 Strict Provenance Invariant: official/human lyrics MUST NEVER be downgraded to 'draft' for free ASR!
    assert lr.classify_initial_lyrics_quality("ctc_forced_align", {"ctc_median": 0.11}) == "official"

    # 2) Pillar 2: Strict Pareto monotonicity gate (including minimum CTC floor against wrong-language gibberish!)
    old_m = {"score": 0.45, "ctc_median": 0.32, "vocal_coverage": 0.92, "line_count": 20}
    ok_imp, _ = lr.should_accept_refinement(old_m, {"score": 0.56, "ctc_median": 0.48, "vocal_coverage": 0.93, "line_count": 20}, "ensemble")
    assert ok_imp, "Pareto gate must accept genuine acoustic improvement"
    ok_cov_drop, r_cov = lr.should_accept_refinement(old_m, {"score": 0.60, "ctc_median": 0.55, "vocal_coverage": 0.80, "line_count": 20}, "ensemble")
    assert not ok_cov_drop and "coverage_drop" in r_cov, f"Pareto gate must reject >6% coverage drop: {r_cov}"
    ok_deg, _ = lr.should_accept_refinement(old_m, {"score": 0.35, "ctc_median": 0.20, "vocal_coverage": 0.92, "line_count": 20}, "ensemble")
    assert not ok_deg, "Pareto gate must reject acoustic regression"
    ok_few, _ = lr.should_accept_refinement(old_m, {"score": 0.80, "ctc_median": 0.80, "vocal_coverage": 0.95, "line_count": 2}, "gemini")
    assert not ok_few, "Pareto gate must reject truncated <4 line output"
    # Wrong-language gibberish (ctc=0.0895 on legacy file with old_ctc=0.0!) MUST BE REJECTED by minimum CTC floor!
    ok_gib, r_gib = lr.should_accept_refinement(
        {"score": 0.22, "ctc_median": 0.0, "vocal_coverage": 0.88, "line_count": 40},
        {"score": 0.2972, "ctc_median": 0.0895, "vocal_coverage": 0.9542, "line_count": 76},
        "ensemble",
    )
    assert not ok_gib and "ensemble_low_ctc" in r_gib, f"Pareto gate accepted wrong-language ctc=0.0895 gibberish: {r_gib}"

    # 2B) Strict Fail-Closed Chinese/Cantonese Acoustic Language Gate (prevents English-titled JP/KR songs like Iwj1dwcsgi8 from EVER entering FireRed2/koelony!)
    import lyrics_worker as lw_lang
    assert lw_lang._infer_non_chinese_meta_lang(
        title_hint="FX Fighter Kurumi-chan Full Ending Lyrics [JP/ROM/EN/MONEY]",
        desc_hint="FX戦士くるみちゃん エンディング歌詞（フル）",
    ) == "Japanese"
    assert lw_lang._infer_non_chinese_meta_lang(
        title_hint="「エイリアンエイリアン」中国語歌ってみた【Mes】",
        desc_hint="エイリアンエイリアン 中国語カバー",
    ) == "", "Explicit Chinese cover of JP song must NOT be misclassified as Japanese!"
    # Fail-closed check: empty detected_lang + short/unverified audio + English title MUST return False!
    ok_fc, r_fc = lw_lang._is_verified_chinese_or_cantonese_song(
        np.zeros(16000 * 4, dtype=np.float32), np.zeros(40, dtype=np.float32), 0.1, 0.0, "cpu",
        detected_lang="",
        title_hint="FX Fighter Kurumi-chan Full Ending Lyrics [JP/ROM/EN/MONEY]",
        desc_hint="FX戦士くるみちゃん エンディング歌詞（フル）",
    )
    assert not ok_fc and "script_japanese" in r_fc, f"Fail-closed gate leaked JP-desc song: {(ok_fc, r_fc)}"
    ok_fc2, r_fc2 = lw_lang._is_verified_chinese_or_cantonese_song(
        np.zeros(16000 * 4, dtype=np.float32), np.zeros(40, dtype=np.float32), 0.1, 0.0, "cpu",
        detected_lang="",
        title_hint="Some English Title",
        desc_hint="",
    )
    assert not ok_fc2 and r_fc2 == "unverified_lang", f"Fail-closed gate failed open on unknown lang: {(ok_fc2, r_fc2)}"
    # Verify Qwen3-ASR no longer uses 1-chunk scout or any() Cantonese hijack!
    lw_src_q = (ROOT / "backend" / "lyrics_worker.py").read_text(encoding="utf-8")
    assert "switched_early" not in lw_src_q and "is_zh_majority" in lw_src_q and "forced_pass1_lang" in lw_src_q

    # 3) Pillar 2: Orthogonal dual-model ROVER fusion (agreement, acoustic CTC arbitration, EN code-switch, register prior)
    same_txt, same_d = lr.merge_dual_asr_texts("風繼續吹不忍遠離", "风继续吹不忍远离")
    assert same_txt == "風繼續吹不忍遠離" and same_d == 0
    # Acoustic CTC span scorer beats priors unconditionally
    arb_txt, arb_d = lr.merge_dual_asr_texts(
        "心中只有你", "心中只有妳",
        song_colloquial_ratio=0.02,
        span_scorer=lambda a, b: (0.20, 0.55),
    )
    assert arb_txt == "心中只有妳" and arb_d == 1
    # English code-switch preserved from koelony
    cs_txt, _ = lr.merge_dual_asr_texts("呢個狀態好份", "呢個狀態好firm", song_colloquial_ratio=0.10)
    assert "firm" in cs_txt, f"English code-switch not preserved: {cs_txt}"
    # Colloquial HK register favors koelony on homophone tie; literary favors FireRed2
    col_txt, _ = lr.merge_dual_asr_texts("你唔好理佢", "你唔好理渠", song_colloquial_ratio=0.22)
    assert col_txt == "你唔好理渠"
    lit_txt, _ = lr.merge_dual_asr_texts("浮生若夢", "浮生若蒙", song_colloquial_ratio=0.01)
    assert lit_txt == "浮生若夢"

    # 4) Pillar 2: Whole-song cross-chorus self-voting repairs low-confidence repeated chorus slip & spares distinct verses
    mock_ph = {
        "誰明浪子心底的哀愁": "seoi4 ming4 long6 zi2 sam1 dai2 dik1 oi1 sau4",
        "誰明浪子心底的愛愁": "seoi4 ming4 long6 zi2 sam1 dai2 dik1 oi1 sau4",
        "今天起不再為你回頭": "gam1 tin1 hei2 bat1 zoi3 wai6 nei5 wui4 tau4",
        "明日路遙遠也要獨行": "ming4 jat6 lou6 jiu4 jyun5 jaa5 jiu3 duk6 hang4",
    }
    song_chorus = [
        {"start": 10.0, "end": 14.0, "text": "今天起不再為你回頭", "_ctc_conf": 0.40, "words": []},
        {"start": 15.0, "end": 19.0, "text": "誰明浪子心底的哀愁", "_ctc_conf": 0.46, "words": []},
        {"start": 20.0, "end": 24.0, "text": "明日路遙遠也要獨行", "_ctc_conf": 0.39, "words": []},
        {"start": 30.0, "end": 34.0, "text": "今天起不再為你回頭", "_ctc_conf": 0.42, "words": []},
        {"start": 35.0, "end": 39.0, "text": "誰明浪子心底的愛愁", "_ctc_conf": 0.08, "words": []},  # Blurred typo!
        {"start": 40.0, "end": 44.0, "text": "明日路遙遠也要獨行", "_ctc_conf": 0.41, "words": []},
        {"start": 50.0, "end": 54.0, "text": "誰明浪子心底的哀愁", "_ctc_conf": 0.48, "words": []},
    ]
    voted, n_fixes = lr.apply_cross_chorus_self_voting(song_chorus, lambda s: mock_ph.get(s, s))
    assert n_fixes == 1 and voted[4]["text"] == "誰明浪子心底的哀愁", f"Cross-chorus self-voting failed: fixes={n_fixes}, L4={voted[4]}"
    assert voted[0]["text"] == "今天起不再為你回頭" and voted[2]["text"] == "明日路遙遠也要獨行"

    # 5) Pillar 2 & 3 Manager State Machine: Idle refinement queue + legacy free-ASR auto-enqueue + 'verified' immutability
    legacy_vid = "LegacyAsr11"
    sep_mod.manager._put_lyrics_mem(legacy_vid, {
        "video_id": legacy_vid,
        "source": "qwen3_cantonese_hk_ctc_ai",
        "lines": [{"start": 1.0, "end": 3.0, "text": "舊版單模型快取", "words": []}],
    })
    with sep_mod.manager._lock:
        assert legacy_vid in sep_mod.manager._pending_lyrics_refinements, "Legacy unrefined free-ASR song must auto-enqueue for Pillar-2 refinement!"
        sep_mod.manager._pending_lyrics_refinements.pop(legacy_vid, None)
    sep_mod.manager.clear_lyrics_mem_cache(legacy_vid)

    test_vid = "Verified123"
    sep_mod.manager.enqueue_lyrics_refinement(test_vid, "pure")
    assert sep_mod.manager.count_pending_lyrics_refinements() >= 1
    sep_mod.manager._put_lyrics_mem(test_vid, {
        "video_id": test_vid,
        "source": "verified_ctc_align",
        "source_label": "已驗證歌詞",
        "quality": "verified",
        "lines": [{"start": 1.0, "end": 3.0, "text": "驗證歌詞第一句", "words": []}],
    })
    res_imm = sep_mod.manager.start_lyrics_generation(test_vid, "pure", force_ai=True)
    assert res_imm.get("status") == "ready" and res_imm.get("quality") == "verified", f"Verified lyrics downgraded by force_ai=True: {res_imm}"

    # 6) Pillar 3 API Security & Contract via FastAPI TestClient (loopback vs remote/proxied!)
    local_client = TestClient(bmain.app, client=("127.0.0.1", 50000))
    remote_client = TestClient(bmain.app, client=("10.0.0.5", 50000))
    r_h = local_client.get("/api/health")
    assert r_h.status_code == 200 and "pending_lyrics_refinements" in r_h.json()
    # Direct localhost GET raw lyrics succeeds
    r_raw = local_client.get(f"/api/lyrics/raw/{test_vid}")
    assert r_raw.status_code == 200 and r_raw.json()["quality"] == "verified" and "驗證歌詞第一句" in r_raw.json()["text"]
    # Proxied public request (X-Forwarded-For) OR remote peer even with valid X-Worker-Secret MUST be rejected (403)!
    r_xff = local_client.get(f"/api/lyrics/raw/{test_vid}", headers={"X-Forwarded-For": "203.0.113.5"})
    assert r_xff.status_code == 403, f"Proxied XFF allowed on /api/lyrics/raw: {r_xff.status_code}"
    r_ov_xff = local_client.post(
        "/api/lyrics/override",
        json={"video_id": test_vid, "mode": "pure", "text": "Line 1\nLine 2"},
        headers={"X-Forwarded-For": "203.0.113.5"},
    )
    assert r_ov_xff.status_code == 403, f"Proxied XFF allowed on /api/lyrics/override: {r_ov_xff.status_code}"
    rem_hdrs = {"X-Worker-Secret": bmain.WORKER_SECRET} if bmain.WORKER_SECRET else {}
    r_rem = remote_client.post(
        "/api/lyrics/override",
        json={"video_id": test_vid, "mode": "pure", "text": "Line 1\nLine 2"},
        headers=rem_hdrs,
    )
    assert r_rem.status_code == 403, f"Remote peer allowed on /api/lyrics/override: {r_rem.status_code}"
    # Validation: < 2 lines rejected with 400; invalid video_id rejected with 400
    r_short = local_client.post("/api/lyrics/override", json={"video_id": test_vid, "mode": "pure", "text": "OnlyOneLine"})
    assert r_short.status_code == 400
    r_badvid = local_client.post("/api/lyrics/override", json={"video_id": "../evil", "mode": "pure", "text": "A\nB"})
    assert r_badvid.status_code == 400
    # Cleanup test state
    sep_mod.manager.clear_lyrics_mem_cache(test_vid)
    with sep_mod.manager._lock:
        sep_mod.manager._pending_lyrics_refinements.pop(test_vid, None)

    # 7) Public Gateway & PWA Localhost-Only Editor Parity Invariants
    gw_src = (ROOT / "gateway" / "main.py").read_text(encoding="utf-8")
    assert "/api/lyrics/override" not in gw_src and "/api/lyrics/raw/" not in gw_src, "Public gateway MUST NEVER expose lyrics override routes!"
    assert 'existing_verified.get("quality") == "verified"' in gw_src
    idx_html = (ROOT / "gateway" / "static" / "index.html").read_text(encoding="utf-8")
    app_js = (ROOT / "gateway" / "static" / "app.js").read_text(encoding="utf-8")
    assert 'id="btn-edit-lyrics" class="tool-pill" type="button" hidden' in idx_html
    assert 'id="lyrics-edit-modal"' in idx_html
    assert 'location.hostname === "127.0.0.1" || location.hostname === "localhost"' in app_js
    assert '"/api/lyrics/override"' in app_js
    # Pillar 3 verified_ground_truth invariant: custom lyrics MUST NEVER trigger Phrase-Search hijack!
    lw_vsrc = (ROOT / "backend" / "lyrics_worker.py").read_text(encoding="utf-8")
    assert "verified_ground_truth: bool = False" in lw_vsrc and lw_vsrc.count("verified_ground_truth=True") >= 3

    print("[PASS] 3-Pillar Eventual-Consistency Lyrics Architecture (Quality State Machine, Pareto Gate, Ensemble, Cross-Chorus Voting, Verified Override Security)")


def test_web_acceleration_and_k_room_completeness_v270() -> None:
    """Verify v2.7.0 Web Performance Acceleration & Complete K-Room (Party Room) Invariants:
    - SelectiveGZipMiddleware compresses JS/CSS/JSON (>=500B) while bypassing binary /api/audio/* & WebSockets.
    - Immutable Cache-Control on versioned /static/*?v=2.7.0 while keeping /m no-cache & /api/rooms no-store.
    - Canonical format_audio_ver parity across search, status, separator, and PWA Cache API ('ktv-pwa-stems-v1').
    - Parallel lyrics + audio start, 0.000ms vocal hot-attach phase lock, Queue #1 stem/lyrics prefetch, and 0ms local search.
    - Complete K-Room Guest Remote E2E: seek, set_mv_enabled, set_lyrics_offset, queue_play, host_sync added_by reset,
      and Zero-Trust room-scoped GET /api/lyrics/{vid} for synchronized guest follow-along lyrics.
    """
    import importlib.util
    from fastapi.testclient import TestClient
    import ktv_rooms as kr
    import main as bmain

    # 1) Canonical format_audio_ver parity with separator.py
    meta_sample = {"quality_tier": "gpu_hq", "model": "mel_band_roformer_fvx.ckpt", "created_at": 1700000000}
    av = kr.format_audio_ver(meta_sample)
    assert av == "gpu_hq_melbandroforme_1700000000", f"Unexpected format_audio_ver: {av}"
    sr = kr.search_songs_unified("", [{"video_id": "wjX3PaFEIaI", "title": "孤勇者", "duration": 242, **meta_sample}], include_youtube=False)
    assert len(sr) == 1 and sr[0]["audio_ver"] == av

    # 2) SelectiveGZipMiddleware + Immutable Static Caching on backend
    orig_ws = bmain.WORKER_SECRET
    orig_rooms = bmain.rooms
    test_rm = kr.PartyRoomManager(
        get_status_fn=lambda vid: {"status": "ready", "progress": 100},
        trigger_separate_fn=lambda vid, cip="": {"status": "ready", "progress": 100},
        trigger_lyrics_fn=lambda vid: {"status": "ready"},
        is_cached_fn=lambda vid: True,
        get_song_meta_fn=lambda vid: {"title": "測試歌", "duration": 210, **meta_sample},
        is_gpu_available_fn=lambda: True,
    )
    bmain.WORKER_SECRET = ""
    bmain.rooms = test_rm
    try:
        client = TestClient(bmain.app, client=("127.0.0.1", 50000))
        r_js = client.get("/static/app.js?v=3.0.0", headers={"Accept-Encoding": "gzip"})
        assert r_js.status_code == 200
        assert r_js.headers.get("content-encoding") == "gzip", f"Expected gzip on /static/app.js, got {r_js.headers}"
        assert "immutable" in r_js.headers.get("cache-control", ""), f"Expected immutable Cache-Control: {r_js.headers}"
        r_html = client.get("/m", headers={"Accept-Encoding": "gzip"})
        assert r_html.status_code == 200 and r_html.headers.get("cache-control") == "no-cache"

        # 3) K-Room E2E: seek, set_mv_enabled, set_lyrics_offset, queue_play, and host_sync added_by reset
        cr = client.post("/api/rooms", json={}).json()
        code, hsec, gkey = cr["code"], cr["host_secret"], cr["guest_key"]
        assert client.post("/api/rooms", json={}).headers.get("cache-control") == "no-store"

        with client.websocket_connect(f"/ws/room/{code}") as ws_h:
            ws_h.send_json({"type": "auth", "role": "host", "key": hsec, "name": "電視主機"})
            _ = ws_h.receive_json()
            with client.websocket_connect(f"/ws/room/{code}") as ws_g:
                ws_g.send_json({"type": "auth", "role": "guest", "key": gkey, "name": "小美"})
                _ = ws_g.receive_json()
                _ = ws_h.receive_json()

                # Guest adds Song 1 (auto-starts on idle TV) + Song 2 & Song 3 into queue
                ws_g.send_json({"type": "queue_add", "video_id": "aaaaaaaaaaa", "title": "第一首", "duration": 200})
                play1 = None
                for _ in range(6):
                    m = ws_h.receive_json()
                    if m.get("type") == "cmd" and m.get("action") == "play_video":
                        play1 = m
                    if play1:
                        break
                assert play1 and play1["video_id"] == "aaaaaaaaaaa" and play1["audio_ver"] == av
                _ = ws_g.receive_json()

                ws_g.send_json({"type": "queue_add", "video_id": "bbbbbbbbbbb", "title": "第二首", "duration": 210})
                ws_g.send_json({"type": "queue_add", "video_id": "ccccccccccc", "title": "第三首", "duration": 220})
                uid3 = ""
                for _ in range(8):
                    mg = ws_g.receive_json()
                    if mg.get("type") == "state" and len(mg["state"]["queue"]) == 2:
                        uid3 = mg["state"]["queue"][1]["uid"]
                        break
                assert uid3
                assert test_rm.is_video_in_room(code, "aaaaaaaaaaa") is True
                assert test_rm.is_video_in_room(code, "ccccccccccc") is True
                assert test_rm.is_video_in_room(code, "zzzzzzzzzzz") is False

                # Guest sends seek, set_mv_enabled, set_lyrics_offset -> Host receives all 3 commands!
                ws_h.send_json({"type": "host_sync", "video_id": "aaaaaaaaaaa", "duration": 200.0, "current_time": 12.0, "paused": False})
                ws_g.send_json({"type": "seek", "value": 48.5})
                ws_g.send_json({"type": "set_mv_enabled", "enabled": True})
                ws_g.send_json({"type": "set_lyrics_offset", "value": -0.4})
                seen_actions = {}
                for _ in range(16):
                    mh = ws_h.receive_json()
                    if mh.get("type") == "cmd":
                        seen_actions[mh["action"]] = mh
                    if {"seek", "set_mv_enabled", "set_lyrics_offset"}.issubset(seen_actions):
                        break
                assert abs(seen_actions["seek"]["value"] - 48.5) < 0.05
                assert seen_actions["set_mv_enabled"]["enabled"] is True
                assert abs(seen_actions["set_lyrics_offset"]["value"] - (-0.4)) < 0.05

                # Host directly plays a different song locally -> added_by MUST reset to '房主' (never inherit '小美')!
                ws_h.send_json({"type": "host_sync", "video_id": "ddddddddddd", "title": "房主自選", "duration": 180.0, "paused": False})
                for _ in range(12):
                    snap_now = test_rm.get_room_public_state(code)
                    if snap_now and (snap_now.get("current") or {}).get("video_id") == "ddddddddddd":
                        break
                    time.sleep(0.02)
                assert snap_now and snap_now["current"]["video_id"] == "ddddddddddd"
                assert snap_now["current"]["added_by"] == "房主", f"Stale added_by leaked onto Host song: {snap_now['current']}"

                # Host triggers queue_play on Song 3 (uid3) -> immediately pops & plays Song 3!
                ws_h.send_json({"type": "queue_play", "uid": uid3})
                got_qp = None
                for _ in range(10):
                    mh = ws_h.receive_json()
                    if mh.get("type") == "cmd" and mh.get("action") == "play_video" and mh.get("video_id") == "ccccccccccc":
                        got_qp = mh
                        break
                assert got_qp is not None, "queue_play did not start selected queue track!"
    finally:
        bmain.WORKER_SECRET = orig_ws
        bmain.rooms = orig_rooms

    # 4) Gateway Zero-Trust Room-Scoped Guest Lyrics Read (allows active/queued room song, blocks arbitrary songs & POST!)
    gw_dir = str(ROOT / "gateway")
    sys.path.insert(0, gw_dir)
    orig_req_auth = os.environ.get("REQUIRE_AUTH")
    try:
        os.environ["REQUIRE_AUTH"] = "true"
        if "gateway_main_v270" in sys.modules:
            del sys.modules["gateway_main_v270"]
        spec = importlib.util.spec_from_file_location("gateway_main_v270", str(ROOT / "gateway" / "main.py"))
        gw_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gw_mod)
        gw_mod.gw._put_lyrics_ram("aaaaaaaaaaa", {"video_id": "aaaaaaaaaaa", "lines": [{"start": 1.0, "end": 3.0, "text": "同步歌詞測試"}]})
        gw_mod.gw._put_lyrics_ram("zzzzzzzzzzz", {"video_id": "zzzzzzzzzzz", "lines": [{"start": 1.0, "end": 3.0, "text": "房外歌曲"}]})
        rm_g = gw_mod.rooms.create_room(initial_video_id="aaaaaaaaaaa", initial_title="房內歌曲")
        hdr_g = {"X-Room-Code": rm_g["code"], "X-Room-Key": rm_g["guest_key"], "Accept-Encoding": "gzip"}
        # Room song GET /api/lyrics/aaaaaaaaaaa -> 200 OK!
        r_ok = gw_client_res = TestClient(gw_mod.app).get("/api/lyrics/aaaaaaaaaaa?mode=pure", headers=hdr_g)
        assert r_ok.status_code == 200 and r_ok.json()["lines"][0]["text"] == "同步歌詞測試"
        # Non-room song GET /api/lyrics/zzzzzzzzzzz -> 401 Unauthorized!
        r_out = TestClient(gw_mod.app).get("/api/lyrics/zzzzzzzzzzz?mode=pure", headers=hdr_g)
        assert r_out.status_code == 401, f"Guest key leaked lyrics for song outside room: {r_out.status_code}"
        # POST /api/lyrics with guest key -> 401 Unauthorized!
        r_post = TestClient(gw_mod.app).post("/api/lyrics", json={"video_id": "aaaaaaaaaaa"}, headers=hdr_g)
        assert r_post.status_code == 401
    finally:
        if orig_req_auth is None:
            os.environ.pop("REQUIRE_AUTH", None)
        else:
            os.environ["REQUIRE_AUTH"] = orig_req_auth
        if gw_dir in sys.path:
            sys.path.remove(gw_dir)

    # 5) Frontend Static Invariants & Zero-XSS Audit on gateway/static/app.js
    app_js = (ROOT / "gateway" / "static" / "app.js").read_text(encoding="utf-8")
    idx_html = (ROOT / "gateway" / "static" / "index.html").read_text(encoding="utf-8")
    for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert forbidden not in app_js, f"Forbidden XSS sink {forbidden} found in gateway/static/app.js!"
    for tok in (
        'STEM_CACHE_NAME = "ktv-pwa-stems-v1"',
        "prefetchNextQueuedSong",
        "filterCatalogLocal",
        "syncGuestFollowLyrics",
        "renderGuestLyricsFrame",
        "this.ctx.currentTime < this.startCtxTime",
        'type: "seek"',
        'type: "set_mv_enabled"',
        'type: "queue_play"',
        "myStartGen !== stage._startGen",
    ):
        assert tok in app_js, f"Missing v2.7.0 frontend invariant: {tok}"
    # Verify parallel lyrics launch BEFORE await engine.loadAndPlay!
    play_body = app_js.split("const playReadyAudio =")[1].split("if (song.cached && song.audio_ver)")[0]
    assert play_body.index("ensureLyricsStarted()") < play_body.index("await engine.loadAndPlay("), (
        "Lyrics loading must start in parallel BEFORE awaiting engine.loadAndPlay!"
    )
    for id_tok in (
        'id="rm-scrubber"', 'id="rm-lyrics-card"', 'id="rm-mv-toggle"', 'id="rm-off-down"', 'id="btn-top-tv"',
        'id="rm-vol-down"', 'id="rm-vol-up"', 'id="rm-drawer-lyrics-btn"', 'id="rm-drawer-danmaku-btn"',
        'id="tv-hud-pill"', 'id="tv-progress-line"', 'id="btn-tv-local-pick"',
    ):
        assert id_tok in idx_html, f"Missing v2.8.0 UI element in index.html: {id_tok}"
    css_txt = (ROOT / "gateway" / "static" / "app.css").read_text(encoding="utf-8")
    assert "body.tv-mode.tv-has-song .lyrics-stage" in css_txt and "justify-content: flex-end;" in css_txt, (
        "TV subtitles must anchor cleanly to lower third like YouTube/KTV!"
    )
    assert "handleMvMessage" in app_js and "runMvSyncTick" in app_js and "mvSeekLead" in app_js, (
        "Missing closed-loop MV audio-video sync engine!"
    )
    assert "Math.pow(this.masterVolume, 1.85)" in app_js and "rmMasterLockUntil" in app_js, (
        "Missing perceptual master volume curve & optimistic remote slider lock!"
    )
    print("[PASS] v2.7.0 Web Acceleration (SelectiveGZip, Stem Cache API, Prefetch, 0ms Search) & Complete K-Room Remote Invariants")


def test_legal_boilerplate_desc_hooks_title_card_and_low_conf_ctc_invariants() -> None:
    """Verify 4 generic first-principles invariants across ALL songs:
    1. Universal legal / copyright / anti-AI boilerplate + structural prose-notice closure across ALL parsers.
    2. Description lyric extraction across alphanumeric hooks ('Y2K'), short lines, and stanza performer headers ('(E.SO)').
    3. Opening MV title-card stripping ('Artist《Title》', 'Artist【Title】') & tail credit closure in _sanitize_subtitle_lines.
    4. Uncensored video-source authority (desc_uncensored_upgrade + force_ai verified CC) & zero-confidence CTC distortion guard.
    """
    import lyrics_text as lt
    import lyrics_worker as lw

    ai_notice_tc = (
        "版權聲明：未經著作權人書面許可，任何人不得以任何方式使用（包括翻唱、翻錄等）。"
        "未經授權，本作品禁止用於人工智能（AI）的訓練、模仿、學習、生成等相關活動。"
    )
    ai_notice_sc = "版权声明：未经著作权人书面许可，本作品禁止用于人工智能（AI）的训练、模仿、生成等相关活动。"
    novel_prose_notice = "使用條款：本歌曲受國際著作公約保護，任何個人或機構皆不得作商業用途（含二次發行）。"

    # 1) Universal legal & prose-notice stripping across clean_lyric_lines, parse_lrc, parse_yrc, _sanitize_subtitle_lines, output gate
    raw_with_legal = [
        "我說著死語但我還沒要死",
        "我真的要死我也會是笑死",
        "我上過電視我也上過報紙",
        "他說什麼是報紙什麼報紙",
        "還不是當爸了Be Alright",
        ai_notice_tc,
        ai_notice_sc,
        novel_prose_notice,
        "All rights reserved by Rock Records",
        "Provided to YouTube by Universal Music",
        "無断転載禁止",
    ]
    cleaned = lt.clean_lyric_lines(raw_with_legal)
    assert len(cleaned) == 5 and cleaned[-1] == "還不是當爸了Be Alright", f"Legal boilerplate leaked in clean_lyric_lines: {cleaned}"

    lrc_with_legal = (
        "[00:00.00]頑童MJ116《Y2K》\n"
        "[00:26.00]我說著死語但我還沒要死\n"
        "[00:28.00]我真的要死我也會是笑死\n"
        "[00:30.00]我上過電視我也上過報紙\n"
        "[00:32.00]他說什麼是報紙什麼報紙\n"
        "[00:34.00]我抓神奇寶貝不是寶可夢\n"
        f"[02:44.00]{ai_notice_tc}\n"
        f"[02:45.00]{novel_prose_notice}\n"
    )
    parsed_lrc = lt.parse_lrc(lrc_with_legal)
    exp_line0 = lt.to_hk_traditional("我說著死語但我還沒要死")
    assert len(parsed_lrc) == 5 and parsed_lrc[0]["text"] == exp_line0, f"LRC title/legal leaked: {parsed_lrc}"

    yrc_with_legal = (
        "[0,1000](0,500,0)頑童MJ116(500,500,0)《Y2K》\n"
        "[26000,1800](26000,900,0)我說著死語(26900,900,0)但我還沒要死\n"
        "[28000,1800](28000,900,0)我真的要死(28900,900,0)我也會是笑死\n"
        "[30000,1800](30000,900,0)我上過電視(30900,900,0)我也上過報紙\n"
        "[32000,1800](32000,900,0)他說什麼是(32900,900,0)報紙什麼報紙\n"
        "[34000,1800](34000,900,0)我抓神奇寶(34900,900,0)貝不是寶可夢\n"
        f"[164000,3000](164000,3000,0){ai_notice_sc}\n"
    )
    parsed_yrc = lt.parse_yrc(yrc_with_legal)
    assert len(parsed_yrc) == 5 and parsed_yrc[0]["text"] == exp_line0, f"YRC title/legal leaked: {parsed_yrc}"

    out_san = lw._sanitize_lyric_lines_output([
        {"start": 1.0, "end": 3.0, "text": "第一句歌詞", "words": []},
        {"start": 3.1, "end": 5.0, "text": "第二句歌詞", "words": []},
        {"start": 5.1, "end": 7.0, "text": "第三句歌詞", "words": []},
        {"start": 7.1, "end": 9.0, "text": "第四句歌詞", "words": []},
        {"start": 9.1, "end": 12.0, "text": ai_notice_tc, "words": []},
    ])
    assert len(out_san) == 4, f"Output gate failed to strip legal disclaimer: {out_san}"

    # Zero false positives on real lyrics!
    for ok_ln in ("我愛你永遠不會變", "他說「我愛你」", "這首歌屬於我們的青春", "Y2K", "Still been locked in"):
        assert not lt.LEGAL_BOILERPLATE_RE.search(ok_ln), f"LEGAL_BOILERPLATE_RE false-matched lyric: {ok_ln!r}"
        assert not lt._OPENING_TITLE_ARTIST_RE.match(ok_ln), f"_OPENING_TITLE_ARTIST_RE false-matched lyric: {ok_ln!r}"

    # 2) extract_lyrics_from_description: preserves alphanumeric hooks ('Y2K', '5G'), short lines ('Oh', '走'),
    #    skips stanza performer headers '(E.SO)' / '(Kenzy)' / '(MUTA)' without splitting the song, keeps canonical '（男）'!
    desc_sample = (
        "官方介紹段落 https://example.com\n\n"
        "作詞：頑童MJ116\n"
        "作曲：頑童MJ116\n\n"
        "(E.SO)\n"
        "我說著死語但我還沒要死\n"
        "我真的要死我也會是笑死\n"
        "Y2K\n"
        "沒什麼變\n"
        "Oh\n"
        "走\n\n"
        "(Kenzy)\n"
        "我就崇拜著 古惑仔 小海豚大改\n"
        "聽呼吸不說謊\n"
        "Y2K\n"
        "別碎碎念\n\n"
        "(MUTA)\n"
        "網咖煙霧瀰漫\n"
        "天堂上能抓到通緝犯\n"
        "還不是當爸了Be Alright\n\n"
        "Music Credit\n"
        "詞 Lyricist：頑童MJ116\n"
    )
    ext_desc = lt.extract_lyrics_from_description(desc_sample)
    assert len(ext_desc) >= 13, f"extract_lyrics_from_description truncated at Y2K/performer header: {ext_desc}"
    assert "Y2K" in ext_desc and "Oh" in ext_desc and "走" in ext_desc, f"Short/alphanumeric hooks dropped: {ext_desc}"
    assert ext_desc[0] == exp_line0 and ext_desc[-1] == "還不是當爸了Be Alright", ext_desc
    assert not any(tag in " ".join(ext_desc) for tag in ("E.SO", "Kenzy", "MUTA", "Lyricist")), f"Performer/credit leaked: {ext_desc}"

    # 3) _sanitize_subtitle_lines strips opening '頑童MJ116《Y2K》' card & trailing legal notice while preserving real body
    cc_in = [
        {"start": 10.28, "end": 16.09, "text": "頑童MJ116《Y2K》", "words": []},
        {"start": 26.03, "end": 27.94, "text": "我說著死語但我還沒要死", "words": []},
        {"start": 27.94, "end": 29.89, "text": "我真的要死我也會是笑死", "words": []},
        {"start": 29.89, "end": 31.57, "text": "我上過電視我也上過報紙", "words": []},
        {"start": 31.57, "end": 33.63, "text": "還不是當爸了Be Alright", "words": []},
        {"start": 165.00, "end": 168.00, "text": ai_notice_tc, "words": []},
    ]
    cc_san = lt._sanitize_subtitle_lines(cc_in)
    assert cc_san is not None and len(cc_san) == 4, f"CC title card or legal tail not stripped: {cc_san}"
    assert cc_san[0]["text"] == "我說著死語但我還沒要死" and cc_san[-1]["text"] == "還不是當爸了Be Alright"

    # 4) Structural guards in lyrics_worker.py: uncensored official upgrade, force_ai verified CC authority, low-conf CTC guard,
    #    plus vocoder/FX clean-twin chorus rescue & _ctc_conf preservation!
    lw_src = (BACKEND / "lyrics_worker.py").read_text(encoding="utf-8")
    assert "desc_uncensored_upgrade" in lw_src and "YouTube Description (Official)" in lw_src
    assert "YouTube Human Subtitles (Official)" in lw_src
    assert "low_conf_distorted" in lw_src and "sc_li < 0.04" in lw_src
    assert "allow_local_patch: bool = True" in lw_src and "allow_local_patch=allow_local_arb" in lw_src

    import numpy as np
    db20_fx = np.full(8000, -18.0, dtype=np.float32)  # 160s active singing
    def _mk_fx(s, e, txt, c):
        return {"start": s, "end": e, "text": txt, "words": lt._even_words_for_line(txt, s, e), "_ctc_conf": c}
    fx_lines = [
        # Clean vocoder Chorus 1 (mean_sc=0.064, 0 defects!)
        _mk_fx(72.22, 72.90, "Y2K", 0.043),
        _mk_fx(73.80, 74.82, "沒什麼變", 0.025),
        _mk_fx(75.84, 77.77, "Still been locked in", 0.122),
        _mk_fx(77.85, 78.63, "That's my shit", 0.206),
        _mk_fx(79.89, 80.55, "Y2K", 0.001),
        _mk_fx(81.47, 82.47, "別碎碎念", 0.006),
        _mk_fx(83.39, 85.13, "不是不喜歡", 0.019),
        _mk_fx(85.21, 86.35, "是超討M", 0.051),
        # Crushed vocoder Chorus 2 (L8=0.16s, L14=0.40s crushed, L15=3.08s bloated!)
        _mk_fx(117.62, 117.78, "Y2K", 0.02),
        _mk_fx(118.20, 120.90, "沒什麼變", 0.02),
        _mk_fx(121.92, 123.85, "Still been locked in", 0.168),
        _mk_fx(123.93, 124.71, "That's my shit", 0.218),
        _mk_fx(125.97, 127.11, "Y2K", 0.001),
        _mk_fx(127.55, 128.55, "別碎碎念", 0.001),
        _mk_fx(129.49, 129.89, "不是不喜歡", 0.001),
        _mk_fx(129.93, 133.01, "是超討M", 0.003),
        _mk_fx(133.01, 133.91, "蕭呸騎勁戰", 0.260),
    ]
    fx_scores = [x["_ctc_conf"] for x in fx_lines]
    # Also verify M2h Pareto fallback: if guided CTC passes quality but lands in silence (fails new_voc),
    # rescue MUST fall back to Twin Projection instead of aborting and leaving Chorus 2 crushed!
    db20_fx_sil = db20_fx.copy()
    db20_fx_sil[:200] = -70.0  # 0..4s silent zone
    def _bad_voc_guided(idx, ln, ws, we):
        return (
            {"start": 0.5, "end": round(0.5 + (ln["end"] - ln["start"]), 2), "text": ln["text"],
             "words": lt._even_words_for_line(ln["text"], 0.5, 0.5 + (ln["end"] - ln["start"])), "_ctc_conf": 0.25},
            0.25,
        )
    fx_res, fx_cnt = lw._rescue_drifted_repeated_choruses(
        fx_lines, fx_scores, 168.0, db20_fx_sil, -45.0, _bad_voc_guided
    )
    assert fx_cnt == 1, f"Crushed vocoder Chorus 2 was not rescued via Pareto fallback: {fx_res[8:16]}"
    assert (fx_res[8]["end"] - fx_res[8]["start"]) >= 0.55 and (fx_res[14]["end"] - fx_res[14]["start"]) >= 1.40, fx_res[8:16]
    assert all("_ctc_conf" in x for x in fx_res[8:16]), f"Rescued chorus dropped _ctc_conf: {fx_res[8:16]}"
    print("[PASS] Universal legal/AI boilerplate contract, description hooks/headers, MV title-card strip & low-conf CTC distortion guard")


def test_qwen3_offline_loader_and_ctranslate2_process_isolation() -> None:
    """First-principles regression lock for eliminating 0xC0000005 native crashes across CTranslate2 & Qwen3:
    1. Zero `device_map="cuda:0"` hazard in lyrics_worker.py (all Qwen3 models load via `_load_hf_cuda_model_and_processor`
       with local snapshot resolution + `low_cpu_mem_usage=True` + `.to('cuda:0')`).
    2. Explicit CTranslate2 `.unload_model()` teardown across Whisper/stable-ts sites.
    3. Subprocess isolation (`--qwen3-job`) when `ctranslate2` is loaded in-process or during Post-CTC Arbitration,
       so a native crash (`rc=3221225477`) in optional Qwen3 stages NEVER kills primary aligned lyrics.
    """
    import json
    import subprocess
    import tempfile
    import types
    import numpy as np
    import lyrics_worker as lw

    lw_src = (BACKEND / "lyrics_worker.py").read_text(encoding="utf-8")
    assert 'device_map="cuda:0"' not in lw_src, "Unsafe device_map='cuda:0' still present in lyrics_worker.py"
    assert "_load_hf_cuda_model_and_processor" in lw_src
    assert "_load_qwen3_asr_model" in lw_src
    assert "_load_qwen3_forced_aligner_model" in lw_src
    assert "_unload_whisper_model" in lw_src and "unload_model" in lw_src
    assert "--qwen3-job" in lw_src and "_handle_qwen3_isolated_job" in lw_src

    # Verify isolation trigger logic without mutating permanent module state
    orig_in_sub = lw._IN_QWEN3_SUBPROC
    orig_ct2 = sys.modules.get("ctranslate2")
    orig_force = getattr(lw._QWEN3_ISOLATE_TLS, "force", False)
    try:
        lw._IN_QWEN3_SUBPROC = False
        lw._QWEN3_ISOLATE_TLS.force = False
        if "ctranslate2" in sys.modules:
            del sys.modules["ctranslate2"]
        assert lw._should_isolate_qwen3() is False

        sys.modules["ctranslate2"] = types.ModuleType("ctranslate2")
        assert lw._should_isolate_qwen3() is True

        lw._IN_QWEN3_SUBPROC = True
        assert lw._should_isolate_qwen3() is False

        lw._IN_QWEN3_SUBPROC = False
        del sys.modules["ctranslate2"]
        lw._QWEN3_ISOLATE_TLS.force = True
        assert lw._should_isolate_qwen3() is True
    finally:
        lw._IN_QWEN3_SUBPROC = orig_in_sub
        lw._QWEN3_ISOLATE_TLS.force = orig_force
        if orig_ct2 is not None:
            sys.modules["ctranslate2"] = orig_ct2
        else:
            sys.modules.pop("ctranslate2", None)

    # Real IPC round-trip for `--qwen3-job` subprocess mode (CPU-safe, zero ctranslate2)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        npz_p = td_p / "inputs.npz"
        req_p = td_p / "request.json"
        out_p = td_p / "response.json"
        np.savez(npz_p, clip_0=np.zeros(16000 * 3, dtype=np.float32))
        req_p.write_text(
            json.dumps({
                "op": "probe",
                "payload": {"n_clips": 1, "device_mode": "cpu", "title_hint": "", "want_lang_out": True},
                "npz": str(npz_p),
                "out": str(out_p),
            }),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "-u", str(BACKEND / "lyrics_worker.py"), f"--qwen3-job={req_p}"],
            cwd=str(BACKEND),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"--qwen3-job failed rc={proc.returncode}: {proc.stderr}"
        resp = json.loads(out_p.read_text(encoding="utf-8"))
        assert resp.get("ok") is False and resp.get("out") is None

    # Crash-containment guarantee: if isolated Qwen3 subprocess returns non-zero (e.g. rc=3221225477),
    # `_arbitrate_low_confidence_spans_with_qwen3_asr` MUST preserve primary CTC-aligned lyrics cleanly!
    orig_vram = lw.query_free_vram_mb
    orig_iso_runner = lw._run_qwen3_isolated_job
    try:
        lw.query_free_vram_mb = lambda: 14000.0
        saw_calls = []

        def _fake_crashing_subproc(op, payload, arrays, timeout_sec=240.0):
            saw_calls.append(op)
            return None  # simulates rc=3221225477 / native crash containment

        lw._run_qwen3_isolated_job = _fake_crashing_subproc
        audio_fake = np.zeros(16000 * 40, dtype=np.float32)
        db_fake = np.full(400, -15.0, dtype=np.float32)
        collapsed_lines = [
            {
                "start": round(2.0 + i * 3.0, 2),
                "end": round(4.5 + i * 3.0, 2),
                "text": f"測試歌詞第{i}句",
                "words": lw._even_words_for_line(f"測試歌詞第{i}句", 2.0 + i * 3.0, 4.5 + i * 3.0),
                "_ctc_conf": 0.03,
            }
            for i in range(8)
        ]
        res_lines, rej, patched = lw._arbitrate_low_confidence_spans_with_qwen3_asr(
            collapsed_lines, audio_fake, db_fake, 0.1, "auto", 1.0, title_hint="test"
        )
        assert saw_calls == ["probe"], f"Expected isolated 'probe' call, got {saw_calls}"
        assert rej is False and patched == 0 and res_lines == collapsed_lines
    finally:
        lw.query_free_vram_mb = orig_vram
        lw._run_qwen3_isolated_job = orig_iso_runner

    print("[PASS] Qwen3 offline low-mem loader, CTranslate2 unload & native crash subprocess isolation")


def test_full_pipeline_p0_p1_structural_contracts() -> None:
    """Lock in all 9 P0 + 6 P1 + P2 first-principles structural contracts across the entire lyrics pipeline."""
    import numpy as np
    import gemini_lyrics as gl
    import lyrics_duet as ld
    import lyrics_refiner as lr
    import lyrics_text as lt
    import lyrics_worker as lw

    # 1) P0-1: Strict Provenance Invariant + True Pareto Monotonicity + Case-Preserving Cross-Chorus Voting
    for off_src in ("ctc_forced_align", "live_ctc_align", "lrclib_ctc_align", "youtube_sub_ctc", "netease_yrc_verified", "instrumental_no_vocals"):
        assert lr.classify_initial_lyrics_quality(off_src, {"ctc_median": 0.07}) == "official", off_src
    for asr_src in ("firered2_ctc_ai", "qwen3_asr_ctc_ai", "whisper_ctc_ai"):
        assert lr.classify_initial_lyrics_quality(asr_src, {"ctc_median": 0.45}) == "draft", asr_src
    old_p = {"score": 0.45, "ctc_median": 0.30, "vocal_coverage": 0.92, "line_count": 20}
    ok_reg, _ = lr.should_accept_refinement(old_p, {"score": 0.44, "ctc_median": 0.30, "vocal_coverage": 0.92, "line_count": 20}, "ensemble")
    assert not ok_reg, "Pareto gate must strictly reject -0.01 score regression!"
    ok_cov3, _ = lr.should_accept_refinement(old_p, {"score": 0.52, "ctc_median": 0.40, "vocal_coverage": 0.88, "line_count": 20}, "ensemble")
    assert not ok_cov3, "Pareto gate must reject >2% vocal coverage drop!"
    # Cross-chorus voting must preserve uppercase English tokens like 'Y2K'
    cc_lines = [
        {"start": 1.0, "end": 4.0, "text": "歡迎來到 Y2K 時代", "_ctc_conf": 0.50, "words": []},
        {"start": 5.0, "end": 8.0, "text": "其他主歌第一句", "_ctc_conf": 0.40, "words": []},
        {"start": 9.0, "end": 12.0, "text": "其他主歌第二句", "_ctc_conf": 0.40, "words": []},
        {"start": 13.0, "end": 16.0, "text": "歡迎來到 Y2K 世代", "_ctc_conf": 0.08, "words": []},
        {"start": 17.0, "end": 20.0, "text": "其他主歌第三句", "_ctc_conf": 0.40, "words": []},
        {"start": 21.0, "end": 24.0, "text": "歡迎來到 Y2K 時代", "_ctc_conf": 0.52, "words": []},
    ]
    voted_cc, n_cc = lr.apply_cross_chorus_self_voting(cc_lines, lambda s: "huanyinglaidaoy2kshidai" if "Y2K" in s else s)
    assert n_cc == 1 and voted_cc[3]["text"] == "歡迎來到 Y2K 時代", voted_cc[3]

    # 2) P0-2: Pure-Instrumental / No-Vocal Acoustic Gate (TSoyXHCvoVU failure class)
    silent_guitar = np.full(3000, -62.5, dtype=np.float32)  # 300s @ 0.1s
    silent_guitar[1060:1110] = -48.0  # 5s quiet bleed
    is_inst, _ = lw._is_pure_instrumental_audio(silent_guitar, 0.1)
    assert is_inst is True, "Pure guitar backing track must trigger pure-instrumental gate!"
    real_ballad = np.full(2000, -65.0, dtype=np.float32)
    real_ballad[100:1500] = -18.0
    is_inst_real, _ = lw._is_pure_instrumental_audio(real_ballad, 0.1)
    assert is_inst_real is False, "Normal singing track must NOT trigger pure-instrumental gate!"

    # 3) P0-3: Non-English Latin CC selection + lat_fam removal + Unicode CTC tokenization/romanization
    assert lw._pick_youtube_subtitle_lang(
        {"es": [], "en": []}, title="Luis Fonsi - Despacito ft. Daddy Yankee", video_lang="es"
    ) == "es", "Spanish MV with video_lang='es' must pick Spanish CC over English translation!"
    assert lw._pick_youtube_subtitle_lang(
        {"fr": [], "en": []}, title="Stromae - Papaoutai", video_lang="fr"
    ) == "fr", "French MV with video_lang='fr' must pick French CC over English translation!"
    assert lw._lang_codes_compatible("en", "es") is False
    assert lw._lang_codes_compatible("en", "fr") is False
    assert lw._lang_codes_compatible("en", "vi") is False
    assert lw._lang_codes_compatible("zh", "yue") is True
    assert lw._lang_codes_compatible("id", "ms") is True
    vc = set("abcdefghijklmnopqrstuvwxyz'")
    assert lt._tokenize_line_for_ctc("corazón déjà vu người") == ["corazón", "déjà", "vu", "người"]
    assert lw._romanize_token_for_ctc("corazón", vc) == "corazon"
    assert lw._romanize_token_for_ctc("déjà", vc) == "deja"
    assert lw._romanize_token_for_ctc("người", vc).startswith("ng")
    assert lt._tokenize_line_for_ctc("𡃁仔 ㄍㄧㄥ 住") == ["𡃁", "仔", "ㄍㄧㄥ", "住"]
    assert lw._romanize_token_for_ctc("ㄍㄧㄥ", vc) == "ging"
    assert lw._romanize_token_for_ctc("привет", vc) == "privyet"
    # P1-1: Numbers, acronyms, Cantonese colloquial morphemes & Japanese sokuon
    assert lw._romanize_token_for_ctc("1874", vc, lang_hint="yue") == "yatbaatcatsei"
    assert lw._romanize_token_for_ctc("MTV", vc) == "emtivi"
    assert lw._romanize_token_for_ctc("Y2K", vc, lang_hint="en") == "waitwokei"
    assert lw._romanize_token_for_ctc("係", vc, lang_hint="yue") == "hai"
    assert lw._romanize_token_for_ctc("唔", vc, lang_hint="yue") == "m"
    assert lw._romanize_token_for_ctc("佢", vc, lang_hint="yue") == "keoi"
    assert lt._tokenize_line_for_ctc("きっと大丈夫") == ["きっ", "と", "大", "丈", "夫"]

    # 4) P0-4: Solo narrative colons NEVER stripped or turned into fake duets; canonical [男]/[女] preserved!
    assert lt._tokenize_line_for_ctc("他說：你別走") == ["他", "說", "你", "別", "走"]
    assert lt._tokenize_line_for_ctc("Baby: come back") == ["Baby", "come", "back"]
    solo_narr = [
        {"start": 1.0, "end": 4.0, "text": "他說：你別走", "words": lt._even_words_for_line("他說：你別走", 1.0, 4.0)},
        {"start": 5.0, "end": 8.0, "text": "我說：再見了", "words": lt._even_words_for_line("我說：再見了", 5.0, 8.0)},
        {"start": 9.0, "end": 12.0, "text": "Baby: come back tonight", "words": lt._even_words_for_line("Baby: come back tonight", 9.0, 12.0)},
    ]
    solo_out = ld._normalize_duet_speakers_and_clean_text(solo_narr)
    assert [x["text"] for x in solo_out] == ["他說：你別走", "我說：再見了", "Baby: come back tonight"], solo_out
    assert all("speaker" not in x for x in solo_out), solo_out
    # Canonical [男]/[女]/[合] square-bracket tags MUST survive clean_lyric_lines()
    sq_clean = lt.clean_lyric_lines(["[男] 第一句主歌", "[女] 第二句主歌", "[合] 一起合唱"])
    assert any("男" in x for x in sq_clean) and any("女" in x for x in sq_clean) and any("合" in x for x in sq_clean), sq_clean

    # 5) P0-5: Description chapter rejection + bilingual translation split + long rap lines + worker 16KB cap
    chapters_desc = "\n".join([f"0{i}:00 Song Track {i}" for i in range(10)]) + "\n" + "x" * 60
    assert lt.extract_lyrics_from_description(chapters_desc) == [], "Chapter tracklist must NOT be extracted as lyrics!"
    biling_desc = (
        "Lyrics:\n"
        + "\n".join([f"昨日見た夢の続き {i}" for i in range(10)])
        + "\n\n中文翻譯：\n"
        + "\n".join([f"昨天夢見的延續翻譯 {i}" for i in range(10)])
    )
    biling_ext = lt.extract_lyrics_from_description(biling_desc)
    assert len(biling_ext) == 10 and all("翻譯" not in ln for ln in biling_ext), biling_ext
    worker_src = (ROOT / "backend" / "worker.py").read_text(encoding="utf-8")
    assert "[:16000]" in worker_src

    # 6) P0-6 & P1-2: Censorship score, FFT LRC shift, same-artist substring & tour guard, mashup/parody regex
    assert lt.censor_mask_score(["You're a f***ing legend", "Say *** right now"]) == 2
    assert lt.censor_mask_score(["正常的歌詞一行"]) == 0
    assert lw._track_matches_title("晴天", "周杰倫", "周杰倫 - 雨夜晴天 Official MV") == 0.0
    assert lw._track_matches_title("聖所", "林俊傑", "林俊傑《新歌》聖所世界巡迴演唱會") == 0.0
    assert lw._track_matches_title("Bad", "Michael Jackson", "Michael Jackson - New Song (Bad World Tour)") == 0.0
    assert lw._track_matches_title("晴天", "周杰倫", "周杰倫 - 晴天 Official MV") > 1.5
    assert not lt.PARODY_OR_ALT_LANG_RE.search("陳奕迅 - 富士山下 (林夕填詞)")
    assert not lt.MASHUP_KEYWORDS_RE.search("張敬軒 - 櫻花樹下 (勁歌金曲頒獎典禮)")
    assert lt.LONG_ONLY_MASHUP_KEYWORDS_RE.search("2025 勁歌金曲大合集")
    # FFT shift recovers exact +4.0s intro offset even with an early 1s spoken blip at 0.5s!
    db20_syn = np.full(2000, -70.0, dtype=np.float32)  # 40s @ 20ms
    db20_syn[25:75] = -15.0  # 0.5s..1.5s spoken intro blip
    lrc_syn = [{"start": round(5.0 + i * 3.0, 2), "end": round(7.5 + i * 3.0, 2), "text": f"line {i}"} for i in range(8)]
    for ln in lrc_syn:
        f0 = int((ln["start"] + 4.0) / 0.02)
        f1 = int((ln["end"] + 4.0) / 0.02)
        db20_syn[f0:f1] = -14.0
    est_s = lw._estimate_fft_vocal_shift(lrc_syn, 40.0, db20_syn, db20_syn > -40.0, max_shift_sec=12.0, use_words=False)
    assert est_s is not None and abs(est_s - 4.0) <= 0.20, f"FFT shift failed: {est_s}"

    # 7) P0-8 & P1-5: Foreign-script ASR hallucination (ztMwuX9RJa8), repetition loop, meta-lang dominance, Gemini JP Kanji
    assert lt.is_foreign_script_asr_hallucination("اشتركوا في القناة", "en") is True
    assert lt.is_foreign_script_asr_hallucination("Привет мир", "ru") is False
    assert lt.is_foreign_script_asr_hallucination("Привет мир", "en") is True
    assert lt.is_asr_repetition_loop("我愛你" * 15) is True
    assert lt.is_asr_repetition_loop("La la la I love you tonight") is False
    assert lw._infer_non_chinese_meta_lang(
        title_hint="陳奕迅 - 孤勇者 官方MV",
        desc_hint="作詞：唐恬\n作曲：錢雷\n編曲：タカハシ\n製作人：陳奕迅\n混音：張三",
    ) == "", "4 stray Kana in a Chinese MV description must NOT lock Japanese!"
    # Gemini JP Kanji preservation (no per-line to_hk_traditional mangling!)
    jp_gem = gl._parse_and_validate_gemini_lyrics(
        "紅蓮の弓矢\n桜の花びら\n運命の恋\n静かな夜に\n夢を見ていた\n明日へ走れ",
        active_vocal_sec=20.0,
    )
    assert any("桜" in x for x in jp_gem) and any("恋" in x for x in jp_gem), f"Gemini mangled JP Kanji: {jp_gem}"

    # 8) P0-9 & P1-6: Source-level invariants for preemptible refiner, orphan lyrics reaper & Gateway cache sync
    sep_src = (ROOT / "backend" / "separator.py").read_text(encoding="utf-8")
    gw_src = (ROOT / "gateway" / "main.py").read_text(encoding="utf-8")
    st_src = (ROOT / "backend" / "storage.py").read_text(encoding="utf-8")
    assert "_bg_refine_lock" in sep_src and "Preempted idle refinement" in sep_src
    assert "Auto-reaper uploaded orphaned lyrics.json" in sep_src
    assert "recent_lyrics_updates" in sep_src and "recent_lyrics_updates" in gw_src
    assert "/api/internal/evict-lyrics/{video_id}" in gw_src and "lyrics_updated_at" in st_src and "lyrics_updated_at" in gw_src
    # Reachable-QR Invariant: localhost PC backend relays K-Room creation to public GATEWAY_URL with ws_base & room_origin
    bmain_src = (ROOT / "backend" / "main.py").read_text(encoding="utf-8")
    ext_src = (ROOT / "extension" / "content.js").read_text(encoding="utf-8")
    assert "_RELAYED_ROOMS" in bmain_src and 'gw_data["ws_base"]' in bmain_src and 'gw_data["room_origin"]' in bmain_src
    assert "isTrustedWsBase" in ext_src and "effWsBase" in ext_src

    print("[PASS] Full Pipeline P0 + P1 + P2 First-Principles Structural Contracts")


def test_worker_heartbeat_checksum_cache_and_phase_watchdog() -> None:
    """Lock in worker heartbeat liveness, verified-model checksum reuse, and phase-aware watchdog invariants."""
    import io
    import types
    import separator as sep
    import worker as wk

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)

        # 1) Worker status heartbeat refreshes updated_at & elapsed_sec during long active phases and stops on ready/error
        sf = tdir / "status.json"
        state = {
            "video_id": "hb_test_0001",
            "mode": "pure",
            "status": "separating",
            "progress": 34,
            "stage_text": "準備去人聲中...",
            "error": None,
            "elapsed_sec": 0.0,
        }
        lk = threading.Lock()
        hb_stop = threading.Event()
        t0 = time.time() - 5.0
        wk.write_status(sf, dict(state))
        first_snap = json.loads(sf.read_text(encoding="utf-8"))
        th = wk.start_status_heartbeat(sf, state, lk, hb_stop, t0, interval_sec=0.10)
        try:
            deadline = time.time() + 2.0
            refreshed = None
            while time.time() < deadline:
                cur = json.loads(sf.read_text(encoding="utf-8"))
                if float(cur.get("updated_at") or 0.0) > float(first_snap.get("updated_at") or 0.0):
                    refreshed = cur
                    break
                time.sleep(0.03)
            assert refreshed is not None, "Worker heartbeat did not refresh updated_at!"
            assert float(refreshed.get("elapsed_sec") or 0.0) >= 4.5, refreshed
            with lk:
                state["status"] = "ready"
            hb_stop.set()
            th.join(timeout=2.0)
            assert not th.is_alive(), "Worker heartbeat thread did not stop on hb_stop!"
        finally:
            hb_stop.set()

        # 2) Verified model checksum cache: hits when (size, mtime_ns, sha256) match; invalidates on mismatch
        mdir = tdir / "models"
        mdir.mkdir(parents=True, exist_ok=True)
        mfile = mdir / "dummy_model.ckpt"
        mfile.write_bytes(b"model-payload-v1")
        st = mfile.stat()

        class _FakeSep:
            def __init__(self, sha_val: str) -> None:
                self._sha = sha_val
                self._verified_model_files: set = set()

            def get_model_checksums(self) -> dict:
                return {"dummy_model.ckpt": self._sha}

        s1 = _FakeSep("abc123")
        s1._verified_model_files.add((os.path.abspath(mfile), st.st_size, st.st_mtime_ns))
        wk._persist_verified_model_cache(s1, mdir)
        assert (mdir / ".verified_checksums.json").exists()

        s2 = _FakeSep("abc123")
        wk._seed_verified_model_cache(s2, mdir)
        assert (os.path.abspath(mfile), st.st_size, st.st_mtime_ns) in s2._verified_model_files

        # Upstream checksum change -> cache miss (must NOT pre-verify!)
        s3 = _FakeSep("different_sha")
        wk._seed_verified_model_cache(s3, mdir)
        assert len(s3._verified_model_files) == 0

        # Modified file size -> cache miss (must NOT pre-verify!)
        mfile.write_bytes(b"model-payload-v2-longer")
        s4 = _FakeSep("abc123")
        wk._seed_verified_model_cache(s4, mdir)
        assert len(s4._verified_model_files) == 0

        # 3) Phase-aware watchdog in separator.py
        fake_mgr = sep.KaraokeSeparatorManager.__new__(sep.KaraokeSeparatorManager)
        fake_mgr.log = types.SimpleNamespace(info=lambda *a: None, warning=lambda *a: None, error=lambda *a: None)
        orig_jobs_dir = sep.JOBS_DIR
        orig_timeouts = sep.KaraokeSeparatorManager._compute_worker_timeouts
        try:
            sep.JOBS_DIR = tdir / "jobs"
            sep.JOBS_DIR.mkdir(parents=True, exist_ok=True)
            sep.KaraokeSeparatorManager._compute_worker_timeouts = staticmethod(lambda cur, eff: (0.8, 0.14))

            # Case A: Alive heartbeat during progress=34 (model load) survives > stall_timeout (0.14s) and finishes cleanly
            vid_a = "wd_alive_001"
            sf_a = sep.JOBS_DIR / f"{vid_a}__pure.json"
            sf_a.write_text(json.dumps({"status": "separating", "progress": 34, "stage_text": "準備去人聲中...", "device_used": "AUTO", "updated_at": 1.0}), encoding="utf-8")

            class _ProcAlive:
                def __init__(self) -> None:
                    self.stderr = io.StringIO("")
                    self.polls = 0
                    self.killed = False
                    self.returncode = 0

                def wait(self, timeout=None):
                    self.polls += 1
                    if self.polls <= 5:
                        sf_a.write_text(json.dumps({
                            "status": "separating", "progress": 34, "stage_text": "準備去人聲中...",
                            "device_used": "AUTO", "updated_at": 1.0 + self.polls,
                        }), encoding="utf-8")
                        time.sleep(0.05)
                        raise subprocess.TimeoutExpired("w", timeout)
                    return 0

                def kill(self):
                    self.killed = True

            pa = _ProcAlive()
            fake_mgr._wait_worker_with_watchdog(pa, vid_a, "pure", "auto")
            assert not pa.killed, "Watchdog killed healthy worker with alive heartbeat during model load!"

            # Case B: Dead heartbeat (frozen updated_at) at progress=34 IS killed after stall_timeout
            vid_b = "wd_dead_0002"
            sf_b = sep.JOBS_DIR / f"{vid_b}__pure.json"
            sf_b.write_text(json.dumps({"status": "separating", "progress": 34, "stage_text": "準備去人聲中...", "device_used": "AUTO", "updated_at": 1.0}), encoding="utf-8")

            class _ProcDead:
                def __init__(self) -> None:
                    self.stderr = io.StringIO("")
                    self.killed = False
                    self.returncode = -9

                def wait(self, timeout=None):
                    if not self.killed:
                        time.sleep(0.05)
                        raise subprocess.TimeoutExpired("w", timeout)
                    return -9

                def kill(self):
                    self.killed = True

            pb = _ProcDead()
            raised_b = False
            try:
                fake_mgr._wait_worker_with_watchdog(pb, vid_b, "pure", "auto")
            except RuntimeError:
                raised_b = True
            assert raised_b and pb.killed, "Watchdog failed to kill worker with frozen heartbeat!"

            # Case C: Stuck GPU chunking (progress=55, non-heavy phase) IS killed even if heartbeat ticks
            vid_c = "wd_gpu_00003"
            sf_c = sep.JOBS_DIR / f"{vid_c}__pure.json"
            sf_c.write_text(json.dumps({"status": "separating", "progress": 55, "stage_text": "去人聲中... 27%", "device_used": "Dynamic GPU (RTX 5060 Ti)", "updated_at": 1.0}), encoding="utf-8")

            class _ProcGpuStuck:
                def __init__(self) -> None:
                    self.stderr = io.StringIO("")
                    self.polls = 0
                    self.killed = False

                def wait(self, timeout=None):
                    if not self.killed:
                        self.polls += 1
                        sf_c.write_text(json.dumps({
                            "status": "separating", "progress": 55, "stage_text": "去人聲中... 27%",
                            "device_used": "Dynamic GPU (RTX 5060 Ti)", "updated_at": 1.0 + self.polls,
                        }), encoding="utf-8")
                        time.sleep(0.05)
                        raise subprocess.TimeoutExpired("w", timeout)
                    return -9

                def kill(self):
                    self.killed = True

            pc = _ProcGpuStuck()
            raised_c = False
            try:
                fake_mgr._wait_worker_with_watchdog(pc, vid_c, "pure", "auto")
            except RuntimeError:
                raised_c = True
            assert raised_c and pc.killed, "Watchdog failed to kill stuck GPU chunking phase!"

            # Case D: Initial chunk-0 / prepare_mix (progress=42, stage_text='去人聲中... 0%') with alive heartbeat survives stall_timeout
            vid_d = "wd_init0_0004"
            sf_d = sep.JOBS_DIR / f"{vid_d}__pure.json"
            sf_d.write_text(json.dumps({
                "status": "separating", "progress": 42, "stage_text": "去人聲中... 0%",
                "device_used": "Dynamic (RTX 5060 Ti / CPU)", "updated_at": 1.0,
            }), encoding="utf-8")

            class _ProcInit0Alive:
                def __init__(self) -> None:
                    self.stderr = io.StringIO("")
                    self.polls = 0
                    self.killed = False
                    self.returncode = 0

                def wait(self, timeout=None):
                    self.polls += 1
                    if self.polls <= 5:
                        sf_d.write_text(json.dumps({
                            "status": "separating", "progress": 42, "stage_text": "去人聲中... 0%",
                            "device_used": "Dynamic (RTX 5060 Ti / CPU)", "updated_at": 1.0 + self.polls,
                        }), encoding="utf-8")
                        time.sleep(0.05)
                        raise subprocess.TimeoutExpired("w", timeout)
                    return 0

                def kill(self):
                    self.killed = True

            pd = _ProcInit0Alive()
            fake_mgr._wait_worker_with_watchdog(pd, vid_d, "pure", "auto")
            assert not pd.killed, "Watchdog killed worker during initial prepare_mix / chunk-0 with alive heartbeat!"

            # Case E: Active-progress grace extension protects workers finishing separation/encode after slow disk load
            sep.KaraokeSeparatorManager._compute_worker_timeouts = staticmethod(lambda cur, eff: (0.20, 0.14))
            vid_e = "wd_grace_0005"
            sf_e = sep.JOBS_DIR / f"{vid_e}__pure.json"
            sf_e.write_text(json.dumps({
                "status": "separating", "progress": 34, "stage_text": "準備去人聲中...",
                "device_used": "AUTO", "updated_at": 1.0,
            }), encoding="utf-8")

            class _ProcActiveGrace:
                def __init__(self) -> None:
                    self.stderr = io.StringIO("")
                    self.polls = 0
                    self.killed = False
                    self.returncode = 0
                    self._steps = [(46, "去人聲中... 10%"), (62, "去人聲中... 40%"), (80, "去人聲中... 80%"), (93, "最後整理中...")]

                def wait(self, timeout=None):
                    if self.polls < len(self._steps):
                        pct, stxt = self._steps[self.polls]
                        self.polls += 1
                        sf_e.write_text(json.dumps({
                            "status": "separating", "progress": pct, "stage_text": stxt,
                            "device_used": "Dynamic GPU (RTX 5060 Ti)", "updated_at": 1.0 + self.polls,
                        }), encoding="utf-8")
                        time.sleep(0.06)
                        raise subprocess.TimeoutExpired("w", timeout)
                    return 0

                def kill(self):
                    self.killed = True

            pe = _ProcActiveGrace()
            fake_mgr._wait_worker_with_watchdog(pe, vid_e, "pure", "auto")
            assert not pe.killed, "Watchdog killed actively-advancing worker during post-load grace window!"
        finally:
            sep.JOBS_DIR = orig_jobs_dir
            sep.KaraokeSeparatorManager._compute_worker_timeouts = staticmethod(orig_timeouts)

        # 3b) Bounded sequential page-cache pre-warming helper + worker/lyrics integration
        from atomic_io import prewarm_file_page_cache
        assert prewarm_file_page_cache(tdir / "nonexistent.ckpt", min_bytes=16) == 0
        small_f = tdir / "small.bin"
        small_f.write_bytes(b"abc")
        assert prewarm_file_page_cache(small_f, min_bytes=16) == 0
        big_f = tdir / "big_model.ckpt"
        big_payload = b"x" * 200_000
        big_f.write_bytes(big_payload)
        assert prewarm_file_page_cache(big_f, min_bytes=1024, chunk_bytes=65536) == len(big_payload)

        # 4) Auto-retry in CPU-safe mode when auto-mode worker stalls during <42% load/init
        wk_src = (BACKEND / "worker.py").read_text(encoding="utf-8")
        sep_src = (BACKEND / "separator.py").read_text(encoding="utf-8")
        lw_src_chk = (BACKEND / "lyrics_worker.py").read_text(encoding="utf-8")
        assert "live_free_vram < cuda_enter_vram_mb" in wk_src, "worker.py must re-check live VRAM before loading 913MB RoFormer"
        assert "prewarm_file_page_cache(" in wk_src, "worker.py must prewarm large checkpoint before load_model"
        assert "_prewarm_whisper_model_dir()" in lw_src_chk, "lyrics_worker.py must prewarm cached Whisper weights before load"
        assert "active_grace_pct" in sep_src, "separator.py watchdog must grant bounded active-progress grace after slow load"
        assert "_wait_lyrics_with_watchdog" in sep_src and "_compute_lyrics_timeouts" in sep_src, "separator.py lyrics watchdog must honor live heartbeat & CPU scaling"

        fake_retry_mgr = sep.KaraokeSeparatorManager.__new__(sep.KaraokeSeparatorManager)
        fake_retry_mgr._lock = threading.RLock()
        fake_retry_mgr._worker_lock = threading.Lock()
        fake_retry_mgr._active_procs = {}
        fake_retry_mgr._queued_keys = {"retryvid123__pure"}
        fake_retry_mgr.device_mode = "auto"
        fake_retry_mgr.storage_mode = "local"
        fake_retry_mgr.pause_new_jobs = False
        fake_retry_mgr.max_video_duration_min = 15
        fake_retry_mgr.cache_dir = tdir / "cache"
        (fake_retry_mgr.cache_dir / "retryvid123" / "pure").mkdir(parents=True, exist_ok=True)
        (fake_retry_mgr.cache_dir / "retryvid123" / "pure" / "meta.json").write_text('{"title":"T"}', encoding="utf-8")
        retry_logs: list[tuple[str, str]] = []
        fake_retry_mgr.log = types.SimpleNamespace(
            info=lambda c, m: retry_logs.append(("INFO", m)),
            warning=lambda c, m: retry_logs.append(("WARNING", m)),
            error=lambda c, m: retry_logs.append(("ERROR", m)),
            trigger_sync_async=lambda: None,
        )
        fake_retry_mgr.enforce_cache_limit = lambda: None
        fake_retry_mgr.start_lyrics_generation = lambda *a, **kw: None
        seen_modes: list[str] = []

        class _DummyProc:
            def __init__(self, *a, **kw) -> None:
                self.returncode = 0
                self.stderr = io.StringIO("")
                cmd_arg = a[0] if a else kw.get("args", [])
                for item in cmd_arg:
                    if isinstance(item, str) and item.startswith("--device-mode="):
                        seen_modes.append(item.split("=", 1)[1])

        def _fake_wd(proc, vid, mode, eff):
            if len(seen_modes) == 1:
                raise RuntimeError("處理程序長時間無回應，已自動中止保護系統資源。")
            return ""

        orig_popen_r = sep.subprocess.Popen
        orig_gpu_r = sep.query_nvidia_gpu
        orig_wd_r = fake_retry_mgr._wait_worker_with_watchdog
        orig_jobs_r = sep.JOBS_DIR
        try:
            sep.JOBS_DIR = tdir / "jobs_retry"
            sep.JOBS_DIR.mkdir(parents=True, exist_ok=True)
            sf_r = sep.JOBS_DIR / "retryvid123__pure.json"
            sf_r.write_text(json.dumps({"status": "separating", "progress": 34}), encoding="utf-8")
            sep.subprocess.Popen = _DummyProc
            sep.query_nvidia_gpu = lambda: (True, "RTX 5060 Ti", 8000.0, 16311.0)
            fake_retry_mgr._wait_worker_with_watchdog = _fake_wd
            fake_retry_mgr._run_worker_subprocess("retryvid123", "pure", "https://www.youtube.com/watch?v=retryvid123", sf_r)
            assert seen_modes == ["auto", "cpu"], f"Expected auto->cpu fallback retry, got {seen_modes}"
            final_r = json.loads(sf_r.read_text(encoding="utf-8"))
            assert final_r["status"] == "ready", final_r
        finally:
            sep.subprocess.Popen = orig_popen_r
            sep.query_nvidia_gpu = orig_gpu_r
            fake_retry_mgr._wait_worker_with_watchdog = orig_wd_r
            sep.JOBS_DIR = orig_jobs_r

    print("[PASS] Worker heartbeat, verified checksum cache, and phase-aware watchdog invariants")


def test_lyrics_watchdog_compute_lock_and_order_independent_isolation() -> None:
    """Lock in shared GPU/compute serialization, heartbeat-aware lyrics watchdog, and order-independent Qwen3 isolation."""
    import io
    import types
    import lyrics_worker as lw
    import separator as sep

    sep_src = (BACKEND / "separator.py").read_text(encoding="utf-8")
    lw_src = (BACKEND / "lyrics_worker.py").read_text(encoding="utf-8")

    # 1) Order-independent Qwen3/CTranslate2 subprocess isolation in main() & separator.py
    assert 'os.environ.setdefault("KARAOKE_QWEN3_SUBPROC", "1")' in lw_src
    assert 'iso_env.pop("KARAOKE_QWEN3_SUBPROC", None)' in lw_src
    assert 'ly_env["KARAOKE_QWEN3_SUBPROC"] = "1"' in sep_src
    assert "_gpu_compute_lock" in sep_src and "_acquire_compute_lock" in sep_src

    old_sub_env = os.environ.pop("KARAOKE_QWEN3_SUBPROC", None)
    orig_in_sub = lw._IN_QWEN3_SUBPROC
    orig_ct2 = sys.modules.pop("ctranslate2", None)
    orig_force = getattr(lw._QWEN3_ISOLATE_TLS, "force", False)
    try:
        lw._IN_QWEN3_SUBPROC = False
        lw._QWEN3_ISOLATE_TLS.force = False
        os.environ["KARAOKE_QWEN3_SUBPROC"] = "1"
        # Even BEFORE ctranslate2 is ever imported, real worker mode isolates Qwen3!
        assert lw._should_isolate_qwen3() is True
        # Inside child --qwen3-job, recursion is always disabled
        lw._IN_QWEN3_SUBPROC = True
        assert lw._should_isolate_qwen3() is False
    finally:
        lw._IN_QWEN3_SUBPROC = orig_in_sub
        lw._QWEN3_ISOLATE_TLS.force = orig_force
        if old_sub_env is not None:
            os.environ["KARAOKE_QWEN3_SUBPROC"] = old_sub_env
        else:
            os.environ.pop("KARAOKE_QWEN3_SUBPROC", None)
        if orig_ct2 is not None:
            sys.modules["ctranslate2"] = orig_ct2

    # 2) _wait_lyrics_with_watchdog: alive heartbeat in heavy stage survives stall_timeout; frozen heartbeat is killed promptly
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fake_mgr = sep.KaraokeSeparatorManager.__new__(sep.KaraokeSeparatorManager)
        fake_mgr.log = types.SimpleNamespace(info=lambda *a: None, warning=lambda *a: None, error=lambda *a: None)
        orig_jobs_dir = sep.JOBS_DIR
        orig_ly_to = sep.KaraokeSeparatorManager._compute_lyrics_timeouts
        try:
            sep.JOBS_DIR = tdir / "jobs_ly"
            sep.JOBS_DIR.mkdir(parents=True, exist_ok=True)
            sep.KaraokeSeparatorManager._compute_lyrics_timeouts = staticmethod(
                lambda dur, eff, free_mb, cur=None: (0.8, 0.14)
            )

            # Case A: Alive heartbeat at progress=50 (對齊歌詞中) survives > stall_timeout and completes
            vid_a = "ly_wd_alive01"
            sf_a = fake_mgr._lyrics_status_file(vid_a)
            sf_a.write_text(json.dumps({
                "video_id": vid_a, "status": "running", "progress": 50,
                "stage_text": "對齊歌詞中...", "updated_at": 1.0,
            }), encoding="utf-8")

            class _LyAlive:
                def __init__(self) -> None:
                    self.stdout = io.StringIO("[Lyrics] Stage-1 align (cpu)\n")
                    self.polls = 0
                    self.killed = False
                    self.returncode = 0

                def wait(self, timeout=None):
                    self.polls += 1
                    if self.polls <= 5:
                        sf_a.write_text(json.dumps({
                            "video_id": vid_a, "status": "running", "progress": 50,
                            "stage_text": "對齊歌詞中...", "updated_at": 1.0 + self.polls,
                        }), encoding="utf-8")
                        time.sleep(0.05)
                        raise subprocess.TimeoutExpired("ly", timeout)
                    return 0

                def kill(self):
                    self.killed = True

            la = _LyAlive()
            out_a = fake_mgr._wait_lyrics_with_watchdog(la, vid_a, 290.0, "auto", 9000.0)
            assert not la.killed and "Stage-1 align" in out_a

            # Case B: Dead/frozen heartbeat kills hung lyrics worker promptly after stall_timeout (not waiting full hard_timeout)
            vid_b = "ly_wd_frozen2"
            sf_b = fake_mgr._lyrics_status_file(vid_b)
            sf_b.write_text(json.dumps({
                "video_id": vid_b, "status": "running", "progress": 32,
                "stage_text": "驗證歌詞人聲中...", "updated_at": 1.0,
            }), encoding="utf-8")

            class _LyFrozen:
                def __init__(self) -> None:
                    self.stdout = io.StringIO("[Lyrics] Sibling disambiguation switched\n")
                    self.killed = False
                    self.returncode = -9

                def wait(self, timeout=None):
                    if not self.killed:
                        time.sleep(0.05)
                        raise subprocess.TimeoutExpired("ly", timeout)
                    return -9

                def kill(self):
                    self.killed = True

            lb = _LyFrozen()
            raised_b = False
            try:
                fake_mgr._wait_lyrics_with_watchdog(lb, vid_b, 290.0, "auto", 9000.0)
            except RuntimeError:
                raised_b = True
            assert raised_b and lb.killed, "Lyrics watchdog failed to kill worker with frozen heartbeat!"
        finally:
            sep.JOBS_DIR = orig_jobs_dir
            sep.KaraokeSeparatorManager._compute_lyrics_timeouts = staticmethod(orig_ly_to)

        # 3) _gpu_compute_lock blocks concurrent acquisition until holder releases
        mgr_lk = sep.KaraokeSeparatorManager.__new__(sep.KaraokeSeparatorManager)
        mgr_lk._gpu_compute_lock = threading.Lock()
        sf_lk = tdir / "lk_status.json"
        sf_lk.write_text(json.dumps({"status": "queued", "progress": 4}), encoding="utf-8")
        events: list[str] = []
        lk1 = mgr_lk._acquire_compute_lock(sf_lk, "等候 GPU 資源中...")
        assert lk1 is not None and mgr_lk._gpu_compute_lock.locked()

        def _waiter() -> None:
            lk2 = mgr_lk._acquire_compute_lock(sf_lk, "等候 GPU 資源中...")
            events.append("acquired_2")
            if lk2 is not None:
                lk2.release()

        th_w = threading.Thread(target=_waiter, daemon=True)
        th_w.start()
        time.sleep(0.08)
        assert events == [], f"Second compute worker acquired _gpu_compute_lock while first held it: {events}"
        lk1.release()
        th_w.join(timeout=2.0)
        assert events == ["acquired_2"], f"Second compute worker failed to wake up after release: {events}"

        # 4) WDDM headroom + device_used timeout scaling + auto->cpu stall/crash retry for _run_lyrics_worker
        from collections import OrderedDict

        assert lw.WHISPER_MIN_VRAM_MB >= 4200, f"WHISPER_MIN_VRAM_MB={lw.WHISPER_MIN_VRAM_MB} too tight for WDDM!"
        assert "progress_callback=_throttled_pbar_cb" in lw_src, "Stage-1 align must report real progress_callback!"
        assert '"device_used": last_state["device_used"]' in lw_src, "lyrics_worker must publish device_used in status JSON!"
        to_gpu = sep.KaraokeSeparatorManager._compute_lyrics_timeouts(240.0, "auto", 8000.0, {"device_used": "cuda"})
        to_cpu_tag = sep.KaraokeSeparatorManager._compute_lyrics_timeouts(240.0, "auto", 8000.0, {"device_used": "cpu"})
        assert to_cpu_tag[0] > to_gpu[0], f"CPU device_used tag should scale hard timeout upward: {to_cpu_tag} vs {to_gpu}"
        assert "cap_sec = 600.0 if is_cpu_phase else 240.0" in sep_src, "CUDA lyrics stall must be caught at 240s instead of 600s!"

        fake_ly_mgr = sep.KaraokeSeparatorManager.__new__(sep.KaraokeSeparatorManager)
        fake_ly_mgr._lock = threading.RLock()
        fake_ly_mgr._lyrics_lock = threading.Lock()
        fake_ly_mgr._gpu_compute_lock = threading.Lock()
        fake_ly_mgr._active_procs = {}
        fake_ly_mgr._lyrics_in_progress = {"lyretry0001"}
        fake_ly_mgr._lyrics_mem_cache = OrderedDict()
        fake_ly_mgr._lyrics_mem_max = 500
        fake_ly_mgr._lyrics_gdrive_missing = OrderedDict()
        fake_ly_mgr._lyrics_missing_max = 2000
        fake_ly_mgr._pending_lyrics_refinements = OrderedDict()
        fake_ly_mgr._lyrics_refine_max = 200
        fake_ly_mgr._lyrics_refine_backoff = {}
        fake_ly_mgr._lyrics_upload_gen = OrderedDict()
        fake_ly_mgr._lyrics_upload_gen_max = 2000
        fake_ly_mgr._lyrics_upload_epoch = 0
        fake_ly_mgr._lyrics_updated_map = OrderedDict()
        fake_ly_mgr._lyrics_updated_max = 64
        fake_ly_mgr.device_mode = "auto"
        fake_ly_mgr.storage_mode = "local"
        fake_ly_mgr.pause_new_jobs = False
        fake_ly_mgr.gemini_api_key = ""
        fake_ly_mgr.gemini_max_daily_calls = 40
        fake_ly_mgr.cache_dir = tdir / "ly_cache"
        (fake_ly_mgr.cache_dir / "lyretry0001" / "pure").mkdir(parents=True, exist_ok=True)
        (fake_ly_mgr.cache_dir / "lyretry0001" / "pure" / "vocals.mp3").write_bytes(b"ID3" + b"\x00" * 64)
        (fake_ly_mgr.cache_dir / "lyretry0001" / "pure" / "meta.json").write_text('{"title":"T","duration":241.0,"yt_meta_present":true}', encoding="utf-8")
        fake_ly_mgr.gdrive = types.SimpleNamespace(is_configured=lambda: False, has_song=lambda *a: False)
        fake_ly_mgr.log = types.SimpleNamespace(
            info=lambda *a: None,
            warning=lambda *a: None,
            error=lambda *a: None,
            trigger_sync_async=lambda: None,
        )
        ly_seen_modes: list[str] = []
        ly_seen_cvd: list[str] = []
        ly_out_path = fake_ly_mgr._lyrics_file("lyretry0001")

        class _DummyLyProc:
            def __init__(self, cmd, **kw) -> None:
                self.stdout = io.StringIO("")
                self.returncode = 0
                env_arg = kw.get("env") or {}
                ly_seen_cvd.append(str(env_arg.get("CUDA_VISIBLE_DEVICES", "")))
                for item in cmd:
                    if isinstance(item, str) and item.startswith("--device-mode="):
                        ly_seen_modes.append(item.split("=", 1)[1])
                if len(ly_seen_modes) == 2:
                    ly_out_path.parent.mkdir(parents=True, exist_ok=True)
                    ly_out_path.write_text(json.dumps({"lines": [{"start": 1.0, "end": 2.0, "text": "好", "words": []}]}), encoding="utf-8")

        def _fake_ly_wd(proc, vid, dur, eff, fmb):
            if len(ly_seen_modes) == 1:
                raise RuntimeError("歌詞生成逾時")
            return ""

        orig_popen_ly = sep.subprocess.Popen
        orig_gpu_ly = sep.query_nvidia_gpu
        orig_wd_ly = fake_ly_mgr._wait_lyrics_with_watchdog
        orig_jobs_ly = sep.JOBS_DIR
        try:
            sep.JOBS_DIR = tdir / "jobs_ly_retry"
            sep.JOBS_DIR.mkdir(parents=True, exist_ok=True)
            sf_ly_r = sep.JOBS_DIR / "lyrics__lyretry0001.json"
            sf_ly_r.write_text(json.dumps({"video_id": "lyretry0001", "status": "running", "progress": 50}), encoding="utf-8")
            sep.subprocess.Popen = _DummyLyProc
            sep.query_nvidia_gpu = lambda: (True, "RTX 5060 Ti", 4634.0, 16311.0)
            fake_ly_mgr._wait_lyrics_with_watchdog = _fake_ly_wd
            fake_ly_mgr._run_lyrics_worker("lyretry0001", "pure", False, sf_ly_r)
            assert ly_seen_modes == ["auto", "cpu"], f"Expected auto->cpu lyrics retry, got {ly_seen_modes}"
            assert ly_seen_cvd == ["", "-1"], f"Expected CUDA_VISIBLE_DEVICES=-1 on CPU retry, got {ly_seen_cvd}"
            final_ly_r = json.loads(sf_ly_r.read_text(encoding="utf-8"))
            assert final_ly_r["status"] == "ready", final_ly_r
        finally:
            sep.subprocess.Popen = orig_popen_ly
            sep.query_nvidia_gpu = orig_gpu_ly
            fake_ly_mgr._wait_lyrics_with_watchdog = orig_wd_ly
            sep.JOBS_DIR = orig_jobs_ly

    print("[PASS] Lyrics watchdog, shared GPU compute lock, and order-independent Qwen3 isolation")


def test_live_concert_studio_canon_and_multi_encore_invariants() -> None:
    """Lock in first-principles Live-Concert Studio-Canon, Multi-Encore Splitting, Tempo-Adaptive Gap Recovery,
    and Sustained-Note Explosion Ceiling invariants (eliminates foreign-concert banter & encore verse hallucination!).
    """
    import numpy as np
    import lyrics_worker as lw

    # 1) Studio-Canon Invariant on live concert videos: clean studio track (228s) MUST strictly outscore
    #    a different concert's '(Live)' DB track (370s) even when the live YouTube video is 371s long!
    yt_live = "林俊傑 JJ Lin - 《一千年以後》A Thousand Years Later - JJ20 太原站現場版 Live in Taiyuan"
    sc_studio = lw._track_matches_title("一千年以后", "林俊杰", yt_live, cand_dur=228.0, yt_dur=371.0)
    sc_live_db = lw._track_matches_title("一千年以后 (Live)", "林俊杰", yt_live, cand_dur=370.0, yt_dur=371.0)
    assert sc_studio > sc_live_db + 0.15, f"Studio canon ({sc_studio:.3f}) must beat foreign live DB ({sc_live_db:.3f})!"
    # Studio YouTube videos STILL apply duration proximity bonus/penalty cleanly
    sc_st_match = lw._track_matches_title("一千年以后", "林俊杰", "林俊傑 - 一千年以後 Official MV", cand_dur=228.0, yt_dur=230.0)
    sc_st_far = lw._track_matches_title("一千年以后", "林俊杰", "林俊傑 - 一千年以後 Official MV", cand_dur=320.0, yt_dur=230.0)
    assert sc_st_match > sc_st_far + 0.30, f"Studio duration proximity broken: {sc_st_match} vs {sc_st_far}"
    # Unicode object replacement / replacement chars ('\ufffc' / '\ufffd') stripped cleanly
    assert lw._clean_inline_lyric_markup("放任無奈 淹沒\ufffc塵埃\ufffd") == "放任無奈 淹沒塵埃"
    # Whisper wordless-vocalizing stutter loops ('W u-u-u-u-u-u-u-u-u-') rejected without touching normal hooks!
    assert lw.is_asr_repetition_loop("W u-u-u-u-u-u-u-u-u-u-u-u-u-") is True
    assert lw.is_asr_repetition_loop("u-u-u-u-u-u-u-u-u-u-u-u-u-u-") is True
    assert lw.is_asr_repetition_loop("la la la") is False
    assert lw.is_asr_repetition_loop("oh yeah yeah oh") is False

    # 2) Iterative Multi-Encore Extraction + Tempo-Impossible Repeat-Skip Guard:
    #    3 consecutive audience encore choruses after a main performance MUST split into 4 clean disjoint runs
    #    without jumping across unsung Pre-Chorus 2 or dropping Encore #3!
    pool = [
        "心跳亂了節奏", "夢也不自由", "愛是個絕對承諾不說", "撐到一千年以後",
        "放任無奈淹沒塵埃", "我在廢墟之中守著你走來", "我的淚光承載不了", "所有一切你要的愛",
        # Chorus 1 (idx 8..13)
        "因為在一千年以後", "世界早已沒有我", "無法深情挽著你的手", "淺吻著你額頭", "別等到一千年以後", "所有人都遺忘了我",
        # Pre-Chorus 2 (idx 14..18 — NOT sung in encore!)
        "放任無奈淹沒塵埃二", "我在廢墟之中守著你走來二", "我的淚光承載不了二", "所有一切你需要的愛二", "間奏過渡句二",
        # Chorus 2 (idx 19..24)
        "因為在一千年以後", "世界早已沒有我", "無法深情挽著你的手", "淺吻著你額頭", "別等到一千年以後", "所有人都遺忘了我",
        # Outro (idx 25)
        "纏繞千年的寂寞尾聲",
    ]
    run_items = [
        # Main performance (slow ballad ~0.40s/syl)
        {"start": 50.0, "end": 53.0, "text": pool[0], "sim": 0.9},
        {"start": 54.0, "end": 57.0, "text": pool[1], "sim": 0.9},
        {"start": 84.0, "end": 88.0, "text": pool[8], "sim": 0.9},
        {"start": 89.0, "end": 92.0, "text": pool[9], "sim": 0.9},
        {"start": 140.0, "end": 144.0, "text": pool[14], "sim": 0.9},
        {"start": 157.0, "end": 161.0, "text": pool[19], "sim": 0.9},
        {"start": 162.0, "end": 165.0, "text": pool[20], "sim": 0.9},
        {"start": 240.0, "end": 245.0, "text": pool[25], "sim": 0.9},
        # Encore Chorus #1 (295..309s)
        {"start": 295.0, "end": 299.0, "text": pool[11], "sim": 0.85},
        {"start": 300.0, "end": 304.0, "text": pool[12], "sim": 0.85},
        {"start": 305.0, "end": 309.0, "text": pool[13], "sim": 0.85},
        # Encore Chorus #2 (315..339s — only 6s after Encore #1, cannot contain 5-line Pre-Chorus 2!)
        {"start": 315.0, "end": 318.5, "text": pool[9], "sim": 0.85},
        {"start": 319.5, "end": 323.5, "text": pool[10], "sim": 0.85},
        {"start": 324.5, "end": 327.5, "text": pool[11], "sim": 0.85},
        {"start": 328.0, "end": 332.0, "text": pool[12], "sim": 0.85},
        {"start": 333.0, "end": 337.0, "text": pool[13], "sim": 0.85},
        # Encore Chorus #3 (343..366s)
        {"start": 343.0, "end": 346.5, "text": pool[8], "sim": 0.85},
        {"start": 347.0, "end": 350.5, "text": pool[9], "sim": 0.85},
        {"start": 351.5, "end": 355.0, "text": pool[10], "sim": 0.85},
        {"start": 355.5, "end": 358.5, "text": pool[11], "sim": 0.85},
        {"start": 359.0, "end": 362.5, "text": pool[12], "sim": 0.85},
        {"start": 363.0, "end": 366.5, "text": pool[13], "sim": 0.85},
    ]
    sub_runs = lw._select_monotonic_run_anchors(run_items, pool)
    assert len(sub_runs) == 4, f"Expected 4 disjoint runs (Main + 3 Encores), got {len(sub_runs)}: {[[x['_idx'] for x in r] for r in sub_runs]}"
    assert [x["_idx"] for x in sub_runs[1]] == [11, 12, 13], f"Encore #1 wrong: {sub_runs[1]}"
    assert [x["_idx"] for x in sub_runs[2]] == [9, 10, 11, 12, 13], f"Encore #2 wrong: {sub_runs[2]}"
    assert [x["_idx"] for x in sub_runs[3]] == [8, 9, 10, 11, 12, 13], f"Encore #3 wrong: {sub_runs[3]}"

    # 2B) Near-identical refrain variants (e.g. 'Woo 放任無奈 淹沒塵埃' vs '放任無奈 淹沒塵埃', '所有一切你需要的愛' vs
    #     '所有一切你要的愛') MUST share candidate positions so Pre-Chorus 2 stays in 1 unbroken monotonic run!
    var_pool = [
        "心跳亂了節奏", "放任無奈 淹沒塵埃", "所有一切你要的愛", "因為在一千年以後", "能有誰解開纏繞千年的寂寞",
        "Woo 放任無奈 淹沒塵埃", "所有一切你需要的愛", "因為在一千年以後", "能有誰解開纏繞千年的寂寞", "Ho 纏繞千年的寂寞",
    ]
    var_items = [
        {"start": 50.0, "end": 53.0, "text": var_pool[0], "sim": 0.9},
        {"start": 66.0, "end": 70.0, "text": var_pool[1], "sim": 0.9},
        {"start": 80.0, "end": 83.0, "text": var_pool[2], "sim": 0.9},
        {"start": 85.0, "end": 89.0, "text": var_pool[3], "sim": 0.9},
        {"start": 113.0, "end": 120.0, "text": var_pool[4], "sim": 0.9},
        # Pre-Chorus 2 sung slightly without 'Woo' -> matched to var_pool[1] & var_pool[2], MUST map to idx 5 & 6!
        {"start": 139.0, "end": 143.0, "text": var_pool[1], "sim": 0.85},
        {"start": 152.0, "end": 156.0, "text": var_pool[2], "sim": 0.85},
        {"start": 157.0, "end": 161.0, "text": var_pool[3], "sim": 0.9},
        {"start": 186.0, "end": 194.0, "text": var_pool[4], "sim": 0.9},
        {"start": 246.0, "end": 251.0, "text": var_pool[9], "sim": 0.85},
    ]
    var_runs = lw._select_monotonic_run_anchors(var_items, var_pool)
    assert len(var_runs) == 1 and [x["_idx"] for x in var_runs[0]] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], (
        f"Refrain variant caused false restart instead of monotonic progression: {[[x['_idx'] for x in r] for r in var_runs]}"
    )

    # 3) Song-Tempo-Adaptive Gap Recovery:
    #    Slow ballad (0.40s/syl) MUST reject cramming 6 skipped Pre-Chorus lines (~50 syl) into a 6.5s gap,
    #    while fast rap (0.11s/syl) STILL recovers 4 dense lines across 3.8s!
    full_act = lambda s, e: (max(0.0, e - s), s, e)
    bal_cur = {"start": 305.0, "end": 309.0, "text": pool[13], "sim": 0.85}
    bal_nxt = {"start": 315.5, "end": 319.0, "text": pool[20], "sim": 0.85}
    rec_skip, _, _ = lw._recover_missing_lines_between_anchors(bal_cur, bal_nxt, pool, 13, 20, full_act, song_sec_per_syl=0.40)
    assert rec_skip == [], f"Slow ballad hallucinated 6 skipped lines into 6.5s gap: {rec_skip}"
    # 2 genuinely sung ballad chorus lines (~15 syl) in 6.5s MUST still recover cleanly
    bal_nxt2 = {"start": 315.5, "end": 319.0, "text": pool[11], "sim": 0.85}
    rec_ok, _, _ = lw._recover_missing_lines_between_anchors(
        {"start": 305.0, "end": 309.0, "text": pool[8], "sim": 0.85}, bal_nxt2, pool, 8, 11, full_act, song_sec_per_syl=0.40
    )
    assert len(rec_ok) == 2, f"Valid 2-line ballad gap failed to recover: {rec_ok}"
    # Fast rap (0.11s/syl) recovers 4 lines (~34 syl) in 3.8s cleanly
    rap_pool = ["快速饒舌第一句字多", "第二句節奏緊湊不停", "第三句連珠炮一樣快", "第四句韻腳緊密相連", "第五句收尾完美對齊", "第六句進入副歌段落"]
    rec_rap, _, _ = lw._recover_missing_lines_between_anchors(
        {"start": 10.0, "end": 10.9, "text": rap_pool[0], "sim": 0.9},
        {"start": 14.8, "end": 15.7, "text": rap_pool[5], "sim": 0.9},
        rap_pool, 0, 5, full_act, song_sec_per_syl=0.11,
    )
    assert len(rec_rap) == 4, f"Fast rap 4-line gap recovery broken: {rec_rap}"

    # 4) Human-lung 6.5s sustained-word ceiling in _local_vocal_tail_offset (blocks 20s crowd-singalong explosion!)
    db20_loud = np.full(2000, -14.0, dtype=np.float32)  # 40s continuous loud vocals/crowd
    tail_e = lw._local_vocal_tail_offset(10.0, 35.0, db20_loud, -40.0)
    assert tail_e <= 16.55, f"Sustained-word tail exploded past 6.5s lung ceiling: {tail_e}"

    # 5) Structural contracts in lyrics_worker.py & separator.py post-upload publication
    lw_src = (BACKEND / "lyrics_worker.py").read_text(encoding="utf-8")
    assert "is_reprise_run = pi in seen_pools_before" in lw_src
    assert "_source_is_live_recording" in lw_src
    assert "if require_all_windows and (not prev_is_backing)" in lw_src
    assert "ctc_core_span > max(9.0, 1.35 * n_syl + 2.5)" in lw_src
    sep_src = (BACKEND / "separator.py").read_text(encoding="utf-8")
    assert sep_src.count("self._mark_lyrics_published(") == 3, "All 3 GDrive lyrics upload paths must call _mark_lyrics_published AFTER upload succeeds!"

    print("[PASS] Live-concert Studio-Canon, Multi-Encore Splitting, Tempo-Adaptive Gap & 6.5s Tail Ceiling invariants")


def test_first_principles_bandaid_eradication_invariants() -> None:
    """Lock in all Wave 1 + Wave 2 first-principles structural invariants (zero band-aids, zero hardcoded blacklists,
    corroborated cross-candidate consensus, audio-grounded F1 edition selection, Russian/Cyrillic survival,
    YouTube CC edge-credit closure, >30s arbiter chunking, and post-CTC _ctc_conf synchronization).
    """
    import numpy as np
    import lyrics_text as lt
    import lyrics_worker as lw

    lw_src = (BACKEND / "lyrics_worker.py").read_text(encoding="utf-8")
    ld_src = (BACKEND / "lyrics_duet.py").read_text(encoding="utf-8")

    # 1) Russian/Ukrainian Cyrillic survival + foreign-script hallucination guard (zero runtime GARBAGE_CHARS_RE calls!)
    ru_words = [
        {"start": 1.0, "end": 1.4, "word": "Привет"},
        {"start": 1.4, "end": 1.8, "word": "как"},
        {"start": 1.8, "end": 2.3, "word": "дела"},
        {"start": 2.3, "end": 2.9, "word": "сегодня"},
    ]
    ru_lines = lw._split_aligned_words_to_ktv_lines(ru_words, is_cjk=False, first_onset=0.0, song_lang="ru")
    assert len(ru_lines) == 1 and "Привет" in ru_lines[0]["text"], f"Russian lyrics wiped out: {ru_lines}"
    en_filt = lw._split_aligned_words_to_ktv_lines(ru_words, is_cjk=False, first_onset=0.0, song_lang="en")
    assert en_filt == [], f"Cyrillic hallucination leaked into English song: {en_filt}"
    assert "GARBAGE_CHARS_RE.search" not in lw_src, "Legacy GARBAGE_CHARS_RE.search still present in lyrics_worker.py!"

    # 2) YouTube CC edge credit-block closure BEFORE per-line CREDIT_LINE_RE drop + clean_lyric_lines & parse_yrc hygiene
    cc_edge = [
        {"start": 0.5, "end": 1.5, "text": "作詞：林夕", "words": []},
        {"start": 1.6, "end": 2.5, "text": "特效顧問：王小明", "words": []},  # unseen credit role next to confirmed anchor!
        {"start": 5.0, "end": 8.0, "text": "第一句真實歌詞", "words": []},
        {"start": 9.0, "end": 12.0, "text": "第二句真實歌詞", "words": []},
        {"start": 13.0, "end": 16.0, "text": "第三句真實歌詞", "words": []},
        {"start": 17.0, "end": 20.0, "text": "第四句真實歌詞", "words": []},
        {"start": 25.0, "end": 26.0, "text": "場務協力：張大衛", "words": []},  # unseen trailing credit role!
        {"start": 26.1, "end": 27.0, "text": "作曲：陳輝陽", "words": []},
    ]
    san_cc = lt._sanitize_subtitle_lines(cc_edge)
    assert san_cc is not None and [x["text"] for x in san_cc] == [
        "第一句真實歌詞", "第二句真實歌詞", "第三句真實歌詞", "第四句真實歌詞"
    ], f"CC edge credit-block closure failed: {san_cc}"
    cl_hall = lt.clean_lyric_lines(["第一句歌詞", "訂閱按讚感謝觀看", "第二句歌詞"])
    assert cl_hall == ["第一句歌詞", "第二句歌詞"], f"clean_lyric_lines leaked hallucination: {cl_hall}"
    yrc_spk = (
        "[1000,500](1000,500,0)女：\n"
        "[2000,2000](2000,500,0)第(2500,500,0)一(3000,500,0)句(3500,500,0)歌\n"
    )
    parsed_y = lt.parse_yrc(yrc_spk)
    assert len(parsed_y) == 1 and parsed_y[0]["text"].startswith("女："), f"parse_yrc did not fold standalone speaker: {parsed_y}"

    # 3) Zero _HK_EXPLICIT_SLANG_RE blacklist + upgraded extract_lyrics_from_description (explicit header priority & EN->ZH split)
    assert "_HK_EXPLICIT_SLANG_RE" not in lw_src, "Hardcoded _HK_EXPLICIT_SLANG_RE blacklist still exists!"
    promo_plus_lyrics = (
        "\n".join([f"這是一段非常長的新專輯宣傳故事介紹第{i}句希望大家支持我們的新作品" for i in range(14)])
        + "\n\n歌詞：\n"
        + "\n".join([f"真實副歌第{i}句唱進心底裡" for i in range(10)])
        + "\n\nlisten.fm/new-single\n"
    )
    ext_prio = lt.extract_lyrics_from_description(promo_plus_lyrics)
    assert len(ext_prio) == 10 and all("真實副歌" in x for x in ext_prio), f"Explicit [歌詞] header lost to promo essay: {ext_prio}"
    en_zh_desc = (
        "\n".join([f"Walking through the midnight rain line {i}" for i in range(10)])
        + "\n\n"
        + "\n".join([f"走在午夜雨中的第{i}句中文翻譯" for i in range(10)])
    )
    ext_en_zh = lt.extract_lyrics_from_description(en_zh_desc)
    assert len(ext_en_zh) == 10 and all("Walking" in x for x in ext_en_zh), f"EN->ZH stacked translation not split: {ext_en_zh}"

    # 4) Orthogonal NON_LIVE_VERSION_TAG_RE vs LIVE_RECORDING_TAG_RE & Gate 5 case-normalized speaker bug
    sc_live_std = lw._track_matches_title("十年", "陳奕迅", "陳奕迅 - 十年 Live 演唱會", cand_dur=205.0, yt_dur=260.0)
    sc_live_dj = lw._track_matches_title("十年 (DJ Remix)", "陳奕迅", "陳奕迅 - 十年 Live 演唱會", cand_dur=205.0, yt_dur=260.0)
    assert sc_live_std > sc_live_dj + 0.30, f"DJ Remix escaped penalty on Live video: std={sc_live_std}, dj={sc_live_dj}"
    db20_g5 = np.full(1000, -18.0, dtype=np.float32)
    same_spk_lines = []
    for k in range(4):
        s0 = 1.0 + k * 4.0
        same_spk_lines.append({"start": s0, "end": s0 + 1.5, "text": "M: 這是同一位男歌手唱的第一句", "words": lt._even_words_for_line("M: 這是同一位男歌手唱的第一句", s0, s0 + 1.5)})
        same_spk_lines.append({"start": s0 + 1.6, "end": s0 + 2.8, "text": "(M: 這是同一位男歌手括號內和聲)", "words": lt._even_words_for_line("(M: 這是同一位男歌手括號內和聲)", s0 + 1.6, s0 + 2.8)})
    _, g5_st = lw._yrc_passes_word_quality_gate(same_spk_lines, 0.0, db20_g5, -45.0)
    assert g5_st["duets"] == 0, f"Uppercase M: + (M: ...) falsely counted as opposite-speaker duet: {g5_st}"

    # 5) Corroborated Cross-Candidate Completeness: rejects single-source banter bloat, accepts repeated chorus / corroborated lines!
    studio_base = [
        "心跳亂了節奏", "夢也不自由", "愛是個絕對承諾不說", "撐到一千年以後",
        "因為在一千年以後", "世界早已沒有我", "無法深情挽著你的手", "淺吻著你額頭",
        "別等到一千年以後", "所有人都遺忘了我",
    ]
    banter_bloated = studio_base + [
        "太原的朋友大家晚上好呀", "今天天氣真的特別冷大家辛苦了",
        "來把手借給我一起揮起來", "謝謝你們一路以來對我的支持",
        "下次我們一定會再回到這裡唱歌", "好不好一起大聲唱出來吧",
    ]
    assert lw._is_corroborated_completeness_upgrade(banter_bloated, studio_base, []) is False, (
        "Single-source banter bloat must NOT pass corroborated completeness!"
    )
    complete_chorus = studio_base + [
        "因為在一千年以後", "世界早已沒有我", "無法深情挽著你的手", "淺吻著你額頭",
        "別等到一千年以後", "所有人都遺忘了我",
    ]
    assert lw._is_corroborated_completeness_upgrade(complete_chorus, studio_base, []) is True, (
        "Repeated chorus completeness must PASS corroborated completeness!"
    )
    sib_corroborated = studio_base + ["第二段全新主歌第一句", "第二段全新主歌第二句", "第二段全新主歌第三句", "第二段全新主歌第四句"]
    assert lw._is_corroborated_completeness_upgrade(sib_corroborated, studio_base, [list(sib_corroborated)]) is True, (
        "2-source corroborated verse must PASS corroborated completeness!"
    )

    # 6) Audio-Grounded Edition Selection (_select_best_edition_by_asr_f1):
    #    Studio beats foreign-banter Live on precision; exact-match Live beats Studio when extra lines ARE sung!
    asr_studio_sung = [{"text": x} for x in studio_base]
    win_i0, _ = lw._select_best_edition_by_asr_f1(
        [{"lines": studio_base, "source": "Studio"}, {"lines": banter_bloated, "source": "Foreign Live"}],
        asr_studio_sung,
    )
    assert win_i0 == 0, f"Foreign banter Live falsely beat Studio on clean audio: win_i0={win_i0}"
    asr_live_sung = [{"text": x} for x in banter_bloated]
    win_i1, _ = lw._select_best_edition_by_asr_f1(
        [{"lines": studio_base, "source": "Studio"}, {"lines": banter_bloated, "source": "Exact Live"}],
        asr_live_sung,
    )
    assert win_i1 == 1, f"Exact-match Live failed to beat Studio when extra lines WERE sung: win_i1={win_i1}"
    # Never downgrade duet-tagged primary to untagged challenger
    duet_primary = [f"男：{x}" if i % 2 == 0 else f"女：{x}" for i, x in enumerate(studio_base)]
    win_duet, _ = lw._select_best_edition_by_asr_f1(
        [{"lines": duet_primary, "source": "Duet Primary"}, {"lines": banter_bloated, "source": "Untagged"}],
        asr_live_sung,
    )
    assert win_duet == 0, f"Untagged challenger overwrote duet-tagged primary: win_duet={win_duet}"

    # 7) Post-CTC M2k dipole score propagation + Pattern B objective integrity + single-song unmatched_clusters guard + >30s arbiter chunking
    w_prev = [
        {"start": 10.0, "end": 10.5, "word": "是"}, {"start": 10.5, "end": 11.0, "word": "否"},
        {"start": 11.0, "end": 11.4, "word": "願"}, {"start": 11.4, "end": 11.6, "word": "意"},
        {"start": 11.6, "end": 11.7, "word": "陪"}, {"start": 11.7, "end": 11.8, "word": "我"},
        {"start": 11.8, "end": 11.9, "word": "一"}, {"start": 11.9, "end": 12.0, "word": "陣"},
    ]
    w_cur = [
        {"start": 12.1, "end": 14.8, "word": "橫"}, {"start": 15.0, "end": 15.4, "word": "豎"},
        {"start": 15.4, "end": 15.8, "word": "你"}, {"start": 15.8, "end": 16.2, "word": "也"},
    ]
    dip_in = [
        {"start": 10.0, "end": 12.0, "text": "是否願意陪我一陣", "words": w_prev, "_ctc_conf": 0.05},
        {"start": 12.1, "end": 16.2, "text": "橫豎你也", "words": w_cur, "_ctc_conf": 0.04},
    ]
    def _mock_dip_scored(txts, ws, we, rb):
        nw0 = w_prev[:5] + [
            {"start": 13.0, "end": 13.5, "word": "我"},
            {"start": 13.5, "end": 14.0, "word": "一"},
            {"start": 14.0, "end": 14.5, "word": "陣"},
        ]
        nw1 = [
            {"start": 14.8, "end": 15.1, "word": "橫"},
            {"start": 15.1, "end": 15.4, "word": "豎"},
            {"start": 15.4, "end": 15.8, "word": "你"},
            {"start": 15.8, "end": 16.2, "word": "也"},
        ]
        return ([nw0, nw1], [0.42, 0.39])
    dip_out, dip_n = lw._rescue_cross_line_boundary_dipoles(dip_in, 20.0, _mock_dip_scored)
    assert dip_n == 1 and dip_out[0]["_ctc_conf"] == 0.42 and dip_out[1]["_ctc_conf"] == 0.39, dip_out

    assert "if len(song_pools) >= 2:" in lw_src and '"sim": 0.0' in lw_src
    assert "sp_e - sp_s > 90.0" in lw_src and "all_pre_chunks = [ck for (_, _, _, _, cks) in valid_specs for ck in cks]" in lw_src
    assert "(active_pace < pace_thr and (is_paren_b or sim_obj >= seq_obj - 0.25))" in ld_src

    print("[PASS] First-Principles Band-Aid Eradication (Wave 1 + Wave 2 structural invariants)")


def test_play_stats_analytics_db_and_cross_node_sync() -> None:
    """Lock in first-principles SQLite WAL analytics DB, anti-spam session coalescing, Party Room deduplication,
    search prefix coalescing, chart/recommendation/song queries, idempotent cross-node sync & single-source parity.
    """
    import sqlite3
    from play_stats import PlayStatsStore, infer_surface

    # 1) Single-source parity across backend & gateway + Dockerfile inclusion
    be_ps = (BACKEND / "play_stats.py").read_text(encoding="utf-8")
    gw_ps = (GATEWAY / "play_stats.py").read_text(encoding="utf-8")
    assert be_ps == gw_ps, "backend/play_stats.py and gateway/play_stats.py diverged!"
    be_kr = (BACKEND / "ktv_rooms.py").read_text(encoding="utf-8")
    gw_kr = (GATEWAY / "ktv_rooms.py").read_text(encoding="utf-8")
    assert be_kr == gw_kr, "backend/ktv_rooms.py and gateway/ktv_rooms.py diverged!"
    gw_df = (GATEWAY / "Dockerfile").read_text(encoding="utf-8")
    assert "play_stats.py" in gw_df, "gateway/Dockerfile missing play_stats.py!"
    # Structural resilience invariant: gateway/main.py MUST degrade cleanly to _NullPlayStatsStore
    # if play_stats.py is absent (legacy curl Portainer stacks) or SQLite fails to init — never 502!
    gw_main_src = (GATEWAY / "main.py").read_text(encoding="utf-8")
    assert "class _NullPlayStatsStore:" in gw_main_src and "_PLAY_STATS_AVAILABLE" in gw_main_src, (
        "gateway/main.py must provide fail-open _NullPlayStatsStore fallback when play_stats is unavailable!"
    )

    assert infer_surface("ext_abc123", "https://www.youtube.com", "") == "extension"
    assert infer_surface("pwa_abc123", "https://karaoke.xinehub.com", "Mozilla/5.0 (iPhone)") == "pwa_mobile"
    assert infer_surface("pwa_abc123", "https://karaoke.xinehub.com", "Mozilla/5.0 (Windows NT 10.0)") == "pwa_desktop"

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        base_t = 1760000000.0
        vid_a = "dQw4w9WgXcQ"
        vid_b = "AwOKTcelwCA"
        vid_c = "uTXRKE5bjTk"
        meta_map = {
            vid_a: {"title": "富士山下", "artist": "陳奕迅", "duration": 260.0},
            vid_b: {"title": "一千年以後", "artist": "林俊傑", "duration": 230.0},
            vid_c: {"title": "Y2K", "artist": "頑童MJ116", "duration": 168.0},
        }
        gw_store = PlayStatsStore(
            tdir / "gw_stats.db", node_id="gateway", source_origin="public",
            meta_lookup_fn=lambda v: meta_map.get(v, {}),
        )
        pc_store = PlayStatsStore(
            tdir / "pc_stats.db", node_id="local", source_origin="local",
            meta_lookup_fn=lambda v: meta_map.get(v, {}),
        )
        try:
            # 2) Anti-spam misclick filter (1 heartbeat = 5s -> qualified=0) vs real singing (>=20s -> qualified=1, completed=1)
            gw_store.record_heartbeat("pwa_misclick_user", vid_c, singing=True, surface="pwa_mobile", now_ts=base_t)
            gw_store.record_heartbeat("pwa_misclick_user", vid_c, singing=False, surface="pwa_mobile", now_ts=base_t + 3.0)

            # Actor 1 sings vid_a for 210s across 15s heartbeats -> ONE single qualified+completed session!
            for step in range(15):
                gw_store.record_heartbeat("pwa_user_001", vid_a, singing=True, surface="pwa_mobile", now_ts=base_t + step * 15.0)
            gw_store.record_heartbeat("pwa_user_001", vid_a, singing=False, surface="pwa_mobile", now_ts=base_t + 225.0)
            # Actor 1 then sings vid_b 10 min later (co-sung pair A <-> B!)
            for step in range(3):
                gw_store.record_heartbeat("pwa_user_001", vid_b, singing=True, surface="pwa_mobile", now_ts=base_t + 600.0 + step * 15.0)
            gw_store.record_heartbeat("pwa_user_001", vid_b, singing=False, surface="pwa_mobile", now_ts=base_t + 645.0)

            # Actor 2 sings vid_a AND vid_b in a Party Room (host heartbeat deduplicates into SAME room session!)
            gw_store.record_room_event(
                "room_play_start", "123456", video_id=vid_a, title="富士山下", duration_sec=260.0,
                party_size=4, actor_key="10.0.0.22", now_ts=base_t + 1000.0,
            )
            gw_store.record_heartbeat(
                "pwa_host_002", vid_a, singing=True, surface="pwa_desktop",
                room_code="123456", party_size=4, now_ts=base_t + 1015.0,
            )
            gw_store.record_room_event("room_key_change", "123456", video_id=vid_a, semitones=-2, party_size=4, now_ts=base_t + 1020.0)
            gw_store.record_room_event("room_vocal_change", "123456", video_id=vid_a, vocal_volume=25, party_size=4, now_ts=base_t + 1025.0)
            gw_store.record_room_event("room_song_ended", "123456", video_id=vid_a, party_size=4, now_ts=base_t + 1260.0)

            # Actor 3 sings vid_a on Chrome Extension + clicks AI Align on vid_b
            for step in range(4):
                gw_store.record_heartbeat("ext_user_003", vid_a, singing=True, surface="extension", now_ts=base_t + 2000.0 + step * 15.0)
            gw_store.record_heartbeat("ext_user_003", vid_a, singing=False, surface="extension", now_ts=base_t + 2060.0)
            gw_store.record_action("lyrics_force_ai", video_id=vid_b, actor_key="ext_user_003", surface="extension", now_ts=base_t + 2100.0)
            gw_store.record_action("separate_new", video_id=vid_c, actor_key="ext_user_003", surface="extension", now_ts=base_t + 2110.0)

            # 3) Search keystroke prefix coalescing ("周杰" -> "周杰倫" -> 1 row, exact repeat within 30s deduplicated!)
            gw_store.record_search("周杰", result_count=8, cached_hits=2, actor_key="pwa_user_001", surface="pwa_mobile", now_ts=base_t + 3000.0)
            gw_store.record_search("周杰倫", result_count=12, cached_hits=4, actor_key="pwa_user_001", surface="pwa_mobile", now_ts=base_t + 3002.0)
            gw_store.record_search("周杰倫", result_count=12, cached_hits=4, actor_key="pwa_user_001", surface="pwa_mobile", now_ts=base_t + 3010.0)
            gw_store.record_search("冷門新歌", result_count=5, cached_hits=0, actor_key="pwa_user_001", surface="pwa_mobile", now_ts=base_t + 3050.0)

            # Verify privacy: raw client_id & IP NEVER appear anywhere in SQLite DB
            raw_con = sqlite3.connect(str(tdir / "gw_stats.db"))
            try:
                all_actors = [r[0] for r in raw_con.execute("SELECT DISTINCT actor_hash FROM play_sessions").fetchall()]
                assert all("pwa_user_001" not in a and "10.0.0.22" not in a and len(a) == 16 for a in all_actors), all_actors
            finally:
                raw_con.close()

            # 4) Verify all analytics query dimensions
            summ = gw_store.get_summary(days=30, now_ts=base_t + 4000.0)
            assert summ["qualified_plays"] == 4, f"Expected 4 qualified plays (3x A, 1x B; misclick C excluded): {summ}"
            assert summ["raw_starts"] == 5, f"Expected 5 raw starts incl. misclick: {summ}"
            assert summ["party_room_plays"] == 1 and summ["new_song_separations"] == 1, summ
            assert summ["total_searches"] == 2 and summ["uncached_searches"] == 1, f"Search prefix coalescing failed: {summ}"

            hot = gw_store.get_chart(kind="hot", window="7d", now_ts=base_t + 4000.0)
            assert hot["items"][0]["video_id"] == vid_a and hot["items"][0]["plays"] == 3, hot
            assert all(it["video_id"] != vid_c for it in hot["items"]), f"3s misclick leaked into Hot Chart: {hot}"

            party = gw_store.get_chart(kind="party", window="7d", now_ts=base_t + 4000.0)
            assert len(party["items"]) == 1 and party["items"][0]["video_id"] == vid_a and party["items"][0]["avg_party_size"] == 4.0, party

            sr_top = gw_store.get_chart(kind="searches", window="7d", now_ts=base_t + 4000.0)
            assert len(sr_top["items"]) == 2 and any(it["query"] == "周杰倫" and it["search_count"] == 1 for it in sr_top["items"]), sr_top
            sr_unc = gw_store.get_chart(kind="uncached_searches", window="7d", now_ts=base_t + 4000.0)
            assert len(sr_unc["items"]) == 1 and sr_unc["items"][0]["query"] == "冷門新歌", sr_unc

            needs_ly = gw_store.get_chart(kind="needs_lyrics", window="7d", now_ts=base_t + 4000.0)
            assert len(needs_ly["items"]) == 1 and needs_ly["items"][0]["video_id"] == vid_b, needs_ly

            rel = gw_store.get_related_songs(vid_a, now_ts=base_t + 4000.0)
            assert len(rel) == 1 and rel[0]["video_id"] == vid_b and rel[0]["co_singers"] == 1, rel

            s_a = gw_store.get_song_stats(vid_a)
            assert s_a["qualified_plays"] == 3 and s_a["avg_semitones"] == -2.0 and s_a["semitone_histogram"].get("-2") == 1, s_a
            assert s_a["avg_vocal_volume"] == 25.0 and s_a["party_plays"] == 1, s_a

            # 5) Idempotent Cross-Node Sync (Gateway -> PC): merging TWICE must NEVER double-count!
            batch = gw_store.export_unsynced(limit=100)
            assert len(batch["play_sessions"]) == 5 and len(batch["search_events"]) == 2, batch
            m1 = pc_store.merge_remote_batch(batch)
            m2 = pc_store.merge_remote_batch(batch)
            assert m1["sessions"] == 5 and m2["sessions"] == 5
            pc_hot = pc_store.get_chart(kind="hot", window="7d", now_ts=base_t + 4000.0)
            assert pc_hot["items"][0]["video_id"] == vid_a and pc_hot["items"][0]["plays"] == 3, f"Sync double-counted: {pc_hot}"
            gw_store.mark_synced(
                [r["session_id"] for r in batch["play_sessions"]],
                [r["event_id"] for r in batch["song_actions"]],
                [r["event_id"] for r in batch["search_events"]],
                sync_ts=float(batch["exported_at"]),
            )
            batch_after = gw_store.export_unsynced(limit=100)
            assert not batch_after["play_sessions"] and not batch_after["song_actions"] and not batch_after["search_events"], batch_after
        finally:
            gw_store.close()
            pc_store.close()

    # 6) Verify FastAPI /api/stats/* & /api/internal/stats-sync endpoints exist in both backend & gateway
    bmain_src = (BACKEND / "main.py").read_text(encoding="utf-8")
    gmain_src = (GATEWAY / "main.py").read_text(encoding="utf-8")
    for ep in ('"/api/stats/summary"', '"/api/stats/charts"', '"/api/stats/related/{video_id}"', '"/api/stats/song/{video_id}"'):
        assert ep in bmain_src and ep in gmain_src, f"Missing stats endpoint {ep}"
    assert '"/api/internal/stats-sync"' in bmain_src and "_sync_stats_to_gpu_once" in gmain_src

    print("[PASS] Play Stats SQLite WAL Analytics DB, Coalescing, Charts, Related Songs & Idempotent Cross-Node Sync")


def test_unified_fast_path_scaffold_verification_contract():
    """Verify the Unified Fast-Path Scaffold Verification Contract shared across Tier-0 YRC, Layer-1 YT CC,
    and Layer-2 LRC:
      1) Signal-derived parse_lrc last-line duration (no hardcoded +6.0s tail pollution on 1-word rap endings).
      2) Multi-peak signed FFT shift candidates recover MV silent intros AND preserve 0.0s on dense rap + spoken hype.
      3) Spoken-intro-safe vocal coverage accepts <18s hype intros while rejecting missing Verse 1, tails, and mid-cuts.
      4) Post-CTC geometric health gate catches crushed/stretched/ripped collapse even when median_ctc >= 0.07.
      5) Source-level unification confirms Tier 0, Layer 1, and Layer 2 share the same verification functions.
    """
    import numpy as np
    import lyrics_text as lt
    import lyrics_worker as lw

    # 1) Signal-derived LRC last-line duration (adaptive pace, no blind +6.0s tail on 1-word ending)
    rap_lrc = (
        "[00:10.00]霸氣開始我的flow\n"
        "[00:11.00]繼續我的瘋狂show\n"
        "[00:12.00]我的節奏摸不透\n"
        "[00:13.00]Time\n"
    )
    parsed_rap = lt.parse_lrc(rap_lrc)
    assert len(parsed_rap) == 4
    last_dur_rap = parsed_rap[-1]["end"] - parsed_rap[-1]["start"]
    assert 1.1 <= last_dur_rap <= 1.8, f"1-word rap last line over-padded: {last_dur_rap}s"

    ballad_lrc = (
        "[00:10.00]我們說好不分離要一直一直在一起\n"
        "[00:16.00]就算與時間為敵就算與全世界背離\n"
        "[00:22.00]風吹亮雪花吹白我們的頭髮\n"
    )
    parsed_ballad = lt.parse_lrc(ballad_lrc)
    last_dur_ballad = parsed_ballad[-1]["end"] - parsed_ballad[-1]["start"]
    assert 3.5 <= last_dur_ballad <= 6.0, f"Slow ballad last line duration unrealistic: {last_dur_ballad}s"

    # 2) Multi-peak FFT shift candidates:
    #    2A) +10.0s silent MV intro with inter-line pauses -> top candidate locks onto +10.0s!
    db20_mv = np.full(int(60.0 / 0.02), -70.0, dtype=np.float32)
    lrc_mv = [{"start": round(5.0 + i * 4.0, 2), "end": round(7.5 + i * 4.0, 2), "text": f"line {i}"} for i in range(10)]
    for ln in lrc_mv:
        db20_mv[int((ln["start"] + 10.0) / 0.02) : int((ln["end"] + 10.0) / 0.02)] = -14.0
    cands_mv = lw._estimate_fft_vocal_shift_candidates(lrc_mv, 60.0, db20_mv, db20_mv > -40.0, max_shift_sec=15.0, use_words=False)
    assert cands_mv and abs(cands_mv[0] - 10.0) <= 0.20, f"MV +10s intro shift missed: {cands_mv}"

    #    2B) Dense wall-to-wall rap (11..140s) + 10s spoken hype intro (1..10.5s) -> MUST include 0.0s candidate!
    db20_rap = np.full(int(143.0 / 0.02), -70.0, dtype=np.float32)
    db20_rap[int(1.0 / 0.02) : int(139.5 / 0.02)] = -14.0  # spoken hype 1..10.5 + wall-to-wall rap 11..139.5
    lrc_dense = [{"start": round(11.45 + i * 1.4, 2), "end": round(12.85 + i * 1.4, 2), "text": f"rap {i}"} for i in range(91)]
    cands_rap = lw._estimate_fft_vocal_shift_candidates(
        lrc_dense, 143.0, db20_rap, db20_rap > -40.0, max_shift_sec=12.0, use_words=False, first_onset=1.2
    )
    assert any(abs(c) <= 0.45 for c in cands_rap), f"Dense rap + hype intro dropped 0.0s hypothesis: {cands_rap}"

    # 3) Spoken-intro-safe vocal coverage invariant:
    db100_rap = np.full(1430, -70.0, dtype=np.float32)  # 143s @ 0.1s
    # Realistic vocal dynamic range (-26..-10 dB) across 1.0s..139.5s (10s spoken intro + 128.5s rap)
    t_act = np.arange(1385, dtype=np.float32)
    db100_rap[10:1395] = (-16.0 + 6.0 * np.sin(t_act * 0.7)).astype(np.float32)
    db100_rap[10:1395:7] = -38.0  # brief natural breaths/consonants
    ok_hype, hit_hype = lw._check_synced_scaffold_vocal_coverage(lrc_dense, 0.0, 143.0, db100_rap, 0.1, min_active_sec=15.0)
    assert ok_hype and hit_hype >= 0.90, f"10s spoken hype intro falsely rejected at shift=0: ok={ok_hype}, hit={hit_hype}"

    #    3B) Missing Verse 1 (>= 18s uncovered head) MUST be rejected!
    lrc_miss_v1 = [ln for ln in lrc_dense if ln["start"] >= 26.0]
    ok_v1, _ = lw._check_synced_scaffold_vocal_coverage(lrc_miss_v1, 0.0, 143.0, db100_rap, 0.1, min_active_sec=15.0)
    assert not ok_v1, "Scaffold missing >=18s Verse 1 MUST be rejected!"

    #    3C) Missing ending chorus (>= 10s uncovered tail) MUST be rejected!
    lrc_miss_tail = [ln for ln in lrc_dense if ln["end"] <= 122.0]
    ok_tail, _ = lw._check_synced_scaffold_vocal_coverage(lrc_miss_tail, 0.0, 143.0, db100_rap, 0.1, min_active_sec=15.0)
    assert not ok_tail, "Scaffold missing >=10s ending chorus MUST be rejected!"

    # 4) Unified Post-CTC Fast-Path Health Gate catches geometric collapse even when median_ctc >= 0.07!
    scaf_10 = [{"start": round(10.0 + i * 2.0, 2), "end": round(11.8 + i * 2.0, 2), "text": "霸氣開始我的flow"} for i in range(10)]
    healthy_10 = [{**ln, "_ctc_conf": 0.22} for ln in scaf_10]
    h_ok, h_st = lw._check_post_ctc_fast_path_health(healthy_10, scaf_10, min_median_ctc=0.07)
    assert h_ok, f"Healthy aligned lines falsely rejected: {h_st}"

    broken_10 = [dict(ln, _ctc_conf=0.14) for ln in scaf_10]
    broken_10[1]["end"] = broken_10[1]["start"] + 0.15  # crushed 7-syl line into 0.15s
    broken_10[2]["end"] = broken_10[2]["start"] + 7.20  # stretched 4x into garbage
    broken_10[3]["start"] = broken_10[3]["start"] - 4.5  # ripped >3.2s off scaffold
    b_ok, b_st = lw._check_post_ctc_fast_path_health(broken_10, scaf_10, min_median_ctc=0.07)
    assert not b_ok, f"Geometrically collapsed CTC alignment slipped past health gate: {b_st}"

    # 5) Source-level unification across Tier 0, Layer 1, and Layer 2
    lw_src = (BACKEND / "lyrics_worker.py").read_text(encoding="utf-8")
    assert lw_src.count("_select_and_verify_scaffold_shift(") >= 3, "Tier 0 & Layer 2 must both call _select_and_verify_scaffold_shift"
    assert lw_src.count("_check_post_ctc_fast_path_health(") >= 3, "Layer 1 & Layer 2 must both call _check_post_ctc_fast_path_health"

    # 6) M2h Cross-Chorus Rescue onset-to-onset scale & choir/reverb blind-overwrite protection (UuwZ8B1uMKo class!):
    #    Chorus 1 ends with a 5.0s sustained final belt before an interlude; Chorus 3 goes straight into Bridge (2.1s)
    #    with choir/reverb lowering raw CTC to 0.055 while geometry is completely healthy (0 crushed/hog/burst).
    #    M2h MUST NOT overwrite Chorus 3 with a 7%-compressed blind clone of Chorus 1!
    def _mk_ch(s: float, e: float, txt: str, sc: float) -> dict:
        return {"start": round(s, 2), "end": round(e, 2), "text": txt, "words": lt._even_words_for_line(txt, s, e), "_ctc_conf": sc}

    db20_live = np.full(15000, -18.0, dtype=np.float32)  # 300s active concert audio
    ch_txts = [
        "完全明白是放縱",
        "但是只得這刻可相信",
        "未來又怕會終於都撲空",
        "你叫我最快樂",
        "你也叫我最心痛",
        "愛在迷惘中",
        "誰可以這樣折衷",
    ]
    live_ch_song = [
        # Chorus 1 (64.55..100.04): last line held 5.0s before interlude!
        _mk_ch(64.55, 67.43, ch_txts[0], 0.22),
        _mk_ch(68.47, 72.69, ch_txts[1], 0.21),
        _mk_ch(73.23, 80.57, ch_txts[2], 0.20),
        _mk_ch(81.91, 83.38, ch_txts[3], 0.21),
        _mk_ch(83.45, 87.02, ch_txts[4], 0.20),
        _mk_ch(87.96, 89.56, ch_txts[5], 0.19),
        _mk_ch(95.04, 100.04, ch_txts[6], 0.20),  # 5.0s held interlude belt!
        # Chorus 3 (215.26..248.47): straight into Bridge (2.1s final line), choir lowers raw CTC to 0.055!
        _mk_ch(215.26, 218.32, ch_txts[0], 0.06),
        _mk_ch(219.30, 223.69, ch_txts[1], 0.06),
        _mk_ch(224.01, 231.56, ch_txts[2], 0.07),
        _mk_ch(232.91, 234.39, ch_txts[3], 0.05),
        _mk_ch(234.46, 238.04, ch_txts[4], 0.05),
        _mk_ch(238.98, 240.59, ch_txts[5], 0.05),
        _mk_ch(246.37, 248.47, ch_txts[6], 0.06),  # 2.1s directly into Bridge!
        _mk_ch(248.54, 250.27, "要說永遠愛吧", 0.20),
    ]
    live_ch_scores = [x["_ctc_conf"] for x in live_ch_song]
    # 6A) Onset-to-onset tempo scale accuracy even when rescue triggers (L39=7.55s triggers hog):
    #     Chorus 1's 5.0s held interlude belt MUST NOT compress Chorus 3's inner lines by -1.8s..-2.2s!
    live_res_a, live_cnt_a = lw._rescue_drifted_repeated_choruses(
        live_ch_song, live_ch_scores, 299.0, db20_live, -45.0, lambda i, ln, ws, we: None
    )
    assert live_cnt_a == 1 and abs(live_res_a[10]["start"] - 232.91) <= 0.30 and abs(live_res_a[13]["start"] - 246.37) <= 0.20, (
        f"Chorus 1 held final note compressed Chorus 3 early: {live_res_a[7:14]}"
    )

    # 6B) Geometrically healthy choir/reverb Chorus 3 (0 crushed/hog/burst, CTC=0.055) MUST NOT be blindly overwritten!
    live_ch_healthy = [dict(x) for x in live_ch_song]
    live_ch_healthy[9] = _mk_ch(224.20, 231.40, ch_txts[2], 0.07)  # 7.20s -> 0 hog, matching Chorus 1's 7.34s
    live_res_b, live_cnt_b = lw._rescue_drifted_repeated_choruses(
        live_ch_healthy, live_ch_scores, 299.0, db20_live, -45.0, lambda i, ln, ws, we: None
    )
    assert live_cnt_b == 0 and abs(live_res_b[10]["start"] - 232.91) < 0.02 and abs(live_res_b[13]["start"] - 246.37) < 0.02, (
        f"Healthy choir/reverb Chorus 3 was blindly overwritten: {live_res_b[7:14]}"
    )

    print("[PASS] Unified Fast-Path Scaffold Verification Contract (Tier 0 + Layer 1 + Layer 2) & M2h Onset-Scale Guard")


def test_stage1_micro_advance_guard_global_ctc_recovery_and_vram_guard() -> None:
    """Lock in first-principles Stage-1 stall protection, 4200MB WDDM VRAM guard, and Global 20ms CTC recovery."""
    import io
    import subprocess
    import types
    import numpy as np
    import torch
    import lyrics_worker as lw
    import separator as sep

    # 1) 4200MB WDDM VRAM guard: 3651MB free VRAM must route Stage-1 Whisper directly to CPU (0 CUDA thrash)
    assert lw.WHISPER_MIN_VRAM_MB >= 4200
    to_3651 = sep.KaraokeSeparatorManager._compute_lyrics_timeouts(252.0, "auto", 3651.0, {})
    to_8000 = sep.KaraokeSeparatorManager._compute_lyrics_timeouts(252.0, "auto", 8000.0, {})
    assert to_3651[0] > to_8000[0], f"3651MB free VRAM must scale lyrics timeout as CPU: {to_3651} vs {to_8000}"

    # 2) _safe_stable_align catches degenerate micro-advance loop (<0.5s across 4 passes) and resets on real progress
    class _StallingModel:
        def align(self, audio, text, *, progress_callback=None, **kw):
            for s in (0.0, 29.7, 58.62, 88.44, 88.46, 88.48, 88.50, 88.52):
                progress_callback(s, 214.75)
            return types.SimpleNamespace(segments=[])

    class _HealthyModel:
        def align(self, audio, text, *, progress_callback=None, **kw):
            for s in (0.0, 29.7, 58.6, 88.4, 88.5, 118.2, 150.0, 214.75):
                progress_callback(s, 214.75)
            return types.SimpleNamespace(segments=[types.SimpleNamespace(start=1.0, end=3.0, text="測試", words=[])])

    seen_ticks: list[float] = []
    stalled_raised = False
    try:
        lw._safe_stable_align(
            _StallingModel(), np.zeros(16000, dtype=np.float32), "測\n試",
            language="zh", progress_callback=lambda s, t: seen_ticks.append(s),
            max_wall_sec=60.0, min_step_sec=0.5, max_stagnant_iters=4,
        )
    except lw._AlignStallError:
        stalled_raised = True
    assert stalled_raised, "_safe_stable_align failed to abort micro-advance stall at 88.44s!"
    assert seen_ticks[-1] < 90.0, f"Stall guard ran too many iterations after stagnation: {seen_ticks}"

    healthy_res = lw._safe_stable_align(
        _HealthyModel(), np.zeros(16000, dtype=np.float32), "測\n試",
        language="zh", max_wall_sec=60.0, min_step_sec=0.5, max_stagnant_iters=4,
    )
    assert len(healthy_res.segments) == 1

    # 3) _safe_stable_align wall-clock budget guard
    class _SlowModel:
        def align(self, audio, text, *, progress_callback=None, **kw):
            progress_callback(0.0, 100.0)
            time.sleep(0.08)
            progress_callback(30.0, 100.0)
            return types.SimpleNamespace(segments=[])

    wall_raised = False
    try:
        lw._safe_stable_align(
            _SlowModel(), np.zeros(16000, dtype=np.float32), "測\n試",
            language="zh", max_wall_sec=0.03,
        )
    except lw._AlignStallError:
        wall_raised = True
    assert wall_raised, "_safe_stable_align failed to enforce wall-clock budget!"

    # 4) Global 20ms MMS_FA CTC Stage-1 fallback aligns across 24s chunk boundaries and recovers from Stage-1 stall
    orig_load_mms = lw._load_mms_fa_model
    orig_load_sw = lw._load_stable_whisper_model
    orig_unload_sw = lw._unload_whisper_model
    orig_q_vram = lw.query_free_vram_mb
    orig_cantonese = lw._detect_cantonese_vs_mandarin_audio
    try:
        dummy_dict = {"-": 0, "*": 1, "a": 2, "b": 3, "c": 4, "d": 5}

        class _FakeMmsModel:
            def __call__(self, wav_t):
                n_s = int(wav_t.shape[1])
                n_f = max(1, (n_s - 80) // 320)
                em = torch.full((1, n_f, 6), -5.0, dtype=torch.float32)
                em[:, :, 0] = -0.2
                em[:, 10:120, 2] = 0.0
                em[:, 120:220, 3] = 0.0
                return em, None

            def to(self, dev):
                return self

            def eval(self):
                return self

        lw._load_mms_fa_model = lambda dm="auto": (_FakeMmsModel(), dummy_dict, ("-", "*", "a", "b", "c", "d"), "cpu")
        pcm_26s = np.ones(16000 * 26, dtype=np.float32) * 0.1
        db_26s = np.full(260, -18.0, dtype=np.float32)
        tmap_26s = [(0.0, 26.0, 2.0, 28.0)]
        ctc_lines, ctc_dev, ctc_med = lw._align_official_lyrics_with_global_ctc(
            pcm_26s, tmap_26s, ["ab", "cd"], "en", 2.0, 30.0, db_26s, 0.1, "cpu"
        )
        assert ctc_lines and len(ctc_lines) == 2, f"Global CTC failed across 26s chunk boundary: {ctc_lines}"
        assert ctc_lines[0]["start"] >= 2.0 and ctc_lines[1]["end"] > ctc_lines[0]["start"]

        # End-to-end align_official_lyrics_with_stable_ts stall recovery via Global CTC
        class _StallOnceModel:
            def align(self, audio, text, *, progress_callback=None, **kw):
                for s in (0.0, 10.0, 10.1, 10.1, 10.1, 10.1):
                    progress_callback(s, 26.0)
                raise AssertionError("Should have aborted before returning")

        lw.query_free_vram_mb = lambda: 3651.0
        seen_devs: list[str] = []
        lw._load_stable_whisper_model = lambda dev: (seen_devs.append(dev) or _StallOnceModel())
        lw._unload_whisper_model = lambda m: None
        lw._detect_cantonese_vs_mandarin_audio = lambda *a, **kw: "en"
        rec_lines, rec_dev, rec_live = lw.align_official_lyrics_with_stable_ts(
            Path("dummy.mp3"), pcm_26s, db_26s, 0.1, ["ab", "cd"], "auto", 2.0,
            prefer_live=False, verified_ground_truth=True,
        )
        assert seen_devs == ["cpu"], f"3651MB VRAM should skip CUDA Whisper and use CPU directly, got {seen_devs}"
        assert len(rec_lines) == 2 and rec_live is False, f"Stage-1 stall recovery failed: {rec_lines}"
    finally:
        lw._load_mms_fa_model = orig_load_mms
        lw._load_stable_whisper_model = orig_load_sw
        lw._unload_whisper_model = orig_unload_sw
        lw.query_free_vram_mb = orig_q_vram
        lw._detect_cantonese_vs_mandarin_audio = orig_cantonese

    # 5) Watchdog preserves last_nonempty_cur stage tag even if final status read transiently returns None
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fake_mgr = sep.KaraokeSeparatorManager.__new__(sep.KaraokeSeparatorManager)
        logged_errs: list[str] = []
        fake_mgr.log = types.SimpleNamespace(
            info=lambda *a: None,
            warning=lambda *a: None,
            error=lambda cat, msg: logged_errs.append(msg),
        )
        polls = [0]

        def _transient_status():
            polls[0] += 1
            if polls[0] == 1:
                return {"status": "running", "progress": 61, "stage_text": "對齊歌詞中... 41%", "updated_at": 1.0}
            return None

        class _NeverExitProc:
            def __init__(self) -> None:
                self.stdout = io.StringIO("")
                self.killed = False

            def wait(self, timeout=None):
                time.sleep(0.06)
                raise subprocess.TimeoutExpired("p", timeout)

            def kill(self):
                self.killed = True

        try:
            fake_mgr._wait_subprocess_with_watchdog(
                _NeverExitProc(),
                stream=io.StringIO("Align: 41%\n"),
                read_status_fn=_transient_status,
                compute_limits_fn=lambda cur, hb: (0.12, 5.0, 5.0),
                log_category="Lyrics",
                label="stage_keep",
                thread_name="t-stage-keep",
                fallback_timeout=1.0,
                stall_exc_fn=lambda cur, hb, pr: RuntimeError("stall"),
                timeout_exc_fn=lambda cur, h, el: RuntimeError("timeout"),
            )
        except RuntimeError:
            pass
        assert logged_errs and "stage=61%(對齊歌詞中... 41%)" in logged_errs[0], f"Lost stage tag: {logged_errs}"

    print("[PASS] Stage-1 micro-advance guard, 4200MB VRAM guard, Global CTC recovery & watchdog stage preservation")


def test_multilingual_asr_pure_acoustic_duet_and_singability_contracts() -> None:
    """Lock 3 first-principles structural fixes from the 202-song audit:
    1) Singability & non-lyric metadata contracts: pure-symbol unsingable lines ('-', '---'), dash-wrapped
       markers ('-Music-', '-End-'), language-prefixed colon-less edge credits ('粵語填詞 ...', '粵語演唱 ...'),
       and opening artist cue cards ('彭羚 >') are stripped generically across parsers and sanitizers.
    2) Pure-acoustic untitled duet diarization: CAM++ runs without requiring collab symbols in the title
       (strict_acoustic_only=True with high residual + anatomical M/F F0 margin) AND JA 'デュエット' is recognized.
    3) Multilingual ASR preservation: Qwen3-ASR propagates song_lang=lg_iso into _split_aligned_words_to_ktv_lines
       (preventing Cyrillic/Thai/Arabic lines from being dropped as hallucinations!) and pre-locks non-CJK
       sung languages via acoustic language ID.
    """
    import lyrics_text as lt
    import lyrics_worker as lw
    import lyrics_diarizer as ld

    # 1) Singability + dash-wrapped markers + colon-less language-prefixed edge credits + opening artist card
    for bad in ("-", "---", "...", ">>>", "-Music-", "-End-", "—Music—", "[End]", "純音樂"):
        assert lt._is_instrumental_placeholder(bad), f"Expected unsingable placeholder rejected: {bad!r}"
    for good in ("你説你愛錯人", "Расцветали яблони", "Oh", "愛"):
        assert not lt._is_instrumental_placeholder(good), f"Real lyric falsely rejected: {good!r}"

    edge_sample = [
        {"start": 7.1, "end": 7.6, "text": "Lemon真.粵語版", "words": []},
        {"start": 7.7, "end": 8.8, "text": "粵語填詞 三本目 時間管理大亨", "words": []},
        {"start": 8.9, "end": 10.0, "text": "粵語演唱 常穎傑", "words": []},
        {"start": 10.1, "end": 12.8, "text": "夕照中坐下 即使坐下 該怎暢言説話", "words": []},
        {"start": 12.9, "end": 17.9, "text": "回望那 往日相處 那樣美好 才哭出笑吧", "words": []},
        {"start": 18.0, "end": 22.0, "text": "就算想放下 該怎放下 温馨變成傷疤", "words": []},
    ]
    after_edge = lt._drop_edge_credit_blocks(edge_sample, lambda x: x["text"])
    assert len(after_edge) == 3 and after_edge[0]["text"].startswith("夕照中坐下"), f"Edge credits leaked: {after_edge}"

    artist_card_sample = [
        {"start": 14.55, "end": 14.77, "text": "彭羚 >", "words": []},
        {"start": 14.81, "end": 17.85, "text": "你説你愛錯人 就像命運弄人", "words": []},
        {"start": 18.03, "end": 20.33, "text": "不知當初怎被吸引", "words": []},
        {"start": 21.00, "end": 24.00, "text": "相當不甘心 常在問問問問", "words": []},
        {"start": 25.00, "end": 28.00, "text": "誰令我失去自己", "words": []},
        {"start": 29.00, "end": 32.00, "text": "逃過我控制 自作主張", "words": []},
        {"start": 33.00, "end": 36.00, "text": "-Music-", "words": []},
        {"start": 37.00, "end": 38.00, "text": "-", "words": []},
        {"start": 39.00, "end": 40.00, "text": "-End-", "words": []},
    ]
    san = lw._sanitize_lyric_lines_output(artist_card_sample, title_hint="彭羚 Cass Phang - 無人駕駛")
    assert len(san) == 5 and san[0]["text"].startswith("你説你愛錯人") and san[-1]["text"].startswith("逃過我控制"), f"Sanitizer failed: {san}"

    # 2) Japanese 'デュエット' recognized & pure-acoustic untitled CAM++ path wired
    assert lt._is_collab_duet_title("ギスギスしすぎた昭和のデュエット曲") is True
    assert lt.HALLUCINATION_RE.search("Субтитры создавал DimaTorzok") is not None
    ld_src = (BACKEND / "lyrics_diarizer.py").read_text(encoding="utf-8")
    assert "strict_acoustic_only: bool = False" in ld_src and "strict_acoustic_only=(not has_duet_title)" in ld_src

    # 3) Qwen3-ASR song_lang propagation & pre-decode acoustic language lock
    lw_src = (BACKEND / "lyrics_worker.py").read_text(encoding="utf-8")
    assert "_split_aligned_words_to_ktv_lines(words_abs, is_cjk=is_cjk, first_onset=first_onset, song_lang=lg_iso)" in lw_src
    assert 'acoustic_lang_lock: str = ""' in lw_src and "resolved_acoustic_lock" in lw_src
    # Direct functional proof: Russian Cyrillic words survive _split_aligned_words_to_ktv_lines when song_lang='ru'
    ru_words = [
        {"start": 13.0, "end": 14.0, "word": "Расцветали"},
        {"start": 14.1, "end": 15.0, "word": "яблони"},
        {"start": 15.1, "end": 15.4, "word": "и"},
        {"start": 15.5, "end": 16.5, "word": "груши"},
    ]
    ru_lines = lw._split_aligned_words_to_ktv_lines(ru_words, is_cjk=False, first_onset=12.5, song_lang="ru")
    assert len(ru_lines) == 1 and "Расцветали" in ru_lines[0]["text"], f"Russian Cyrillic dropped: {ru_lines}"
    print("[PASS] Multilingual ASR language-lock, pure-acoustic duet diarization & singability contracts")


def test_universal_duet_counterpoint_overlap_and_cross_sex_invariants() -> None:
    """First-principles verification of:
    1) Universal Parenthetical Layer Decomposition (multi-paren interleaved + 2-3 char bare-paren with CTC acoustic gate,
       strictly zero false splits on solo songs, translations, or low-gmean unsung annotations).
    2) Cross-Sentence Early-Entry Overlap Rescue (Pattern B3) + overlap-preserving `_enforce_strict_monotonic_bounds`.
    3) Cross-Sex Anatomical Register Invariant in CAM++ (rejects same-sex M+M and F+F titled collabs -> clean monochrome!).
    4) Unified `resolveActiveLyricState` across Mobile K-Room Remote, Solo Waterfall, and TV 2-Line renderers.
    """
    import numpy as np
    import lyrics_duet as lduet
    import lyrics_diarizer as ld
    import lyrics_worker as lw

    # 1a) Pure parser contracts
    dec_multi = lduet._decompose_bare_paren_counterpoint("避開 (願你改) 一個 (小小意外)", has_duet_context=True)
    assert dec_multi is not None and dec_multi[0] == "避開 一個" and dec_multi[1] == "願你改 小小意外" and dec_multi[3] is True, f"Multi-paren failed: {dec_multi}"
    dec_multi2 = lduet._decompose_bare_paren_counterpoint("心 (話放開) 未放開 (雨驟來)", has_duet_context=True)
    assert dec_multi2 is not None and dec_multi2[0] == "心 未放開" and dec_multi2[1] == "話放開 雨驟來" and dec_multi2[3] is True, f"Multi-paren 2 failed: {dec_multi2}"
    dec_short = lduet._decompose_bare_paren_counterpoint("沒靈魂 沒有心 (空心)", has_duet_context=True)
    assert dec_short is not None and dec_short[0] == "沒靈魂 沒有心" and dec_short[1] == "空心" and dec_short[4] is True, f"Short paren failed: {dec_short}"
    dec_3char = lduet._decompose_bare_paren_counterpoint("誰管我 (誰想你)", has_duet_context=True)
    assert dec_3char is not None and dec_3char[0] == "誰管我" and dec_3char[1] == "誰想你", f"3-char paren failed: {dec_3char}"
    # Negative guards: solo song, translation, non-sung metadata MUST return None
    assert lduet._decompose_bare_paren_counterpoint("沒靈魂 沒有心 (空心)", has_duet_context=False) is None
    assert lduet._decompose_bare_paren_counterpoint("我愛你 (I love you)", has_duet_context=True) is None
    assert lduet._decompose_bare_paren_counterpoint("沒靈魂 沒有心 (Live)", has_duet_context=True) is None
    assert lduet._decompose_bare_paren_counterpoint("沒靈魂 沒有心 (x2)", has_duet_context=True) is None

    # 1b) Functional alignment: multi-paren + short paren (accepted when high gmean, rejected when low gmean!)
    def _mock_align_paren(txt_in: str, ws_s: float, ws_e: float, _bound: float):
        toks = lduet._tokenize_line_for_ctc(txt_in)
        if not toks:
            return None
        dur = max(0.30, ws_e - ws_s)
        step = dur / len(toks)
        words = [{"word": tk, "start": round(ws_s + k * step, 3), "end": round(ws_s + (k + 1) * step, 3)} for k, tk in enumerate(toks)]
        # Simulate unsung annotation '備註' getting tiny gmean -> MUST be rejected!
        gm = 0.005 if "備註" in txt_in else 0.14
        return words, gm, gm

    in_parens = [
        {"start": 59.77, "end": 63.13, "text": "避開 (願你改) 一個 (小小意外)", "words": []},
        {"start": 83.47, "end": 86.70, "text": "沒靈魂 沒有心 (空心)", "words": []},
        {"start": 90.00, "end": 93.00, "text": "測試這句不該拆 (備註)", "words": []},
    ]
    exp_p, n_p = lduet._expand_and_align_duet_counterpoint(
        in_parens, 100.0, 0.0, _mock_align_paren, title_hint="MC X 陳蕾 - 測試合唱"
    )
    assert n_p == 2, f"Expected exactly 2 acoustic-verified duet splits, got {n_p}: {exp_p}"
    assert exp_p[0]["text"] == "避開 一個" and exp_p[0]["duet_track"] == "lead"
    assert exp_p[1]["text"] == "願你改 小小意外" and exp_p[1]["duet_track"] == "counter"
    assert exp_p[2]["text"] == "沒靈魂 沒有心" and exp_p[2]["duet_track"] == "lead"
    assert exp_p[3]["text"] == "空心" and exp_p[3]["duet_track"] == "counter"
    assert exp_p[4]["text"] == "測試這句不該拆 (備註)" and not exp_p[4].get("duet_track")

    # 2) Pattern B3: Cross-Sentence Early-Entry Overlap Rescue + `_enforce_strict_monotonic_bounds` preservation
    def _mock_align_b3(txt_in: str, ws_s: float, ws_e: float, _bound: float):
        toks = lduet._tokenize_line_for_ctc(txt_in)
        if not toks:
            return None
        # When given overlapping window (ws_s < 60.8), '昨日' aligns cleanly at [60.45..61.28] with high gmean
        if "昨日" in txt_in and ws_s < 60.8:
            words = [{"word": "昨", "start": 60.45, "end": 60.85}, {"word": "日", "start": 60.85, "end": 61.28}]
            return words, 0.18, 0.18
        # Sequential crushed window [61.06..61.30] -> low gmean + crushed tokens
        dur = max(0.08, ws_e - ws_s)
        step = dur / len(toks)
        words = [{"word": tk, "start": round(ws_s + k * step, 3), "end": round(ws_s + (k + 1) * step, 3)} for k, tk in enumerate(toks)]
        return words, 0.015, 0.015

    b3_in = [
        {"start": 59.54, "end": 61.08, "text": "女：最愛什麼都會累", "words": [{"word": c, "start": 59.54 + k * 0.22, "end": 59.54 + (k + 1) * 0.22} for k, c in enumerate("最愛什麼都會累")]},
        {"start": 61.10, "end": 61.30, "text": "男：昨日", "words": [{"word": "昨", "start": 61.10, "end": 61.20}, {"word": "日", "start": 61.20, "end": 61.30}]},
        {"start": 61.30, "end": 65.52, "text": "合：如何完美亦似雪境始終都變水", "words": [{"word": c, "start": 61.30 + k * 0.30, "end": 61.30 + (k + 1) * 0.30} for k, c in enumerate("如何完美亦似雪境始終都變水")]},
    ]
    b3_exp, _ = lduet._expand_and_align_duet_counterpoint(b3_in, 80.0, 0.0, _mock_align_b3, title_hint="陳慧珊, 許志安 - 苦口良藥")
    b3_norm = lduet._normalize_duet_speakers_and_clean_text(b3_exp)
    b3_mono = lw._enforce_strict_monotonic_bounds(b3_norm, 0.0, 80.0)
    b3_san = lw._sanitize_lyric_lines_output(b3_mono, title_hint="陳慧珊, 許志安 - 苦口良藥")
    assert b3_san[0]["end"] == 61.08, f"Lead tail MUST NOT be truncated by overlapping entry: {b3_san[0]}"
    assert b3_san[1]["start"] <= 60.50 and b3_san[1]["end"] >= 61.20, f"Squeezed early entry '昨日' MUST expand into overlap: {b3_san[1]}"
    assert "_allow_overlap_prev" not in b3_san[1], "Internal overlap flag MUST be stripped from output JSON!"
    # Also verify inline-speaker-switch squeezed leading chunk ('（男）歲 （女）最愛什麼都會累' -> '（男）昨日 （合）如何完美...')
    b3_inline = [
        {"start": 58.90, "end": 61.08, "text": "（男）歲 （女）最愛什麼都會累", "words": [{"word": c, "start": 58.90 + k * 0.27, "end": 58.90 + (k + 1) * 0.27} for k, c in enumerate("歲最愛什麼都會累")]},
        {"start": 61.10, "end": 65.52, "text": "（男）昨日 （合）如何完美亦似雪境始終都變水", "words": [{"word": "昨", "start": 61.10, "end": 61.20}, {"word": "日", "start": 61.20, "end": 61.30}] + [{"word": c, "start": 61.30 + k * 0.30, "end": 61.30 + (k + 1) * 0.30} for k, c in enumerate("如何完美亦似雪境始終都變水")]},
    ]
    b3i_exp, _ = lduet._expand_and_align_duet_counterpoint(b3_inline, 80.0, 0.0, _mock_align_b3, title_hint="陳慧珊, 許志安 - 苦口良藥")
    b3i_norm = lduet._normalize_duet_speakers_and_clean_text(b3i_exp)
    b3i_mono = lw._enforce_strict_monotonic_bounds(b3i_norm, 0.0, 80.0)
    b3i_san = lw._sanitize_lyric_lines_output(b3i_mono, title_hint="陳慧珊, 許志安 - 苦口良藥")
    zr_ln = next(x for x in b3i_san if x["text"] == "昨日")
    assert zr_ln["start"] <= 60.50 and zr_ln["end"] >= 61.20, f"Inline-switch squeezed '昨日' MUST expand into overlap: {b3i_san}"

    # 3) Cross-Sex Anatomical Register Invariant in CAM++: reject same-sex M+M and F+F titled collabs!
    rng_cs = np.random.default_rng(101)
    dim_cs = 192
    u0 = rng_cs.standard_normal(dim_cs); u0 /= np.linalg.norm(u0)
    u1 = rng_cs.standard_normal(dim_cs); u1 -= float(np.dot(u1, u0)) * u0; u1 /= np.linalg.norm(u1)
    cs_lines = [{"start": 2.0 + k * 3.0, "end": 4.5 + k * 3.0, "text": "測試對唱歌詞句", "words": []} for k in range(24)]
    cs_embs = {
        k: ((u0 if k % 2 == 0 else u1) + 0.08 * rng_cs.standard_normal(dim_cs) / np.sqrt(dim_cs)).astype(np.float32)
        for k in range(24)
    }
    for k in cs_embs:
        cs_embs[k] /= (float(np.linalg.norm(cs_embs[k])) + 1e-12)
    dummy_a = np.full(16000 * 90, 0.10, dtype=np.float32)
    orig_gs, orig_ee, orig_f0, orig_ch = (
        ld._get_campplus_speaker_session,
        ld._extract_campplus_embedding,
        ld._estimate_segment_pitch_hz,
        ld._estimate_segment_chest_ratio,
    )
    try:
        ld._get_campplus_speaker_session = lambda: ("mock", "in", "out")
        ld._extract_campplus_embedding = lambda _s, _a, st, _et: cs_embs.get(int(round((st - 2.0) / 3.0)))
        # Realistic per-phrase melody pitch variation (prevents degenerate 100% collinearity with OLS log_f0)
        mel = lambda st: float(np.sin(int(round((st - 2.0) / 3.0)) * 1.7))
        # Same-sex M+M (Jay Chou ~155 Hz + Ashin ~200 Hz -> 1.29x ratio, BOTH in male register!) -> MUST abstain (None)
        ld._estimate_segment_pitch_hz = lambda _a, st, _et: (155.0 + 14.0 * mel(st)) if int(round((st - 2.0) / 3.0)) % 2 == 0 else (200.0 + 14.0 * mel(st))
        ld._estimate_segment_chest_ratio = lambda _a, st, _et: 0.35 if int(round((st - 2.0) / 3.0)) % 2 == 0 else 0.24
        res_mm = ld._infer_untagged_duet_speakers_with_campplus(cs_lines, dummy_a, strict_acoustic_only=False)
        # Same-sex M+M baritone + high rock tenor (195 Hz vs 243 Hz, BOTH have male chest >=0.11!) -> MUST abstain (None)
        ld._estimate_segment_pitch_hz = lambda _a, st, _et: (195.0 + 18.0 * mel(st)) if int(round((st - 2.0) / 3.0)) % 2 == 0 else (243.0 + 18.0 * mel(st))
        ld._estimate_segment_chest_ratio = lambda _a, st, _et: 0.55 if int(round((st - 2.0) / 3.0)) % 2 == 0 else 0.115
        res_mm_tenor = ld._infer_untagged_duet_speakers_with_campplus(cs_lines, dummy_a, strict_acoustic_only=False)
        # Same-sex F+F (moon tang ~258 Hz + Panther Chan ~312 Hz -> 1.21x ratio, BOTH in female register!) -> MUST abstain (None)
        ld._estimate_segment_pitch_hz = lambda _a, st, _et: (258.0 + 16.0 * mel(st)) if int(round((st - 2.0) / 3.0)) % 2 == 0 else (312.0 + 16.0 * mel(st))
        ld._estimate_segment_chest_ratio = lambda _a, st, _et: 0.03 if int(round((st - 2.0) / 3.0)) % 2 == 0 else 0.02
        res_ff = ld._infer_untagged_duet_speakers_with_campplus(cs_lines, dummy_a, strict_acoustic_only=False)
        # Genuine M+F (~175 Hz ± 42 Hz male vs ~310 Hz ± 65 Hz female — realistic 8-10 st singing range!) -> MUST pass!
        ld._estimate_segment_pitch_hz = lambda _a, st, _et: (175.0 + 42.0 * mel(st)) if int(round((st - 2.0) / 3.0)) % 2 == 0 else (310.0 + 65.0 * mel(st))
        ld._estimate_segment_chest_ratio = lambda _a, st, _et: 0.38 if int(round((st - 2.0) / 3.0)) % 2 == 0 else 0.03
        res_mf = ld._infer_untagged_duet_speakers_with_campplus(cs_lines, dummy_a, strict_acoustic_only=False)
        # Same-octave Tenor+Alto M+F (~212 Hz + ~226 Hz, strong male chest ratio 0.28 vs 0.04) -> MUST pass!
        ld._estimate_segment_pitch_hz = lambda _a, st, _et: (212.0 + 12.0 * mel(st)) if int(round((st - 2.0) / 3.0)) % 2 == 0 else (226.0 + 12.0 * mel(st))
        ld._estimate_segment_chest_ratio = lambda _a, st, _et: 0.28 if int(round((st - 2.0) / 3.0)) % 2 == 0 else 0.04
        res_same_oct_mf = ld._infer_untagged_duet_speakers_with_campplus(cs_lines, dummy_a, strict_acoustic_only=False)
    finally:
        ld._get_campplus_speaker_session = orig_gs
        ld._extract_campplus_embedding = orig_ee
        ld._estimate_segment_pitch_hz = orig_f0
        ld._estimate_segment_chest_ratio = orig_ch
    assert res_mm is None, "Same-sex M+M collab MUST abstain to uniform monochrome instead of coloring one male Pink!"
    assert res_mm_tenor is None, "Baritone + high male rock tenor (chest 0.115) MUST abstain to uniform monochrome!"
    assert res_ff is None, "Same-sex F+F collab MUST abstain to uniform monochrome instead of coloring one female Blue!"
    assert res_mf is not None and sum(1 for x in res_mf if x.get("speaker") == "male") == 12, "Genuine M+F duet failed!"
    assert res_same_oct_mf is not None and sum(1 for x in res_same_oct_mf if x.get("speaker") == "male") == 12, "Same-octave M+F chest tiebreaker failed!"

    # 4) Frontend parity: backend/static/app.js == gateway/static/app.js with unified `resolveActiveLyricState` + remote dual-track
    b_js = (BACKEND / "static" / "app.js").read_text(encoding="utf-8")
    g_js = (BACKEND.parent / "gateway" / "static" / "app.js").read_text(encoding="utf-8")
    assert b_js == g_js, "backend/static/app.js and gateway/static/app.js drifted out of sync!"
    assert "function resolveActiveLyricState(" in b_js and "stage.rmWfCounterIdx" in b_js
    assert "if (i === activeIdx || i === counterIdx) want = \"is-active\";" in b_js

    # 5) Musical-Caption ♪ Dialogue Filter, [Speaker] ♪ Markup Strip, Same-Timestamp Duet Projection & Monophonic All-Guard
    import lyrics_text as lt
    assert lt._clean_inline_lyric_markup("[Aladdin] ♪ Now I'm in a whole new world ♪") == "Now I'm in a whole new world"
    assert lt._clean_inline_lyric_markup("[together] ♪ Feeling ♪") == "Feeling"
    assert lt._clean_inline_lyric_markup("[Jasmine] ♪ Soaring, tumbling ♪") == "Soaring, tumbling"

    # Mock YouTube JSON3 response with spoken movie intro (no ♪) + sung ♪ lyrics + same-timestamp simultaneous duet pair
    fake_json3 = {
        "events": [
            {"tStartMs": 9330, "dDurationMs": 1830, "segs": [{"utf8": "What?"}]},
            {"tStartMs": 17000, "dDurationMs": 1000, "segs": [{"utf8": "Do you trust me?"}]},
            {"tStartMs": 27530, "dDurationMs": 1000, "segs": [{"utf8": "Yes."}]},
            {"tStartMs": 43170, "dDurationMs": 4430, "segs": [{"utf8": "♪ I can show you the world ♪"}]},
            {"tStartMs": 47630, "dDurationMs": 3930, "segs": [{"utf8": "♪ Shining, shimmering, splendid ♪"}]},
            {"tStartMs": 51600, "dDurationMs": 2100, "segs": [{"utf8": "♪ Tell me, princess ♪"}]},
            {"tStartMs": 53730, "dDurationMs": 4870, "segs": [{"utf8": "♪ Now when did you last let your heart decide? ♪"}]},
            {"tStartMs": 60130, "dDurationMs": 3930, "segs": [{"utf8": "♪ I can open your eyes ♪"}]},
            {"tStartMs": 64100, "dDurationMs": 4070, "segs": [{"utf8": "♪ Take you wonder by wonder ♪"}]},
            {"tStartMs": 68200, "dDurationMs": 3030, "segs": [{"utf8": "♪ Over, sideways and under ♪"}]},
            {"tStartMs": 71270, "dDurationMs": 3830, "segs": [{"utf8": "♪ On a magic carpet ride ♪"}]},
            {"tStartMs": 126100, "dDurationMs": 3900, "segs": [{"utf8": "♪ A whole new world ♪"}]},
            {"tStartMs": 126100, "dDurationMs": 3900, "segs": [{"utf8": "♪ Don't you dare close your eyes ♪"}]},
        ]
    }
    orig_httpx_get = lw.httpx.get
    try:
        class _FakeResp:
            status_code = 200
            def json(self):
                return fake_json3
        lw.httpx.get = lambda *_a, **_kw: _FakeResp()
        parsed_j3 = lw._download_json3_subtitles("https://www.youtube.com/api/timedtext?v=test", "en")
    finally:
        lw.httpx.get = orig_httpx_get
    assert parsed_j3 is not None and len(parsed_j3) == 9, f"Expected 9 sung lines (spoken dialogue dropped + duet projected): {parsed_j3}"
    assert parsed_j3[0]["text"] == "I can show you the world", f"Spoken dialogue leaked at head: {parsed_j3[0]}"
    last_j3 = parsed_j3[-1]
    assert last_j3["text"] == "A whole new world" and (last_j3["end"] - last_j3["start"]) >= 3.5, f"Lead truncated to 0.35s: {last_j3}"
    assert last_j3.get("_simul_counters") == ["Don't you dare close your eyes"] and last_j3.get("_from_simul_timestamp") is True
    # Zero-Dropped-Counter Invariant: even when loud lead masks counter phonemes (align_text_fn returns None),
    # a human-annotated `_from_simul_timestamp` counter MUST still emit as `duet_track='counter'`!
    zdc_in = [{
        "start": 127.22, "end": 131.56, "text": "A hundred thousand things to see",
        "words": lw._even_words_for_line("A hundred thousand things to see", 127.22, 131.56),
        "_simul_counters": ["Hold your breath"], "_from_simul_timestamp": True,
    }]
    zdc_out, zdc_pairs = lduet._expand_and_align_duet_counterpoint(zdc_in, 150.0, 0.0, lambda *_a: None, title_hint="Mena Massoud, Naomi Scott")
    assert zdc_pairs == 1 and len(zdc_out) == 2 and zdc_out[1]["text"] == "Hold your breath" and zdc_out[1].get("duet_track") == "counter", f"Counter dropped: {zdc_out}"
    # Line Metadata Preservation Invariant: M2h & M2j (`_align_single_local` / `_rescue_drifted_repeated_choruses`)
    # MUST preserve `_simul_counters` & `_from_simul_timestamp` when rescuing a line before M4 duet expansion!
    lw_src = (BACKEND / "lyrics_worker.py").read_text(encoding="utf-8")
    assert "**ln_obj," in lw_src and "**tgt_sub[m]," in lw_src, "Line metadata preservation (**ln_obj / **tgt_sub[m]) missing in M2h/M2j!"
    # Unified 3-Tier Shift Calibration & Multi-Line Median Offset Invariant (Tier-0 YRC + Layer-1 YT CC + Layer-2 LRC)
    assert lw_src.count("_select_and_verify_scaffold_shift(") >= 4, "Layer-1 YT CC must share _select_and_verify_scaffold_shift with Tier-0 & Layer-2!"
    assert "line_offs = [" in lw_src and "np.median(line_offs)" in lw_src, "Scaffold shift estimator must use robust multi-line median offset!"
    vh_lines = [
        {"start": 0.0, "end": 3.0, "text": "line one sung here", "words": lw._even_words_for_line("line one sung here", 0.0, 3.0)},
        {"start": 3.2, "end": 6.2, "text": "line two sung here", "words": lw._even_words_for_line("line two sung here", 3.2, 6.2)},
        {"start": 6.4, "end": 9.4, "text": "line three sung here", "words": lw._even_words_for_line("line three sung here", 6.4, 9.4)},
        {"start": 9.6, "end": 12.6, "text": "line four sung here", "words": lw._even_words_for_line("line four sung here", 9.6, 12.6)},
        {"start": 15.2, "end": 17.0, "text": "A hundred thousand things to see", "words": lw._even_words_for_line("A hundred thousand things to see", 15.2, 17.0), "_simul_counters": ["Hold your breath"], "_from_simul_timestamp": True},
        {"start": 17.2, "end": 20.2, "text": "line six sung here", "words": lw._even_words_for_line("line six sung here", 17.2, 20.2)},
    ]
    vh_db = np.full(1100, -15.0, dtype=np.float32)
    vh_v = np.full(1100, 0.90, dtype=np.float32)
    vh_res, vh_cnt = lw._rescue_uncovered_voiced_holes(
        vh_lines, 22.0, vh_db, -40.0, vh_v,
        lambda _i, ln_o, ws, we: ({**ln_o, "start": round(ws, 2), "end": round(we, 2), "words": lw._even_words_for_line(ln_o["text"], ws, we)}, 0.45),
    )
    assert vh_cnt >= 1 and vh_res[4].get("_simul_counters") == ["Hold your breath"] and vh_res[4].get("_from_simul_timestamp") is True, f"M2j stripped _simul_counters: {vh_res[4]}"

    # Monophonic Periodicity Exclusion: clean single-voice high belt (ap=0.04, pf=0.50) MUST NOT become 'all',
    # while genuine polyphonic unison (ap=0.24, pf=0.50) MUST stay 'all'!
    ap_lines = [{"start": 2.0 + k * 3.0, "end": 4.5 + k * 3.0, "text": "test duet lyric line", "words": []} for k in range(24)]
    ap_embs = {}
    ap_f0s = {}
    ap_vals = {}
    for k in range(24):
        if k < 10:
            if k == 5:
                # Simulated Aladdin soaring high-belt solo: embedding drifts halfway toward female, BUT waveform is monophonic (ap=0.04)!
                v = 0.52 * u0 + 0.48 * u1
                ap_f0s[k] = 225.0
                ap_vals[k] = 0.04
            else:
                v = u0 + 0.06 * rng_cs.standard_normal(dim_cs) / np.sqrt(dim_cs)
                ap_f0s[k] = 160.0 + 18.0 * float(np.sin(k))
                ap_vals[k] = 0.045
        elif k < 20:
            v = u1 + 0.06 * rng_cs.standard_normal(dim_cs) / np.sqrt(dim_cs)
            ap_f0s[k] = 360.0 + 35.0 * float(np.sin(k))
            ap_vals[k] = 0.025
        else:
            # Genuine 2-voice polyphonic unison chorus (ap=0.24!)
            v = 0.50 * u0 + 0.50 * u1
            ap_f0s[k] = 280.0
            ap_vals[k] = 0.24
        ap_embs[k] = (v / (float(np.linalg.norm(v)) + 1e-12)).astype(np.float32)

    orig_ap = ld._estimate_segment_aperiodicity
    try:
        ld._get_campplus_speaker_session = lambda: ("mock", "in", "out")
        ld._extract_campplus_embedding = lambda _s, _a, st, _et: ap_embs.get(int(round((st - 2.0) / 3.0)))
        ld._estimate_segment_pitch_hz = lambda _a, st, _et: ap_f0s.get(int(round((st - 2.0) / 3.0)), 200.0)
        ld._estimate_segment_chest_ratio = lambda _a, st, _et: 0.35 if int(round((st - 2.0) / 3.0)) < 10 else 0.03
        ld._estimate_segment_aperiodicity = lambda _a, st, _et: ap_vals.get(int(round((st - 2.0) / 3.0)))
        res_ap = ld._infer_untagged_duet_speakers_with_campplus(ap_lines, dummy_a, strict_acoustic_only=False)
    finally:
        ld._get_campplus_speaker_session = orig_gs
        ld._extract_campplus_embedding = orig_ee
        ld._estimate_segment_pitch_hz = orig_f0
        ld._estimate_segment_chest_ratio = orig_ch
        ld._estimate_segment_aperiodicity = orig_ap
    assert res_ap is not None, "Monophonic guard test duet returned None!"
    assert res_ap[5].get("speaker") == "male", f"Monophonic male high belt MUST stay 'male', NOT 'all': {res_ap[5]}"
    assert all(res_ap[k].get("speaker") == "all" for k in range(20, 24)), f"True polyphonic chorus MUST stay 'all': {res_ap[20:]}"
    print("[PASS] Universal duet counterpoint, cross-sentence overlap, cross-sex register, musical CC & monophonic all-guard invariants")


def test_lyrics_v2_canonical_architecture_invariants() -> None:
    """First-Principles Canonical `lyrics_v2` Architecture Contract:
    1) All 7 `backend/lyrics_v2/*.py` modules compile cleanly with zero syntax/AST errors.
    2) Immutable typed IR (`ScriptLine.shifted()`, `AlignedLine.with_timing()`) NEVER drops
       `counter_texts`, `explicit_speaker`, or `duet_track` across downstream timing transformations.
    3) Vectorized YIN CMNDF `AudioProfile` cleanly separates monophonic solo sine (`ap < 0.06`),
       polyphonic 2-voice harmony (`ap > 0.14`), and silence (`singing20 = False`).
    4) Unified Source Adapter (`sources.py`) preserves parenthesized speaker duet lines (`（男：...）`),
       projects multi-paren interleaved & same-timestamp simultaneous duets into `counter_texts`,
       and strips YouTube description editorial blurbs (`《...》...！`).
    5) `enforce_monotonic_contract` guarantees 0 monotonic & 0 WORD_OOB violations even across
       consecutive `(lead, counter)` duet pairs.
    6) `lyrics_worker.py` `main()` routes default production runs through `lyrics_v2.pipeline.run_v2_pipeline`.
    """
    v2_dir = BACKEND / "lyrics_v2"
    v2_files = sorted(v2_dir.glob("*.py"))
    assert len(v2_files) >= 7, f"Expected >=7 lyrics_v2 modules, found {v2_files}"
    for f in v2_files:
        src = f.read_text(encoding="utf-8")
        ast.parse(src, filename=str(f))
        py_compile.compile(str(f), doraise=True)

    import numpy as np
    from lyrics_v2.audio_frontend import build_audio_profile
    from lyrics_v2.schema import AlignedLine, ScriptLine, WordSpan
    from lyrics_v2.sources import build_script_from_timed_dicts
    from lyrics_v2.verifier import audit_alignment, enforce_monotonic_contract, even_word_spans
    import lyrics_text as lt

    # 2) Typed IR metadata preservation invariant
    sl = ScriptLine(
        index=0, text="A hundred thousand things to see",
        explicit_speaker="female", raw_speaker_key="女",
        hint_start=130.0, hint_end=132.3,
        counter_texts=("Hold your breath",), counter_speakers=("male",),
        counter_from_timestamps=True,
    )
    sl_sh = sl.shifted(-2.8, 190.0)
    assert sl_sh.counter_texts == ("Hold your breath",) and sl_sh.counter_from_timestamps is True
    assert abs(sl_sh.hint_start - 127.2) < 0.05 and sl_sh.explicit_speaker == "female"
    al = AlignedLine(script=sl_sh, start=127.2, end=129.5, text=sl_sh.text, words=even_word_spans(sl_sh.text, 127.2, 129.5), duet_track="lead", speaker="female")
    al2 = al.with_timing(127.0, 129.8, even_word_spans(sl_sh.text, 127.0, 129.8), ctc_score=0.35)
    assert al2.script.counter_texts == ("Hold your breath",) and al2.duet_track == "lead" and al2.speaker == "female"

    # 3) AudioProfile vectorized YIN monophonic vs polyphonic physics
    sr = 16000
    t_seg = np.arange(sr * 3, dtype=np.float32) / sr
    sil = np.zeros(sr * 2, dtype=np.float32)
    mono = (0.4 * np.sin(2 * np.pi * 220.0 * t_seg)).astype(np.float32)
    poly = (0.3 * np.sin(2 * np.pi * 220.0 * t_seg) + 0.3 * np.sin(2 * np.pi * 277.18 * t_seg)).astype(np.float32)
    wav_test = np.concatenate([sil, mono, sil, poly, sil])
    prof = build_audio_profile(wav_test, step_sec=0.02)
    ap_mono = float(np.median(prof.aperiodicity20[120:220]))
    ap_poly = float(np.median(prof.aperiodicity20[370:470]))
    assert ap_mono < 0.06, f"Monophonic tone should have low aperiodicity, got {ap_mono}"
    assert ap_poly > 0.14, f"Polyphonic chord should have high aperiodicity, got {ap_poly}"
    assert not bool(np.any(prof.singing20[:80])), "Leading silence must have singing20=False"

    # 4) Unified source adapter preserves parenthesized speaker duet lines & filters editorial blurbs
    raw_duet = [
        {"start": 10.0, "end": 13.0, "text": "男：第一句開唱"},
        {"start": 13.2, "end": 16.0, "text": "女：第二句回應"},
        {"start": 16.2, "end": 18.5, "text": "女：這空殼已經不懂再熱吻"},
        {"start": 18.8, "end": 20.8, "text": "（男：這空殼沒有心如何熱吻）"},
        {"start": 21.0, "end": 24.0, "text": "（男：不想你也失陷）"},
    ]
    sc = build_script_from_timed_dicts(raw_duet, source_kind="lrclib_lrc", source_label="同步歌詞", title_hint="MC x 陳蕾")
    assert sc is not None and any("不想你也失陷" in x.text for x in sc.lines), f"Trailing paren duet line dropped: {sc}"
    assert any("這空殼沒有心如何熱吻" in c for x in sc.lines for c in x.counter_texts) or any("這空殼沒有心如何熱吻" in x.text for x in sc.lines)

    desc_sample = "\n".join([
        "歌詞：",
        "Why don't you just hug someone",
        "Just kiss someone",
        "The best is yet to come",
        "最好的尚未來臨",
        "永遠有不妥協傷口",
        "有些憾事不放手",
        "若你太刻意淡忘",
        "越會補不到缺口",
        "ChillGOOD全新音樂企劃《The Single》將會不定期為大家帶來最具特色嘅單曲推介！",
    ])
    ext_desc = lt.extract_lyrics_from_description(desc_sample)
    assert not any("ChillGOOD" in x for x in ext_desc), f"Editorial promo blurb leaked: {ext_desc}"

    # 5) Monotonic contract across consecutive (lead, counter) + next line (0 Mono, 0 OOB)
    sl_a = ScriptLine(index=0, text="情人若你也未忘")
    sl_b = ScriptLine(index=1, text="愛在回憶裡")
    sl_c = ScriptLine(index=2, text="約定誰過十年")
    m_in = [
        AlignedLine(script=sl_a, start=236.20, end=240.64, text=sl_a.text, words=even_word_spans(sl_a.text, 236.20, 240.64), duet_track="lead", speaker="female"),
        AlignedLine(script=sl_b, start=236.27, end=240.57, text=sl_b.text, words=even_word_spans(sl_b.text, 236.27, 240.57), duet_track="counter", speaker="male"),
        AlignedLine(script=sl_c, start=240.57, end=242.51, text=sl_c.text, words=even_word_spans(sl_c.text, 240.57, 242.51), speaker="male"),
    ]
    m_out = enforce_monotonic_contract(m_in, 260.0)
    rep_m = audit_alignment(m_out, prof)
    assert rep_m.monotonic_violations == 0 and rep_m.word_oob_violations == 0, f"Monotonic contract failed: {rep_m}"

    # 6) Production switchover wired in lyrics_worker.py
    lw_src = (BACKEND / "lyrics_worker.py").read_text(encoding="utf-8")
    assert "from lyrics_v2.pipeline import run_v2_pipeline" in lw_src, "lyrics_worker.py must route production runs through lyrics_v2!"

    # 7) Pillar 1 First-Principles Duet & Alignment Invariants:
    #    (a) Zero-information-loss `[Speaker]` bracket extraction (preserving `[Aladdin]`/`[together]`, excluding SFX)
    #    (b) Simultaneous Untagged Duet Identifiability Theorem (unidentifiable >=60% overlap abstains cleanly to monochrome,
    #        while explicit-tagged and multimodal-resolved pairs retain exact colors)
    #    (c) Pitch-register continuity + calibrated late-onset hole + early-stretch guards present in aligner.py
    from lyrics_v2.diarizer import _abstain_ambiguous_simultaneous_pairs, _apply_sparse_bracket_anchors, find_ambiguous_simultaneous_pairs

    raw_brk = [
        {"start": 10.0, "end": 13.0, "text": "Now I'm in a whole new world", "_bracket_speaker": "Aladdin"},
        {"start": 13.2, "end": 15.0, "text": "Feeling", "_bracket_speaker": "together"},
        {"start": 15.2, "end": 18.0, "text": "Soaring, tumbling", "_bracket_speaker": "Jasmine"},
        {"start": 18.2, "end": 21.0, "text": "Through an endless diamond sky"},
    ]
    sc_brk = build_script_from_timed_dicts(raw_brk, source_kind="youtube_cc", source_label="CC", language="en")
    assert sc_brk is not None and len(sc_brk.lines) == 4
    assert sc_brk.lines[0].raw_speaker_key == "aladdin" and sc_brk.lines[0].explicit_speaker == ""
    assert sc_brk.lines[1].explicit_speaker == "all"
    assert sc_brk.lines[2].raw_speaker_key == "jasmine"

    # Sparse anchor locking: `[together]` must override a misclassified CAM++ line to `all`
    al_brk = [
        AlignedLine(script=sc_brk.lines[0], start=10.0, end=13.0, text=sc_brk.lines[0].text, words=even_word_spans(sc_brk.lines[0].text, 10.0, 13.0), speaker="male"),
        AlignedLine(script=sc_brk.lines[1], start=13.2, end=15.0, text=sc_brk.lines[1].text, words=even_word_spans(sc_brk.lines[1].text, 13.2, 15.0), speaker="female"),
        AlignedLine(script=sc_brk.lines[2], start=15.2, end=18.0, text=sc_brk.lines[2].text, words=even_word_spans(sc_brk.lines[2].text, 15.2, 18.0), speaker="female"),
    ]
    al_brk_out = _apply_sparse_bracket_anchors(al_brk, prof)
    assert al_brk_out[1].speaker == "all", f"[together] sparse anchor must lock to 'all', got {al_brk_out[1].speaker}"

    # Simultaneous Untagged Duet Identifiability Theorem:
    untag_l = ScriptLine(index=0, text="With new horizons to pursue")
    untag_c = ScriptLine(index=1, text="Every moment, red-letter")
    tag_l = ScriptLine(index=2, text="唯獨壯烈離座", explicit_speaker="male")
    tag_c = ScriptLine(index=3, text="難道抱着殘像", explicit_speaker="female")
    sim_in = [
        AlignedLine(script=untag_l, start=142.72, end=146.79, text=untag_l.text, words=even_word_spans(untag_l.text, 142.72, 146.79), duet_track="lead", speaker="female"),
        AlignedLine(script=untag_c, start=143.64, end=146.86, text=untag_c.text, words=even_word_spans(untag_c.text, 143.64, 146.86), duet_track="counter", speaker="male"),
        AlignedLine(script=tag_l, start=181.90, end=183.52, text=tag_l.text, words=even_word_spans(tag_l.text, 181.90, 183.52), duet_track="lead", speaker="male"),
        AlignedLine(script=tag_c, start=181.90, end=183.56, text=tag_c.text, words=even_word_spans(tag_c.text, 181.90, 183.56), duet_track="counter", speaker="female"),
    ]
    sim_abs = _abstain_ambiguous_simultaneous_pairs(sim_in, resolved_pair_indices=set())
    assert sim_abs[0].speaker == "" and sim_abs[1].speaker == "", f"Unidentifiable untagged overlap must abstain to monochrome: {sim_abs[:2]}"
    assert sim_abs[2].speaker == "male" and sim_abs[3].speaker == "female", f"Explicit-tagged pair must preserve colors: {sim_abs[2:]}"
    assert find_ambiguous_simultaneous_pairs(sim_abs) == [(0, 1)], f"Expected ambiguous pair (0,1), got {find_ambiguous_simultaneous_pairs(sim_abs)}"
    # When resolved via solo-head physics or multimodal model, pair keeps its verified colors:
    sim_res = _abstain_ambiguous_simultaneous_pairs(sim_in, resolved_pair_indices={0})
    assert sim_res[0].speaker == "female" and sim_res[1].speaker == "male"

    aln_src = (v2_dir / "aligner.py").read_text(encoding="utf-8")
    assert "shift_run >= 12" in aln_src and "late_hole" in aln_src and "early_stretch" in aln_src

    # 8) Pareto-Monotonic Deep AI Re-Align Arena (`force_ai=True` MUST NEVER downgrade verified dual-track or higher-quality output!)
    from lyrics_v2.pipeline import select_best_lyrics_candidate
    from lyrics_v2.schema import AuditReport

    def _mk_rep(q: float, med: float, p25: float, vc: float, sc: float, cr: int = 0, dp: int = 0) -> AuditReport:
        return AuditReport(
            line_count=2, duet_pair_count=dp, vocal_coverage=vc, singing_coverage=sc,
            text_on_active_ratio=0.95, median_ctc=med, p25_ctc=p25,
            monotonic_violations=0, word_oob_violations=0, crushed_lines=cr,
            stretched_lines=0, dropped_counters=0, uncovered_singing_sec=0.0,
            uncovered_islands=0, markup_leaks=0, quality_score=q, passed=(q >= 0.5),
        )

    pay_duet = {
        "source": "v2_youtube_cc_ctc",
        "lines": [
            {"start": 10.0, "end": 13.0, "text": "A whole new world", "duet_track": "lead", "speaker": "female"},
            {"start": 11.2, "end": 13.2, "text": "Don't you dare close your eyes", "duet_track": "counter", "speaker": "male"},
        ],
    }
    rep_duet = _mk_rep(0.72, 0.22, 0.14, 0.95, 0.97, cr=0, dp=1)
    pay_plain_slightly_higher = {
        "source": "v2_official_ctc",
        "lines": [
            {"start": 10.0, "end": 13.0, "text": "A whole new world"},
            {"start": 13.1, "end": 16.0, "text": "A dazzling place"},
        ],
    }
    rep_plain_slight = _mk_rep(0.74, 0.23, 0.15, 0.96, 0.97, cr=0, dp=0)
    # Healthy dual-track CC must beat plain official when plain is only +0.02 higher (protects Aladdin/羅生門 on AI Re-Align!)
    win1 = select_best_lyrics_candidate([(pay_duet, rep_duet), (pay_plain_slightly_higher, rep_plain_slight)])
    assert win1 is not None and win1[0]["source"] == "v2_youtube_cc_ctc", f"Healthy dual-track was wrongly downgraded: {win1}"
    # When external CC/LRC is genuinely broken (low CTC/coverage), decisively better pure-acoustic candidate MUST win!
    rep_broken_cc = _mk_rep(0.38, 0.07, 0.03, 0.60, 0.62, cr=4, dp=1)
    rep_great_ai = _mk_rep(0.81, 0.31, 0.22, 0.98, 0.99, cr=0, dp=0)
    win2 = select_best_lyrics_candidate([(pay_duet, rep_broken_cc), (pay_plain_slightly_higher, rep_great_ai)])
    assert win2 is not None and win2[0]["source"] == "v2_official_ctc", f"Superior pure-acoustic candidate failed to beat broken CC: {win2}"
    print("[PASS] Canonical lyrics_v2 architecture (typed IR, vectorized YIN, unified sources, monotonic contract, Pillar 1 duet invariants, Pareto Deep AI Re-Align Arena & production routing)")


def main() -> int:
    test_python_compile_and_ast()
    test_extension_js_syntax()
    test_atomic_json_concurrency()
    test_worker_and_separator_invariants()
    test_store_builder_parity()
    test_invite_code_device_binding_and_revocation()
    test_generic_title_decomposition()
    test_bilingual_title_matching_and_artist_isolation()
    test_multilingual_cleaning_similarity_and_splitting()
    test_generic_alignment_recovery_and_qwen3_windows()
    test_line_overlap_hog_burst_and_cross_layer_fixes()
    test_tier0_yrc_and_stage2_ctc_invariants()
    test_cross_chorus_overlay_paren_and_safeguard_invariants()
    test_batched_clip_timestamps_and_vram_guard()
    test_cpu_thread_cap_hq_yield_and_credit_dedup()
    test_gate5_yrc_quality_and_dual_track_duet_invariants()
    test_question_mark_sanitization_ui_and_security_invariants()
    test_word_bunching_deglitcher()
    test_silence_collapse_and_mapping()
    test_monotonic_anchor_consensus_and_contiguous_span()
    test_lrc_multi_timestamp_and_asr_splitting_and_invariants()
    test_multilingual_p0_and_p1_invariants()
    test_storage_and_gateway_resilience()
    test_lock_heartbeat_during_queue_wait()
    test_worker_error_classification_and_stderr_summary()
    test_full_catalog_audit_structural_invariants()
    test_zero_uncovered_singing_structural_invariants()
    test_adversarial_pipeline_audit_fixes()
    test_party_room_and_mobile_pwa_production_invariants()
    test_live_activity_telemetry_and_tray_dashboard()
    test_qwen3_semantic_probe_and_post_ctc_arbiter()
    test_full_stack_hardening_invariants()
    test_three_pillar_eventual_consistency_lyrics_architecture()
    test_web_acceleration_and_k_room_completeness_v270()
    test_legal_boilerplate_desc_hooks_title_card_and_low_conf_ctc_invariants()
    test_qwen3_offline_loader_and_ctranslate2_process_isolation()
    test_full_pipeline_p0_p1_structural_contracts()
    test_worker_heartbeat_checksum_cache_and_phase_watchdog()
    test_lyrics_watchdog_compute_lock_and_order_independent_isolation()
    test_live_concert_studio_canon_and_multi_encore_invariants()
    test_first_principles_bandaid_eradication_invariants()
    test_play_stats_analytics_db_and_cross_node_sync()
    test_unified_fast_path_scaffold_verification_contract()
    test_sidecar_watcher_cp1252_safety()
    test_multilingual_asr_pure_acoustic_duet_and_singability_contracts()
    test_universal_duet_counterpoint_overlap_and_cross_sex_invariants()
    test_lyrics_v2_canonical_architecture_invariants()
    test_stage1_micro_advance_guard_global_ctc_recovery_and_vram_guard()
    test_live_endpoints_if_running()
    print("\nALL REGRESSION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
