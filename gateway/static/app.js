(() => {
  "use strict";

  const VIDEO_ID_RE = /^[A-Za-z0-9_-]{11}$/;
  const ROOM_PATH_RE = /^\/r\/([0-9]{4,6})(?:\/.*)?$/;
  const ROOM_CODE_RE = /^[0-9]{4,6}$/;
  const $ = (id) => document.getElementById(id);

  // Works identically on BOTH HTMLElement AND SVGElement (SVGElement has no .hidden setter!)
  function setHidden(node, hide) {
    if (!node) return;
    if (hide) node.setAttribute("hidden", "");
    else node.removeAttribute("hidden");
  }

  function el(tag, attrs = {}, children = []) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "className") n.className = v;
      else if (k === "textContent") n.textContent = v;
      else if (k.startsWith("on") && typeof v === "function") n.addEventListener(k.slice(2).toLowerCase(), v);
      else if (v !== undefined && v !== null) n.setAttribute(k, String(v));
    }
    for (const c of children) {
      if (typeof c === "string") n.appendChild(document.createTextNode(c));
      else if (c) n.appendChild(c);
    }
    return n;
  }

  function svgEl(paths, size = 14, cls = "") {
    const ns = "http://www.w3.org/2000/svg";
    const s = document.createElementNS(ns, "svg");
    s.setAttribute("viewBox", "0 0 24 24");
    s.setAttribute("width", String(size));
    s.setAttribute("height", String(size));
    s.setAttribute("fill", "none");
    s.setAttribute("stroke", "currentColor");
    s.setAttribute("stroke-width", "2");
    s.setAttribute("stroke-linecap", "round");
    s.setAttribute("stroke-linejoin", "round");
    if (cls) s.setAttribute("class", cls);
    for (const d of paths) {
      const p = document.createElementNS(ns, "path");
      p.setAttribute("d", d);
      s.appendChild(p);
    }
    return s;
  }

  function fmtTime(sec) {
    const t = Math.max(0, Math.floor(Number(sec) || 0));
    const m = Math.floor(t / 60);
    const s = t % 60;
    return `${m}:${s < 10 ? "0" : ""}${s}`;
  }

  function fmtRoomCode(code) {
    const s = String(code || "").replace(/\s+/g, "");
    return s.length === 6 ? `${s.slice(0, 3)} ${s.slice(3)}` : s;
  }

  const TV_TITLE_BRACKET_RE = /\s*[\(\[（【]\s*(?:official(?:\s+(?:music|lyric|hd|4k|full))?\s*(?:video|mv|audio)|music\s*video|lyric\s*video|full\s*mv|mv|4k|8k|hd|hq|1080p|官方(?:完整|高畫質)?版?|完整版|高音質|動態歌詞版?|歌詞版|純享版?|字幕版?|中文字幕|中英字幕|繁體字幕|cc歌詞字幕)\s*[\)\]）】]/gi;
  function cleanTvTitle(raw) {
    const orig = String(raw || "").trim();
    if (!orig) return "";
    let s = orig;
    const pipeIdx = s.search(/\s*[|｜]\s*/);
    if (pipeIdx >= 3) s = s.slice(0, pipeIdx);
    s = s.replace(TV_TITLE_BRACKET_RE, " ").replace(/\s{2,}/g, " ").replace(/[\s\-–—]+$/, "").trim();
    return s.length >= 2 ? s : orig;
  }

  let toastTimer = null;
  function showToast(msg, isErr = false) {
    const t = $("toast");
    if (!t || !msg) return;
    t.textContent = msg;
    t.classList.toggle("err", !!isErr);
    t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove("show"), 2600);
  }

  // -------------------- Auth & Session Context --------------------
  const auth = {
    required: false,
    authenticated: true,
    token: localStorage.getItem("ktv_access_token") || "",
    deviceId: (() => {
      let d = localStorage.getItem("ktv_device_id");
      if (!d) {
        const b = new Uint8Array(10);
        crypto.getRandomValues(b);
        d = "pwa_" + Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
        localStorage.setItem("ktv_device_id", d);
      }
      return d;
    })(),
  };

  const routeMatch = ROOM_PATH_RE.exec(location.pathname);
  const urlParams = new URLSearchParams(location.search);
  const initRoomCode = routeMatch ? routeMatch[1] : "";
  let initRoomKey = urlParams.get("k") || "";
  if (initRoomCode) {
    const skey = `ktv_room_key_${initRoomCode}`;
    if (initRoomKey) {
      try {
        sessionStorage.setItem(skey, initRoomKey);
        if (window.history && history.replaceState) history.replaceState(null, "", location.pathname);
      } catch (_e) {}
    } else {
      try { initRoomKey = sessionStorage.getItem(skey) || ""; } catch (_e) {}
    }
  }

  const appState = {
    role: initRoomCode ? "guest" : (location.pathname === "/tv" ? "host" : "solo"), // "solo" | "host" | "guest"
    tvFullscreen: location.pathname === "/tv",
    activeTab: "search", // "search" | "stage" | "queue"
    roomCode: initRoomCode,
    roomKey: initRoomKey,
    hostSecret: "",
    roomUrl: "",
    nickname: localStorage.getItem("ktv_nickname") || "朋友",
    filterCachedOnly: false,
    catalogTotal: 0,
    searchTimer: null,
    searchSeq: 0,
  };

  function apiHeaders(extra = {}) {
    const h = { ...extra };
    if (auth.token) h["X-Karaoke-Token"] = auth.token;
    if (appState.role === "guest" && appState.roomCode && appState.roomKey) {
      h["X-Room-Code"] = appState.roomCode;
      h["X-Room-Key"] = appState.roomKey;
    }
    return h;
  }

  async function apiJson(path, opts = {}) {
    const headers = apiHeaders(opts.headers || {});
    if (opts.body && typeof opts.body === "object" && !(opts.body instanceof FormData)) {
      headers["Content-Type"] = "application/json";
      opts = { ...opts, body: JSON.stringify(opts.body) };
    }
    let res;
    try {
      res = await fetch(path, { ...opts, headers });
    } catch (_err) {
      return { ok: false, status: 0, data: { detail: "網絡連線異常，請重試" } };
    }
    const data = await res.json().catch(() => ({}));
    if (res.status === 401 && data && data.auth_required && appState.role !== "guest") {
      auth.required = true;
      auth.authenticated = false;
      auth.token = "";
      localStorage.removeItem("ktv_access_token");
      showAuthGate(data.detail || "請輸入邀請碼");
    }
    return { ok: res.ok, status: res.status, data };
  }

  function showAuthGate(errText = "") {
    $("auth-gate").hidden = false;
    $("app-shell").hidden = true;
    $("auth-error").textContent = errText;
  }

  async function submitInviteCode() {
    const code = ($("auth-code-input").value || "").trim();
    if (!code) {
      $("auth-error").textContent = "請輸入邀請碼";
      return;
    }
    $("auth-submit-btn").disabled = true;
    $("auth-error").textContent = "";
    try {
      const r = await apiJson("/api/auth/activate", {
        method: "POST",
        body: { code, device_id: auth.deviceId },
      });
      if (r.ok && r.data && r.data.token) {
        auth.token = r.data.token;
        auth.authenticated = true;
        localStorage.setItem("ktv_access_token", auth.token);
        $("auth-gate").hidden = true;
        $("app-shell").hidden = false;
        await bootApp();
      } else {
        $("auth-error").textContent = (r.data && r.data.detail) || "邀請碼無效";
      }
    } finally {
      $("auth-submit-btn").disabled = false;
    }
  }

  // ==================== STEM CACHE API + CLIENT LYRICS/SEARCH CACHES ====================
  const STEM_CACHE_NAME = "ktv-pwa-stems-v1";
  const STEM_CACHE_MAX = 24;
  const stemPrefetchInflight = new Set();
  const lyricsMemCache = new Map();
  const searchQueryCache = new Map();

  async function readStemCache(path) {
    if (typeof caches === "undefined" || !caches || typeof caches.open !== "function") return null;
    try {
      const cache = await caches.open(STEM_CACHE_NAME);
      const hit = await cache.match(path);
      if (!hit || !hit.ok) return null;
      const buf = await hit.arrayBuffer();
      return buf && buf.byteLength > 16384 ? buf : null;
    } catch (_e) {
      return null;
    }
  }

  async function writeStemCache(path, rawBuf) {
    if (typeof caches === "undefined" || !caches || typeof caches.open !== "function") return;
    if (!rawBuf || rawBuf.byteLength <= 16384) return;
    try {
      const cache = await caches.open(STEM_CACHE_NAME);
      await cache.put(path, new Response(rawBuf.slice(0), { headers: { "Content-Type": "audio/mpeg" } }));
      const keys = await cache.keys();
      if (keys.length > STEM_CACHE_MAX) {
        const excess = keys.length - STEM_CACHE_MAX;
        for (let i = 0; i < excess; i++) {
          await cache.delete(keys[i]);
        }
      }
    } catch (_e) {}
  }

  function putLyricsCache(videoId, lines) {
    if (!videoId || !Array.isArray(lines) || lines.length === 0) return;
    lyricsMemCache.delete(videoId);
    lyricsMemCache.set(videoId, lines);
    while (lyricsMemCache.size > 40) {
      lyricsMemCache.delete(lyricsMemCache.keys().next().value);
    }
  }

  function extractClientVideoId(raw) {
    const s = String(raw || "").trim();
    if (!s || s.length > 300) return "";
    if (VIDEO_ID_RE.test(s)) return s;
    try {
      const u = new URL(s.includes("://") ? s : `https://${s}`);
      const h = u.hostname.toLowerCase().replace(/^www\./, "");
      if (h === "youtu.be") {
        const seg = u.pathname.replace(/^\/+/, "").split("/")[0] || "";
        return VIDEO_ID_RE.test(seg) ? seg : "";
      }
      if (h === "youtube.com" || h.endsWith(".youtube.com")) {
        const v = u.searchParams.get("v") || "";
        if (VIDEO_ID_RE.test(v)) return v;
        const parts = u.pathname.split("/").filter(Boolean);
        if (parts.length >= 2 && ["shorts", "embed", "live", "v"].includes(parts[0])) {
          return VIDEO_ID_RE.test(parts[1]) ? parts[1] : "";
        }
      }
    } catch (_e) {}
    return "";
  }

  // ==================== WEB AUDIO ENGINE (SOLO + HOST) ====================
  class KaraokeAudioEngine {
    constructor() {
      this.ctx = null;
      this.instGain = null;
      this.vocGain = null;
      this.masterGain = null;
      this.pitchNode = null;
      this.workletLoaded = false;
      this.instSrc = null;
      this.vocSrc = null;
      this.instBuf = null;
      this.vocBuf = null;
      this.vocLoading = false;
      this.loadedVid = "";
      this.loadedVer = "";
      this.vocalVolume = 0.0;
      this.masterVolume = 1.0;
      this.muted = false;
      this.semitones = 0;
      this.playing = false;
      this.startCtxTime = 0;
      this.offsetSec = 0;
      this.duration = 0;
      this.onEnded = null;
      this._bufCache = new Map();
      this._loadGen = 0;
      this._wakeLock = null;
    }

    async syncWakeLock(active) {
      if (!navigator.wakeLock || typeof navigator.wakeLock.request !== "function") return;
      try {
        if (active && !document.hidden) {
          if (!this._wakeLock || this._wakeLock.released) {
            this._wakeLock = await navigator.wakeLock.request("screen");
          }
        } else if (this._wakeLock && !this._wakeLock.released) {
          await this._wakeLock.release();
          this._wakeLock = null;
        }
      } catch (_e) {}
    }

    resetPitchBuffer() {
      if (this.pitchNode && this.workletLoaded) {
        try {
          this.pitchNode.port.postMessage({ type: "reset", semitones: this.semitones });
        } catch (_e) {}
      }
    }

    async ensureContext() {
      let pendingResume = null;
      if (!this.ctx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        this.ctx = new AC();
        // CRITICAL iOS Safari / Android Chrome invariant: call resume() SYNCHRONOUSLY inside
        // the user gesture BEFORE awaiting audioWorklet.addModule() network I/O!
        if (this.ctx.state !== "running") {
          pendingResume = this.ctx.resume().catch(() => {});
        }
        this.ctx.addEventListener("statechange", () => {
          if (this.ctx && (this.ctx.state === "suspended" || this.ctx.state === "interrupted") && this.playing) {
            // Preserve true playback position when iOS interrupts audio (phone call / lock screen)
            this.offsetSec = this.getCurrentTime();
          }
        });
        this.instGain = this.ctx.createGain();
        this.vocGain = this.ctx.createGain();
        this.masterGain = this.ctx.createGain();
        this.instGain.gain.value = 1.0;
        this.vocGain.gain.value = this.vocalVolume;
        this.masterGain.gain.value = this.muted ? 0.0 : (this.masterVolume <= 0.001 ? 0.0 : Math.pow(this.masterVolume, 1.85));

        if (this.ctx.audioWorklet) {
          try {
            await this.ctx.audioWorklet.addModule("/static/pitch-worklet.js?v=2.7.1");
            this.pitchNode = new AudioWorkletNode(this.ctx, "karaoke-pitch-processor", {
              numberOfInputs: 1,
              numberOfOutputs: 1,
              outputChannelCount: [2],
            });
            this.workletLoaded = true;
            this.instGain.connect(this.pitchNode);
            this.vocGain.connect(this.pitchNode);
            this.pitchNode.connect(this.masterGain);
          } catch (_e) {
            this.instGain.connect(this.masterGain);
            this.vocGain.connect(this.masterGain);
          }
        } else {
          this.instGain.connect(this.masterGain);
          this.vocGain.connect(this.masterGain);
        }
        this.masterGain.connect(this.ctx.destination);
      }
      if (pendingResume) await pendingResume;
      if (this.ctx.state === "suspended" || this.ctx.state === "interrupted") {
        await this.ctx.resume().catch(() => {});
      }
      return this.ctx.state === "running";
    }

    async fetchDecode(path) {
      if (this._bufCache.has(path)) {
        const v = this._bufCache.get(path);
        this._bufCache.delete(path);
        this._bufCache.set(path, v);
        return v;
      }
      let raw = await readStemCache(path);
      if (!raw) {
        const res = await fetch(path, { headers: apiHeaders() });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        raw = await res.arrayBuffer();
        writeStemCache(path, raw);
      }
      const decoded = await this.ctx.decodeAudioData(raw.slice(0));
      this._bufCache.set(path, decoded);
      // Bound uncompressed Float32 PCM cache (2 buffers on touch/iOS to prevent Safari Jetsam tab kills)
      const maxBufs = (navigator.maxTouchPoints > 0) ? 2 : 3;
      while (this._bufCache.size > maxBufs) {
        this._bufCache.delete(this._bufCache.keys().next().value);
      }
      return decoded;
    }

    stopSources() {
      for (const s of [this.instSrc, this.vocSrc]) {
        if (s) {
          try { s.onended = null; s.stop(); s.disconnect(); } catch (_e) {}
        }
      }
      this.instSrc = null;
      this.vocSrc = null;
      this.playing = false;
      this.resetPitchBuffer();
      this.syncWakeLock(false);
    }

    getCurrentTime() {
      if (!this.instBuf) return 0;
      if (!this.playing || !this.ctx) return this.offsetSec;
      return Math.max(0, Math.min(this.duration, this.offsetSec + (this.ctx.currentTime - this.startCtxTime)));
    }

    async loadAndPlay(videoId, audioVer = "") {
      const myGen = ++this._loadGen;
      const running = await this.ensureContext();
      if (myGen !== this._loadGen) return false;
      this.stopSources();
      const qv = audioVer ? `?v=${encodeURIComponent(audioVer)}` : "";
      const instPath = `/api/audio/${videoId}/pure/instrumental${qv}`;
      this.loadedVid = videoId;
      this.loadedVer = audioVer;
      this.vocBuf = null;
      const instBuf = await this.fetchDecode(instPath);
      if (myGen !== this._loadGen) return false;
      this.instBuf = instBuf;
      this.duration = this.instBuf.duration || 0;
      this.offsetSec = 0;
      if (this.vocalVolume > 0.001) await this.ensureVocalsLoaded(myGen);
      if (myGen !== this._loadGen) return false;
      const started = running ? this.startAt(0) : false;
      if (!this.vocBuf) this.ensureVocalsLoaded(myGen);
      return started;
    }

    async ensureVocalsLoaded(expectedGen = this._loadGen) {
      if (this.vocBuf || this.vocLoading || !this.loadedVid) return;
      this.vocLoading = true;
      const vid = this.loadedVid;
      const qv = this.loadedVer ? `?v=${encodeURIComponent(this.loadedVer)}` : "";
      try {
        const buf = await this.fetchDecode(`/api/audio/${vid}/pure/vocals${qv}`);
        if (this.loadedVid !== vid || expectedGen !== this._loadGen) return;
        this.vocBuf = buf;
        if (this.playing && !this.vocSrc && this.ctx && this.ctx.state === "running") {
          const vs = this.ctx.createBufferSource();
          vs.buffer = this.vocBuf;
          vs.connect(this.vocGain);
          const maxVocOff = Math.max(0, this.vocBuf.duration - 0.05);
          if (this.ctx.currentTime < this.startCtxTime) {
            // Sample-accurate 0.000ms phase lock when vocals finish within the 30ms start lookahead window!
            vs.start(this.startCtxTime, Math.min(Math.max(0, this.offsetSec), maxVocOff));
            this.vocSrc = vs;
          } else {
            const targetWhen = this.ctx.currentTime + 0.025;
            const exactPos = this.offsetSec + (targetWhen - this.startCtxTime);
            if (exactPos < maxVocOff) {
              vs.start(targetWhen, Math.max(0, exactPos));
              this.vocSrc = vs;
            }
          }
        }
      } catch (_e) {
      } finally {
        this.vocLoading = false;
      }
    }

    startAt(sec) {
      if (!this.instBuf || !this.ctx || this.ctx.state !== "running") return false;
      this.stopSources();
      const pos = Math.max(0, Math.min(sec, Math.max(0, this.duration - 0.05)));
      const when = this.ctx.currentTime + 0.03;
      const isrc = this.ctx.createBufferSource();
      isrc.buffer = this.instBuf;
      isrc.connect(this.instGain);
      isrc.onended = () => {
        if (this.instSrc === isrc && this.playing) {
          this.playing = false;
          this.offsetSec = this.duration;
          if (typeof this.onEnded === "function") this.onEnded();
        }
      };
      isrc.start(when, pos);
      this.instSrc = isrc;

      if (this.vocBuf) {
        const vsrc = this.ctx.createBufferSource();
        vsrc.buffer = this.vocBuf;
        vsrc.connect(this.vocGain);
        vsrc.start(when, Math.min(pos, Math.max(0, this.vocBuf.duration - 0.05)));
        this.vocSrc = vsrc;
      }
      this.offsetSec = pos;
      this.startCtxTime = when;
      this.playing = true;
      this.applyPitch();
      this.applyGains();
      this.syncWakeLock(true);
      return true;
    }

    pause() {
      if (!this.playing) return;
      this.offsetSec = this.getCurrentTime();
      this.stopSources();
    }

    async resume() {
      if (!this.instBuf || this.playing) return !!this.playing;
      const running = await this.ensureContext();
      if (!running) return false;
      return this.startAt(this.offsetSec >= this.duration - 0.2 ? 0 : this.offsetSec);
    }

    setVocalVolume(v) {
      this.vocalVolume = Math.max(0, Math.min(1, Number(v) || 0));
      if (this.vocalVolume > 0.001 && !this.vocBuf) this.ensureVocalsLoaded();
      this.applyGains();
    }

    setMasterVolume(v) {
      this.masterVolume = Math.max(0, Math.min(1, Number(v) || 0));
      if (this.masterVolume > 0) this.muted = false;
      this.applyGains();
    }

    toggleMute() {
      this.muted = !this.muted;
      this.applyGains();
    }

    applyGains() {
      if (!this.ctx) return;
      const now = this.ctx.currentTime;
      const effMaster = this.muted ? 0.0 : (this.masterVolume <= 0.001 ? 0.0 : Math.pow(this.masterVolume, 1.85));
      if (this.vocGain) this.vocGain.gain.setTargetAtTime(this.vocalVolume, now, 0.02);
      if (this.masterGain) this.masterGain.gain.setTargetAtTime(effMaster, now, 0.02);
    }

    setSemitones(s) {
      this.semitones = Math.max(-6, Math.min(6, Math.round(Number(s) || 0)));
      this.applyPitch();
    }

    applyPitch() {
      if (this.pitchNode && this.workletLoaded && this.ctx) {
        const p = this.pitchNode.parameters.get("semitones");
        if (p) p.setTargetAtTime(this.semitones, this.ctx.currentTime, 0.02);
      }
    }
  }

  const engine = new KaraokeAudioEngine();

  // ==================== STAGE & QUEUE STATE ====================
  const stage = {
    current: null,
    queue: [], // used in solo mode (in host/guest mode roomState.snapshot.queue is source of truth)
    lyrics: [],
    lyricsVisible: true,
    lyricsOffset: 0.0,
    mvOn: false,
    mvUserOverride: false,
    mvIframe: null,
    mvVid: "",
    mvId: 0,
    mvReady: false,
    mvState: -1,
    mvTime: 0,
    mvReportAt: 0,
    mvLastSeekAt: 0,
    mvSeekTarget: -1,
    mvSeekLead: 0.18,
    mvHandshakeTimer: null,
    mvFallbackTimers: [],
    lastMvSyncAt: 0,
    tvHudTimer: null,
    tvIdleTimer: null,
    renderedTopIdx: -1,
    renderedBotIdx: -1,
    wfNodes: [],
    wfActiveIdx: -1,
    wfCounterIdx: -1,
    wfNextIdx: -1,
    wfFocusIdx: -1,
    wfManualUntil: 0,
    scrubberDragging: false,
    sepPollTimer: null,
    lyricsPollTimer: null,
    danmakuLane: 0,
    loadingText: "",
    lyricsStatusText: "",
    autoplayBlocked: false,
    _startGen: 0,
    catalogItems: [],
    lastSearchItems: [],
    searchLoadingMore: false,
    rmVocalDragging: false,
    rmMasterDragging: false,
    rmScrubDragging: false,
    rmVocalLockUntil: 0,
    rmMasterLockUntil: 0,
    rmFollowOpen: true,
    rmDanmakuOpen: false,
    rmLyricsVid: "",
    rmLyricsLines: [],
    rmLyricsFetchingVid: "",
    rmLyricsPollTimer: null,
    rmWfNodes: [],
    rmWfActiveIdx: -1,
    rmWfCounterIdx: -1,
    rmWfNextIdx: -1,
    rmWfManualUntil: 0,
  };

  function paintSliderFill(inp) {
    if (!inp) return;
    const min = Number(inp.min || 0);
    const max = Number(inp.max || 100);
    const val = Number(inp.value || 0);
    const pct = max > min ? Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100)) : 0;
    inp.style.setProperty("--pct", `${pct.toFixed(1)}%`);
  }

  function showTvHud(text) {
    const hud = $("tv-hud-pill");
    if (!hud || !appState.tvFullscreen || !text) return;
    hud.textContent = text;
    hud.hidden = false;
    clearTimeout(stage.tvHudTimer);
    stage.tvHudTimer = setTimeout(() => { hud.hidden = true; }, 1900);
  }

  function bumpTvHudActivity() {
    if (!appState.tvFullscreen) return;
    document.body.classList.remove("tv-hud-idle");
    clearTimeout(stage.tvIdleTimer);
    if (stage.current) {
      stage.tvIdleTimer = setTimeout(() => {
        if (appState.tvFullscreen && stage.current) {
          document.body.classList.add("tv-hud-idle");
        }
      }, 4500);
    }
  }

  function setAutoplayBlocked(blocked) {
    stage.autoplayBlocked = !!blocked;
    const btn = $("btn-unlock-audio");
    if (!btn) return;
    btn.hidden = !stage.autoplayBlocked;
    if (stage.autoplayBlocked) {
      requestAnimationFrame(() => {
        try { btn.focus(); } catch (_e) {}
      });
    }
  }

  // ==================== ROOM WEBSOCKET CLIENT (BOTH HOST & GUEST) ====================
  const room = {
    ws: null,
    connected: false,
    reconnectTimer: null,
    reconnectDelay: 1000,
    pingTimer: null,
    syncTimer: null,
    snapshot: null,
    lastSyncAt: 0,
    outbox: [],
  };

  function sendWs(payload) {
    if (room.ws && room.ws.readyState === WebSocket.OPEN) {
      try {
        room.ws.send(JSON.stringify(payload));
        return true;
      } catch (_e) {
        return false;
      }
    }
    // Never silently drop commands while WS is handshaking or reconnecting in an active room!
    if (appState.role !== "solo" && appState.roomCode) {
      if (payload && payload.type !== "host_sync" && payload.type !== "ping") {
        if (room.outbox.length < 16) room.outbox.push(payload);
      }
      if (!room.ws || room.ws.readyState === WebSocket.CLOSED) {
        connectRoomWs();
      }
      return true;
    }
    return false;
  }

  function flushWsOutbox() {
    if (!room.ws || room.ws.readyState !== WebSocket.OPEN || room.outbox.length === 0) return;
    const queued = room.outbox.splice(0, room.outbox.length);
    for (const msg of queued) {
      try { room.ws.send(JSON.stringify(msg)); } catch (_e) {}
    }
  }

  function disconnectRoomWs() {
    clearTimeout(room.reconnectTimer);
    clearInterval(room.pingTimer);
    clearInterval(room.syncTimer);
    room.reconnectTimer = null;
    room.pingTimer = null;
    room.syncTimer = null;
    room.connected = false;
    if (room.ws) {
      try { room.ws.onclose = null; room.ws.onmessage = null; room.ws.close(); } catch (_e) {}
      room.ws = null;
    }
  }

  function connectRoomWs() {
    if (appState.role === "solo" || !appState.roomCode) return;
    const key = appState.role === "host" ? appState.hostSecret : appState.roomKey;
    if (!key) return;
    disconnectRoomWs();

    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws/room/${appState.roomCode}`);
    room.ws = ws;

    ws.onopen = () => {
      if (room.ws !== ws) return;
      room.connected = true;
      room.reconnectDelay = 1000;
      const role = appState.role === "host" ? "host" : "guest";
      const name = role === "host" ? "電視主機" : appState.nickname;
      try {
        ws.send(JSON.stringify({ type: "auth", role, key, name }));
        flushWsOutbox();
      } catch (_e) {}
      room.pingTimer = setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) {
          try { ws.send('{"type":"ping"}'); } catch (_e) {}
        }
      }, 25000);
      if (role === "host") {
        sendHostSync();
        room.syncTimer = setInterval(() => {
          if (ws.readyState === WebSocket.OPEN) sendHostSync();
        }, 2500);
      }
      updateChrome();
    };

    ws.onmessage = (ev) => {
      if (room.ws !== ws) return;
      let msg;
      try { msg = JSON.parse(ev.data); } catch (_e) { return; }
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "state" && msg.state) {
        room.snapshot = msg.state;
        room.lastSyncAt = performance.now();
        onRoomStateUpdated();
        if (msg.toast) showToast(msg.toast);
      } else if (msg.type === "cmd" && appState.role === "host") {
        handleHostCmd(msg);
      } else if (msg.type === "danmaku" && appState.role === "host") {
        spawnDanmaku(msg.text, msg.by, msg.color);
      } else if (msg.type === "toast" && msg.message) {
        showToast(msg.message, true);
      } else if (msg.type === "room_closed") {
        showToast("K 房已關閉");
        leaveOrCloseRoom(false);
      }
    };

    ws.onclose = (ev) => {
      if (room.ws !== ws) return;
      room.ws = null;
      room.connected = false;
      clearInterval(room.pingTimer);
      clearInterval(room.syncTimer);
      if (ev && (ev.code === 4404 || ev.code === 4403 || ev.code === 4401)) {
        showToast(ev.code === 4404 ? "K 房已結束" : "房號驗證失效", true);
        leaveOrCloseRoom(false);
        return;
      }
      if (appState.role !== "solo") {
        room.reconnectTimer = setTimeout(() => {
          room.reconnectDelay = Math.min(8000, room.reconnectDelay * 1.6);
          connectRoomWs();
        }, room.reconnectDelay);
      }
      updateChrome();
    };
  }

  function sendHostSync() {
    if (appState.role !== "host" || !room.connected) return;
    sendWs({
      type: "host_sync",
      video_id: stage.current ? stage.current.video_id : "",
      title: stage.current ? stage.current.title : "",
      artist: stage.current ? (stage.current.artist || "") : "",
      current_time: engine.getCurrentTime(),
      duration: engine.duration || 0,
      paused: !engine.playing,
      vocal_volume: Math.round(engine.vocalVolume * 100),
      master_volume: Math.round(engine.masterVolume * 100),
      muted: !!engine.muted,
      semitones: engine.semitones,
      lyrics_enabled: stage.lyricsVisible,
      lyrics_offset: stage.lyricsOffset,
      mv_enabled: !!stage.mvOn,
      loading_text: stage.loadingText || "",
      autoplay_blocked: !!stage.autoplayBlocked,
    });
  }

  function handleHostCmd(msg) {
    const a = String(msg.action || "");
    if (a === "set_vocal_volume") {
      const vv = Math.max(0, Math.min(100, Math.round(Number(msg.value) || 0)));
      setVocalPct(vv);
      showTvHud(vv === 0 ? "純伴奏" : (vv >= 95 ? "開原唱" : `導唱 ${vv}%`));
      sendHostSync();
    } else if (a === "set_master_volume") {
      const val = Math.max(0, Math.min(100, Math.round(Number(msg.value) || 0)));
      engine.masterVolume = val / 100;
      engine.muted = ("muted" in msg) ? !!msg.muted : (val <= 0);
      engine.applyGains();
      updateVolumeUI();
      showTvHud((engine.muted || val <= 0) ? "電視靜音" : `音量 ${val}%`);
      sendHostSync();
    } else if (a === "set_semitones") {
      const sv = Math.max(-6, Math.min(6, Math.round(Number(msg.value) || 0)));
      engine.setSemitones(sv);
      updateStageControls();
      showTvHud(sv === 0 ? "原調" : (sv > 0 ? `升調 +${sv}` : `降調 ${sv}`));
      sendHostSync();
    } else if (a === "set_paused") {
      if (msg.paused) {
        engine.pause();
        syncMv("pauseVideo");
        showTvHud("已暫停");
        updatePlayButtons();
        sendHostSync();
      } else {
        engine.resume().then(() => {
          setAutoplayBlocked(!engine.playing && !!engine.instBuf);
          if (engine.playing) {
            syncMv("seekTo", [engine.getCurrentTime() + stage.mvSeekLead, true]);
            syncMv("playVideo");
            showTvHud("繼續播放");
          }
          updatePlayButtons();
          sendHostSync();
        });
      }
    } else if (a === "replay") {
      if (engine.instBuf) {
        engine.ensureContext().then((running) => {
          if (running) {
            stage.wfManualUntil = 0;
            stage.wfActiveIdx = -2;
            engine.startAt(0);
            setAutoplayBlocked(false);
            stage.mvLastSeekAt = performance.now();
            stage.mvSeekTarget = 0;
            syncMv("seekTo", [0, true]);
            syncMv("playVideo");
            showTvHud("重新播放");
          } else {
            setAutoplayBlocked(true);
          }
          updatePlayButtons();
          sendHostSync();
        });
      } else {
        sendHostSync();
      }
    } else if (a === "seek") {
      const t = Math.max(0, Math.min(engine.duration || 86400, Number(msg.value) || 0));
      if (engine.instBuf) {
        stage.wfManualUntil = 0;
        stage.wfActiveIdx = -2;
        if (engine.playing) engine.startAt(t);
        else engine.offsetSec = t;
        $("scrubber").value = String(t);
        paintSliderFill($("scrubber"));
        $("time-cur").textContent = fmtTime(t);
        stage.mvLastSeekAt = performance.now();
        stage.mvSeekTarget = t;
        syncMv("seekTo", [t + stage.mvSeekLead, true]);
      }
      sendHostSync();
    } else if (a === "set_mv_enabled") {
      stage.mvOn = !!msg.enabled;
      stage.mvUserOverride = true;
      mountMv(true);
      updateStageControls();
      showTvHud(stage.mvOn ? "MV 開" : "MV 關");
      sendHostSync();
    } else if (a === "set_lyrics_enabled") {
      stage.lyricsVisible = !!msg.enabled;
      updateStageControls();
      showTvHud(stage.lyricsVisible ? "歌詞 開" : "歌詞 關");
      sendHostSync();
    } else if (a === "set_lyrics_offset") {
      stage.lyricsOffset = Math.max(-5, Math.min(5, Math.round((Number(msg.value) || 0) * 10) / 10));
      updateStageControls();
      showTvHud(`歌詞微調 ${stage.lyricsOffset === 0 ? "0.0s" : (stage.lyricsOffset > 0 ? `+${stage.lyricsOffset.toFixed(1)}s` : `${stage.lyricsOffset.toFixed(1)}s`)}`);
      sendHostSync();
    } else if (a === "play_video" && msg.video_id) {
      startSong({
        video_id: String(msg.video_id),
        title: String(msg.title || msg.video_id),
        artist: String(msg.artist || ""),
        audio_ver: String(msg.audio_ver || ""),
        cached: !!msg.audio_ver,
      });
    }
  }

  function onRoomStateUpdated() {
    const st = room.snapshot;
    if (!st) return;
    if (appState.role === "host") {
      if (st.current && st.current.video_id && (!stage.current || stage.current.video_id !== st.current.video_id)) {
        // Server promoted a queued song (or resumed room) -> ensure Host plays it!
        startSong(st.current);
      } else if (!st.current && !stage.current && Array.isArray(st.queue) && st.queue.length > 0) {
        sendWs({ type: "skip_next" });
      } else if (stage.current && engine.instBuf) {
        prefetchNextQueuedSong();
      }
    }
    updateChrome();
    updatePlayButtons();
    renderQueueView();
    if (appState.role === "guest") renderGuestRemote();
    if (appState.role === "host") updateTvOverlays();
  }

  // ==================== PHONE-FIRST ROOM ACTIONS ====================
  async function createHostRoom(enterTv = false) {
    $("sheet-err").textContent = "";
    const btn = $("btn-create-room");
    if (btn) btn.disabled = true;
    try {
      const r = await apiJson("/api/rooms", {
        method: "POST",
        body: {
          video_id: stage.current ? stage.current.video_id : "",
          title: stage.current ? stage.current.title : "",
          artist: stage.current ? (stage.current.artist || "") : "",
          duration: engine.duration || 0,
        },
      });
      if (!r.ok || !r.data || !r.data.code) {
        $("sheet-err").textContent = (r.data && r.data.detail) || "無法建立房間";
        return false;
      }
      appState.role = "host";
      appState.roomCode = String(r.data.code);
      appState.hostSecret = String(r.data.host_secret || "");
      appState.roomKey = String(r.data.guest_key || "");
      appState.roomUrl = String(r.data.room_url || `${location.origin}/r/${appState.roomCode}?k=${appState.roomKey}`);
      room.snapshot = r.data.state || null;
      try {
        sessionStorage.setItem("ktv_web_host_v1", JSON.stringify({
          code: appState.roomCode,
          hostSecret: appState.hostSecret,
          roomKey: appState.roomKey,
          roomUrl: appState.roomUrl,
        }));
      } catch (_e) {}
      // Preserve any queued Solo songs into the newly created K room
      const soloQueued = stage.queue.splice(0);
      connectRoomWs();
      for (const qItem of soloQueued) {
        sendWs({
          type: "queue_add",
          video_id: qItem.video_id,
          title: qItem.title,
          artist: qItem.artist || "",
          duration: qItem.duration || 0,
        });
      }
      engine.syncWakeLock(true);
      renderRoomSheet();
      renderSearchList();
      updateTvOverlays();
      updateChrome();
      if (enterTv) {
        closeRoomSheet();
        setTvFullscreen(true);
      }
      return true;
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function joinRoomByPin(rawCode) {
    const clean = String(rawCode || "").replace(/\s+/g, "");
    if (!ROOM_CODE_RE.test(clean)) {
      $("sheet-err").textContent = "請輸入 6 位數字房號";
      return;
    }
    $("sheet-err").textContent = "";
    $("btn-join-code").disabled = true;
    try {
      const r = await apiJson("/api/rooms/join", { method: "POST", body: { code: clean } });
      if (!r.ok || !r.data || !r.data.guest_key) {
        $("sheet-err").textContent = (r.data && r.data.detail) || "找不到此房號";
        return;
      }
      stage._startGen++;
      engine._loadGen++;
      engine.stopSources();
      clearInterval(stage.sepPollTimer);
      clearInterval(stage.lyricsPollTimer);
      clearInterval(stage.rmLyricsPollTimer);
      stage.current = null;
      stage.loadingText = "";
      stage.lyricsStatusText = "";
      setAutoplayBlocked(false);
      stage.rmLyricsVid = "";
      stage.rmLyricsLines = [];
      appState.role = "guest";
      appState.roomCode = String(r.data.code);
      appState.roomKey = String(r.data.guest_key);
      appState.hostSecret = "";
      room.snapshot = r.data.state || null;
      room.lastSyncAt = performance.now();
      room.outbox = [];
      try {
        sessionStorage.setItem(`ktv_room_key_${appState.roomCode}`, appState.roomKey);
        if (window.history && history.replaceState) history.replaceState(null, "", `/r/${appState.roomCode}`);
      } catch (_e) {}
      $("auth-gate").hidden = true;
      $("app-shell").hidden = false;
      closeRoomSheet();
      connectRoomWs();
      if (!stage.lastSearchItems || stage.lastSearchItems.length === 0) runSearch();
      else renderSearchList();
      renderQueueView();
      renderGuestRemote();
      updatePlayButtons();
      updateChrome();
      if (room.snapshot && room.snapshot.current) switchTab("stage");
      else switchTab("search");
      showToast(`已連接電視 K 房 ${fmtRoomCode(appState.roomCode)}`);
      return true;
    } finally {
      $("btn-join-code").disabled = false;
    }
  }

  async function leaveOrCloseRoom(sendClose = true) {
    const wasHost = appState.role === "host";
    const oldCode = appState.roomCode;
    const oldSec = appState.hostSecret;
    if (sendClose && wasHost && oldCode && oldSec) {
      if (room.ws && room.ws.readyState === WebSocket.OPEN) {
        sendWs({ type: "close_room" });
      } else {
        apiJson(`/api/rooms/${oldCode}/close`, { method: "POST", body: { host_secret: oldSec } });
      }
    }
    disconnectRoomWs();
    clearInterval(stage.rmLyricsPollTimer);
    stage.rmLyricsVid = "";
    stage.rmLyricsLines = [];
    setTvFullscreen(false);
    appState.role = "solo";
    appState.roomCode = "";
    appState.roomKey = "";
    appState.hostSecret = "";
    appState.roomUrl = "";
    room.snapshot = null;
    room.outbox = [];
    try {
      sessionStorage.removeItem("ktv_web_host_v1");
      if (location.pathname !== "/m" && location.pathname !== "/") {
        history.replaceState(null, "", "/m");
      }
    } catch (_e) {}
    closeRoomSheet();
    closeStageTrays();
    closeRmTrays();
    if ($("stage-tune-modal")) $("stage-tune-modal").hidden = true;
    if ($("rm-tune-modal")) $("rm-tune-modal").hidden = true;
    if ($("rm-danmaku-modal")) $("rm-danmaku-modal").hidden = true;
    renderSearchList();
    updatePlayButtons();
    switchTab(appState.activeTab === "stage" ? "search" : appState.activeTab);
    renderQueueView();
  }

  function renderQrInto(container, url, sizePx) {
    if (!container) return;
    if (container._qrUrl === url && container._qrSize === sizePx && container.childNodes.length > 0) {
      return;
    }
    container.textContent = "";
    container._qrUrl = url;
    container._qrSize = sizePx;
    const fn = window.__ktvRenderQrSvg;
    if (typeof fn === "function" && url) {
      try {
        container.appendChild(fn(url, sizePx));
      } catch (_e) {}
    }
  }

  function setTvFullscreen(on) {
    appState.tvFullscreen = !!on;
    document.body.classList.toggle("tv-mode", appState.tvFullscreen);
    if (appState.tvFullscreen) {
      // Auto-enable MV in TV cinema mode unless user explicitly switched MV off in this session!
      if (!stage.mvUserOverride && !stage.mvOn) {
        stage.mvOn = true;
        mountMv();
        updateStageControls();
        if (appState.role === "host") sendHostSync();
      }
      switchTab("stage");
      updateTvOverlays();
      bumpTvHudActivity();
      const docEl = document.documentElement;
      if (docEl && docEl.requestFullscreen && !document.fullscreenElement) {
        docEl.requestFullscreen().catch(() => {});
      }
    } else {
      document.body.classList.remove("tv-hud-idle");
      clearTimeout(stage.tvIdleTimer);
      if (document.fullscreenElement && document.exitFullscreen) {
        document.exitFullscreen().catch(() => {});
      }
    }
    if (stage.current) {
      const rawTitle = stage.current.title || stage.current.video_id;
      $("stage-title").textContent = appState.tvFullscreen ? cleanTvTitle(rawTitle) : rawTitle;
    }
    updateStageEmptyAndStandby();
  }

  function updateTvOverlays() {
    const isHost = appState.role === "host";
    const st = room.snapshot;
    const gc = st ? Number(st.guest_count || 0) : 0;
    const q = st && Array.isArray(st.queue) ? st.queue : [];
    const codeFmt = fmtRoomCode(appState.roomCode);

    // Fullscreen TV standby QR
    if (isHost && appState.roomUrl) {
      renderQrInto($("tv-standby-qr"), appState.roomUrl, 200);
      $("tv-standby-code").textContent = codeFmt;
      if ($("tv-standby-url")) $("tv-standby-url").textContent = location.host;
      $("tv-standby-peers").textContent = gc > 0 ? `${gc} 部手機已連線` : "掃碼後喺手機直接點歌、調音量";

      // Corner QR when playing in TV fullscreen
      renderQrInto($("tv-corner-qr"), appState.roomUrl, 58);
      $("tv-corner-code").textContent = codeFmt;
      $("tv-corner-next").textContent = q.length > 0 ? `下一首 · ${q[0].title}` : (gc > 0 ? `${gc} 人已連線` : "");
    }
    $("tv-corner").hidden = !(appState.tvFullscreen && isHost && stage.current);
    updateStageEmptyAndStandby();
  }

  function updateStageEmptyAndStandby() {
    const hasSong = !!stage.current;
    document.body.classList.toggle("tv-has-song", appState.tvFullscreen && hasSong);
    const showStandby = appState.tvFullscreen && appState.role === "host" && !hasSong;
    const showCorner = appState.tvFullscreen && appState.role === "host" && hasSong;
    const hasLyrics = stage.lyrics.length > 0;
    const useWaterfall = !appState.tvFullscreen && hasSong && stage.lyricsVisible && hasLyrics;
    const useDual = appState.tvFullscreen && hasSong && stage.lyricsVisible;
    $("tv-standby").hidden = !showStandby;
    $("stage-empty").hidden = hasSong || showStandby;
    $("lyrics-dual").hidden = !useDual;
    const wfEl = $("lyrics-waterfall");
    if (wfEl) wfEl.hidden = !useWaterfall;
    const lyrStage = $("lyrics-stage");
    if (lyrStage) lyrStage.classList.toggle("wf-active", useWaterfall);
    $("tv-corner").hidden = !showCorner;
    const tvProg = $("tv-progress-line");
    if (tvProg) tvProg.hidden = !(appState.tvFullscreen && hasSong);
    // Always provide a visible exit button in fullscreen whenever tv-corner is NOT already showing one!
    const floatExit = $("btn-tv-exit-float");
    if (floatExit) floatExit.hidden = !(appState.tvFullscreen && !showCorner);
    const lyrStat = $("stage-lyrics-status");
    if (lyrStat) {
      const showStat = hasSong && stage.lyricsVisible && !hasLyrics && !!stage.lyricsStatusText;
      lyrStat.hidden = !showStat;
      if (showStat) lyrStat.textContent = stage.lyricsStatusText;
    }
    if (appState.tvFullscreen && hasSong) bumpTvHudActivity();
    if (useWaterfall && stage.wfNodes.length > 0) {
      // Force smooth re-center on next frame when returning from TV fullscreen or another tab
      stage.wfActiveIdx = -2;
    }
  }

  function openRoomSheet() {
    $("sheet-err").textContent = "";
    renderRoomSheet();
    $("room-modal").hidden = false;
  }

  function closeRoomSheet() {
    $("room-modal").hidden = true;
  }

  function renderRoomSheet() {
    const role = appState.role;
    $("sheet-idle").hidden = role !== "solo";
    $("sheet-host").hidden = role !== "host";
    $("sheet-guest").hidden = role !== "guest";
    const gc = room.snapshot ? Number(room.snapshot.guest_count || 0) : 0;
    const tvHint = $("tv-url-hint");
    if (tvHint) {
      tvHint.textContent = `電視打開：${location.host}/tv`;
    }
    if (role === "host") {
      renderQrInto($("sheet-qr-box"), appState.roomUrl, 176);
      $("sheet-code").textContent = fmtRoomCode(appState.roomCode);
      $("sheet-peers").textContent = `${gc} 人已連線`;
    } else if (role === "guest") {
      $("sheet-guest-code").textContent = fmtRoomCode(appState.roomCode);
      $("sheet-guest-peers").textContent = `${gc} 人已連線`;
      const nameInp = $("sheet-name-input");
      if (nameInp && document.activeElement !== nameInp) {
        nameInp.value = appState.nickname;
      }
    }
  }

  // ==================== CHROME & NAVIGATION ====================
  function updateChrome() {
    const isGuest = appState.role === "guest";
    const isHost = appState.role === "host";
    const gc = room.snapshot ? Number(room.snapshot.guest_count || 0) : 0;
    const roomQ = (room.snapshot && Array.isArray(room.snapshot.queue)) ? room.snapshot.queue : [];

    document.body.classList.toggle("guest-mode", isGuest);
    document.body.classList.toggle("remote-tab-active", isGuest && appState.activeTab === "stage");

    $("room-live-dot").hidden = !(isHost || isGuest);
    $("btn-room-sheet").classList.toggle("live", isHost || isGuest);
    if (isHost) {
      $("room-btn-text").textContent = gc > 0 ? `${fmtRoomCode(appState.roomCode)} · ${gc}` : fmtRoomCode(appState.roomCode);
    } else if (isGuest) {
      const hostOn = !!(room.snapshot && room.snapshot.host_online);
      $("room-live-dot").classList.toggle("off", !hostOn);
      $("room-btn-text").textContent = gc > 0
        ? `電視 ${fmtRoomCode(appState.roomCode)} · ${gc}人`
        : `電視 ${fmtRoomCode(appState.roomCode)}`;
    } else {
      $("room-live-dot").classList.remove("off");
      $("room-btn-text").textContent = "K 房";
    }

    const topNextBtn = $("btn-top-next");
    if (topNextBtn) {
      topNextBtn.hidden = !isGuest;
      if (isGuest && $("top-next-text")) {
        $("top-next-text").textContent = roomQ.length > 0
          ? `下一首：${roomQ[0].title} ›`
          : "點歌 ›";
      }
    }

    $("remote-banner").hidden = true;
    if (isGuest) {
      const hostOn = !!(room.snapshot && room.snapshot.host_online);
      $("remote-host-dot").classList.toggle("off", !hostOn);
      $("remote-banner-label").textContent = `K 房 ${fmtRoomCode(appState.roomCode)}`;
      $("remote-peers-label").textContent = gc > 0 ? `${gc} 人` : "";
      $("btn-edit-name").textContent = appState.nickname;
    }

    $("nav-stage-lbl").textContent = isGuest ? "遙控" : "唱K";

    const qLen = (isHost || isGuest) ? roomQ.length : stage.queue.length;
    const badge = $("nav-q-badge");
    badge.textContent = String(qLen);
    badge.hidden = qLen === 0;

    // Mini player shown on Search / Queue for Solo, Host, AND Guest (showing TV's now-playing song!)
    const activeSong = isGuest ? (room.snapshot && room.snapshot.current) : stage.current;
    const showMini = !!activeSong && appState.activeTab !== "stage" && !appState.tvFullscreen;
    $("mini-player").hidden = !showMini;
    if (showMini) {
      $("mini-thumb").src = activeSong.thumbnail || `https://i.ytimg.com/vi/${activeSong.video_id}/hqdefault.jpg`;
      $("mini-title").textContent = activeSong.title || activeSong.video_id;
      if (isGuest) {
        const p = (room.snapshot && room.snapshot.player) || {};
        $("mini-sub").textContent = p.loading_text || (p.paused ? "電視已暫停" : "電視播放中");
      } else {
        $("mini-sub").textContent = stage.loadingText || activeSong.artist || "";
      }
    }

    renderRoomSheet();
  }

  function switchTab(tab) {
    closeStageTrays();
    closeRmTrays();
    appState.activeTab = tab;
    const isGuest = appState.role === "guest";
    const onStage = (tab === "stage" && !isGuest);
    const onRemote = (tab === "stage" && isGuest);
    document.body.classList.toggle("stage-tab-active", onStage);
    document.body.classList.toggle("remote-tab-active", onRemote);
    $("view-search").hidden = tab !== "search";
    $("view-stage").hidden = !onStage;
    $("view-remote").hidden = !onRemote;
    $("view-queue").hidden = tab !== "queue";

    $("nav-search").classList.toggle("active", tab === "search");
    $("nav-stage").classList.toggle("active", tab === "stage");
    $("nav-queue").classList.toggle("active", tab === "queue");

    if (tab === "queue") renderQueueView();
    if (tab === "stage" && isGuest) renderGuestRemote();
    if (onStage && !appState.tvFullscreen && stage.wfNodes.length > 0) {
      stage.wfActiveIdx = -2;
    }
    updateChrome();
  }

  // ==================== SEARCH & SONG LIST ====================
  function onSongPrimaryAction(it) {
    if (!it || !VIDEO_ID_RE.test(it.video_id)) return;
    if (appState.role === "guest") {
      const tvIdle = !(room.snapshot && room.snapshot.current);
      if (sendWs({ type: "queue_add", video_id: it.video_id, title: it.title, artist: it.artist, duration: it.duration, play_next: false })) {
        showToast(tvIdle ? `正在電視播放：${it.title}` : `已點歌：${it.title}`);
      } else {
        showToast("尚未連上電視 K 房，請重試", true);
      }
      return;
    }
    startSong(it);
  }

  function onSongSecondaryAction(it) {
    if (!it || !VIDEO_ID_RE.test(it.video_id)) return;
    if (appState.role === "guest") {
      if (sendWs({ type: "queue_add", video_id: it.video_id, title: it.title, artist: it.artist, duration: it.duration, play_next: true })) {
        showToast(`已插播：${it.title}`);
      } else {
        showToast("尚未連上電視 K 房，請重試", true);
      }
      return;
    }
    if (appState.role === "host") {
      sendWs({ type: "queue_add", video_id: it.video_id, title: it.title, artist: it.artist, duration: it.duration, play_next: false });
      showToast(`已加入歌單：${it.title}`);
      return;
    }
    stage.queue.push({ ...it, presepStarted: false });
    triggerSoloLookahead();
    updateChrome();
    showToast(`已加入歌單：${it.title}`);
  }

  function renderSearchList() {
    const list = $("search-list");
    if (!list) return;
    const items = stage.lastSearchItems || [];
    list.textContent = "";
    if (items.length === 0) {
      list.appendChild(el("div", {
        className: "empty-msg",
        textContent: stage.searchLoadingMore ? "正在搜尋 YouTube..." : "沒有結果",
      }));
      return;
    }

    const isGuest = appState.role === "guest";
    const frag = document.createDocumentFragment();
    for (const it of items) {
      const subNodes = [];
      if (it.cached) subNodes.push(svgEl(["M13 2L3 14h9l-1 8 10-12h-9l1-8z"], 12, "bolt-ic"));
      else subNodes.push(el("span", { className: "yt-badge", textContent: "YouTube" }));
      const subText = [it.artist, it.duration_text].filter(Boolean).join(" · ");
      if (subText) subNodes.push(el("span", { textContent: subText }));

      const acts = [
        el("button", {
          className: "row-icon-btn",
          type: "button",
          "aria-label": isGuest ? "插播" : "排隊",
          onClick: () => onSongSecondaryAction(it),
        }, [isGuest ? svgEl(["M12 19V5", "m5 12 7-7 7 7"], 15) : svgEl(["M12 5v14", "M5 12h14"], 16)]),
        el("button", {
          className: "row-play-btn",
          type: "button",
          textContent: isGuest ? "點歌" : "唱",
          onClick: () => onSongPrimaryAction(it),
        }),
      ];

      frag.appendChild(el("div", { className: "song-row" }, [
        el("img", { className: "song-thumb", src: it.thumbnail || `https://i.ytimg.com/vi/${it.video_id}/hqdefault.jpg`, alt: "", loading: "lazy" }),
        el("div", { className: "song-meta" }, [
          el("div", { className: "song-title", textContent: it.title }),
          el("div", { className: "song-sub" }, subNodes),
        ]),
        el("div", { className: "song-acts" }, acts),
      ]));
    }
    if (stage.searchLoadingMore) {
      frag.appendChild(el("div", { className: "search-more-hint", textContent: "正在搜尋更多 YouTube 歌曲..." }));
    }
    list.appendChild(frag);
  }

  function filterCatalogLocal(rawQuery) {
    const q = String(rawQuery || "").trim();
    const cat = stage.catalogItems || [];
    if (!q) return cat.slice(0, 500);
    const directVid = extractClientVideoId(q);
    if (directVid) {
      return cat.filter((it) => it && it.video_id === directVid);
    }
    const tokens = q.toLowerCase().split(/\s+/).filter(Boolean).slice(0, 12);
    if (tokens.length === 0) return cat.slice(0, 500);
    const out = [];
    for (let i = 0; i < cat.length; i++) {
      const it = cat[i];
      if (!it) continue;
      const hay = `${it.title || ""} ${it.artist || ""} ${it.video_id || ""}`.toLowerCase();
      let ok = true;
      for (let j = 0; j < tokens.length; j++) {
        if (!hay.includes(tokens[j])) { ok = false; break; }
      }
      if (ok) {
        out.push(it);
        if (out.length >= 24) break;
      }
    }
    return out;
  }

  function onSearchInputChanged() {
    const q = ($("search-input").value || "").trim();
    $("search-clear").hidden = !q;
    clearTimeout(appState.searchTimer);

    if (!q) {
      stage.searchLoadingMore = false;
      if (stage.catalogItems.length > 0) {
        appState.searchSeq++;
        stage.lastSearchItems = stage.catalogItems;
        renderSearchList();
        return;
      }
      runSearch();
      return;
    }

    // 0ms instant in-memory catalog filtering — never wipe existing song matches to blank screen!
    if (stage.catalogItems.length > 0) {
      const localHits = filterCatalogLocal(q);
      if (appState.filterCachedOnly) {
        appState.searchSeq++;
        stage.searchLoadingMore = false;
        stage.lastSearchItems = localHits;
        renderSearchList();
        return;
      }
      const cacheKey = q.toLowerCase();
      const cachedHit = searchQueryCache.get(cacheKey);
      if (cachedHit && (Date.now() - cachedHit.ts) < 180000) {
        appState.searchSeq++;
        stage.searchLoadingMore = false;
        stage.lastSearchItems = cachedHit.items;
        renderSearchList();
        return;
      }
      stage.lastSearchItems = localHits;
      stage.searchLoadingMore = true;
      renderSearchList();
    }

    appState.searchTimer = setTimeout(runSearch, 210);
  }

  async function runSearch() {
    const q = ($("search-input").value || "").trim();
    $("search-clear").hidden = !q;
    const seq = ++appState.searchSeq;
    const list = $("search-list");
    const liveYt = !!q && !appState.filterCachedOnly;
    if (liveYt) {
      const cacheKey = q.toLowerCase();
      const cachedHit = searchQueryCache.get(cacheKey);
      if (cachedHit && (Date.now() - cachedHit.ts) < 180000) {
        stage.searchLoadingMore = false;
        stage.lastSearchItems = cachedHit.items;
        renderSearchList();
        return;
      }
      const localHits = stage.catalogItems.length > 0 ? filterCatalogLocal(q) : [];
      stage.lastSearchItems = localHits;
      stage.searchLoadingMore = true;
      renderSearchList();
    } else {
      stage.searchLoadingMore = false;
    }
    const params = new URLSearchParams({
      q,
      youtube: appState.filterCachedOnly ? "0" : "1",
      limit: (!q || appState.filterCachedOnly) ? "500" : "24",
    });
    const res = await apiJson(`/api/search?${params.toString()}`);
    if (seq !== appState.searchSeq) return;
    stage.searchLoadingMore = false;
    if (!res.ok) {
      if (!stage.lastSearchItems || stage.lastSearchItems.length === 0) {
        stage.lastSearchItems = [];
        if (list) {
          list.textContent = "";
          list.appendChild(el("div", { className: "empty-msg", textContent: (res.data && res.data.detail) || "搜尋失敗" }));
        }
      } else {
        renderSearchList();
      }
      return;
    }
    const items = (res.data && res.data.items) || [];
    stage.lastSearchItems = items;
    if (!q) {
      stage.catalogItems = items;
      appState.catalogTotal = items.length;
      $("catalog-count").textContent = items.length > 0 ? String(items.length) : "";
    } else if (liveYt && items.length > 0) {
      const cacheKey = q.toLowerCase();
      searchQueryCache.delete(cacheKey);
      searchQueryCache.set(cacheKey, { ts: Date.now(), items });
      while (searchQueryCache.size > 40) {
        searchQueryCache.delete(searchQueryCache.keys().next().value);
      }
    }
    renderSearchList();
  }

  // ==================== QUEUE VIEW ====================
  function renderQueueView() {
    const list = $("queue-list");
    list.textContent = "";
    const isRoom = appState.role === "host" || appState.role === "guest";
    const curSong = isRoom ? (room.snapshot && room.snapshot.current) : stage.current;
    const items = isRoom
      ? (room.snapshot && Array.isArray(room.snapshot.queue) ? room.snapshot.queue : [])
      : stage.queue;

    if (curSong) {
      list.appendChild(el("div", {
        className: "queue-section-lbl",
        textContent: appState.role === "guest" ? "正在電視播放" : "正在播放",
      }));
      list.appendChild(el("div", { className: "song-row now-playing" }, [
        el("img", { className: "song-thumb", src: curSong.thumbnail || `https://i.ytimg.com/vi/${curSong.video_id}/hqdefault.jpg`, alt: "" }),
        el("div", { className: "song-meta" }, [
          el("div", { className: "song-title", textContent: curSong.title || curSong.video_id }),
          el("div", { className: "song-sub", textContent: [curSong.added_by, curSong.artist].filter(Boolean).join(" · ") || "播放中" }),
        ]),
        el("div", { className: "song-acts" }, [
          el("button", {
            className: "row-play-btn",
            type: "button",
            textContent: appState.role === "guest" ? "遙控" : "舞台",
            onClick: () => switchTab("stage"),
          }),
        ]),
      ]));
    }

    if (items.length === 0) {
      if (!curSong) list.appendChild(el("div", { className: "empty-msg", textContent: "歌單空白" }));
      return;
    }

    list.appendChild(el("div", { className: "queue-section-lbl", textContent: `即將播放（${items.length}）` }));

    items.forEach((it, idx) => {
      const subNodes = [];
      if (it.cached || it.sep_status === "ready") {
        subNodes.push(svgEl(["M13 2L3 14h9l-1 8 10-12h-9l1-8z"], 12, "bolt-ic"));
      } else if (it.sep_status === "running" || it.sep_status === "queued" || it.presepStarted) {
        subNodes.push(el("span", { className: "proc-tag", textContent: `準備中 ${it.sep_progress || ""}%`.replace(" %", "") }));
      }
      const metaStr = [it.added_by, it.artist].filter(Boolean).join(" · ");
      if (metaStr) subNodes.push(el("span", { textContent: metaStr }));

      const acts = [];
      if (isRoom) {
        if (appState.role === "host" || !curSong) {
          acts.push(el("button", {
            className: "row-play-btn",
            type: "button",
            textContent: "即播",
            onClick: () => sendWs({ type: "queue_play", uid: it.uid }),
          }));
        }
        if (idx > 0) {
          acts.push(el("button", {
            className: "row-icon-btn",
            type: "button",
            "aria-label": "插播",
            onClick: () => sendWs({ type: "queue_promote", uid: it.uid }),
          }, [svgEl(["M12 19V5", "m5 12 7-7 7 7"], 15)]));
        }
        acts.push(el("button", {
          className: "row-icon-btn",
          type: "button",
          "aria-label": "移除",
          onClick: () => sendWs({ type: "queue_remove", uid: it.uid }),
        }, [svgEl(["M18 6 6 18", "m6 6 12 12"], 14)]));
      } else {
        acts.push(el("button", {
          className: "row-play-btn",
          type: "button",
          textContent: "唱",
          onClick: () => {
            const picked = stage.queue.splice(idx, 1)[0];
            updateChrome();
            renderQueueView();
            startSong(picked);
          },
        }));
        acts.push(el("button", {
          className: "row-icon-btn",
          type: "button",
          "aria-label": "移除",
          onClick: () => {
            stage.queue.splice(idx, 1);
            updateChrome();
            renderQueueView();
          },
        }, [svgEl(["M18 6 6 18", "m6 6 12 12"], 14)]));
      }

      list.appendChild(el("div", { className: "song-row" }, [
        el("img", { className: "song-thumb", src: it.thumbnail || `https://i.ytimg.com/vi/${it.video_id}/hqdefault.jpg`, alt: "", loading: "lazy" }),
        el("div", { className: "song-meta" }, [
          el("div", { className: "song-title", textContent: `${idx + 1}. ${it.title}` }),
          el("div", { className: "song-sub" }, subNodes),
        ]),
        el("div", { className: "song-acts" }, acts),
      ]));
    });
  }

  // ==================== GUEST REMOTE VIEW & FOLLOW-ALONG LYRICS ====================
  function clearGuestFollowLyrics(emptyMsg = "載入歌詞中...") {
    stage.rmWfNodes = [];
    stage.rmWfActiveIdx = -1;
    stage.rmWfCounterIdx = -1;
    stage.rmWfNextIdx = -1;
    const wfList = $("rm-wf-list");
    if (wfList) {
      wfList.textContent = "";
      wfList.classList.remove("has-duet");
    }
    const emptyEl = $("rm-lyrics-empty");
    if (emptyEl) {
      emptyEl.hidden = !emptyMsg;
      emptyEl.textContent = emptyMsg;
    }
  }

  function buildGuestFollowLyrics(lines) {
    clearGuestFollowLyrics("");
    const wfList = $("rm-wf-list");
    if (!wfList || !Array.isArray(lines) || lines.length === 0) {
      clearGuestFollowLyrics("純音樂／暫無歌詞");
      return;
    }
    const hasDuet = lines.some((l) => l && (l.speaker === "female" || l.speaker === "all"));
    wfList.classList.toggle("has-duet", hasDuet);
    const frag = document.createDocumentFragment();
    const nodes = [];
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const txt = cleanLyricText(line.text || "");
      if (!txt) continue;
      const spk = line.speaker || "male";
      const row = el("div", {
        className: `rm-wf-line spk-${spk}${line.duet_track === "counter" ? " is-counter" : ""}`,
        textContent: txt,
        onClick: () => {
          const off = Number(room.snapshot?.player?.lyrics_offset || 0);
          stage.rmWfManualUntil = 0;
          sendWs({ type: "seek", value: Math.max(0, Number(line.start || 0) - off) });
        },
      });
      frag.appendChild(row);
      nodes.push({ el: row, line, cls: "" });
    }
    wfList.appendChild(frag);
    stage.rmWfNodes = nodes;
    stage.rmWfActiveIdx = -2;
    stage.rmWfCounterIdx = -1;
  }

  async function syncGuestFollowLyrics(videoId) {
    if (!videoId || !VIDEO_ID_RE.test(videoId)) {
      clearInterval(stage.rmLyricsPollTimer);
      stage.rmLyricsVid = "";
      stage.rmLyricsLines = [];
      clearGuestFollowLyrics("");
      return;
    }
    if (stage.rmLyricsVid === videoId && (stage.rmLyricsLines.length > 0 || stage.rmLyricsFetchingVid === videoId)) {
      return;
    }
    clearInterval(stage.rmLyricsPollTimer);
    stage.rmLyricsVid = videoId;
    stage.rmLyricsLines = [];
    stage.rmLyricsFetchingVid = videoId;

    const cachedLines = lyricsMemCache.get(videoId);
    if (cachedLines && cachedLines.length > 0) {
      stage.rmLyricsFetchingVid = "";
      stage.rmLyricsLines = cachedLines;
      buildGuestFollowLyrics(cachedLines);
      return;
    }

    clearGuestFollowLyrics("載入同步歌詞...");
    const fetchOnce = async () => {
      if (appState.role !== "guest" || stage.rmLyricsVid !== videoId) {
        clearInterval(stage.rmLyricsPollTimer);
        return;
      }
      const r = await apiJson(`/api/lyrics/${videoId}?mode=pure`);
      if (appState.role !== "guest" || stage.rmLyricsVid !== videoId) return;
      stage.rmLyricsFetchingVid = "";
      const d = r.data || {};
      if (r.ok && d.status === "ready" && Array.isArray(d.lines) && d.lines.length > 0) {
        clearInterval(stage.rmLyricsPollTimer);
        putLyricsCache(videoId, d.lines);
        stage.rmLyricsLines = d.lines;
        buildGuestFollowLyrics(d.lines);
      } else if (!r.ok || d.status === "error") {
        clearInterval(stage.rmLyricsPollTimer);
        clearGuestFollowLyrics("暫無同步歌詞");
      } else {
        clearGuestFollowLyrics(d.stage_text || "電視準備歌詞中...");
      }
    };
    await fetchOnce();
    if (stage.rmLyricsVid === videoId && stage.rmLyricsLines.length === 0) {
      stage.rmLyricsPollTimer = setInterval(fetchOnce, 3500);
    }
  }

  function resolveActiveLyricState(lines, lt) {
    if (!lines || lines.length === 0) {
      return { activeIdx: -1, counterIdx: -1, nextIdx: -1, focusIdx: 0, isPair: false };
    }
    const s0 = Number(lines[0].start || 0);
    if (lt < s0 - 0.15) {
      return { activeIdx: -1, counterIdx: -1, nextIdx: 0, focusIdx: 0, isPair: false };
    }
    let idx = 0;
    for (let i = 0; i < lines.length; i++) {
      if (lt >= Number(lines[i].start || 0) - 0.15) idx = i;
      else break;
    }
    const cur = lines[idx];
    const nxt = idx + 1 < lines.length ? lines[idx + 1] : null;
    const prev = idx > 0 ? lines[idx - 1] : null;
    const curEnd = Number(cur.end || cur.start || 0);

    if (cur.duet_track === "lead" && nxt && nxt.duet_track === "counter") {
      const pairEnd = Math.max(curEnd, Number(nxt.end || 0));
      const afterPair = idx + 2 < lines.length ? lines[idx + 2] : null;
      if (afterPair && (Number(afterPair.start || 0) - pairEnd > 6.5) && lt > pairEnd + 1.5) {
        return { activeIdx: -1, counterIdx: -1, nextIdx: idx + 2, focusIdx: lt >= Number(afterPair.start || 0) - 4.0 ? idx + 2 : idx, isPair: false };
      }
      return { activeIdx: idx, counterIdx: idx + 1, nextIdx: idx + 2 < lines.length ? idx + 2 : -1, focusIdx: idx, isPair: true };
    }
    if (cur.duet_track === "counter" && prev && prev.duet_track === "lead") {
      const pairEnd = Math.max(curEnd, Number(prev.end || 0));
      if (nxt && (Number(nxt.start || 0) - pairEnd > 6.5) && lt > pairEnd + 1.5) {
        return { activeIdx: -1, counterIdx: -1, nextIdx: idx + 1, focusIdx: lt >= Number(nxt.start || 0) - 4.0 ? idx + 1 : idx - 1, isPair: false };
      }
      return { activeIdx: idx - 1, counterIdx: idx, nextIdx: idx + 1 < lines.length ? idx + 1 : -1, focusIdx: idx - 1, isPair: true };
    }
    // Cross-sentence natural vocal overlap (e.g. Singer B enters on Singer A's held tail):
    // Keep BOTH lines active simultaneously until Singer A finishes so neither singer loses lyrics!
    const prevEnd = prev ? Number(prev.end || 0) : -1;
    const curStart = Number(cur.start || 0);
    if (prev && prevEnd > curStart + 0.10 && lt <= prevEnd + 0.08) {
      return { activeIdx: idx - 1, counterIdx: idx, nextIdx: idx + 1 < lines.length ? idx + 1 : -1, focusIdx: idx, isPair: false };
    }
    const inLongInterlude = Boolean(nxt && (Number(nxt.start || 0) - curEnd > 6.5) && lt > curEnd + 1.5);
    if (inLongInterlude) {
      return { activeIdx: -1, counterIdx: -1, nextIdx: idx + 1, focusIdx: lt >= Number(nxt.start || 0) - 4.0 ? idx + 1 : idx, isPair: false };
    }
    if (lt > curEnd + 2.5 && !nxt) {
      return { activeIdx: -1, counterIdx: -1, nextIdx: -1, focusIdx: idx, isPair: false };
    }
    return { activeIdx: idx, counterIdx: -1, nextIdx: idx + 1 < lines.length ? idx + 1 : -1, focusIdx: idx, isPair: false };
  }

  function renderGuestLyricsFrame(lt) {
    const nodes = stage.rmWfNodes;
    if (!nodes || nodes.length === 0 || !stage.rmFollowOpen) return;
    const rmLines = nodes.map((n) => n.line);
    const { activeIdx, counterIdx, nextIdx, focusIdx } = resolveActiveLyricState(rmLines, lt);
    if (activeIdx !== stage.rmWfActiveIdx || counterIdx !== stage.rmWfCounterIdx || nextIdx !== stage.rmWfNextIdx) {
      const wasInit = stage.rmWfActiveIdx === -2;
      stage.rmWfActiveIdx = activeIdx;
      stage.rmWfCounterIdx = counterIdx;
      stage.rmWfNextIdx = nextIdx;
      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        let want = "";
        if (i === activeIdx || i === counterIdx) want = "is-active";
        else if (i === nextIdx) want = "is-next";
        else if ((activeIdx >= 0 && i < activeIdx) || (activeIdx < 0 && nextIdx > 0 && i < nextIdx) || (activeIdx < 0 && nextIdx < 0)) want = "is-past";
        if (n.cls !== want) {
          n.el.classList.remove("is-active", "is-next", "is-past");
          if (want) n.el.classList.add(want);
          n.cls = want;
        }
      }
      const scrollIdx = focusIdx >= 0 ? focusIdx : Math.max(0, nextIdx);
      const box = $("rm-lyrics-box");
      const targetEl = nodes[scrollIdx] && nodes[scrollIdx].el;
      if (box && !box.hidden && targetEl && box.clientHeight >= 40 && (wasInit || performance.now() >= stage.rmWfManualUntil)) {
        const rawTop = targetEl.offsetTop - box.clientHeight * 0.36 + targetEl.offsetHeight * 0.5;
        const clamped = Math.max(0, Math.min(Math.max(0, box.scrollHeight - box.clientHeight), rawTop));
        if (Math.abs(box.scrollTop - clamped) >= 2) {
          try {
            box.scrollTo({ top: clamped, behavior: wasInit ? "auto" : "smooth" });
          } catch (_e) {
            box.scrollTop = clamped;
          }
        }
      }
    }
  }

  function renderGuestRemote() {
    const st = room.snapshot;
    const pill = $("rm-status-pill");
    const timeTxt = $("rm-time-text");
    const curTimeEl = $("rm-cur-time");
    const durTimeEl = $("rm-dur-time");
    const lyrCard = $("rm-lyrics-card");
    const lyrDrawerBtn = $("rm-drawer-lyrics-btn");
    const fBtn = $("rm-follow-toggle");
    if (fBtn) {
      fBtn.textContent = stage.rmFollowOpen ? "開" : "關";
      fBtn.classList.toggle("active", stage.rmFollowOpen);
    }
    if (lyrCard) lyrCard.hidden = !stage.rmFollowOpen;
    if ($("rm-lyrics-box")) $("rm-lyrics-box").hidden = !stage.rmFollowOpen;
    if (lyrDrawerBtn) lyrDrawerBtn.classList.toggle("active", stage.rmFollowOpen);
    if (!st) {
      $("rm-thumb").hidden = true;
      $("rm-title").textContent = "連線中...";
      $("rm-artist").textContent = "";
      if (pill) { pill.textContent = "連線中"; pill.className = "status-pill"; }
      if (timeTxt) timeTxt.textContent = "";
      if (curTimeEl) curTimeEl.textContent = "0:00";
      if (durTimeEl) durTimeEl.textContent = "0:00";
      setHidden($("rm-ic-play"), false);
      setHidden($("rm-ic-pause"), true);
      return;
    }
    const p = st.player || {};
    const quickPickBtn = $("rm-quick-pick");
    if (st.current) {
      $("rm-thumb").hidden = false;
      $("rm-thumb").src = st.current.thumbnail || `https://i.ytimg.com/vi/${st.current.video_id}/hqdefault.jpg`;
      $("rm-title").textContent = st.current.title || st.current.video_id;
      $("rm-artist").textContent = [st.current.added_by ? `由 ${st.current.added_by} 點歌` : "", st.current.artist].filter(Boolean).join(" · ");
      if (quickPickBtn) quickPickBtn.hidden = true;
      syncGuestFollowLyrics(st.current.video_id);
    } else {
      $("rm-thumb").hidden = true;
      $("rm-title").textContent = "尚未點歌";
      $("rm-artist").textContent = "點歌後電視會自動開播";
      if (quickPickBtn) quickPickBtn.hidden = false;
      syncGuestFollowLyrics("");
      clearGuestFollowLyrics("點歌後即時顯示同步歌詞");
    }

    const dur = Number(p.duration || 0);
    const cur = Number(p.current_time || 0);
    const pct = dur > 0 ? Math.min(100, (cur / dur) * 100) : 0;
    $("rm-prog").style.width = `${pct.toFixed(1)}%`;
    const rmScrub = $("rm-scrubber");
    if (rmScrub) {
      rmScrub.disabled = !(st.current && dur > 0);
      rmScrub.max = String(Math.max(1, dur));
      if (!stage.rmScrubDragging) {
        rmScrub.value = String(Math.min(Math.max(1, dur), cur));
        paintSliderFill(rmScrub);
      }
    }
    if (timeTxt) timeTxt.textContent = (st.current && dur > 0) ? `${fmtTime(cur)} / ${fmtTime(dur)}` : "";
    if (!stage.rmScrubDragging) {
      if (curTimeEl) curTimeEl.textContent = (st.current && dur > 0) ? fmtTime(cur) : "0:00";
      if (durTimeEl) durTimeEl.textContent = (st.current && dur > 0) ? fmtTime(dur) : "0:00";
    }

    const isPlaying = !!(st.current && !p.paused && !p.loading_text && !p.autoplay_blocked);
    if (pill) {
      if (!st.host_online) {
        pill.textContent = "電視離線";
        pill.className = "status-pill warn";
      } else if (!st.current) {
        pill.textContent = "電視待機中";
        pill.className = "status-pill";
      } else if (p.loading_text) {
        pill.textContent = p.loading_text;
        pill.className = "status-pill warn";
      } else if (p.autoplay_blocked) {
        pill.textContent = "請按電視 OK／點畫面出聲";
        pill.className = "status-pill warn";
      } else if (p.paused) {
        pill.textContent = "電視已暫停";
        pill.className = "status-pill";
      } else {
        pill.textContent = "● 電視播放中";
        pill.className = "status-pill live";
      }
    }

    const nowMs = performance.now();
    const vv = Math.round(Number(p.vocal_volume || 0));
    if (!stage.rmVocalDragging && nowMs >= stage.rmVocalLockUntil) {
      const rmV = $("rm-vocal-slider");
      rmV.value = String(vv);
      paintSliderFill(rmV);
      $("rm-vocal-pct").textContent = `${vv}%`;
      renderVocalTile("rm", vv);
    }

    const mv = p.muted ? 0 : Math.round(Number(p.master_volume !== undefined ? p.master_volume : 100));
    const mvSlider = $("rm-master-slider");
    if (mvSlider && !stage.rmMasterDragging && nowMs >= stage.rmMasterLockUntil) {
      mvSlider.value = String(mv);
      paintSliderFill(mvSlider);
      $("rm-master-pct").textContent = `${mv}%`;
      $("rm-btn-mute").classList.toggle("muted-on", !!p.muted || mv === 0);
      setHidden($("rm-ic-vol-on"), !!p.muted || mv === 0);
      setHidden($("rm-ic-vol-off"), !(!!p.muted || mv === 0));
      renderVolTile("rm", mv, !!p.muted || mv === 0);
    }

    const semi = Number(p.semitones || 0);
    renderKeyTile("rm", semi);
    setHidden($("rm-ic-play"), isPlaying);
    setHidden($("rm-ic-pause"), !isPlaying);

    const lyrOn = p.lyrics_enabled !== false;
    $("rm-lyrics-toggle").textContent = lyrOn ? "開" : "關";
    $("rm-lyrics-toggle").classList.toggle("active", lyrOn);

    const mvOn = !!p.mv_enabled;
    const mvBtn = $("rm-mv-toggle");
    if (mvBtn) {
      mvBtn.textContent = mvOn ? "開" : "關";
      mvBtn.classList.toggle("active", mvOn);
    }

    const off = Number(p.lyrics_offset || 0);
    const offEl = $("rm-off-val");
    if (offEl) {
      offEl.textContent = off === 0 ? "0.0s" : (off > 0 ? `+${off.toFixed(1)}s` : `${off.toFixed(1)}s`);
    }
  }

  // ==================== STAGE PLAYBACK & CLOSED-LOOP AUDIO-VIDEO SYNC ====================
  function clearMvSyncTimers() {
    clearInterval(stage.mvHandshakeTimer);
    stage.mvHandshakeTimer = null;
    for (const tm of stage.mvFallbackTimers) clearTimeout(tm);
    stage.mvFallbackTimers = [];
  }

  function syncMv(func, args = []) {
    if (!stage.mvOn || !stage.mvIframe || !stage.mvIframe.contentWindow) return;
    try {
      stage.mvIframe.contentWindow.postMessage(
        JSON.stringify({ event: "command", func, args, id: stage.mvId }),
        "https://www.youtube.com"
      );
    } catch (_e) {}
  }

  function postMvHandshake() {
    if (!stage.mvOn || !stage.mvIframe || !stage.mvIframe.contentWindow) return;
    try {
      const win = stage.mvIframe.contentWindow;
      win.postMessage(JSON.stringify({ event: "listening", id: stage.mvId, channel: "widget" }), "https://www.youtube.com");
      win.postMessage(JSON.stringify({ event: "command", func: "addEventListener", args: ["onStateChange"], id: stage.mvId }), "https://www.youtube.com");
    } catch (_e) {}
  }

  function seekMvToAudio(forcePlay = false) {
    if (!stage.mvOn || !stage.mvIframe || !stage.current) return;
    const audioT = engine.instBuf ? engine.getCurrentTime() : 0;
    const now = performance.now();
    stage.mvLastSeekAt = now;
    stage.mvSeekTarget = audioT;
    syncMv("mute");
    if (engine.playing || forcePlay) {
      syncMv("seekTo", [Math.max(0, audioT + stage.mvSeekLead), true]);
      syncMv("playVideo");
    } else {
      syncMv("seekTo", [Math.max(0, audioT), true]);
      syncMv("pauseVideo");
    }
  }

  function handleMvMessage(ev) {
    if (!stage.mvOn || !stage.mvIframe) return;
    if (ev.origin !== "https://www.youtube.com" && ev.origin !== "https://www.youtube-nocookie.com") return;
    let data = ev.data;
    if (typeof data === "string") {
      if (data.charCodeAt(0) !== 123) return;
      try { data = JSON.parse(data); } catch (_e) { return; }
    }
    if (!data || typeof data !== "object") return;
    const now = performance.now();
    if (data.event === "onReady" || data.event === "initialDelivery") {
      const wasReady = stage.mvReady;
      stage.mvReady = true;
      clearInterval(stage.mvHandshakeTimer);
      stage.mvHandshakeTimer = null;
      if (data.info && typeof data.info.currentTime === "number") {
        stage.mvTime = data.info.currentTime;
        stage.mvReportAt = now;
      }
      if (data.info && typeof data.info.playerState === "number") {
        stage.mvState = data.info.playerState;
      }
      if (!wasReady) {
        seekMvToAudio(false);
      }
    } else if (data.event === "infoDelivery" && data.info) {
      stage.mvReady = true;
      clearInterval(stage.mvHandshakeTimer);
      stage.mvHandshakeTimer = null;
      if (typeof data.info.playerState === "number") {
        const prevState = stage.mvState;
        stage.mvState = data.info.playerState;
        // First time video actually begins playing: snap cleanly to Web Audio clock!
        if (prevState !== 1 && stage.mvState === 1 && engine.instBuf) {
          const driftInit = Math.abs((typeof data.info.currentTime === "number" ? data.info.currentTime : stage.mvTime) - engine.getCurrentTime());
          if (driftInit > 0.35 && (now - stage.mvLastSeekAt) > 1200) {
            seekMvToAudio(false);
          }
        }
      }
      if (typeof data.info.currentTime === "number" && Number.isFinite(data.info.currentTime)) {
        const reportedT = data.info.currentTime;
        // Self-calibrate seek lead from actual post-seek landing error (converges to <0.15s on any TV!)
        if (stage.mvSeekTarget >= 0 && (now - stage.mvLastSeekAt) >= 450 && (now - stage.mvLastSeekAt) <= 1800 && stage.mvState === 1 && engine.playing) {
          const landingErr = engine.getCurrentTime() - reportedT; // positive => video landed behind audio
          if (Math.abs(landingErr) < 1.8) {
            stage.mvSeekLead = Math.max(0.04, Math.min(0.55, stage.mvSeekLead + landingErr * 0.35));
          }
          stage.mvSeekTarget = -1;
        }
        stage.mvTime = reportedT;
        stage.mvReportAt = now;
      }
    } else if (data.event === "onStateChange" && typeof data.info === "number") {
      stage.mvState = data.info;
    }
  }

  function runMvSyncTick() {
    if (!stage.mvOn || !stage.mvIframe || !stage.current || !engine.instBuf) return;
    const now = performance.now();
    if (now - stage.lastMvSyncAt < 650) return;
    stage.lastMvSyncAt = now;
    if (!stage.mvReady) return;

    if (!engine.playing) {
      if (stage.mvState === 1) syncMv("pauseVideo");
      return;
    }
    if (stage.mvState === 2 || stage.mvState === 5 || stage.mvState === -1) {
      seekMvToAudio(true);
      return;
    }
    // Closed-loop drift governor while playing (ignores buffering state=3 and enforces 2.2s cooldown)
    if (stage.mvState === 1 && stage.mvReportAt > 0 && (now - stage.mvLastSeekAt) >= 2200) {
      const mvEst = stage.mvTime + Math.max(0, (now - stage.mvReportAt) / 1000);
      const audioT = engine.getCurrentTime();
      const drift = mvEst - audioT;
      if (Math.abs(drift) > 0.40) {
        seekMvToAudio(true);
      }
    }
  }

  function mountMv(forceRemount = false) {
    const host = $("mv-host");
    const wantVid = (stage.mvOn && stage.current) ? stage.current.video_id : "";
    $("mv-wrap").hidden = !wantVid;
    const mainArea = $("stage-main-area");
    if (mainArea) mainArea.classList.toggle("mv-split", !!wantVid);
    if (!wantVid) {
      clearMvSyncTimers();
      host.textContent = "";
      stage.mvIframe = null;
      stage.mvVid = "";
      stage.mvReady = false;
      stage.mvState = -1;
      return;
    }
    // Avoid destroying an already-preloaded iframe for the same song!
    if (!forceRemount && stage.mvIframe && stage.mvVid === wantVid) {
      seekMvToAudio(false);
      return;
    }
    clearMvSyncTimers();
    host.textContent = "";
    stage.mvIframe = null;
    stage.mvVid = wantVid;
    stage.mvId = (stage.mvId || 0) + 1;
    stage.mvReady = false;
    stage.mvState = -1;
    stage.mvTime = 0;
    stage.mvReportAt = 0;
    stage.mvLastSeekAt = 0;
    stage.mvSeekTarget = -1;

    const curT = engine.instBuf ? Math.floor(engine.getCurrentTime()) : 0;
    const qs = [
      "enablejsapi=1",
      `origin=${encodeURIComponent(location.origin)}`,
      "autoplay=1",
      "mute=1",
      "playsinline=1",
      "controls=0",
      "rel=0",
      "modestbranding=1",
      "iv_load_policy=3",
      "disablekb=1",
    ];
    if (curT > 1) qs.push(`start=${curT}`);
    const ifr = el("iframe", {
      src: `https://www.youtube.com/embed/${wantVid}?${qs.join("&")}`,
      allow: "autoplay; encrypted-media",
      referrerpolicy: "strict-origin-when-cross-origin",
    });
    const myId = stage.mvId;
    ifr.addEventListener("load", () => {
      if (stage.mvId !== myId) return;
      postMvHandshake();
      let tries = 0;
      clearInterval(stage.mvHandshakeTimer);
      stage.mvHandshakeTimer = setInterval(() => {
        if (stage.mvId !== myId || stage.mvReady || ++tries > 14) {
          clearInterval(stage.mvHandshakeTimer);
          stage.mvHandshakeTimer = null;
          return;
        }
        postMvHandshake();
      }, 350);
      // Open-loop safety snap if a restricted TV browser strips postMessage replies
      stage.mvFallbackTimers.push(setTimeout(() => {
        if (stage.mvId === myId && !stage.mvReady && engine.instBuf) seekMvToAudio(false);
      }, 850));
      stage.mvFallbackTimers.push(setTimeout(() => {
        if (stage.mvId === myId && !stage.mvReady && engine.instBuf) seekMvToAudio(false);
      }, 2200));
    });
    host.appendChild(ifr);
    stage.mvIframe = ifr;
  }

  function triggerSoloLookahead() {
    const nextUnready = stage.queue.find((q) => !q.cached && !q.presepStarted);
    if (!nextUnready) {
      prefetchNextQueuedSong();
      return;
    }
    nextUnready.presepStarted = true;
    apiJson("/api/separate", { method: "POST", body: { video_id: nextUnready.video_id, mode: "pure" } })
      .then((r) => {
        if (r.ok && r.data && r.data.status === "ready") {
          nextUnready.cached = true;
          nextUnready.audio_ver = r.data.audio_ver || nextUnready.audio_ver || "";
          renderQueueView();
          prefetchNextQueuedSong();
        }
      })
      .catch(() => {});
  }

  async function prefetchNextQueuedSong() {
    if (appState.role === "guest") return;
    const nextItem = (appState.role === "host")
      ? (room.snapshot && Array.isArray(room.snapshot.queue) ? room.snapshot.queue[0] : null)
      : stage.queue[0];
    if (!nextItem || !VIDEO_ID_RE.test(nextItem.video_id || "")) return;
    if (!nextItem.cached && nextItem.sep_status !== "ready") return;
    const vid = nextItem.video_id;

    // 1) Prefetch lyrics JSON into bounded client RAM cache (~5KB gzipped -> 0ms next-song lyrics!)
    if (!lyricsMemCache.has(vid)) {
      apiJson(`/api/lyrics/${vid}?mode=pure`)
        .then((r) => {
          if (r.ok && r.data && r.data.status === "ready" && Array.isArray(r.data.lines) && r.data.lines.length > 0) {
            putLyricsCache(vid, r.data.lines);
          }
        })
        .catch(() => {});
    }

    // 2) Prefetch instrumental MP3 bytes into browser Cache API (~4-6MB -> <120ms instant next-song start!)
    let audioVer = nextItem.audio_ver || "";
    if (!audioVer) {
      const catHit = (stage.catalogItems || []).find((c) => c && c.video_id === vid);
      if (catHit && catHit.audio_ver) audioVer = catHit.audio_ver;
    }
    if (!audioVer) {
      try {
        const st = await apiJson(`/api/status/${vid}?mode=pure`);
        if (st.ok && st.data && st.data.status === "ready") {
          audioVer = st.data.audio_ver || "";
          nextItem.audio_ver = audioVer;
        } else {
          return;
        }
      } catch (_e) {
        return;
      }
    }
    const qv = audioVer ? `?v=${encodeURIComponent(audioVer)}` : "";
    const instPath = `/api/audio/${vid}/pure/instrumental${qv}`;
    if (engine._bufCache.has(instPath) || stemPrefetchInflight.has(instPath)) return;
    const existing = await readStemCache(instPath);
    if (existing) return;
    stemPrefetchInflight.add(instPath);
    try {
      const res = await fetch(instPath, { headers: apiHeaders() });
      if (res.ok) {
        const raw = await res.arrayBuffer();
        await writeStemCache(instPath, raw);
      }
    } catch (_e) {
    } finally {
      stemPrefetchInflight.delete(instPath);
    }
  }

  async function startSong(song) {
    // Hard architectural invariant: Guest Remote NEVER plays audio locally on the phone!
    if (appState.role === "guest") return;
    if (!song || !VIDEO_ID_RE.test(song.video_id)) return;
    // Enrich audio_ver from loaded catalog when available for 0-RTT instant playback
    if (!song.audio_ver) {
      const catHit = (stage.catalogItems || []).find((c) => c && c.video_id === song.video_id);
      if (catHit && catHit.audio_ver) {
        song = { ...song, cached: true, audio_ver: catHit.audio_ver };
      }
    }
    // Single-flight synchronous state commit BEFORE first await prevents double-start & sepPollTimer leaks
    // when WS play_video + broadcast_state arrive back-to-back! (Own stage._startGen decoupled from engine._loadGen!)
    const myStartGen = ++stage._startGen;
    engine._loadGen++;
    clearInterval(stage.sepPollTimer);
    clearInterval(stage.lyricsPollTimer);
    stage.sepPollTimer = null;
    stage.lyricsPollTimer = null;
    engine.stopSources();
    engine.setSemitones(0);
    stage.current = song;
    stage.lyrics = [];
    stage.lyricsOffset = 0.0;
    stage.loadingText = "準備伴奏...";
    setAutoplayBlocked(false);
    stage.renderedTopIdx = -1;
    stage.renderedBotIdx = -1;
    clearWaterfallLyrics();
    $("line-top").textContent = "";
    $("line-bot").textContent = "";
    const rawStageTitle = song.title || song.video_id;
    $("stage-title").textContent = appState.tvFullscreen ? cleanTvTitle(rawStageTitle) : rawStageTitle;
    $("stage-artist").textContent = song.artist || "";
    $("stage-ambient").style.backgroundImage = `url("https://i.ytimg.com/vi/${song.video_id}/hqdefault.jpg")`;
    updatePlayButtons();
    updateStageControls();
    updateStageEmptyAndStandby();
    if (stage.mvOn) mountMv(true);
    if (!appState.tvFullscreen) switchTab("stage");
    updateChrome();
    if (appState.role === "host") sendHostSync();

    try { await engine.ensureContext(); } catch (_e) {}
    if (myStartGen !== stage._startGen || !stage.current || stage.current.video_id !== song.video_id) return;

    const failCurrentSong = (errMsg) => {
      clearInterval(stage.sepPollTimer);
      clearInterval(stage.lyricsPollTimer);
      stage.sepPollTimer = null;
      stage.lyricsPollTimer = null;
      hideLoad();
      showToast(errMsg || "無法播放此曲", true);
      if (stage.current && stage.current.video_id === song.video_id) {
        stage.current = null;
        stage.lyrics = [];
        updatePlayButtons();
        updateStageEmptyAndStandby();
        updateChrome();
        if (appState.role === "host") {
          sendWs({ type: "host_song_failed", video_id: song.video_id, reason: String(errMsg || "播放失敗") });
        }
      }
    };

    const setLoad = (txt, pct) => {
      stage.loadingText = txt;
      $("stage-loading").hidden = false;
      $("stage-loading-text").textContent = txt;
      $("stage-loading-fill").style.width = `${Math.max(5, Math.min(100, pct))}%`;
      if (appState.role === "host") sendHostSync();
    };
    const hideLoad = () => {
      stage.loadingText = "";
      $("stage-loading").hidden = true;
    };

    let lyricsStarted = false;
    const ensureLyricsStarted = () => {
      if (lyricsStarted) return;
      lyricsStarted = true;
      loadLyrics(song.video_id, false);
    };

    const playReadyAudio = async (audioVer, allowFallback = false) => {
      clearInterval(stage.sepPollTimer);
      stage.sepPollTimer = null;
      setLoad("載入音軌", 88);
      // Fire lyrics IN PARALLEL with MP3 download/decode so lyrics render at 0.00s!
      ensureLyricsStarted();
      try {
        const running = await engine.loadAndPlay(song.video_id, audioVer || "");
        if (myStartGen !== stage._startGen || !stage.current || stage.current.video_id !== song.video_id) return true;
        hideLoad();
        setAutoplayBlocked(!running);
        $("scrubber").max = String(Math.max(1, engine.duration));
        $("time-dur").textContent = fmtTime(engine.duration);
        updatePlayButtons();
        mountMv();
        if (appState.role === "solo") triggerSoloLookahead();
        else prefetchNextQueuedSong();
        if (appState.role === "host") sendHostSync();
        updateTvOverlays();
        sendPwaHeartbeat(false);
        return true;
      } catch (_err) {
        if (allowFallback) return false;
        failCurrentSong("音軌載入失敗");
        return true;
      }
    };

    // Fast-path 0-RTT instant playback for cached catalog tracks (falls back cleanly if cache was just evicted)
    if (song.cached && song.audio_ver) {
      const fastOk = await playReadyAudio(song.audio_ver, true);
      if (fastOk || myStartGen !== stage._startGen) return;
    }

    setLoad("準備伴奏", 15);
    const sepRes = await apiJson("/api/separate", {
      method: "POST",
      body: { video_id: song.video_id, mode: "pure" },
    });
    if (myStartGen !== stage._startGen || !stage.current || stage.current.video_id !== song.video_id) return;
    if (!sepRes.ok) {
      failCurrentSong((sepRes.data && sepRes.data.detail) || "無法開始分軌");
      return;
    }

    const handleStatus = async (sd) => {
      if (myStartGen !== stage._startGen || !stage.current || stage.current.video_id !== song.video_id) return;
      if (sd.status === "ready") {
        await playReadyAudio(sd.audio_ver || "", false);
      } else if (sd.status === "error") {
        failCurrentSong(sd.error || sd.stage_text || "分軌失敗");
      } else {
        setLoad(sd.stage_text || "去人聲中", sd.progress || 25);
      }
    };

    if (sepRes.data && sepRes.data.status === "ready") {
      await handleStatus(sepRes.data);
      return;
    }
    await handleStatus(sepRes.data || { status: "running", progress: 15, stage_text: "去人聲中" });
    if (myStartGen !== stage._startGen || !stage.current || stage.current.video_id !== song.video_id) return;
    clearInterval(stage.sepPollTimer);
    stage.sepPollTimer = setInterval(async () => {
      if (myStartGen !== stage._startGen || !stage.current || stage.current.video_id !== song.video_id) {
        clearInterval(stage.sepPollTimer);
        stage.sepPollTimer = null;
        return;
      }
      const st = await apiJson(`/api/status/${song.video_id}?mode=pure`);
      if (st.ok && st.data) await handleStatus(st.data);
    }, 2200);
  }

  async function loadLyrics(videoId, forceAi = false) {
    clearInterval(stage.lyricsPollTimer);
    if (forceAi) {
      lyricsMemCache.delete(videoId);
      stage.lyrics = [];
      stage.renderedTopIdx = -1;
      stage.renderedBotIdx = -1;
      clearWaterfallLyrics();
      $("line-top").textContent = "";
      $("line-bot").textContent = "";
    } else if (lyricsMemCache.has(videoId)) {
      const memLines = lyricsMemCache.get(videoId);
      if (stage.current && stage.current.video_id === videoId && Array.isArray(memLines) && memLines.length > 0) {
        stage.lyrics = memLines;
        stage.lyricsStatusText = "";
        stage.renderedTopIdx = -1;
        stage.renderedBotIdx = -1;
        buildWaterfallLyrics(stage.lyrics);
        updateStageEmptyAndStandby();
        return;
      }
    }
    stage.lyricsStatusText = "正在載入歌詞...";
    updateStageEmptyAndStandby();
    const r = await apiJson("/api/lyrics", {
      method: "POST",
      body: { video_id: videoId, mode: "pure", force_ai: !!forceAi },
    });
    const apply = (d) => {
      if (d && d.status === "ready" && Array.isArray(d.lines) && d.lines.length > 0) {
        putLyricsCache(videoId, d.lines);
      }
      if (!stage.current || stage.current.video_id !== videoId) return;
      if (d && d.status === "ready" && Array.isArray(d.lines) && d.lines.length > 0) {
        clearInterval(stage.lyricsPollTimer);
        stage.lyrics = d.lines;
        stage.lyricsStatusText = "";
        stage.renderedTopIdx = -1;
        stage.renderedBotIdx = -1;
        buildWaterfallLyrics(stage.lyrics);
        updateStageEmptyAndStandby();
      } else if (d && d.status === "error") {
        clearInterval(stage.lyricsPollTimer);
        stage.lyricsStatusText = "純音樂／暫無歌詞";
        updateStageEmptyAndStandby();
      } else if (d && d.stage_text) {
        stage.lyricsStatusText = d.stage_text;
        updateStageEmptyAndStandby();
      }
    };
    if (r.ok && r.data) apply(r.data);
    else if (!r.ok) {
      stage.lyricsStatusText = "暫無歌詞";
      updateStageEmptyAndStandby();
      return;
    }
    if (stage.lyrics.length === 0 && stage.lyricsStatusText !== "純音樂／暫無歌詞") {
      stage.lyricsPollTimer = setInterval(async () => {
        if (!stage.current || stage.current.video_id !== videoId) {
          clearInterval(stage.lyricsPollTimer);
          return;
        }
        const st = await apiJson(`/api/lyrics/${videoId}?mode=pure`);
        if (st.ok && st.data) apply(st.data);
      }, 2500);
    }
  }

  function playNext() {
    if (appState.role === "host") {
      sendWs({ type: "skip_next" });
      return;
    }
    if (stage.queue.length > 0) {
      const nxt = stage.queue.shift();
      updateChrome();
      renderQueueView();
      startSong(nxt);
    } else {
      showToast("歌單已播完");
    }
  }

  engine.onEnded = () => {
    updatePlayButtons();
    if (appState.role === "host") {
      const endedVid = stage.current ? stage.current.video_id : "";
      stage.current = null;
      stage.lyrics = [];
      updateStageEmptyAndStandby();
      sendWs({ type: "host_song_ended", video_id: endedVid });
    } else if (stage.queue.length > 0) {
      playNext();
    }
    sendPwaHeartbeat(false);
  };

  function renderVocalTile(prefix, pct) {
    const v = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
    const tile = $(`btn-${prefix}-vocal-cycle`);
    const lbl = $(`lbl-${prefix}-vocal`);
    const dots = $(`dots-${prefix}-vocal`);
    const modeIdx = v === 0 ? 0 : (v < 95 ? 1 : 2);
    if (tile) {
      tile.classList.toggle("v-guide", modeIdx === 1);
      tile.classList.toggle("v-orig", modeIdx === 2);
    }
    setHidden($(`ic-${prefix}-vocal-off`), modeIdx !== 0);
    setHidden($(`ic-${prefix}-vocal-guide`), modeIdx !== 1);
    setHidden($(`ic-${prefix}-vocal-orig`), modeIdx !== 2);
    if (lbl) {
      lbl.textContent = modeIdx === 0 ? "純伴奏" : (modeIdx === 2 ? "開原唱" : (v === 25 ? "微導唱" : `導唱 ${v}%`));
    }
    if (dots) {
      dots.querySelectorAll("i").forEach((d, i) => d.classList.toggle("on", i === modeIdx));
    }
  }

  function renderVolTile(prefix, pct, muted) {
    const eff = muted ? 0 : Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
    const tile = $(`btn-${prefix}-vol-tile`);
    const lbl = $(`lbl-${prefix}-vol`);
    setHidden($(`ic-${prefix}-tile-vol-on`), eff === 0);
    setHidden($(`ic-${prefix}-tile-vol-off`), eff !== 0);
    if (lbl) lbl.textContent = eff === 0 ? "靜音" : `${eff}%`;
    if (tile) tile.classList.toggle("muted-on", eff === 0);
  }

  function renderKeyTile(prefix, semi) {
    const s = Math.max(-6, Math.min(6, Math.round(Number(semi) || 0)));
    const tile = $(`btn-${prefix}-key-tile`);
    const lbl = $(`lbl-${prefix}-key`);
    if (lbl) lbl.textContent = s === 0 ? "原調" : (s > 0 ? `升 ${s}` : `降 ${Math.abs(s)}`);
    if (tile) tile.classList.toggle("accent-shift", s !== 0);
    const presets = $(`${prefix}-key-presets`);
    if (presets) {
      presets.querySelectorAll("button").forEach((b) => {
        const val = Number(b.dataset.sk !== undefined ? b.dataset.sk : b.dataset.rk);
        b.classList.toggle("on", val === s);
      });
    }
  }

  function closeStageTrays() {
    for (const k of ["vol", "key"]) {
      if ($(`stage-tray-${k}`)) $(`stage-tray-${k}`).hidden = true;
      if ($(`btn-stage-${k}-tile`)) $(`btn-stage-${k}-tile`).classList.remove("open");
    }
  }

  function toggleStageTray(which) {
    const tray = $(`stage-tray-${which}`);
    if (!tray) return;
    const willOpen = tray.hidden;
    closeStageTrays();
    if (willOpen) {
      tray.hidden = false;
      if ($(`btn-stage-${which}-tile`)) $(`btn-stage-${which}-tile`).classList.add("open");
    }
  }

  function closeRmTrays() {
    for (const k of ["vol", "key"]) {
      if ($(`rm-tray-${k}`)) $(`rm-tray-${k}`).hidden = true;
      if ($(`btn-rm-${k}-tile`)) $(`btn-rm-${k}-tile`).classList.remove("open");
    }
  }

  function toggleRmTray(which) {
    const tray = $(`rm-tray-${which}`);
    if (!tray) return;
    const willOpen = tray.hidden;
    closeRmTrays();
    if (willOpen) {
      tray.hidden = false;
      if ($(`btn-rm-${which}-tile`)) $(`btn-rm-${which}-tile`).classList.add("open");
    }
  }

  function setVocalPct(pct) {
    const clamped = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
    engine.setVocalVolume(clamped / 100);
    const vSl = $("vocal-slider");
    vSl.value = String(clamped);
    paintSliderFill(vSl);
    $("vocal-pct").textContent = `${clamped}%`;
    renderVocalTile("stage", clamped);
  }

  function setMasterPct(pct) {
    const clamped = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
    engine.setMasterVolume(clamped / 100);
    updateVolumeUI();
  }

  function updateVolumeUI() {
    const eff = engine.muted ? 0 : Math.round(engine.masterVolume * 100);
    const mSl = $("master-slider");
    mSl.value = String(eff);
    paintSliderFill(mSl);
    $("master-pct").textContent = `${eff}%`;
    $("btn-mute").classList.toggle("muted-on", engine.muted || eff === 0);
    setHidden($("ic-vol-on"), engine.muted || eff === 0);
    setHidden($("ic-vol-off"), !(engine.muted || eff === 0));
    renderVolTile("stage", eff, engine.muted || eff === 0);
  }

  function updatePlayButtons() {
    if (appState.role === "guest") {
      const st = room.snapshot;
      const p = (st && st.player) || {};
      const playing = !!(st && st.current && !p.paused && !p.loading_text && !p.autoplay_blocked);
      setHidden($("mini-ic-play"), playing);
      setHidden($("mini-ic-pause"), !playing);
      setHidden($("rm-ic-play"), playing);
      setHidden($("rm-ic-pause"), !playing);
      return;
    }
    const playing = !!engine.playing;
    setHidden($("ic-play"), playing);
    setHidden($("ic-pause"), !playing);
    setHidden($("mini-ic-play"), playing);
    setHidden($("mini-ic-pause"), !playing);
  }

  function updateStageControls() {
    renderKeyTile("stage", engine.semitones);
    const off = stage.lyricsOffset;
    $("off-val").textContent = off === 0 ? "0.0s" : (off > 0 ? `+${off.toFixed(1)}s` : `${off.toFixed(1)}s`);
    const lyrBtn = $("btn-lyrics-vis");
    if (lyrBtn) {
      lyrBtn.textContent = stage.lyricsVisible ? "開" : "關";
      lyrBtn.classList.toggle("active", stage.lyricsVisible);
    }
    $("btn-mv").classList.toggle("active", stage.mvOn);
    updateStageEmptyAndStandby();
  }

  function spawnDanmaku(text, by = "", color = "#ffffff") {
    if (!text) return;
    const layer = $("stage-danmaku");
    if (!layer) return;
    while (layer.childElementCount >= 16) layer.firstElementChild.remove();
    const lane = stage.danmakuLane % 4;
    stage.danmakuLane++;
    const item = el("div", { className: "danmaku-item", textContent: by ? `${by}：${text}` : String(text) });
    item.style.top = `${8 + lane * 23}%`;
    if (/^#[0-9a-fA-F]{3,6}$/.test(String(color))) item.style.color = color;
    layer.appendChild(item);
    setTimeout(() => { if (item.isConnected) item.remove(); }, 7400);
  }

  // ==================== 60FPS 2-LAYER CLIP-PATH HK KTV LYRICS ====================
  function computeLineProgress(line, now) {
    if (!line) return 0;
    const start = Number(line.start || 0);
    const end = Math.max(start + 0.2, Number(line.end || start + 3));
    if (now <= start) return 0;
    if (now >= end) return 1;
    const words = Array.isArray(line.words) ? line.words : [];
    if (words.length > 0) {
      const vw = (s) => {
        let u = 0;
        for (const ch of String(s || "")) {
          if (/\s/.test(ch)) u += 0.35;
          else if (/[\u3000-\u9fff\uac00-\ud7af\uff00-\uffef]/.test(ch)) u += 1.0;
          else u += 0.56;
        }
        return Math.max(0.4, u);
      };
      const hasSpaces = /\s/.test(line.text || "");
      let totalW = 0;
      const weights = [];
      const gaps = [];
      for (let i = 0; i < words.length; i++) {
        const wt = vw(words[i].word || "");
        let gw = 0;
        if (hasSpaces && i + 1 < words.length) {
          const a = String(words[i].word || "").trim();
          const b = String(words[i + 1].word || "").trim();
          if (a && b) {
            const aCjk = /[\u4e00-\u9fff\u3040-\u30ff]/.test(a[a.length - 1]);
            const bCjk = /[\u4e00-\u9fff\u3040-\u30ff]/.test(b[0]);
            if (!(aCjk && bCjk)) gw = 0.35;
          }
        }
        weights.push(wt);
        gaps.push(gw);
        totalW += wt + gw;
      }
      let acc = 0;
      for (let i = 0; i < words.length; i++) {
        const w = words[i];
        const ws = Number(w.start || 0);
        const we = Math.min(end, Number(w.end || ws + 0.05));
        if (now < ws) return totalW > 0 ? acc / totalW : 0;
        if (now <= we) {
          const frac = Math.max(0, Math.min(1, (now - ws) / Math.max(0.012, we - ws)));
          return totalW > 0 ? (acc + weights[i] * frac) / totalW : 0;
        }
        acc += weights[i] + gaps[i];
      }
      return 1;
    }
    return Math.max(0, Math.min(1, (now - start) / Math.max(0.2, end - start)));
  }

  function fitLineToStage(container) {
    if (!container || !container._baseEl) return;
    const stageEl = $("lyrics-stage");
    const availW = stageEl ? Math.max(0, stageEl.clientWidth - 32) : 0;
    if (availW < 60) return;
    if (container._fittedW === availW) return;
    container.style.transform = "";
    const natW = container._baseEl.getBoundingClientRect().width || container.scrollWidth;
    if (natW > availW) {
      const scale = Math.max(0.48, (availW - 4) / natW);
      container.style.transform = `scale(${scale.toFixed(3)})`;
    }
    container._fittedW = availW;
  }

  const LANG_TAG_RE = /[\(\[（【]\s*(?:(?:國語?|国语?|粵語?|粤语?|普通話|普通话|廣東話|广东话|中文|英文|日文|韓文|韩文|閩南語?|闽南语?|台語|台语|國|国|粵|粤|中|英|日|韓|韩|cantonese|mandarin|english|japanese|korean)(?:\s*[/／・,&＆+＋]\s*(?:國語?|国语?|粵語?|粤语?|普通話|普通话|廣東話|广东话|中文|英文|日文|韓文|韩文|國|国|粵|粤|中|英|日|韓|韩|cantonese|mandarin|english|japanese|korean))*|rap|獨白|独白|念白|口白|和聲|和声|合聲|合声|間奏|间奏)\s*[\)\]）】]/gi;

  function buildLineDom(container, line) {
    container.textContent = "";
    container.style.transform = "";
    container._fittedW = 0;
    const spk = line.speaker || "male";
    container.className = `ktv-line spk-${spk}`;
    const txt = String(line.text || "").replace(LANG_TAG_RE, " ").replace(/\s+/g, " ").trim();
    const baseEl = el("span", { className: "ktv-layer-base", textContent: txt });
    const fillEl = el("span", { className: "ktv-layer-fill", textContent: txt });
    container.appendChild(baseEl);
    container.appendChild(fillEl);
    container._baseEl = baseEl;
    container._fillEl = fillEl;
    container._line = line;
    fitLineToStage(container);
  }

  function paintLineProgress(container, t) {
    if (!container._baseEl || !container._fillEl || !container._line) return;
    fitLineToStage(container);
    const p = computeLineProgress(container._line, t);
    let baseClip;
    let fillClip;
    if (p <= 0) {
      baseClip = "inset(-24px -24px -24px 0%)";
      fillClip = "inset(-24px 100% -24px -24px)";
    } else if (p >= 1) {
      baseClip = "inset(-24px -24px -24px 100%)";
      fillClip = "inset(-24px 0% -24px -24px)";
    } else {
      const lp = (p * 100).toFixed(2);
      const rp = (100 - Number(lp)).toFixed(2);
      baseClip = `inset(-24px -24px -24px ${lp}%)`;
      fillClip = `inset(-24px ${rp}% -24px -24px)`;
    }
    container._baseEl.style.clipPath = baseClip;
    container._fillEl.style.clipPath = fillClip;
  }

  function clearWaterfallLyrics() {
    stage.wfNodes = [];
    stage.wfActiveIdx = -1;
    stage.wfCounterIdx = -1;
    stage.wfNextIdx = -1;
    stage.wfFocusIdx = -1;
    stage.wfManualUntil = 0;
    const wfList = $("wf-list");
    if (wfList) {
      wfList.textContent = "";
      wfList.classList.remove("has-duet");
    }
    const wfEl = $("lyrics-waterfall");
    if (wfEl) wfEl.scrollTop = 0;
  }

  function cleanLyricText(raw) {
    return String(raw || "").replace(LANG_TAG_RE, " ").replace(/\s+/g, " ").trim();
  }

  function visualWeight(s) {
    let u = 0;
    for (const ch of String(s || "")) {
      if (/\s/.test(ch)) u += 0.35;
      else if (/[\u3000-\u9fff\uac00-\ud7af\uff00-\uffef]/.test(ch)) u += 1.0;
      else u += 0.56;
    }
    return Math.max(0.4, u);
  }

  function needsWordGap(a, b) {
    if (!a || !b) return false;
    const lastA = a[a.length - 1];
    const firstB = b[0];
    const aCjk = /[\u4e00-\u9fff\u3040-\u30ff]/.test(lastA);
    const bCjk = /[\u4e00-\u9fff\u3040-\u30ff]/.test(firstB);
    return !(aCjk && bCjk);
  }

  function extractLineTokens(line) {
    const cleanTxt = cleanLyricText(line.text || "");
    const start = Number(line.start || 0);
    const end = Math.max(start + 0.2, Number(line.end || start + 3));
    const rawWords = Array.isArray(line.words) ? line.words : [];
    const cleanedWords = [];
    for (const w of rawWords) {
      const wt = cleanLyricText(w.word || "");
      if (!wt) continue;
      const ws = Number(w.start !== undefined ? w.start : start);
      const we = Math.max(ws + 0.02, Math.min(end, Number(w.end !== undefined ? w.end : ws + 0.08)));
      cleanedWords.push({ text: wt, start: ws, end: we });
    }
    if (cleanedWords.length > 0) {
      // Verify cleaned words did not lose the line text due to stale/partial word arrays
      const joinedW = cleanedWords.map((x) => x.text).join("").replace(/\s+/g, "").toLowerCase();
      const joinedT = cleanTxt.replace(/\s+/g, "").toLowerCase();
      if (!joinedT || joinedW.length >= Math.max(1, Math.floor(joinedT.length * 0.5))) {
        return cleanedWords;
      }
    }
    // Fallback: tokenize cleanTxt into CJK characters / Latin words with visual-weight timing
    const parts = cleanTxt.match(/[\u3000-\u9fff\uac00-\ud7af\uff00-\uffef]|[^\s\u3000-\u9fff\uac00-\ud7af\uff00-\uffef]+/g) || (cleanTxt ? [cleanTxt] : []);
    if (parts.length === 0) return [];
    const weights = parts.map(visualWeight);
    const totalW = weights.reduce((a, b) => a + b, 0) || 1;
    const dur = Math.max(0.2, end - start);
    let acc = 0;
    return parts.map((p, i) => {
      const ws = start + (acc / totalW) * dur;
      acc += weights[i];
      const we = start + (acc / totalW) * dur;
      return { text: p, start: ws, end: Math.max(ws + 0.02, we) };
    });
  }

  function seekToLyricTime(lyricStart) {
    if (!engine.instBuf) return;
    const target = Math.max(0, Math.min(engine.duration || lyricStart, Number(lyricStart || 0) - stage.lyricsOffset));
    stage.wfManualUntil = 0;
    if (engine.playing) {
      engine.startAt(target);
    } else {
      engine.offsetSec = target;
    }
    $("scrubber").value = String(target);
    $("time-cur").textContent = fmtTime(target);
    syncMv("seekTo", [target, true]);
    if (appState.role === "host") sendHostSync();
  }

  function buildWaterfallLyrics(lines) {
    clearWaterfallLyrics();
    const wfList = $("wf-list");
    if (!wfList || !Array.isArray(lines) || lines.length === 0) return;

    const hasDuet = lines.some((l) => l && (l.speaker === "female" || l.speaker === "all"));
    wfList.classList.toggle("has-duet", hasDuet);

    const frag = document.createDocumentFragment();
    const nodes = [];
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const tokens = extractLineTokens(line);
      const spk = line.speaker || "male";
      const lineEl = document.createElement("div");
      lineEl.className = `wf-line spk-${spk} is-upcoming`;
      lineEl.dataset.idx = String(i);
      if (line.duet_track === "counter") lineEl.classList.add("is-counter");

      const wordEls = [];
      const cleanLine = cleanLyricText(line.text || "");
      let scanPos = 0;
      for (let j = 0; j < tokens.length; j++) {
        const tokTxt = tokens[j].text;
        let hadOrigSpace = false;
        if (cleanLine) {
          const foundAt = cleanLine.indexOf(tokTxt, scanPos);
          if (foundAt >= scanPos) {
            if (j > 0 && /\s/.test(cleanLine.slice(scanPos, foundAt))) {
              hadOrigSpace = true;
            }
            scanPos = foundAt + tokTxt.length;
          }
        }
        if (j > 0 && (hadOrigSpace || needsWordGap(tokens[j - 1].text, tokTxt))) {
          lineEl.appendChild(document.createTextNode(" "));
        }
        const sp = document.createElement("span");
        sp.className = "wf-word";
        sp.textContent = tokTxt;
        lineEl.appendChild(sp);
        wordEls.push({
          el: sp,
          start: tokens[j].start,
          end: tokens[j].end,
          state: "",
          pct: -1,
        });
      }

      lineEl.addEventListener("click", () => {
        seekToLyricTime(line.start);
      });

      frag.appendChild(lineEl);
      nodes.push({
        el: lineEl,
        line,
        words: wordEls,
        roleCls: "is-upcoming",
      });
    }
    wfList.appendChild(frag);
    stage.wfNodes = nodes;
    stage.wfActiveIdx = -2;
  }

  function paintWaterfallWords(node, lt) {
    if (!node || !node.words) return;
    for (let i = 0; i < node.words.length; i++) {
      const w = node.words[i];
      if (lt >= w.end) {
        if (w.state !== "done") {
          w.el.className = "wf-word w-done";
          w.el.style.removeProperty("--wp");
          w.state = "done";
          w.pct = 100;
        }
      } else if (lt < w.start) {
        if (w.state !== "pending") {
          w.el.className = "wf-word w-pending";
          w.el.style.removeProperty("--wp");
          w.state = "pending";
          w.pct = 0;
        }
      } else {
        const rawPct = Math.max(0, Math.min(100, ((lt - w.start) / Math.max(0.015, w.end - w.start)) * 100));
        const qPct = Math.round(rawPct * 2) / 2; // 0.5% quantization avoids redundant style recalcs
        if (w.state !== "cur") {
          w.el.className = "wf-word w-cur";
          w.state = "cur";
        }
        if (qPct !== w.pct) {
          w.el.style.setProperty("--wp", `${qPct}%`);
          w.pct = qPct;
        }
      }
    }
  }

  function resetWaterfallWords(node) {
    if (!node || !node.words) return;
    for (let i = 0; i < node.words.length; i++) {
      const w = node.words[i];
      if (w.state !== "") {
        w.el.className = "wf-word";
        w.el.style.removeProperty("--wp");
        w.state = "";
        w.pct = -1;
      }
    }
  }

  function scrollWaterfallToNode(idx, instant = false) {
    const wf = $("lyrics-waterfall");
    if (!wf || wf.hidden || idx < 0 || idx >= stage.wfNodes.length) return;
    if (!instant && performance.now() < stage.wfManualUntil) return;
    const targetEl = stage.wfNodes[idx].el;
    if (!targetEl || wf.clientHeight < 40) return;
    const rawTop = targetEl.offsetTop - wf.clientHeight * 0.35 + targetEl.offsetHeight * 0.5;
    const maxTop = Math.max(0, wf.scrollHeight - wf.clientHeight);
    const clamped = Math.max(0, Math.min(maxTop, rawTop));
    if (Math.abs(wf.scrollTop - clamped) < 2) return;
    try {
      wf.scrollTo({ top: clamped, behavior: instant ? "auto" : "smooth" });
    } catch (_e) {
      wf.scrollTop = clamped;
    }
  }

  function renderWaterfallFrame(lt) {
    const nodes = stage.wfNodes;
    const lines = stage.lyrics;
    if (!nodes || nodes.length === 0 || nodes.length !== lines.length) return;

    const { activeIdx, counterIdx, nextIdx, focusIdx } = resolveActiveLyricState(lines, lt);

    const stateChanged = (
      activeIdx !== stage.wfActiveIdx ||
      counterIdx !== stage.wfCounterIdx ||
      nextIdx !== stage.wfNextIdx ||
      focusIdx !== stage.wfFocusIdx
    );

    if (stateChanged) {
      const wasInitial = (stage.wfActiveIdx === -2);
      stage.wfActiveIdx = activeIdx;
      stage.wfCounterIdx = counterIdx;
      stage.wfNextIdx = nextIdx;
      stage.wfFocusIdx = focusIdx;

      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        let wantCls = "is-upcoming";
        if (i === activeIdx || i === counterIdx) {
          wantCls = "is-active";
        } else if (i === nextIdx) {
          wantCls = "is-next";
        } else if (
          (activeIdx >= 0 && i < activeIdx) ||
          (activeIdx < 0 && nextIdx >= 0 && i < nextIdx) ||
          (activeIdx < 0 && nextIdx < 0)
        ) {
          wantCls = "is-past";
        }

        if (n.roleCls !== wantCls) {
          n.el.classList.remove("is-past", "is-upcoming", "is-next", "is-active");
          n.el.classList.add(wantCls);
          if (n.roleCls === "is-active" && wantCls !== "is-active") {
            resetWaterfallWords(n);
          }
          n.roleCls = wantCls;
        }
      }
      scrollWaterfallToNode(focusIdx, wasInitial);
    }

    if (activeIdx >= 0) paintWaterfallWords(nodes[activeIdx], lt);
    if (counterIdx >= 0) paintWaterfallWords(nodes[counterIdx], lt);
  }

  function renderFrame() {
    if (appState.role === "guest" && appState.activeTab === "stage" && room.snapshot && room.snapshot.current) {
      const p = room.snapshot.player || {};
      const dur = Number(p.duration || 0);
      const isPlaying = !p.paused && !p.loading_text && !p.autoplay_blocked && dur > 0;
      const elapsed = (isPlaying && room.lastSyncAt > 0) ? ((performance.now() - room.lastSyncAt) / 1000) : 0;
      const est = dur > 0 ? Math.min(dur, Number(p.current_time || 0) + elapsed) : Number(p.current_time || 0);
      if (isPlaying && room.lastSyncAt > 0) {
        $("rm-prog").style.width = `${Math.min(100, (est / dur) * 100).toFixed(1)}%`;
        const rmScrub = $("rm-scrubber");
        if (rmScrub && !stage.rmScrubDragging) {
          rmScrub.value = String(est);
          paintSliderFill(rmScrub);
        }
        const tt = $("rm-time-text");
        if (tt && !stage.rmScrubDragging) tt.textContent = `${fmtTime(est)} / ${fmtTime(dur)}`;
        if (!stage.rmScrubDragging) {
          if ($("rm-cur-time")) $("rm-cur-time").textContent = fmtTime(est);
          if ($("rm-dur-time")) $("rm-dur-time").textContent = fmtTime(dur);
        }
      }
      if (stage.rmWfNodes.length > 0 && stage.rmFollowOpen) {
        renderGuestLyricsFrame(est + Number(p.lyrics_offset || 0));
      }
    }
    if (appState.role !== "guest" && stage.current && engine.instBuf) {
      const t = engine.getCurrentTime();
      if (!stage.scrubberDragging) {
        const scEl = $("scrubber");
        scEl.value = String(t);
        paintSliderFill(scEl);
        $("time-cur").textContent = fmtTime(t);
      }
      if (appState.tvFullscreen && engine.duration > 0) {
        const fill = $("tv-progress-fill");
        if (fill) fill.style.width = `${Math.min(100, (t / engine.duration) * 100).toFixed(2)}%`;
      }
      runMvSyncTick();
      const lines = stage.lyrics;
      if (stage.lyricsVisible && lines.length > 0) {
        const lt = t + stage.lyricsOffset;
        if (!appState.tvFullscreen) {
          renderWaterfallFrame(lt);
        } else {
          const firstLine = lines[0];
          const lastLine = lines[lines.length - 1];
          let topIdx = -1;
          let botIdx = -1;
          // Cleanly blank lyric stage during long intro (>5s before first line), outro (>3s after last line),
          // or long silent interludes (>6.5s gap between adjacent lines)!
          if (lt >= firstLine.start - 5.0 && lt <= lastLine.end + 3.0) {
            const stTv = resolveActiveLyricState(lines, lt);
            if (stTv.activeIdx >= 0 && stTv.counterIdx >= 0) {
              // Dual-track simultaneous pair OR cross-sentence natural overlap:
              // preserve slot parity (even=top, odd=bottom) on cross-sentence overlap to avoid mid-line jumps!
              if (stTv.isPair) {
                topIdx = stTv.activeIdx;
                botIdx = stTv.counterIdx;
              } else {
                const evenA = (stTv.activeIdx % 2 === 0);
                topIdx = evenA ? stTv.activeIdx : stTv.counterIdx;
                botIdx = evenA ? stTv.counterIdx : stTv.activeIdx;
              }
            } else if (stTv.activeIdx >= 0) {
              const idx = stTv.activeIdx;
              const cur = lines[idx];
              const nxt = idx + 1 < lines.length ? lines[idx + 1] : null;
              const even = (idx % 2 === 0);
              const nextPreviewOk = nxt && (nxt.start - cur.end <= 6.5 || lt >= nxt.start - 4.5);
              topIdx = even ? idx : (nextPreviewOk ? idx + 1 : -1);
              botIdx = even ? (nextPreviewOk ? idx + 1 : -1) : idx;
            } else if (stTv.nextIdx >= 0) {
              const nIdx = stTv.nextIdx;
              const nLine = lines[nIdx];
              if (lt >= Number(nLine.start || 0) - 4.5) {
                const evenN = (nIdx % 2 === 0);
                const n2 = nIdx + 1 < lines.length ? lines[nIdx + 1] : null;
                const n2Ok = n2 && (Number(n2.start || 0) - Number(nLine.end || 0) <= 6.5);
                topIdx = evenN ? nIdx : (n2Ok ? nIdx + 1 : -1);
                botIdx = evenN ? (n2Ok ? nIdx + 1 : -1) : nIdx;
              }
            }
          }
          const topEl = $("line-top");
          const botEl = $("line-bot");
          if (topIdx !== stage.renderedTopIdx) {
            stage.renderedTopIdx = topIdx;
            if (topIdx >= 0 && topIdx < lines.length) buildLineDom(topEl, lines[topIdx]);
            else { topEl.textContent = ""; topEl._baseEl = null; topEl._fillEl = null; topEl._line = null; }
          }
          if (botIdx !== stage.renderedBotIdx) {
            stage.renderedBotIdx = botIdx;
            if (botIdx >= 0 && botIdx < lines.length) buildLineDom(botEl, lines[botIdx]);
            else { botEl.textContent = ""; botEl._baseEl = null; botEl._fillEl = null; botEl._line = null; }
          }
          if (topIdx >= 0) paintLineProgress(topEl, lt);
          if (botIdx >= 0) paintLineProgress(botEl, lt);
        }
      }
    }
    requestAnimationFrame(renderFrame);
  }

  // ==================== EVENT BINDING ====================
  function bindEvents() {
    $("auth-submit-btn").addEventListener("click", submitInviteCode);
    $("auth-code-input").addEventListener("keydown", (e) => { if (e.key === "Enter") submitInviteCode(); });
    if ($("auth-room-btn")) {
      const joinFromGate = async () => {
        const clean = ($("auth-room-input").value || "").replace(/\s+/g, "");
        if (!ROOM_CODE_RE.test(clean)) {
          $("auth-error").textContent = "請輸入 6 位數字房號";
          return;
        }
        $("auth-error").textContent = "";
        $("auth-room-btn").disabled = true;
        try {
          const ok = await joinRoomByPin(clean);
          if (!ok) $("auth-error").textContent = $("sheet-err").textContent || "找不到此房號";
        } finally {
          $("auth-room-btn").disabled = false;
        }
      };
      $("auth-room-btn").addEventListener("click", joinFromGate);
      $("auth-room-input").addEventListener("keydown", (e) => { if (e.key === "Enter") joinFromGate(); });
    }
    // Pre-unlock AudioContext on very first user gesture on TV/Desktop so incoming remote songs autoplay!
    const preUnlockOnce = () => {
      if (appState.role !== "guest") engine.ensureContext().catch(() => {});
      document.removeEventListener("pointerdown", preUnlockOnce);
      document.removeEventListener("keydown", preUnlockOnce);
    };
    document.addEventListener("pointerdown", preUnlockOnce, { passive: true });
    document.addEventListener("keydown", preUnlockOnce, { passive: true });

    // Bottom nav
    $("nav-search").addEventListener("click", () => switchTab("search"));
    $("nav-stage").addEventListener("click", () => switchTab("stage"));
    $("nav-queue").addEventListener("click", () => switchTab("queue"));
    $("btn-pick-first").addEventListener("click", () => switchTab("search"));

    // Mini player
    $("mini-open-stage").addEventListener("click", () => switchTab("stage"));
    $("mini-play").addEventListener("click", () => {
      if (appState.role === "guest") {
        sendWs({ type: "toggle_pause" });
      } else {
        togglePlayPause();
      }
    });

    // Search (0ms instant local-catalog filter + progressive debounced live YouTube merge)
    $("search-input").addEventListener("input", onSearchInputChanged);
    $("search-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") { clearTimeout(appState.searchTimer); runSearch(); }
    });
    $("search-clear").addEventListener("click", () => {
      $("search-input").value = "";
      $("search-clear").hidden = true;
      onSearchInputChanged();
    });
    $("filter-all").addEventListener("click", () => {
      appState.filterCachedOnly = false;
      $("filter-all").classList.add("active");
      $("filter-cached").classList.remove("active");
      onSearchInputChanged();
    });
    $("filter-cached").addEventListener("click", () => {
      appState.filterCachedOnly = true;
      $("filter-cached").classList.add("active");
      $("filter-all").classList.remove("active");
      onSearchInputChanged();
    });

    // Stage tools
    window.addEventListener("message", handleMvMessage);
    document.addEventListener("pointermove", bumpTvHudActivity, { passive: true });
    $("btn-mv").addEventListener("click", () => {
      stage.mvOn = !stage.mvOn;
      stage.mvUserOverride = true;
      mountMv(true);
      updateStageControls();
      if (appState.role === "host") sendHostSync();
    });
    if ($("btn-tv-local-pick")) {
      $("btn-tv-local-pick").addEventListener("click", () => {
        setTvFullscreen(false);
        switchTab("search");
      });
    }
    $("btn-lyrics-vis").addEventListener("click", () => {
      stage.lyricsVisible = !stage.lyricsVisible;
      updateStageControls();
      if (appState.role === "host") sendHostSync();
    });
    const closeStageTuneModal = () => {
      if ($("stage-tune-modal")) $("stage-tune-modal").hidden = true;
      if ($("btn-lyrics-tune")) $("btn-lyrics-tune").classList.remove("active");
    };
    $("btn-lyrics-tune").addEventListener("click", () => {
      closeStageTrays();
      const m = $("stage-tune-modal");
      if (!m) return;
      const willOpen = m.hidden;
      m.hidden = !willOpen;
      $("btn-lyrics-tune").classList.toggle("active", willOpen);
    });
    if ($("btn-close-stage-tune")) $("btn-close-stage-tune").addEventListener("click", closeStageTuneModal);
    if ($("stage-tune-modal")) {
      $("stage-tune-modal").addEventListener("click", (e) => { if (e.target === $("stage-tune-modal")) closeStageTuneModal(); });
    }
    if ($("btn-stage-vol-tile")) $("btn-stage-vol-tile").addEventListener("click", () => toggleStageTray("vol"));
    if ($("btn-close-stage-vol")) $("btn-close-stage-vol").addEventListener("click", closeStageTrays);
    if ($("btn-stage-key-tile")) $("btn-stage-key-tile").addEventListener("click", () => toggleStageTray("key"));
    if ($("btn-close-stage-key")) $("btn-close-stage-key").addEventListener("click", closeStageTrays);
    if ($("btn-stage-vocal-cycle")) {
      $("btn-stage-vocal-cycle").addEventListener("click", () => {
        closeStageTrays();
        const cur = Math.round(engine.vocalVolume * 100);
        const next = cur === 0 ? 25 : (cur < 95 ? 100 : 0);
        setVocalPct(next);
        if (appState.role === "host") sendHostSync();
        showToast(next === 0 ? "純伴奏" : (next >= 95 ? "開原唱" : "微導唱"));
      });
    }
    if ($("stage-main-area")) {
      $("stage-main-area").addEventListener("click", () => closeStageTrays());
    }
    $("btn-tv-stage").addEventListener("click", () => {
      if (appState.role === "solo") {
        // Turn phone directly into TV fullscreen (and offer K room via sheet if desired)
        setTvFullscreen(true);
      } else {
        setTvFullscreen(!appState.tvFullscreen);
      }
    });
    $("btn-tv-exit").addEventListener("click", () => setTvFullscreen(false));
    if ($("btn-tv-exit-float")) $("btn-tv-exit-float").addEventListener("click", () => setTvFullscreen(false));
    document.addEventListener("fullscreenchange", () => {
      if (!document.fullscreenElement && appState.tvFullscreen && location.pathname !== "/tv") {
        appState.tvFullscreen = false;
        document.body.classList.remove("tv-mode");
        updateStageEmptyAndStandby();
      }
    });

    // Lyrics offset + AI align
    const adjOff = (d) => {
      stage.lyricsOffset = Math.max(-5, Math.min(5, Math.round((stage.lyricsOffset + d) * 10) / 10));
      updateStageControls();
      if (appState.role === "host") sendHostSync();
    };
    $("off-down").addEventListener("click", () => adjOff(-0.2));
    $("off-up").addEventListener("click", () => adjOff(0.2));
    $("off-val").addEventListener("click", () => {
      stage.lyricsOffset = 0;
      updateStageControls();
      if (appState.role === "host") sendHostSync();
    });
    $("btn-ai-align").addEventListener("click", () => {
      if (stage.current) loadLyrics(stage.current.video_id, true);
    });

    // Localhost-only Pillar-3 Verified Lyrics Editor (never shown on public karaoke.xinehub.com)
    const isLocalHost = (location.hostname === "127.0.0.1" || location.hostname === "localhost");
    const editBtn = $("btn-edit-lyrics");
    const editModal = $("lyrics-edit-modal");
    if (isLocalHost && editBtn && editModal) {
      editBtn.hidden = false;
      const closeEditModal = () => { editModal.hidden = true; };
      const openEditModal = async () => {
        if (!stage.current || !stage.current.video_id) {
          showToast("請先播放歌曲", true);
          return;
        }
        $("lyrics-edit-err").textContent = "";
        const curText = (stage.lyrics || []).map((l) => cleanLyricText(l.text || "")).filter(Boolean).join("\n");
        $("lyrics-edit-text").value = curText;
        editModal.hidden = false;
        if (!curText) {
          const r = await apiJson(`/api/lyrics/raw/${stage.current.video_id}?mode=pure`);
          if (r.ok && r.data && typeof r.data.text === "string" && !$("lyrics-edit-text").value) {
            $("lyrics-edit-text").value = r.data.text;
          }
        }
      };
      const saveEditModal = async () => {
        if (!stage.current || !stage.current.video_id) return;
        const vid = stage.current.video_id;
        const rawTxt = ($("lyrics-edit-text").value || "").trim();
        if (!rawTxt) {
          $("lyrics-edit-err").textContent = "請輸入歌詞";
          return;
        }
        $("lyrics-edit-err").textContent = "";
        const saveBtn = $("btn-save-lyrics-edit");
        saveBtn.disabled = true;
        const origLbl = saveBtn.textContent;
        saveBtn.textContent = "對齊中...";
        try {
          const r = await apiJson("/api/lyrics/override", {
            method: "POST",
            body: { video_id: vid, mode: "pure", text: rawTxt },
          });
          if (!r.ok || !r.data || !Array.isArray(r.data.lines) || r.data.lines.length === 0) {
            $("lyrics-edit-err").textContent = (r.data && r.data.detail) || "儲存失敗，請重試";
            return;
          }
          putLyricsCache(vid, r.data.lines);
          if (stage.current && stage.current.video_id === vid) {
            clearInterval(stage.lyricsPollTimer);
            stage.lyrics = r.data.lines;
            stage.lyricsStatusText = "";
            stage.renderedTopIdx = -1;
            stage.renderedBotIdx = -1;
            buildWaterfallLyrics(stage.lyrics);
            updateStageEmptyAndStandby();
          }
          closeEditModal();
          showToast("已鎖定驗證歌詞並完成對齊");
        } finally {
          saveBtn.disabled = false;
          saveBtn.textContent = origLbl;
        }
      };
      editBtn.addEventListener("click", openEditModal);
      $("btn-close-lyrics-edit").addEventListener("click", closeEditModal);
      $("btn-cancel-lyrics-edit").addEventListener("click", closeEditModal);
      editModal.addEventListener("click", (e) => { if (e.target === editModal) closeEditModal(); });
      $("btn-save-lyrics-edit").addEventListener("click", saveEditModal);
    }

    // Waterfall manual scroll yield: never fight the user's thumb while browsing lyrics
    const wfBox = $("lyrics-waterfall");
    if (wfBox) {
      const pauseWfAutoScroll = () => { stage.wfManualUntil = performance.now() + 4000; };
      wfBox.addEventListener("touchstart", pauseWfAutoScroll, { passive: true });
      wfBox.addEventListener("touchmove", pauseWfAutoScroll, { passive: true });
      wfBox.addEventListener("wheel", pauseWfAutoScroll, { passive: true });
    }

    // Audio unlock button & Smart TV remote / full-stage tap unlock
    const unlockBlockedAudio = async () => {
      await engine.ensureContext();
      if (engine.instBuf && !engine.playing) engine.startAt(engine.offsetSec);
      setAutoplayBlocked(false);
      updatePlayButtons();
      if (appState.role === "host") sendHostSync();
    };
    $("btn-unlock-audio").addEventListener("click", unlockBlockedAudio);
    $("lyrics-stage").addEventListener("click", (e) => {
      if (stage.autoplayBlocked && e.target !== $("btn-unlock-audio")) {
        unlockBlockedAudio();
      }
    });

    // Scrubber (single-commit seek: avoids double-start click from pointerup + change, syncs Host immediately!)
    const scrub = $("scrubber");
    let lastSeekCommitAt = 0;
    scrub.addEventListener("pointerdown", () => { stage.scrubberDragging = true; });
    scrub.addEventListener("pointercancel", () => { stage.scrubberDragging = false; });
    scrub.addEventListener("blur", () => { stage.scrubberDragging = false; });
    scrub.addEventListener("input", () => {
      paintSliderFill(scrub);
      $("time-cur").textContent = fmtTime(Number(scrub.value));
    });
    const commitSeek = () => {
      const nowMs = performance.now();
      stage.scrubberDragging = false;
      if (nowMs - lastSeekCommitAt < 80) return;
      lastSeekCommitAt = nowMs;
      const t = Number(scrub.value);
      if (engine.instBuf) {
        stage.wfManualUntil = 0;
        stage.wfActiveIdx = -2;
        if (engine.playing) engine.startAt(t);
        else engine.offsetSec = t;
        syncMv("seekTo", [t, true]);
        if (appState.role === "host") sendHostSync();
      }
    };
    scrub.addEventListener("change", commitSeek);
    scrub.addEventListener("pointerup", commitSeek);

    // Vocal mix slider + presets
    $("vocal-slider").addEventListener("input", (e) => {
      setVocalPct(Number(e.target.value));
      if (appState.role === "host") sendHostSync();
    });
    document.querySelectorAll("[data-vp]").forEach((b) => {
      b.addEventListener("click", () => {
        setVocalPct(Number(b.dataset.vp));
        if (appState.role === "host") sendHostSync();
      });
    });

    // Master volume slider + mute
    $("master-slider").addEventListener("input", (e) => {
      setMasterPct(Number(e.target.value));
      if (appState.role === "host") sendHostSync();
    });
    $("btn-mute").addEventListener("click", () => {
      engine.toggleMute();
      updateVolumeUI();
      if (appState.role === "host") sendHostSync();
    });

    // Pitch + Transport
    const applyStageKey = (nextKey) => {
      if (nextKey !== 0 && !engine.workletLoaded && engine.ctx) {
        showToast("需透過 HTTPS 連線先支援升降 Key", true);
        return;
      }
      engine.setSemitones(nextKey);
      updateStageControls();
      if (appState.role === "host") sendHostSync();
    };
    $("key-down").addEventListener("click", () => applyStageKey(engine.semitones - 1));
    $("key-up").addEventListener("click", () => applyStageKey(engine.semitones + 1));
    document.querySelectorAll("[data-sk]").forEach((b) => {
      b.addEventListener("click", () => applyStageKey(Number(b.dataset.sk)));
    });

    async function togglePlayPause() {
      if (!engine.instBuf) {
        if (stage.current) startSong(stage.current);
        return;
      }
      if (engine.playing) {
        engine.pause();
        syncMv("pauseVideo");
      } else {
        await engine.resume();
        setAutoplayBlocked(!engine.playing);
        if (engine.playing) syncMv("playVideo");
      }
      updatePlayButtons();
      if (appState.role === "host") sendHostSync();
      sendPwaHeartbeat(false);
    }
    $("btn-play").addEventListener("click", togglePlayPause);
    $("btn-replay").addEventListener("click", async () => {
      if (!engine.instBuf) return;
      await engine.ensureContext();
      stage.wfManualUntil = 0;
      stage.wfActiveIdx = -2;
      engine.startAt(0);
      syncMv("seekTo", [0, true]);
      syncMv("playVideo");
      updatePlayButtons();
      if (appState.role === "host") sendHostSync();
    });
    $("btn-next").addEventListener("click", playNext);

    // Guest Remote controls (live-throttled WebSocket + 700ms optimistic lock so sliders respond instantly & never snap back!)
    const rmVoc = $("rm-vocal-slider");
    let lastRmVocSendAt = 0;
    const commitRmVocal = (forceSend) => {
      const v = Math.max(0, Math.min(100, Math.round(Number(rmVoc.value) || 0)));
      const nowMs = performance.now();
      stage.rmVocalLockUntil = nowMs + 700;
      $("rm-vocal-pct").textContent = `${v}%`;
      paintSliderFill(rmVoc);
      renderVocalTile("rm", v);
      if (forceSend || (nowMs - lastRmVocSendAt) >= 80) {
        lastRmVocSendAt = nowMs;
        sendWs({ type: "set_vocal_volume", value: v });
      }
    };
    rmVoc.addEventListener("pointerdown", () => { stage.rmVocalDragging = true; });
    rmVoc.addEventListener("input", () => commitRmVocal(false));
    rmVoc.addEventListener("change", () => { stage.rmVocalDragging = false; commitRmVocal(true); });
    rmVoc.addEventListener("pointerup", () => { stage.rmVocalDragging = false; commitRmVocal(true); });
    rmVoc.addEventListener("pointercancel", () => { stage.rmVocalDragging = false; commitRmVocal(true); });
    if ($("btn-rm-vocal-cycle")) {
      $("btn-rm-vocal-cycle").addEventListener("click", () => {
        closeRmTrays();
        const cur = Math.round(Number(rmVoc.value) || 0);
        const next = cur === 0 ? 25 : (cur < 95 ? 100 : 0);
        rmVoc.value = String(next);
        commitRmVocal(true);
        showToast(next === 0 ? "電視：純伴奏" : (next >= 95 ? "電視：開原唱" : "電視：微導唱"));
      });
    }
    if ($("btn-rm-vol-tile")) $("btn-rm-vol-tile").addEventListener("click", () => toggleRmTray("vol"));
    if ($("btn-close-rm-vol")) $("btn-close-rm-vol").addEventListener("click", closeRmTrays);
    if ($("btn-rm-key-tile")) $("btn-rm-key-tile").addEventListener("click", () => toggleRmTray("key"));
    if ($("btn-close-rm-key")) $("btn-close-rm-key").addEventListener("click", closeRmTrays);
    if ($("rm-eyes-zone")) {
      $("rm-eyes-zone").addEventListener("click", () => closeRmTrays());
    }

    if ($("rm-master-slider")) {
      const rmMas = $("rm-master-slider");
      let lastRmMasSendAt = 0;
      const paintRmMuteIcons = (v, muted) => {
        const isM = !!muted || v <= 0;
        $("rm-btn-mute").classList.toggle("muted-on", isM);
        setHidden($("rm-ic-vol-on"), isM);
        setHidden($("rm-ic-vol-off"), !isM);
      };
      const commitRmMaster = (forceSend, explicitMuted = null) => {
        const v = Math.max(0, Math.min(100, Math.round(Number(rmMas.value) || 0)));
        const muted = explicitMuted !== null ? !!explicitMuted : (v <= 0);
        const nowMs = performance.now();
        stage.rmMasterLockUntil = nowMs + 750;
        $("rm-master-pct").textContent = `${muted ? 0 : v}%`;
        paintSliderFill(rmMas);
        paintRmMuteIcons(v, muted);
        renderVolTile("rm", v, muted);
        if (forceSend || (nowMs - lastRmMasSendAt) >= 80) {
          lastRmMasSendAt = nowMs;
          sendWs({ type: "set_master_volume", value: v, muted });
        }
      };
      rmMas.addEventListener("pointerdown", () => { stage.rmMasterDragging = true; });
      rmMas.addEventListener("input", () => commitRmMaster(false));
      rmMas.addEventListener("change", () => { stage.rmMasterDragging = false; commitRmMaster(true); });
      rmMas.addEventListener("pointerup", () => { stage.rmMasterDragging = false; commitRmMaster(true); });
      rmMas.addEventListener("pointercancel", () => { stage.rmMasterDragging = false; commitRmMaster(true); });

      const stepRmVol = (delta) => {
        const cur = Number(rmMas.value) || 0;
        const next = Math.max(0, Math.min(100, Math.round((cur + delta) / 5) * 5));
        rmMas.value = String(next);
        commitRmMaster(true, next <= 0);
      };
      if ($("rm-vol-down")) $("rm-vol-down").addEventListener("click", () => stepRmVol(-10));
      if ($("rm-vol-up")) $("rm-vol-up").addEventListener("click", () => stepRmVol(10));
      $("rm-btn-mute").addEventListener("click", () => {
        const p = (room.snapshot && room.snapshot.player) || {};
        const nextMuted = !p.muted;
        const vol = Math.max(10, Number(p.master_volume !== undefined ? p.master_volume : 100));
        rmMas.value = String(nextMuted ? 0 : vol);
        commitRmMaster(true, nextMuted);
      });
    }
    if ($("rm-quick-pick")) {
      $("rm-quick-pick").addEventListener("click", () => switchTab("search"));
    }
    if ($("btn-top-next")) {
      $("btn-top-next").addEventListener("click", () => {
        const hasQ = !!(room.snapshot && Array.isArray(room.snapshot.queue) && room.snapshot.queue.length > 0);
        switchTab(hasQ ? "queue" : "search");
      });
    }
    if ($("rm-drawer-lyrics-btn")) {
      $("rm-drawer-lyrics-btn").addEventListener("click", () => {
        stage.rmFollowOpen = !stage.rmFollowOpen;
        if (stage.rmFollowOpen) stage.rmWfActiveIdx = -2;
        renderGuestRemote();
      });
    }
    const closeRmTuneModal = () => {
      if ($("rm-tune-modal")) $("rm-tune-modal").hidden = true;
      if ($("rm-drawer-tune-btn")) $("rm-drawer-tune-btn").classList.remove("active");
    };
    const closeRmDanmakuModal = () => {
      stage.rmDanmakuOpen = false;
      if ($("rm-danmaku-modal")) $("rm-danmaku-modal").hidden = true;
      if ($("rm-drawer-danmaku-btn")) $("rm-drawer-danmaku-btn").classList.remove("active");
    };
    if ($("rm-drawer-tune-btn")) {
      $("rm-drawer-tune-btn").addEventListener("click", () => {
        closeRmTrays();
        const m = $("rm-tune-modal");
        if (!m) return;
        const willOpen = m.hidden;
        if (willOpen) closeRmDanmakuModal();
        m.hidden = !willOpen;
        $("rm-drawer-tune-btn").classList.toggle("active", willOpen);
      });
    }
    if ($("btn-close-rm-tune")) $("btn-close-rm-tune").addEventListener("click", closeRmTuneModal);
    if ($("rm-tune-modal")) {
      $("rm-tune-modal").addEventListener("click", (e) => { if (e.target === $("rm-tune-modal")) closeRmTuneModal(); });
    }
    if ($("rm-drawer-danmaku-btn")) {
      $("rm-drawer-danmaku-btn").addEventListener("click", () => {
        closeRmTrays();
        const m = $("rm-danmaku-modal");
        if (!m) return;
        const willOpen = m.hidden;
        if (willOpen) closeRmTuneModal();
        stage.rmDanmakuOpen = willOpen;
        m.hidden = !willOpen;
        $("rm-drawer-danmaku-btn").classList.toggle("active", willOpen);
        if (willOpen && $("rm-danmaku-in")) {
          setTimeout(() => { try { $("rm-danmaku-in").focus(); } catch (_e) {} }, 60);
        }
      });
    }
    if ($("btn-close-rm-danmaku")) $("btn-close-rm-danmaku").addEventListener("click", closeRmDanmakuModal);
    if ($("rm-danmaku-modal")) {
      $("rm-danmaku-modal").addEventListener("click", (e) => { if (e.target === $("rm-danmaku-modal")) closeRmDanmakuModal(); });
    }
    const applyRmKey = (next) => {
      const clamped = Math.max(-6, Math.min(6, Math.round(Number(next) || 0)));
      renderKeyTile("rm", clamped);
      sendWs({ type: "set_semitones", value: clamped });
    };
    $("rm-key-down").addEventListener("click", () => {
      const cur = Number(room.snapshot?.player?.semitones || 0);
      applyRmKey(cur - 1);
    });
    $("rm-key-up").addEventListener("click", () => {
      const cur = Number(room.snapshot?.player?.semitones || 0);
      applyRmKey(cur + 1);
    });
    document.querySelectorAll("[data-rk]").forEach((b) => {
      b.addEventListener("click", () => applyRmKey(Number(b.dataset.rk)));
    });
    $("rm-replay").addEventListener("click", () => sendWs({ type: "replay" }));
    $("rm-pause").addEventListener("click", () => {
      if (!(room.snapshot && room.snapshot.current) && room.snapshot && Array.isArray(room.snapshot.queue) && room.snapshot.queue.length > 0) {
        sendWs({ type: "skip_next" });
        return;
      }
      sendWs({ type: "toggle_pause" });
    });
    $("rm-skip").addEventListener("click", () => sendWs({ type: "skip_next" }));
    $("rm-lyrics-toggle").addEventListener("click", () => {
      const cur = room.snapshot?.player?.lyrics_enabled !== false;
      sendWs({ type: "set_lyrics_enabled", enabled: !cur });
    });
    if ($("rm-mv-toggle")) {
      $("rm-mv-toggle").addEventListener("click", () => {
        const cur = !!room.snapshot?.player?.mv_enabled;
        sendWs({ type: "set_mv_enabled", enabled: !cur });
      });
    }
    if ($("rm-scrubber")) {
      const rmScrub = $("rm-scrubber");
      let lastRmSeekAt = 0;
      rmScrub.addEventListener("pointerdown", () => { stage.rmScrubDragging = true; });
      rmScrub.addEventListener("pointercancel", () => { stage.rmScrubDragging = false; });
      rmScrub.addEventListener("blur", () => { stage.rmScrubDragging = false; });
      rmScrub.addEventListener("input", () => {
        paintSliderFill(rmScrub);
        const dur = Number(room.snapshot?.player?.duration || 0);
        const tt = $("rm-time-text");
        if (tt && dur > 0) tt.textContent = `${fmtTime(Number(rmScrub.value))} / ${fmtTime(dur)}`;
        if ($("rm-cur-time")) $("rm-cur-time").textContent = fmtTime(Number(rmScrub.value));
      });
      const commitRmSeek = () => {
        const nowMs = performance.now();
        stage.rmScrubDragging = false;
        if (nowMs - lastRmSeekAt < 80) return;
        lastRmSeekAt = nowMs;
        if (room.snapshot && room.snapshot.current) {
          stage.rmWfManualUntil = 0;
          sendWs({ type: "seek", value: Number(rmScrub.value) || 0 });
        }
      };
      rmScrub.addEventListener("change", commitRmSeek);
      rmScrub.addEventListener("pointerup", commitRmSeek);
    }
    if ($("rm-off-down")) {
      const adjRmOff = (delta) => {
        const cur = Number(room.snapshot?.player?.lyrics_offset || 0);
        const next = Math.max(-5, Math.min(5, Math.round((cur + delta) * 10) / 10));
        sendWs({ type: "set_lyrics_offset", value: next });
      };
      $("rm-off-down").addEventListener("click", () => adjRmOff(-0.2));
      $("rm-off-up").addEventListener("click", () => adjRmOff(0.2));
      $("rm-off-val").addEventListener("click", () => sendWs({ type: "set_lyrics_offset", value: 0 }));
    }
    if ($("rm-follow-toggle")) {
      $("rm-follow-toggle").addEventListener("click", () => {
        stage.rmFollowOpen = !stage.rmFollowOpen;
        if (stage.rmFollowOpen) stage.rmWfActiveIdx = -2;
        renderGuestRemote();
      });
    }
    const rmLyrBox = $("rm-lyrics-box");
    if (rmLyrBox) {
      const pauseRmAutoScroll = () => { stage.rmWfManualUntil = performance.now() + 4000; };
      rmLyrBox.addEventListener("touchstart", pauseRmAutoScroll, { passive: true });
      rmLyrBox.addEventListener("touchmove", pauseRmAutoScroll, { passive: true });
      rmLyrBox.addEventListener("wheel", pauseRmAutoScroll, { passive: true });
    }
    document.querySelectorAll("[data-cheer]").forEach((b) => {
      b.addEventListener("click", () => {
        sendWs({ type: "danmaku", text: b.dataset.cheer });
        showToast(`彈幕已發送：${b.dataset.cheer}`);
        closeRmDanmakuModal();
      });
    });
    const sendDm = () => {
      const inp = $("rm-danmaku-in");
      const txt = (inp.value || "").trim();
      if (!txt) return;
      sendWs({ type: "danmaku", text: txt });
      inp.value = "";
      showToast("彈幕已射上電視");
      closeRmDanmakuModal();
    };
    $("rm-danmaku-send").addEventListener("click", sendDm);
    $("rm-danmaku-in").addEventListener("keydown", (e) => { if (e.key === "Enter") sendDm(); });

    // K 房 Modal Sheet (Phone-First Create / Join / Share / Fullscreen TV)
    if ($("btn-top-tv")) {
      $("btn-top-tv").addEventListener("click", async () => {
        if (appState.role === "guest") {
          openRoomSheet();
        } else if (appState.role === "host") {
          setTvFullscreen(true);
        } else {
          await createHostRoom(true);
        }
      });
    }
    if ($("tv-url-hint")) {
      $("tv-url-hint").addEventListener("click", () => {
        const tvUrl = `${location.origin}/tv`;
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(tvUrl).then(() => showToast(`已複製：${tvUrl}`)).catch(() => {});
        }
      });
    }
    $("btn-room-sheet").addEventListener("click", openRoomSheet);
    $("btn-close-sheet").addEventListener("click", closeRoomSheet);
    $("room-modal").addEventListener("click", (e) => { if (e.target === $("room-modal")) closeRoomSheet(); });
    $("btn-create-room").addEventListener("click", () => createHostRoom(false));
    $("btn-join-code").addEventListener("click", () => joinRoomByPin($("join-code-input").value));
    $("join-code-input").addEventListener("keydown", (e) => { if (e.key === "Enter") joinRoomByPin($("join-code-input").value); });
    $("btn-enter-tv").addEventListener("click", () => {
      closeRoomSheet();
      setTvFullscreen(true);
    });
    $("btn-share-room").addEventListener("click", async () => {
      if (!appState.roomUrl) return;
      if (navigator.share) {
        try {
          await navigator.share({ title: `K 房 ${fmtRoomCode(appState.roomCode)}`, url: appState.roomUrl });
          return;
        } catch (_e) {}
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(appState.roomUrl).then(() => showToast("已複製連結")).catch(() => {});
      }
    });
    $("btn-end-room").addEventListener("click", () => leaveOrCloseRoom(true));
    $("btn-sheet-leave").addEventListener("click", () => leaveOrCloseRoom(false));
    $("btn-leave-room").addEventListener("click", () => leaveOrCloseRoom(false));
    $("btn-edit-name").addEventListener("click", openRoomSheet);
    $("btn-save-name").addEventListener("click", () => {
      const v = ($("sheet-name-input").value || "").trim().slice(0, 20);
      if (!v) return;
      appState.nickname = v;
      localStorage.setItem("ktv_nickname", v);
      sendWs({ type: "set_name", name: v });
      updateChrome();
      closeRoomSheet();
    });

    // Resume WS, iOS interrupted AudioContext & WakeLock cleanly on phone wake / tab return
    document.addEventListener("visibilitychange", async () => {
      if (!document.hidden) {
        if (appState.role !== "solo" && !room.connected) {
          connectRoomWs();
        }
        if (appState.role !== "guest" && engine.ctx && (engine.ctx.state === "suspended" || engine.ctx.state === "interrupted")) {
          if (engine.playing && engine.instBuf) {
            const ok = await engine.ensureContext();
            if (ok) {
              engine.startAt(engine.offsetSec);
              updatePlayButtons();
            } else {
              setAutoplayBlocked(true);
            }
          }
        }
        if (appState.role !== "guest" && (engine.playing || appState.role === "host")) {
          engine.syncWakeLock(true);
        }
      }
    });

    // Global Desktop & Smart TV Remote Keyboard Ergonomics
    document.addEventListener("keydown", (e) => {
      if (e.isComposing) return;
      if (stage.autoplayBlocked && (e.key === "Enter" || e.key === " ")) {
        e.preventDefault();
        unlockBlockedAudio();
        return;
      }
      if (e.key === "Escape") {
        closeStageTrays();
        closeRmTrays();
        if (!$("room-modal").hidden) { closeRoomSheet(); return; }
        if ($("stage-tune-modal") && !$("stage-tune-modal").hidden) { closeStageTuneModal(); return; }
        if ($("rm-tune-modal") && !$("rm-tune-modal").hidden) { closeRmTuneModal(); return; }
        if ($("rm-danmaku-modal") && !$("rm-danmaku-modal").hidden) { closeRmDanmakuModal(); return; }
        if ($("lyrics-edit-modal") && !$("lyrics-edit-modal").hidden) { $("lyrics-edit-modal").hidden = true; return; }
      }
      const tag = (e.target && e.target.tagName) ? e.target.tagName.toUpperCase() : "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (e.target && e.target.isContentEditable)) {
        return;
      }
      if (e.key === "/" && !appState.tvFullscreen) {
        e.preventDefault();
        switchTab("search");
        $("search-input").focus();
      } else if (e.key === " " && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (appState.role === "guest") {
          if (room.snapshot && room.snapshot.current) {
            e.preventDefault();
            sendWs({ type: "toggle_pause" });
          }
        } else if (stage.current) {
          e.preventDefault();
          togglePlayPause();
        }
      }
    });
  }

  // ==================== LIVE HEARTBEAT ====================
  let heartbeatTimer = null;
  function sendPwaHeartbeat(leaving = false) {
    if (appState.role === "guest") return;
    if (auth.required && !auth.authenticated) return;
    const vid = (stage.current && VIDEO_ID_RE.test(stage.current.video_id || "")) ? stage.current.video_id : null;
    const payload = {
      client_id: auth.deviceId,
      video_id: vid,
      singing: !!engine.playing && !!vid,
      leaving: !!leaving,
    };
    try {
      fetch("/api/heartbeat", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...apiHeaders() },
        body: JSON.stringify(payload),
        keepalive: !!leaving,
      }).catch(() => {});
    } catch (_e) {}
  }

  function startHeartbeatLoop() {
    if (heartbeatTimer) clearInterval(heartbeatTimer);
    sendPwaHeartbeat(false);
    heartbeatTimer = setInterval(() => sendPwaHeartbeat(false), 15000);
    window.addEventListener("pagehide", () => sendPwaHeartbeat(true));
  }

  // ==================== BOOT ====================
  async function bootApp() {
    updateChrome();
    updateVolumeUI();
    updateStageControls();
    startHeartbeatLoop();

    if (appState.role === "guest") {
      if (!appState.roomKey) {
        // Exchange 6-digit PIN for guest_key BEFORE runSearch so REQUIRE_AUTH=true NAS returns 200!
        const ok = await joinRoomByPin(appState.roomCode);
        if (!ok) {
          const badCode = appState.roomCode;
          appState.role = "solo";
          appState.roomCode = "";
          try { if (location.pathname !== "/m") history.replaceState(null, "", "/m"); } catch (_e) {}
          if (auth.required && !auth.authenticated) {
            showAuthGate(`找不到 K 房 ${fmtRoomCode(badCode)} 或已關閉`);
            return;
          }
          runSearch();
          switchTab("search");
          showToast(`找不到 K 房 ${fmtRoomCode(badCode)} 或已關閉`, true);
          return;
        }
      } else {
        connectRoomWs();
        runSearch();
      }
      if (room.snapshot && room.snapshot.current) switchTab("stage");
      else switchTab("search");
    } else if (location.pathname === "/tv") {
      runSearch();
      // Pure-Web TV Host auto-create room & enter fullscreen TV stage
      let resumed = false;
      try {
        const raw = sessionStorage.getItem("ktv_web_host_v1");
        if (raw) {
          const p = JSON.parse(raw);
          if (p && p.code && p.hostSecret && p.roomKey) {
            const chk = await apiJson(`/api/rooms/${p.code}`, { headers: { "X-Room-Key": p.roomKey } });
            if (chk.ok) {
              appState.role = "host";
              appState.roomCode = p.code;
              appState.hostSecret = p.hostSecret;
              appState.roomKey = p.roomKey;
              appState.roomUrl = p.roomUrl;
              room.snapshot = chk.data.state || null;
              connectRoomWs();
              resumed = true;
            }
          }
        }
      } catch (_e) {}
      if (!resumed) await createHostRoom(true);
      else setTvFullscreen(true);
    } else {
      runSearch();
      // Resume phone-hosted K room if still open in session
      try {
        const raw = sessionStorage.getItem("ktv_web_host_v1");
        if (raw) {
          const p = JSON.parse(raw);
          if (p && p.code && p.hostSecret && p.roomKey) {
            const chk = await apiJson(`/api/rooms/${p.code}`, { headers: { "X-Room-Key": p.roomKey } });
            if (chk.ok) {
              appState.role = "host";
              appState.roomCode = p.code;
              appState.hostSecret = p.hostSecret;
              appState.roomKey = p.roomKey;
              appState.roomUrl = p.roomUrl;
              room.snapshot = chk.data.state || null;
              connectRoomWs();
              updateChrome();
            } else {
              sessionStorage.removeItem("ktv_web_host_v1");
            }
          }
        }
      } catch (_e) {}
      switchTab("search");
    }
  }

  async function init() {
    bindEvents();
    requestAnimationFrame(renderFrame);
    const vr = await apiJson("/api/auth/verify");
    if (vr.ok && vr.data) {
      auth.required = !!vr.data.auth_required;
      auth.authenticated = vr.data.authenticated !== false;
    }
    if (auth.required && !auth.authenticated && appState.role !== "guest") {
      showAuthGate("");
      return;
    }
    await bootApp();
  }

  init();
})();
