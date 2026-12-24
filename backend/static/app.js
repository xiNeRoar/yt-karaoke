(() => {
  "use strict";

  const VIDEO_ID_RE = /^[A-Za-z0-9_-]{11}$/;
  const ROOM_PATH_RE = /^\/r\/([0-9]{4,6})\/?$/;

  const $ = (id) => document.getElementById(id);

  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "className") node.className = v;
      else if (k === "textContent") node.textContent = v;
      else if (k.startsWith("on") && typeof v === "function") {
        node.addEventListener(k.slice(2).toLowerCase(), v);
      } else if (v !== undefined && v !== null) {
        node.setAttribute(k, String(v));
      }
    }
    for (const ch of children) {
      if (typeof ch === "string") node.appendChild(document.createTextNode(ch));
      else if (ch) node.appendChild(ch);
    }
    return node;
  }

  function fmtTime(sec) {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${m}:${String(r).padStart(2, "0")}`;
  }

  function fmtKey(semi) {
    const n = Math.round(Number(semi) || 0);
    if (n === 0) return "原調";
    return n > 0 ? `+${n} Key` : `${n} Key`;
  }

  // -------------------- Toast --------------------
  let toastTimer = null;
  function showToast(msg, isError = false) {
    const t = $("toast");
    if (!t || !msg) return;
    t.textContent = msg;
    t.classList.toggle("error", !!isError);
    t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove("show"), 2600);
  }

  // -------------------- Auth & API Helpers --------------------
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
  const roomCode = routeMatch ? routeMatch[1] : "";
  let roomKey = urlParams.get("k") || "";
  if (roomCode) {
    const skey = `ktv_room_key_${roomCode}`;
    if (roomKey) {
      try {
        sessionStorage.setItem(skey, roomKey);
        if (window.history && history.replaceState) {
          history.replaceState(null, "", location.pathname);
        }
      } catch (_e) {}
    } else {
      try { roomKey = sessionStorage.getItem(skey) || ""; } catch (_e) {}
    }
  }
  const ctx = {
    mode: routeMatch ? "room" : "solo",
    roomCode,
    roomKey,
    nickname: localStorage.getItem("ktv_nickname") || "朋友",
  };

  function apiHeaders(extra = {}) {
    const h = { ...extra };
    if (auth.token) h["X-Karaoke-Token"] = auth.token;
    if (ctx.mode === "room" && ctx.roomCode && ctx.roomKey) {
      h["X-Room-Code"] = ctx.roomCode;
      h["X-Room-Key"] = ctx.roomKey;
    }
    return h;
  }

  async function apiJson(path, opts = {}) {
    const headers = apiHeaders(opts.headers || {});
    if (opts.body && typeof opts.body === "object" && !(opts.body instanceof FormData)) {
      headers["Content-Type"] = "application/json";
      opts = { ...opts, body: JSON.stringify(opts.body) };
    }
    const res = await fetch(path, { ...opts, headers });
    const data = await res.json().catch(() => ({}));
    if (res.status === 401 && data && data.auth_required && ctx.mode === "solo") {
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
    $("solo-view").hidden = true;
    $("room-view").hidden = true;
    $("auth-error").textContent = errText;
  }

  async function submitInviteCode() {
    const code = ($("auth-code-input").value || "").trim();
    if (!code) {
      $("auth-error").textContent = "請先輸入邀請碼";
      return;
    }
    $("auth-submit-btn").disabled = true;
    $("auth-error").textContent = "驗證中...";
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
        showToast("邀請碼啟用成功！");
        startActiveMode();
      } else {
        $("auth-error").textContent = (r.data && r.data.detail) || "邀請碼無效或已達裝置上限";
      }
    } finally {
      $("auth-submit-btn").disabled = false;
    }
  }

  // ==================== PARTY ROOM REMOTE CLIENT ====================
  const roomState = {
    ws: null,
    connected: false,
    reconnectTimer: null,
    reconnectDelay: 1000,
    pingTimer: null,
    snapshot: null,
    filterCachedOnly: false,
    searchTimer: null,
  };

  function sendRoomMsg(payload) {
    if (!roomState.ws || roomState.ws.readyState !== WebSocket.OPEN) {
      showToast("正在重新連線 K 房...", true);
      return false;
    }
    try {
      roomState.ws.send(JSON.stringify(payload));
      return true;
    } catch (_e) {
      return false;
    }
  }

  function connectRoomWs() {
    if (!ctx.roomCode || !ctx.roomKey) {
      showToast("K 房連結缺少驗證金鑰，請重新掃描電視 QR Code", true);
      return;
    }
    if (roomState.ws) {
      try { roomState.ws.close(); } catch (_e) {}
    }
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    // Zero guest_key in WS URL — authenticate cleanly via first-frame JSON auth message!
    const url = `${proto}//${location.host}/ws/room/${ctx.roomCode}`;
    const ws = new WebSocket(url);
    roomState.ws = ws;

    ws.onopen = () => {
      try {
        ws.send(JSON.stringify({ type: "auth", role: "guest", key: ctx.roomKey, name: ctx.nickname }));
      } catch (_e) {}
      roomState.connected = true;
      roomState.reconnectDelay = 1000;
      $("header-sub").textContent = `房號 ${ctx.roomCode} · 已連線`;
      clearInterval(roomState.pingTimer);
      roomState.pingTimer = setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) {
          try { ws.send('{"type":"ping"}'); } catch (_e) {}
        }
      }, 25000);
    };

    ws.onmessage = (ev) => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch (_e) { return; }
      if (!msg || !msg.type) return;
      if (msg.type === "state" && msg.state) {
        roomState.snapshot = msg.state;
        renderRoomState();
        if (msg.toast) showToast(msg.toast);
      } else if (msg.type === "danmaku" && msg.text) {
        showToast(`💬 ${msg.by || "朋友"}：${msg.text}`);
      } else if (msg.type === "room_closed") {
        showToast(msg.reason || "K 房已關閉", true);
        clearTimeout(roomState.reconnectTimer);
        roomState.connected = false;
        $("room-host-pill").textContent = "已關閉";
        $("room-host-pill").className = "status-pill offline";
      }
    };

    ws.onclose = (ev) => {
      roomState.connected = false;
      clearInterval(roomState.pingTimer);
      if (ev.code === 4404 || ev.code === 4403) {
        $("header-sub").textContent = `房號 ${ctx.roomCode} · 已失效`;
        showToast(ev.code === 4404 ? "此 K 房已關閉或不存在" : "房間金鑰無效，請重新掃描 QR Code", true);
        return;
      }
      $("header-sub").textContent = `房號 ${ctx.roomCode} · 重新連線中...`;
      clearTimeout(roomState.reconnectTimer);
      roomState.reconnectTimer = setTimeout(() => {
        if (ctx.mode === "room") connectRoomWs();
      }, roomState.reconnectDelay);
      roomState.reconnectDelay = Math.min(8000, roomState.reconnectDelay * 1.6);
    };
  }

  function renderRoomState() {
    const snap = roomState.snapshot;
    if (!snap) return;

    const hostPill = $("room-host-pill");
    if (snap.host_online) {
      hostPill.textContent = "📺 電視主機在線";
      hostPill.className = "status-pill online";
    } else {
      hostPill.textContent = "⏳ 等待電視主機連線";
      hostPill.className = "status-pill offline";
    }
    $("room-peers-pill").textContent = `${snap.guest_count || 0} 位朋友 · 房號 ${snap.code}`;

    const cur = snap.current;
    const thumb = $("room-now-thumb");
    if (cur && cur.video_id) {
      $("room-now-title").textContent = cur.title || cur.video_id;
      $("room-now-artist").textContent = cur.artist ? `${cur.artist} · ${cur.added_by || "房主"}點歌` : `${cur.added_by || "房主"}點歌`;
      thumb.src = cur.thumbnail || `https://i.ytimg.com/vi/${cur.video_id}/hqdefault.jpg`;
      thumb.hidden = false;
    } else {
      $("room-now-title").textContent = "等待播放歌曲...";
      $("room-now-artist").textContent = "撳「🔍 搜歌點歌」揀歌即刻喺電視開唱";
      thumb.hidden = true;
    }

    const p = snap.player || {};
    const pct = p.duration > 0 ? Math.min(100, Math.max(0, (p.current_time / p.duration) * 100)) : 0;
    $("room-progress-fill").style.width = `${pct.toFixed(1)}%`;

    const vv = Number(p.vocal_volume || 0);
    $("room-vocal-slider").value = String(vv);
    $("room-vocal-val").textContent = vv === 0 ? "純伴奏 0%" : (vv >= 95 ? "原唱 100%" : `導唱 ${vv}%`);
    [0, 25, 100].forEach((m) => {
      const btn = $(`rmix-${m}`);
      if (btn) btn.classList.toggle("active", Math.abs(vv - m) <= 4);
    });

    $("room-key-val").textContent = fmtKey(p.semitones || 0);
    $("room-pause-icon").textContent = p.paused ? "▶" : "⏸";
    $("room-pause-txt").textContent = p.paused ? "繼續" : "暫停";
    const lyrBtn = $("room-btn-lyrics");
    lyrBtn.textContent = p.lyrics_enabled !== false ? "KTV 歌詞：開" : "KTV 歌詞：關";
    lyrBtn.classList.toggle("active", p.lyrics_enabled !== false);

    // Render queue
    const q = Array.isArray(snap.queue) ? snap.queue : [];
    $("room-q-count").textContent = String(q.length);
    const qList = $("room-queue-list");
    qList.textContent = "";
    if (q.length === 0) {
      qList.appendChild(el("div", { className: "empty-state", textContent: "未有排隊歌曲，撳右上角「+ 去點歌」加入！" }));
      return;
    }
    q.forEach((item, idx) => {
      let badgeEl;
      if (item.sep_status === "ready" || item.cached) {
        badgeEl = el("span", { className: "badge-ready", textContent: "⚡ 已就緒" });
      } else if (item.sep_status === "running" || item.sep_status === "queued") {
        badgeEl = el("span", { className: "badge-proc", textContent: `🔄 背景拆軌 ${item.sep_progress || 5}%` });
      } else if (item.sep_status === "error") {
        badgeEl = el("span", { className: "badge-yt", textContent: "⚠️ 處理失敗" });
      } else {
        badgeEl = el("span", { textContent: "⏳ 等待拆軌" });
      }
      const acts = [];
      if (idx > 0) {
        acts.push(el("button", {
          className: "act-btn primary",
          type: "button",
          textContent: "插播",
          onClick: () => sendRoomMsg({ type: "queue_promote", uid: item.uid }),
        }));
      } else {
        acts.push(el("span", { className: "badge-ready", textContent: "下首" }));
      }
      acts.push(el("button", {
        className: "act-btn",
        type: "button",
        textContent: "✕",
        onClick: () => sendRoomMsg({ type: "queue_remove", uid: item.uid }),
      }));

      qList.appendChild(el("div", { className: "song-item" }, [
        el("img", { className: "song-thumb", src: item.thumbnail || `https://i.ytimg.com/vi/${item.video_id}/hqdefault.jpg`, alt: "", loading: "lazy" }),
        el("div", { className: "song-info" }, [
          el("div", { className: "song-title", textContent: `${idx + 1}. ${item.title}` }),
          el("div", { className: "song-sub" }, [
            el("span", { textContent: item.added_by || "朋友" }),
            "·",
            badgeEl,
          ]),
        ]),
        el("div", { className: "song-actions" }, acts),
      ]));
    });
  }

  async function runRoomSearch() {
    const q = ($("room-search-input").value || "").trim();
    const statusEl = $("room-search-status");
    statusEl.textContent = q ? "搜尋歌庫及 YouTube 中..." : "載入現有歌庫...";
    const params = new URLSearchParams({
      q,
      youtube: roomState.filterCachedOnly ? "0" : "1",
      limit: (!q || roomState.filterCachedOnly) ? "500" : "24",
    });
    const res = await apiJson(`/api/search?${params.toString()}`);
    const list = $("room-search-list");
    list.textContent = "";
    if (!res.ok) {
      statusEl.textContent = (res.data && res.data.detail) || "搜尋失敗，請重試";
      return;
    }
    const items = (res.data && res.data.items) || [];
    statusEl.textContent = q
      ? `搵到 ${items.length} 首相關歌曲（點選後自動加入歌單並背景預拆軌）`
      : `歌庫共 ${items.length} 首即唱歌曲（打字可搜全個 YouTube）`;

    if (items.length === 0) {
      list.appendChild(el("div", { className: "empty-state", textContent: "搵唔到相關歌曲，試下輸入其他關鍵字或貼 YouTube 網址" }));
      return;
    }
    for (const it of items) {
      const badge = it.cached
        ? el("span", { className: "badge-ready", textContent: "⚡ 歌庫即唱" })
        : el("span", { className: "badge-yt", textContent: "▶ YouTube 新歌" });
      const subParts = [];
      if (it.artist) subParts.push(el("span", { textContent: it.artist }));
      if (it.duration_text) subParts.push(el("span", { textContent: it.duration_text }));
      subParts.push(badge);

      list.appendChild(el("div", { className: "song-item" }, [
        el("img", { className: "song-thumb", src: it.thumbnail, alt: "", loading: "lazy" }),
        el("div", { className: "song-info" }, [
          el("div", { className: "song-title", textContent: it.title }),
          el("div", { className: "song-sub" }, subParts),
        ]),
        el("div", { className: "song-actions" }, [
          el("button", {
            className: "act-btn",
            type: "button",
            textContent: "插播",
            onClick: () => {
              if (sendRoomMsg({
                type: "queue_add",
                video_id: it.video_id,
                title: it.title,
                artist: it.artist,
                duration: it.duration || 0,
                play_next: true,
              })) {
                switchRoomSubTab("remote");
              }
            },
          }),
          el("button", {
            className: "act-btn primary",
            type: "button",
            textContent: "+ 點歌",
            onClick: () => {
              if (sendRoomMsg({
                type: "queue_add",
                video_id: it.video_id,
                title: it.title,
                artist: it.artist,
                duration: it.duration || 0,
                play_next: false,
              })) {
                switchRoomSubTab("remote");
              }
            },
          }),
        ]),
      ]));
    }
  }

  function switchRoomSubTab(tab) {
    const isRemote = tab === "remote";
    $("rpanel-remote").hidden = !isRemote;
    $("rpanel-search").hidden = isRemote;
    $("rtab-remote").classList.toggle("active", isRemote);
    $("rtab-search").classList.toggle("active", !isRemote);
    if (!isRemote && $("room-search-list").children.length === 0) {
      runRoomSearch();
    }
  }

  // ==================== SOLO MOBILE KARAOKE ENGINE (iOS Safari Safe) ====================
  class SoloAudioEngine {
    constructor() {
      this.ctx = null;
      this.workletReady = false;
      this.pitchNode = null;
      this.instGain = null;
      this.vocalGain = null;
      this.instSource = null;
      this.vocalSource = null;
      this.instBuf = null;
      this.vocalBuf = null;
      this.bufCache = new Map(); // videoId -> { instBuf, vocalBuf }
      this.playing = false;
      this.startCtxTime = 0;
      this.offsetSec = 0;
      this.duration = 0;
      this.vocalVolume = 0;
      this.semitones = 0;
      this.onEnded = null;
      this._endGuard = 0;
    }

    async ensureContext() {
      if (!this.ctx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        this.ctx = new AC();
        this.instGain = this.ctx.createGain();
        this.vocalGain = this.ctx.createGain();
        this.instGain.gain.value = 1.0;
        this.vocalGain.gain.value = this.vocalVolume / 100;

        try {
          if (this.ctx.audioWorklet) {
            await this.ctx.audioWorklet.addModule("/static/pitch-worklet.js");
            this.pitchNode = new AudioWorkletNode(this.ctx, "karaoke-pitch-processor", {
              numberOfInputs: 1,
              numberOfOutputs: 1,
              outputChannelCount: [2],
            });
            this.instGain.connect(this.pitchNode);
            this.vocalGain.connect(this.pitchNode);
            this.pitchNode.connect(this.ctx.destination);
            this.workletReady = true;
          }
        } catch (_e) {
          this.pitchNode = null;
          this.workletReady = false;
        }
        if (!this.workletReady) {
          this.instGain.connect(this.ctx.destination);
          this.vocalGain.connect(this.ctx.destination);
        }
      }
      if (this.ctx.state === "suspended") {
        await this.ctx.resume();
      }
    }

    stopSources() {
      this._endGuard += 1;
      for (const s of [this.instSource, this.vocalSource]) {
        if (s) {
          try { s.onended = null; s.stop(); } catch (_e) {}
          try { s.disconnect(); } catch (_e) {}
        }
      }
      this.instSource = null;
      this.vocalSource = null;
      this.playing = false;
    }

    getCurrentTime() {
      if (!this.ctx) return this.offsetSec;
      if (!this.playing) return this.offsetSec;
      const t = (this.ctx.currentTime - this.startCtxTime) + this.offsetSec;
      return Math.max(0, Math.min(this.duration || t, t));
    }

    setVocalVolume(pct) {
      this.vocalVolume = Math.max(0, Math.min(100, Number(pct) || 0));
      if (this.vocalGain && this.ctx) {
        this.vocalGain.gain.setTargetAtTime(this.vocalVolume / 100, this.ctx.currentTime, 0.02);
      }
    }

    setSemitones(semi) {
      this.semitones = Math.max(-6, Math.min(6, Math.round(Number(semi) || 0)));
      if (this.pitchNode && this.ctx) {
        const param = this.pitchNode.parameters.get("semitones");
        if (param) param.setValueAtTime(this.semitones, this.ctx.currentTime);
      }
    }

    async fetchDecodeStem(url) {
      const res = await fetch(url, { headers: apiHeaders() });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const ab = await res.arrayBuffer();
      if (!ab || ab.byteLength < 8192) throw new Error("Empty audio");
      return await this.ctx.decodeAudioData(ab);
    }

    async loadAndPlay(videoId, audioVer = "") {
      await this.ensureContext();
      this.stopSources();
      this.offsetSec = 0;
      const vq = audioVer ? `?v=${encodeURIComponent(audioVer)}` : "";

      let cached = this.bufCache.get(videoId);
      if (!cached) {
        const instBuf = await this.fetchDecodeStem(`/api/audio/${videoId}/pure/instrumental${vq}`);
        cached = { instBuf, vocalBuf: null };
        this.bufCache.set(videoId, cached);
        if (this.bufCache.size > 4) {
          const oldestKey = this.bufCache.keys().next().value;
          if (oldestKey !== videoId) this.bufCache.delete(oldestKey);
        }
      }
      this.instBuf = cached.instBuf;
      this.vocalBuf = cached.vocalBuf;
      this.duration = this.instBuf.duration;
      this.playFrom(0);

      // Hot-attach vocals stem in background without delaying start!
      if (!cached.vocalBuf) {
        const curVid = videoId;
        this.fetchDecodeStem(`/api/audio/${curVid}/pure/vocals${vq}`)
          .then((vBuf) => {
            cached.vocalBuf = vBuf;
            if (soloState.current && soloState.current.video_id === curVid) {
              this.vocalBuf = vBuf;
              if (this.playing && !this.vocalSource && this.ctx) {
                const pos = this.getCurrentTime();
                if (pos < vBuf.duration - 0.1) {
                  const vs = this.ctx.createBufferSource();
                  vs.buffer = vBuf;
                  vs.connect(this.vocalGain);
                  vs.start(this.ctx.currentTime, pos);
                  this.vocalSource = vs;
                }
              }
            }
          })
          .catch(() => {});
      }
    }

    playFrom(sec) {
      if (!this.ctx || !this.instBuf) return;
      this.stopSources();
      const pos = Math.max(0, Math.min(Math.max(0, this.duration - 0.05), Number(sec) || 0));
      const guard = ++this._endGuard;

      if (this.pitchNode) {
        try { this.pitchNode.port.postMessage({ type: "reset", semitones: this.semitones }); } catch (_e) {}
      }

      const t0 = this.ctx.currentTime + 0.02;
      const isrc = this.ctx.createBufferSource();
      isrc.buffer = this.instBuf;
      isrc.connect(this.instGain);
      isrc.onended = () => {
        if (guard === this._endGuard && this.playing) {
          this.playing = false;
          this.offsetSec = this.duration;
          if (typeof this.onEnded === "function") this.onEnded();
        }
      };
      isrc.start(t0, pos);
      this.instSource = isrc;

      if (this.vocalBuf && pos < this.vocalBuf.duration - 0.05) {
        const vsrc = this.ctx.createBufferSource();
        vsrc.buffer = this.vocalBuf;
        vsrc.connect(this.vocalGain);
        vsrc.start(t0, pos);
        this.vocalSource = vsrc;
      }

      this.startCtxTime = t0;
      this.offsetSec = pos;
      this.playing = true;
    }

    pause() {
      if (!this.playing) return;
      this.offsetSec = this.getCurrentTime();
      this.stopSources();
    }

    togglePlay() {
      if (!this.instBuf) return false;
      if (this.playing) {
        this.pause();
      } else {
        this.playFrom(this.offsetSec >= this.duration - 0.2 ? 0 : this.offsetSec);
      }
      return this.playing;
    }
  }

  const soloEngine = new SoloAudioEngine();
  const soloState = {
    current: null,
    queue: [],
    lyrics: [],
    lyricsOffset: 0.0,
    mvOn: false,
    mvIframe: null,
    lastMvSyncAt: 0,
    filterCachedOnly: false,
    searchTimer: null,
    sepPollTimer: null,
    lyricsPollTimer: null,
    renderedTopIdx: -1,
    renderedBotIdx: -1,
    scrubberDragging: false,
  };

  soloEngine.onEnded = () => {
    $("solo-btn-play").textContent = "▶";
    syncMvCommand("pauseVideo");
    if (soloState.queue.length > 0) {
      soloPlayNext();
    }
  };

  function syncMvCommand(func, args = []) {
    if (!soloState.mvOn || !soloState.mvIframe || !soloState.mvIframe.contentWindow) return;
    try {
      soloState.mvIframe.contentWindow.postMessage(
        JSON.stringify({ event: "command", func, args }),
        "https://www.youtube.com"
      );
    } catch (_e) {}
  }

  function mountSoloMvIframe() {
    const host = $("solo-mv-frame-host");
    host.textContent = "";
    soloState.mvIframe = null;
    if (!soloState.mvOn || !soloState.current) return;
    const vid = soloState.current.video_id;
    const ifr = el("iframe", {
      src: `https://www.youtube.com/embed/${vid}?enablejsapi=1&autoplay=1&mute=1&playsinline=1&controls=0&rel=0`,
      allow: "autoplay; encrypted-media",
      referrerpolicy: "strict-origin-when-cross-origin",
    });
    host.appendChild(ifr);
    soloState.mvIframe = ifr;
  }

  function switchSoloSubTab(tab) {
    $("spanel-stage").hidden = tab !== "stage";
    $("spanel-search").hidden = tab !== "search";
    $("spanel-queue").hidden = tab !== "queue";
    $("stab-stage").classList.toggle("active", tab === "stage");
    $("stab-search").classList.toggle("active", tab === "search");
    $("stab-queue").classList.toggle("active", tab === "queue");
    if (tab === "search" && $("solo-search-list").children.length === 0) {
      runSoloSearch();
    }
    if (tab === "queue") renderSoloQueue();
  }

  function renderSoloQueue() {
    $("solo-q-count").textContent = String(soloState.queue.length);
    const list = $("solo-queue-list");
    list.textContent = "";
    if (soloState.queue.length === 0) {
      list.appendChild(el("div", { className: "empty-state", textContent: "待唱清單空白，去「🔍 搜歌點歌」揀幾首排隊啦！" }));
      return;
    }
    soloState.queue.forEach((it, idx) => {
      const badge = it.cached
        ? el("span", { className: "badge-ready", textContent: "⚡ 已就緒" })
        : el("span", { className: "badge-proc", textContent: it.presepStarted ? "🔄 背景準備中" : "⏳ 待處理" });
      list.appendChild(el("div", { className: "song-item" }, [
        el("img", { className: "song-thumb", src: it.thumbnail || `https://i.ytimg.com/vi/${it.video_id}/hqdefault.jpg`, alt: "", loading: "lazy" }),
        el("div", { className: "song-info" }, [
          el("div", { className: "song-title", textContent: `${idx + 1}. ${it.title}` }),
          el("div", { className: "song-sub" }, [el("span", { textContent: it.artist || "" }), badge]),
        ]),
        el("div", { className: "song-actions" }, [
          el("button", {
            className: "act-btn primary",
            type: "button",
            textContent: "即唱",
            onClick: () => {
              const picked = soloState.queue.splice(idx, 1)[0];
              renderSoloQueue();
              soloStartSong(picked);
            },
          }),
          el("button", {
            className: "act-btn",
            type: "button",
            textContent: "✕",
            onClick: () => {
              soloState.queue.splice(idx, 1);
              renderSoloQueue();
            },
          }),
        ]),
      ]));
    });
  }

  function triggerSoloLookahead() {
    const nextUnready = soloState.queue.find((q) => !q.cached && !q.presepStarted);
    if (!nextUnready) return;
    nextUnready.presepStarted = true;
    apiJson("/api/separate", { method: "POST", body: { video_id: nextUnready.video_id, mode: "pure" } })
      .then((r) => {
        if (r.ok && r.data && r.data.status === "ready") {
          nextUnready.cached = true;
          renderSoloQueue();
        }
      })
      .catch(() => {});
  }

  async function soloStartSong(song) {
    if (!song || !VIDEO_ID_RE.test(song.video_id)) return;
    // Unlock iOS AudioContext synchronously inside user gesture chain!
    try { await soloEngine.ensureContext(); } catch (_e) {}

    clearInterval(soloState.sepPollTimer);
    clearInterval(soloState.lyricsPollTimer);
    soloState.current = song;
    soloState.lyrics = [];
    soloState.lyricsOffset = 0.0;
    soloState.renderedTopIdx = -1;
    soloState.renderedBotIdx = -1;
    $("solo-off-val").textContent = "0.0s";
    $("solo-title").textContent = song.title || song.video_id;
    $("solo-artist").textContent = song.artist || "YouTube AI 伴奏";
    $("solo-ambient-bg").style.backgroundImage = `url("https://i.ytimg.com/vi/${song.video_id}/hqdefault.jpg")`;
    $("solo-lyrics-lines").hidden = true;
    $("solo-lyrics-hint").hidden = false;
    $("solo-lyrics-hint").textContent = "載入歌詞與伴奏中...";
    switchSoloSubTab("stage");

    const showLoad = (txt, pct) => {
      $("solo-loading-bar").hidden = false;
      $("solo-loading-text").textContent = txt;
      $("solo-loading-fill").style.width = `${Math.max(5, Math.min(100, pct))}%`;
    };
    const hideLoad = () => { $("solo-loading-bar").hidden = true; };

    showLoad("檢查伴奏快取中...", 15);
    const sepRes = await apiJson("/api/separate", {
      method: "POST",
      body: { video_id: song.video_id, mode: "pure" },
    });
    if (!sepRes.ok) {
      hideLoad();
      showToast((sepRes.data && sepRes.data.detail) || "無法啟動 AI 分軌，請稍後再試", true);
      return;
    }

    const waitReadyAndPlay = async (statusData) => {
      if (soloState.current?.video_id !== song.video_id) return;
      if (statusData.status === "ready") {
        clearInterval(soloState.sepPollTimer);
        showLoad("串流載入純伴奏中...", 88);
        try {
          await soloEngine.loadAndPlay(song.video_id, statusData.audio_ver || "");
          hideLoad();
          $("solo-btn-play").textContent = "⏸";
          $("solo-scrubber").max = String(Math.max(1, soloEngine.duration));
          $("solo-time-dur").textContent = fmtTime(soloEngine.duration);
          mountSoloMvIframe();
          soloLoadLyrics(song.video_id, false);
          triggerSoloLookahead();
        } catch (err) {
          hideLoad();
          showToast(`音軌載入失敗：${err.message || err}`, true);
        }
      } else if (statusData.status === "error") {
        clearInterval(soloState.sepPollTimer);
        hideLoad();
        showToast(statusData.error || statusData.stage_text || "伴奏生成失敗", true);
      } else {
        showLoad(statusData.stage_text || "AI 分離純伴奏中...", statusData.progress || 25);
      }
    };

    if (sepRes.data && sepRes.data.status === "ready") {
      await waitReadyAndPlay(sepRes.data);
      return;
    }
    await waitReadyAndPlay(sepRes.data || { status: "running", progress: 15, stage_text: "AI 分離純伴奏中..." });
    soloState.sepPollTimer = setInterval(async () => {
      if (soloState.current?.video_id !== song.video_id) {
        clearInterval(soloState.sepPollTimer);
        return;
      }
      const st = await apiJson(`/api/status/${song.video_id}?mode=pure`);
      if (st.ok && st.data) await waitReadyAndPlay(st.data);
    }, 2200);
  }

  async function soloLoadLyrics(videoId, forceAi = false) {
    clearInterval(soloState.lyricsPollTimer);
    if (forceAi) {
      soloState.lyrics = [];
      soloState.renderedTopIdx = -1;
      soloState.renderedBotIdx = -1;
      $("solo-lyrics-lines").hidden = true;
      $("solo-lyrics-hint").hidden = false;
      $("solo-lyrics-hint").textContent = "AI 重新對齊歌詞中...";
    }
    const r = await apiJson("/api/lyrics", {
      method: "POST",
      body: { video_id: videoId, mode: "pure", force_ai: !!forceAi },
    });
    const apply = (d) => {
      if (soloState.current?.video_id !== videoId) return;
      if (d && d.status === "ready" && Array.isArray(d.lines) && d.lines.length > 0) {
        clearInterval(soloState.lyricsPollTimer);
        soloState.lyrics = d.lines;
        soloState.renderedTopIdx = -1;
        soloState.renderedBotIdx = -1;
        $("solo-lyrics-hint").hidden = true;
        $("solo-lyrics-lines").hidden = false;
      } else if (d && d.status === "error") {
        clearInterval(soloState.lyricsPollTimer);
        $("solo-lyrics-hint").textContent = d.stage_text || "暫未找到此曲同步歌詞";
      } else if (d) {
        $("solo-lyrics-hint").textContent = d.stage_text || "對齊歌詞中...";
      }
    };
    if (r.ok && r.data) apply(r.data);
    if (soloState.lyrics.length === 0) {
      soloState.lyricsPollTimer = setInterval(async () => {
        if (soloState.current?.video_id !== videoId) {
          clearInterval(soloState.lyricsPollTimer);
          return;
        }
        const g = await apiJson(`/api/lyrics/${videoId}?mode=pure`);
        if (g.ok && g.data) apply(g.data);
      }, 2500);
    }
  }

  function soloPlayNext() {
    if (soloState.queue.length === 0) {
      showToast("待唱清單已播完，去搜歌加多幾首啦！");
      return;
    }
    const nxt = soloState.queue.shift();
    renderSoloQueue();
    soloStartSong(nxt);
  }

  async function runSoloSearch() {
    const q = ($("solo-search-input").value || "").trim();
    const statusEl = $("solo-search-status");
    statusEl.textContent = q ? "搜尋歌庫及 YouTube 中..." : "載入現有歌庫...";
    const params = new URLSearchParams({
      q,
      youtube: soloState.filterCachedOnly ? "0" : "1",
      limit: (!q || soloState.filterCachedOnly) ? "500" : "24",
    });
    const res = await apiJson(`/api/search?${params.toString()}`);
    const list = $("solo-search-list");
    list.textContent = "";
    if (!res.ok) {
      statusEl.textContent = (res.data && res.data.detail) || "搜尋失敗";
      return;
    }
    const items = (res.data && res.data.items) || [];
    statusEl.textContent = q
      ? `搵到 ${items.length} 首歌曲（⚡ 歌庫已有歌曲 0 秒開唱）`
      : `歌庫共 ${items.length} 首即唱歌曲（可直接打歌名搜全個 YouTube）`;

    if (items.length === 0) {
      list.appendChild(el("div", { className: "empty-state", textContent: "未找到相關歌曲，試下其他關鍵字或貼 YouTube 連結" }));
      return;
    }
    for (const it of items) {
      const badge = it.cached
        ? el("span", { className: "badge-ready", textContent: "⚡ 歌庫即唱" })
        : el("span", { className: "badge-yt", textContent: "▶ YouTube 新歌" });
      const subParts = [];
      if (it.artist) subParts.push(el("span", { textContent: it.artist }));
      if (it.duration_text) subParts.push(el("span", { textContent: it.duration_text }));
      subParts.push(badge);

      list.appendChild(el("div", { className: "song-item" }, [
        el("img", { className: "song-thumb", src: it.thumbnail, alt: "", loading: "lazy" }),
        el("div", { className: "song-info" }, [
          el("div", { className: "song-title", textContent: it.title }),
          el("div", { className: "song-sub" }, subParts),
        ]),
        el("div", { className: "song-actions" }, [
          el("button", {
            className: "act-btn",
            type: "button",
            textContent: "+ 排隊",
            onClick: () => {
              soloState.queue.push({ ...it, presepStarted: false });
              renderSoloQueue();
              triggerSoloLookahead();
              showToast(`已加入清單：《${it.title}》`);
            },
          }),
          el("button", {
            className: "act-btn primary",
            type: "button",
            textContent: "▶ 即唱",
            onClick: () => soloStartSong(it),
          }),
        ]),
      ]));
    }
  }

  // -------------------- 60fps HK KTV Lyrics Renderer (2-Layer clip-path Engine) --------------------
  function computeSoloLineProgress(line, now) {
    if (!line) return 0;
    const start = Number(line.start || 0);
    const end = Math.max(start + 0.2, Number(line.end || start + 3));
    if (now <= start) return 0;
    if (now >= end) return 1;

    const words = Array.isArray(line.words) ? line.words : [];
    if (words.length > 0) {
      const visualW = (s) => {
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
        const wt = visualW(words[i].word || "");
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

  function buildLineDom(container, line) {
    container.textContent = "";
    container.style.transform = "";
    const spk = line.speaker || "male";
    container.className = `ktv-line spk-${spk}`;
    const txt = String(line.text || "").trim();
    const baseEl = el("span", { className: "ktv-layer-base", textContent: txt });
    const fillEl = el("span", { className: "ktv-layer-fill", textContent: txt });
    container.appendChild(baseEl);
    container.appendChild(fillEl);
    container._baseEl = baseEl;
    container._fillEl = fillEl;
    container._line = line;

    // Auto-fit single-row KTV line cleanly within mobile viewport width (zero overflow/clipping)
    const slotW = container.parentElement ? container.parentElement.clientWidth : 0;
    const natW = container.scrollWidth;
    if (slotW > 40 && natW > slotW) {
      const scale = Math.max(0.58, (slotW - 4) / natW);
      container.style.transform = `scale(${scale.toFixed(3)})`;
    }
  }

  function paintLineProgress(container, t) {
    if (!container._baseEl || !container._fillEl || !container._line) return;
    const p = computeSoloLineProgress(container._line, t);
    let baseClip;
    let fillClip;
    if (p <= 0) {
      baseClip = "inset(-24px -24px -24px 0%)";
      fillClip = "inset(-24px 100% -24px -24px)";
    } else if (p >= 1) {
      baseClip = "inset(-24px -24px -24px 100%)";
      fillClip = "inset(-24px 0% -24px -24px)";
    } else {
      const leftPct = (p * 100).toFixed(2);
      const rightPct = (100 - Number(leftPct)).toFixed(2);
      baseClip = `inset(-24px -24px -24px ${leftPct}%)`;
      fillClip = `inset(-24px ${rightPct}% -24px -24px)`;
    }
    container._baseEl.style.clipPath = baseClip;
    container._fillEl.style.clipPath = fillClip;
  }

  function renderSoloFrame() {
    if (ctx.mode === "solo" && soloState.current && soloEngine.instBuf) {
      const t = soloEngine.getCurrentTime();
      if (!soloState.scrubberDragging) {
        $("solo-scrubber").value = String(t);
        $("solo-time-cur").textContent = fmtTime(t);
      }

      // Gentle MV sync every 2.5s if optional MV mode is enabled
      if (soloState.mvOn && soloEngine.playing && performance.now() - soloState.lastMvSyncAt > 2500) {
        soloState.lastMvSyncAt = performance.now();
        syncMvCommand("seekTo", [t, true]);
      }

      const lines = soloState.lyrics;
      if (lines.length > 0) {
        const lt = t + soloState.lyricsOffset;
        // Find active or upcoming line index
        let idx = 0;
        for (let i = 0; i < lines.length; i++) {
          if (lt >= lines[i].start - 0.15) idx = i;
          else break;
        }
        const curLine = lines[idx];
        let topIdx, botIdx;
        // Support simultaneous duet_track pairs cleanly (lead on top, counter on bottom)
        if (curLine.duet_track === "lead" && idx + 1 < lines.length && lines[idx + 1].duet_track === "counter") {
          topIdx = idx;
          botIdx = idx + 1;
        } else if (curLine.duet_track === "counter" && idx > 0 && lines[idx - 1].duet_track === "lead") {
          topIdx = idx - 1;
          botIdx = idx;
        } else {
          const evenSlot = (idx % 2 === 0);
          topIdx = evenSlot ? idx : (idx + 1 < lines.length ? idx + 1 : idx - 1);
          botIdx = evenSlot ? (idx + 1 < lines.length ? idx + 1 : -1) : idx;
        }

        const topEl = $("solo-line-top");
        const botEl = $("solo-line-bot");
        if (topIdx !== soloState.renderedTopIdx) {
          soloState.renderedTopIdx = topIdx;
          if (topIdx >= 0 && topIdx < lines.length) buildLineDom(topEl, lines[topIdx]);
          else topEl.textContent = "";
        }
        if (botIdx !== soloState.renderedBotIdx) {
          soloState.renderedBotIdx = botIdx;
          if (botIdx >= 0 && botIdx < lines.length) buildLineDom(botEl, lines[botIdx]);
          else botEl.textContent = "";
        }
        if (topIdx >= 0) paintLineProgress(topEl, lt);
        if (botIdx >= 0) paintLineProgress(botEl, lt);
      }
    }
    requestAnimationFrame(renderSoloFrame);
  }

  // -------------------- Wire Events --------------------
  function bindEvents() {
    $("auth-submit-btn").addEventListener("click", submitInviteCode);
    $("auth-code-input").addEventListener("keydown", (e) => { if (e.key === "Enter") submitInviteCode(); });

    $("btn-nickname").addEventListener("click", () => {
      const nxt = prompt("設定你喺 K 房顯示嘅稱呼：", ctx.nickname);
      if (nxt && nxt.trim()) {
        ctx.nickname = nxt.trim().slice(0, 20);
        localStorage.setItem("ktv_nickname", ctx.nickname);
        $("btn-nickname").textContent = ctx.nickname;
        if (ctx.mode === "room") sendRoomMsg({ type: "set_name", name: ctx.nickname });
      }
    });

    $("btn-mode-switch").addEventListener("click", () => {
      if (ctx.mode === "room") {
        location.href = "/m";
      } else {
        const code = prompt("輸入電視畫面嘅 4 位 K 房房號（或直接掃電視 QR Code）：");
        if (code && /^[0-9]{4,6}$/.test(code.trim())) {
          location.href = `/r/${code.trim()}`;
        }
      }
    });

    // Room controls
    $("rtab-remote").addEventListener("click", () => switchRoomSubTab("remote"));
    $("rtab-search").addEventListener("click", () => switchRoomSubTab("search"));
    $("room-goto-search").addEventListener("click", () => switchRoomSubTab("search"));

    [0, 25, 100].forEach((m) => {
      $(`rmix-${m}`).addEventListener("click", () => sendRoomMsg({ type: "set_vocal_volume", value: m }));
    });
    $("room-vocal-slider").addEventListener("change", (e) => {
      sendRoomMsg({ type: "set_vocal_volume", value: Number(e.target.value) });
    });
    $("room-key-down").addEventListener("click", () => {
      const cur = Number((roomState.snapshot?.player?.semitones) || 0);
      sendRoomMsg({ type: "set_semitones", value: Math.max(-6, cur - 1) });
    });
    $("room-key-up").addEventListener("click", () => {
      const cur = Number((roomState.snapshot?.player?.semitones) || 0);
      sendRoomMsg({ type: "set_semitones", value: Math.min(6, cur + 1) });
    });
    $("room-key-val").addEventListener("click", () => sendRoomMsg({ type: "set_semitones", value: 0 }));
    $("room-btn-replay").addEventListener("click", () => sendRoomMsg({ type: "replay" }));
    $("room-btn-pause").addEventListener("click", () => sendRoomMsg({ type: "toggle_pause" }));
    $("room-btn-skip").addEventListener("click", () => sendRoomMsg({ type: "skip_next" }));
    $("room-btn-lyrics").addEventListener("click", () => {
      const cur = roomState.snapshot?.player?.lyrics_enabled !== false;
      sendRoomMsg({ type: "set_lyrics_enabled", enabled: !cur });
    });

    document.querySelectorAll(".cheer-btn").forEach((b) => {
      b.addEventListener("click", () => sendRoomMsg({ type: "danmaku", text: b.dataset.cheer }));
    });
    const sendCustomDanmaku = () => {
      const inp = $("danmaku-input");
      const txt = (inp.value || "").trim();
      if (!txt) return;
      if (sendRoomMsg({ type: "danmaku", text: txt })) inp.value = "";
    };
    $("danmaku-send").addEventListener("click", sendCustomDanmaku);
    $("danmaku-input").addEventListener("keydown", (e) => { if (e.key === "Enter") sendCustomDanmaku(); });

    $("room-search-input").addEventListener("input", () => {
      clearTimeout(roomState.searchTimer);
      roomState.searchTimer = setTimeout(runRoomSearch, 340);
    });
    $("rfilter-all").addEventListener("click", () => {
      roomState.filterCachedOnly = false;
      $("rfilter-all").classList.add("active");
      $("rfilter-cached").classList.remove("active");
      runRoomSearch();
    });
    $("rfilter-cached").addEventListener("click", () => {
      roomState.filterCachedOnly = true;
      $("rfilter-cached").classList.add("active");
      $("rfilter-all").classList.remove("active");
      runRoomSearch();
    });

    // Solo controls
    $("stab-stage").addEventListener("click", () => switchSoloSubTab("stage"));
    $("stab-search").addEventListener("click", () => switchSoloSubTab("search"));
    $("stab-queue").addEventListener("click", () => switchSoloSubTab("queue"));
    $("solo-goto-search").addEventListener("click", () => switchSoloSubTab("search"));

    $("solo-mv-toggle").addEventListener("click", () => {
      soloState.mvOn = !soloState.mvOn;
      $("solo-mv-wrap").hidden = !soloState.mvOn;
      $("solo-mv-toggle").classList.toggle("active", soloState.mvOn);
      $("solo-mv-toggle").textContent = soloState.mvOn ? "🎵 返去純詞" : "🎬 顯示 MV";
      mountSoloMvIframe();
    });

    [0, 25, 100].forEach((m) => {
      $(`smix-${m}`).addEventListener("click", () => {
        soloEngine.setVocalVolume(m);
        [0, 25, 100].forEach((x) => $(`smix-${x}`).classList.toggle("active", x === m));
      });
    });

    const updateSoloKeyUi = () => { $("solo-key-val").textContent = fmtKey(soloEngine.semitones); };
    $("solo-key-down").addEventListener("click", () => { soloEngine.setSemitones(soloEngine.semitones - 1); updateSoloKeyUi(); });
    $("solo-key-up").addEventListener("click", () => { soloEngine.setSemitones(soloEngine.semitones + 1); updateSoloKeyUi(); });
    $("solo-key-val").addEventListener("click", () => { soloEngine.setSemitones(0); updateSoloKeyUi(); });

    $("solo-btn-play").addEventListener("click", async () => {
      if (!soloState.current) {
        switchSoloSubTab("search");
        return;
      }
      await soloEngine.ensureContext();
      const playing = soloEngine.togglePlay();
      $("solo-btn-play").textContent = playing ? "⏸" : "▶";
      syncMvCommand(playing ? "playVideo" : "pauseVideo");
    });
    $("solo-btn-replay").addEventListener("click", async () => {
      if (!soloEngine.instBuf) return;
      await soloEngine.ensureContext();
      soloEngine.playFrom(0);
      $("solo-btn-play").textContent = "⏸";
      syncMvCommand("seekTo", [0, true]);
      syncMvCommand("playVideo");
    });
    $("solo-btn-next").addEventListener("click", soloPlayNext);

    const scrub = $("solo-scrubber");
    scrub.addEventListener("input", () => {
      soloState.scrubberDragging = true;
      $("solo-time-cur").textContent = fmtTime(scrub.value);
    });
    scrub.addEventListener("change", async () => {
      soloState.scrubberDragging = false;
      if (!soloEngine.instBuf) return;
      await soloEngine.ensureContext();
      const pos = Number(scrub.value) || 0;
      if (soloEngine.playing) soloEngine.playFrom(pos);
      else soloEngine.offsetSec = pos;
      syncMvCommand("seekTo", [pos, true]);
    });

    const setOff = (val) => {
      soloState.lyricsOffset = Math.max(-5, Math.min(5, Math.round(val * 10) / 10));
      $("solo-off-val").textContent = `${soloState.lyricsOffset >= 0 ? "+" : ""}${soloState.lyricsOffset.toFixed(1)}s`;
    };
    $("solo-off-down").addEventListener("click", () => setOff(soloState.lyricsOffset - 0.2));
    $("solo-off-up").addEventListener("click", () => setOff(soloState.lyricsOffset + 0.2));
    $("solo-off-val").addEventListener("click", () => setOff(0));
    $("solo-ai-align").addEventListener("click", () => {
      if (soloState.current) soloLoadLyrics(soloState.current.video_id, true);
    });

    $("solo-search-input").addEventListener("input", () => {
      clearTimeout(soloState.searchTimer);
      soloState.searchTimer = setTimeout(runSoloSearch, 340);
    });
    $("sfilter-all").addEventListener("click", () => {
      soloState.filterCachedOnly = false;
      $("sfilter-all").classList.add("active");
      $("sfilter-cached").classList.remove("active");
      runSoloSearch();
    });
    $("sfilter-cached").addEventListener("click", () => {
      soloState.filterCachedOnly = true;
      $("sfilter-cached").classList.add("active");
      $("sfilter-all").classList.remove("active");
      runSoloSearch();
    });

    // Recover room WebSocket immediately when phone wakes from sleep
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && ctx.mode === "room" && !roomState.connected) {
        connectRoomWs();
      }
    });
  }

  function startActiveMode() {
    if (ctx.mode === "room") {
      $("header-title").textContent = `客廳 K 房 · ${ctx.roomCode}`;
      $("header-sub").textContent = "連線電視主機中...";
      $("btn-nickname").textContent = ctx.nickname;
      $("btn-nickname").hidden = false;
      $("btn-mode-switch").textContent = "🎧 單人唱K";
      $("btn-mode-switch").hidden = false;
      $("room-view").hidden = false;
      $("solo-view").hidden = true;
      connectRoomWs();
    } else {
      $("header-title").textContent = "YouTube AI 唱K";
      $("header-sub").textContent = "隨身唱 K 模式 · 純伴奏＋逐字歌詞";
      $("btn-mode-switch").textContent = "📺 入 K 房";
      $("btn-mode-switch").hidden = false;
      $("btn-nickname").hidden = true;
      $("solo-view").hidden = false;
      $("room-view").hidden = true;
      // Start on search tab immediately so user sees the 128+ instant songs right away!
      switchSoloSubTab("search");
    }
  }

  async function boot() {
    bindEvents();
    requestAnimationFrame(renderSoloFrame);

    if (ctx.mode === "solo") {
      const v = await apiJson("/api/auth/verify");
      if (v.ok && v.data && v.data.auth_required && !v.data.authenticated) {
        auth.required = true;
        auth.authenticated = false;
        showAuthGate("");
        return;
      }
    }
    startActiveMode();
  }

  boot();
})();
