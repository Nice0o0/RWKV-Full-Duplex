(() => {
  const $ = (id) => document.getElementById(id);

  const I18N = {
    zh: {
      page_title: "RWKV-Full-Duplex · 实时全双工语音控制台",
      waiting_conn: "等待连接...",
      ready: "就绪",
      tts_picker_title: "选择语音合成引擎（支持通话前或通话中热切换）",
      tts_matcha: "Matcha-zh-en (本地 · 极速 ~50ms)",
      tts_kokoro: "Kokoro-v1.1-zh (本地 · 24kHz)",
      tts_edge: "Edge-TTS (云端 · 音质佳)",
      tts_not_downloaded: "未下载",
      lang_btn: "EN",
      lang_btn_title: "Switch UI language to English",
      theme_to_dark: "☾ 深色",
      theme_to_light: "☀ 浅色",
      theme_to_dark_title: "切换到深色主题（默认跟随系统）",
      theme_to_light_title: "切换到浅色主题（默认跟随系统）",
      btn_connect: "开始 WebRTC 通话",
      btn_connecting: "正在连接 WebRTC...",
      btn_connected: "通话中 (WebRTC)",
      btn_mic_on: "麦克风: 开",
      btn_mic_muted: "麦克风: 静音",
      btn_disconnect: "挂断",
      btn_reset: "重置会话",
      fsm_title: "全双工状态机 (FSM)",
      fsm_waiting: "等待连接",
      fsm_disconnected: "已断开",
      fsm_sub: "支持随时语音打断与 <1ms DMA 状态回滚",
      pid_title: "PID 静音状态冻结 (S_t = S_t-1)",
      pid_gate_title: "开启后在静音段冻结 RWKV 状态，防止底噪漂移",
      pid_enable: "启用门控",
      pid_sub_init: "静音段自动冻结隐状态，零算力漂移",
      pid_sub_frozen: "静音段已冻结隐状态 (S_t = S_t-1)，零算力漂移",
      pid_sub_active: "语音活跃中，RWKV 实时步进隐状态",
      mic_title: "麦克风 & 原始音频采集",
      mic_mode_title: "当前浏览器麦克风预处理状态",
      mic_mode_aec_ns: "AEC + 降噪",
      mic_mode_raw: "原始音频 RAW",
      mic_mode_aec_only: "仅 AEC (无降噪)",
      mic_mode_ns_only: "仅降噪 (无 AEC)",
      nearfield_label: "近场门限 RMS:",
      ns_label: "自带降噪 (NS/AGC)",
      ns_title: "关闭后禁用浏览器自带降噪 (NS) 与自动增益 (AGC)，避免轻声/环境音/音乐被滤掉",
      aec_label: "回声消除 (AEC)",
      aec_title: "外放时建议开启以消除扬声器回声；戴耳机时关闭可与关闭降噪一起获得 100% 原始音频",
      chat_title: "实时全双工对话流",
      leg_committed: "已听达 (Committed)",
      leg_spec: "超前生成 (Speculative)",
      leg_disc: "打断回滚丢弃 (Rolled Back)",
      empty_hint: "点击右上角“开始 WebRTC 通话”即可通过麦克风对话，或在下方直接发送文本 / 模拟打断与附和。",
      browser_asr: "浏览器 ASR 辅助",
      browser_asr_title: "未下载本地 Zipformer ASR 模型时，可使用浏览器自带语音识别辅助实时转写",
      input_placeholder: "输入文本直接对话，或在助手说话中途输入新指令测试打断回滚...",
      btn_send: "发送",
      btn_backchannel: "附和 (嗯,对)",
      backchannel_title: "在助手说话时发送附和，验证不断播、不污染状态",
      backchannel_phrase: "嗯，对",
      btn_barge_in: "强制打断",
      barge_in_title: "立即触发打断级联取消与 RWKV State Ring Buffer 回滚",
      metrics_title: "实时性能与 State Ring Buffer",
      m_ttfa: "首声延迟 TTFA",
      m_barge_in: "打断切换 Barge-in",
      m_decode: "RWKV Decode",
      m_capture: "Ring DMA Capture",
      m_restore: "Ring DMA Restore",
      m_ring_slots: "Ring 槽位占用",
      m_vram: "GPU 显存 (VRAM)",
      stack_meta_init: "VAD / ASR / TTS 信息将在连接后显示",
      stack_meta_health: "当前默认 TTS: {tts}\nVAD / ASR / State 信息将在连接后显示",
      tab_log: "状态转移日志",
      tab_context: "RWKV 原始上下文",
      btn_clear: "清空",
      btn_copy: "复制",
      btn_expand: "放大",
      ctx_waiting: "等待会话初始化...",
      ctx_empty: "(空上下文)",
      ctx_updated: "更新于",
      modal_title: "RWKV-7 隐状态原始上下文（实时同步回滚）",
      btn_copy_raw: "复制原文",
      btn_close: "关闭",
      role_user: "用户",
      role_assistant: "RWKV-7 助手",
      turn_done: "完成",
      turn_streaming: "流式中...",
      on: "开",
      off: "关",
      log_mic_saved: "麦克风采集设置已更新 (降噪NS/AGC={ns}, 回声消除AEC={aec})，通话时生效",
      log_mic_switch_err: "实时切换麦克风原始音频失败: {err}",
      log_mic_switched: "已实时切换麦克风模式 (NS={ns}, AGC={agc}, AEC={aec})",
      log_ctx_copied: "已复制 RWKV 原始上下文到剪贴板",
      log_loaded: "已加载 {backend} ({tts})",
      log_tts_fail: "TTS 切换失败: {msg}",
      log_tts_req_fail: "TTS 切换请求失败: {err}",
      log_tts_switching: "正在热切换 TTS -> {mode}...",
      log_tts_selected: "已选择 TTS: {name}",
      log_unknown_err: "未知错误",
      log_no_web_speech: "当前浏览器不支持 Web Speech API，请使用本地 Zipformer 或文本输入。",
      log_browser_asr_on: "浏览器 Web Speech 辅助识别已启动",
      log_req_mic: "正在请求麦克风权限 (降噪NS/AGC={ns}, AEC={aec})...",
      log_mic_ready: "麦克风已就绪 (NS={ns}, AGC={agc}, AEC={aec})",
      log_mic_unavail: "麦克风不可用 ({err})，改用无麦数据通道模式连接",
      log_ice_state: "ICE 状态: {state}",
      log_ice_failed: "WebRTC ICE 连接失败，请检查防火墙或本地代理设置。",
      log_pc_state: "PeerConnection 状态: {state}",
      log_dc_ready: "WebRTC DataChannel 已就绪，可以开始语音或文字对话！",
      log_dc_closed: "DataChannel 已关闭",
      log_dc_err: "DataChannel 错误: {err}",
      log_session_open: "WebRTC 会话已建立 (session={id})",
      log_disconnected: "已挂断 WebRTC 会话",
      log_conn_failed: "连接失败: {err}",
      log_mic_muted: "已静音本地麦克风",
      log_mic_unmuted: "已开启本地麦克风",
      log_reset_req: "已请求重置 RWKV 会话状态",
      log_no_dc: "尚未建立 DataChannel 连接，请先点击“开始 WebRTC 通话”并等待通道就绪。",
    },
    en: {
      page_title: "RWKV-Full-Duplex · Real-Time Full-Duplex Voice Console",
      waiting_conn: "Waiting...",
      ready: "Ready",
      tts_picker_title: "Select TTS engine (hot-swappable before or during call)",
      tts_matcha: "Matcha-zh-en (Local · ~50ms)",
      tts_kokoro: "Kokoro-v1.1-zh (Local · 24kHz)",
      tts_edge: "Edge-TTS (Cloud · High Quality)",
      tts_not_downloaded: "Not Downloaded",
      lang_btn: "中文",
      lang_btn_title: "切换界面为简体中文",
      theme_to_dark: "☾ Dark",
      theme_to_light: "☀ Light",
      theme_to_dark_title: "Switch to dark theme (follows OS by default)",
      theme_to_light_title: "Switch to light theme (follows OS by default)",
      btn_connect: "Start WebRTC",
      btn_connecting: "Connecting...",
      btn_connected: "In Call (WebRTC)",
      btn_mic_on: "Mic: On",
      btn_mic_muted: "Mic: Muted",
      btn_disconnect: "Hang Up",
      btn_reset: "Reset",
      fsm_title: "FULL-DUPLEX FSM",
      fsm_waiting: "Idle",
      fsm_disconnected: "Disconnected",
      fsm_sub: "Instant barge-in & <1ms DMA state rollback",
      pid_title: "PID SILENCE FREEZE (S_t = S_t-1)",
      pid_gate_title: "Freeze RWKV hidden state during silence to prevent noise drift",
      pid_enable: "Enable Gate",
      pid_sub_init: "Auto-freezes hidden state during silence (zero drift)",
      pid_sub_frozen: "Hidden state frozen in silence (S_t = S_t-1), zero drift",
      pid_sub_active: "Speech active, stepping RWKV hidden state live",
      mic_title: "MIC & RAW AUDIO CAPTURE",
      mic_mode_title: "Current browser microphone preprocessing mode",
      mic_mode_aec_ns: "AEC + NS",
      mic_mode_raw: "RAW AUDIO",
      mic_mode_aec_only: "AEC Only (No NS)",
      mic_mode_ns_only: "NS Only (No AEC)",
      nearfield_label: "Near-field RMS:",
      ns_label: "Noise Supp. (NS/AGC)",
      ns_title: "Disable browser Noise Suppression (NS) & Auto Gain Control (AGC) so soft speech, ambient audio, or music are preserved",
      aec_label: "Echo Cancel (AEC)",
      aec_title: "Keep enabled on speakers to remove echo; disable with NS off on headphones for 100% raw audio",
      chat_title: "Real-Time Full-Duplex Transcript",
      leg_committed: "Committed",
      leg_spec: "Speculative",
      leg_disc: "Rolled Back",
      empty_hint: "Click \"Start WebRTC\" in the top right to talk via microphone, or type below to chat and test barge-in / backchannel.",
      browser_asr: "Browser ASR",
      browser_asr_title: "Use browser Web Speech API as fallback transcription when local ASR is unavailable",
      input_placeholder: "Type a message to chat, or send a new prompt mid-speech to test barge-in rollback...",
      btn_send: "Send",
      btn_backchannel: "Backchannel",
      backchannel_title: "Send a backchannel cue while assistant speaks to verify uninterrupted playback",
      backchannel_phrase: "uh-huh, yeah",
      btn_barge_in: "Barge-In",
      barge_in_title: "Trigger immediate cascade cancel and RWKV State Ring Buffer rollback",
      metrics_title: "Live Performance & State Ring Buffer",
      m_ttfa: "First Audio (TTFA)",
      m_barge_in: "Barge-in Switch",
      m_decode: "RWKV Decode",
      m_capture: "Ring DMA Capture",
      m_restore: "Ring DMA Restore",
      m_ring_slots: "Ring Buffer Slots",
      m_vram: "GPU Memory (VRAM)",
      stack_meta_init: "VAD / ASR / TTS stack details will appear once connected",
      stack_meta_health: "Default TTS: {tts}\nVAD / ASR / State details will appear once connected",
      tab_log: "State Event Log",
      tab_context: "RWKV Raw Context",
      btn_clear: "Clear",
      btn_copy: "Copy",
      btn_expand: "Expand",
      ctx_waiting: "Waiting for session...",
      ctx_empty: "(empty context)",
      ctx_updated: "Updated",
      modal_title: "RWKV-7 Hidden State Raw Context (Rollback-Synced)",
      btn_copy_raw: "Copy Raw",
      btn_close: "Close",
      role_user: "User",
      role_assistant: "RWKV-7 Assistant",
      turn_done: "Done",
      turn_streaming: "Streaming...",
      on: "ON",
      off: "OFF",
      log_mic_saved: "Mic settings updated (NS/AGC={ns}, AEC={aec}); will apply on call",
      log_mic_switch_err: "Failed to switch live mic mode: {err}",
      log_mic_switched: "Live mic mode updated (NS={ns}, AGC={agc}, AEC={aec})",
      log_ctx_copied: "Copied RWKV raw context to clipboard",
      log_loaded: "Loaded {backend} ({tts})",
      log_tts_fail: "TTS switch failed: {msg}",
      log_tts_req_fail: "TTS switch request failed: {err}",
      log_tts_switching: "Hot-switching TTS -> {mode}...",
      log_tts_selected: "Selected TTS: {name}",
      log_unknown_err: "Unknown error",
      log_no_web_speech: "Web Speech API is not supported in this browser; use local ASR or text input.",
      log_browser_asr_on: "Browser Web Speech recognition started",
      log_req_mic: "Requesting microphone access (NS/AGC={ns}, AEC={aec})...",
      log_mic_ready: "Microphone ready (NS={ns}, AGC={agc}, AEC={aec})",
      log_mic_unavail: "Microphone unavailable ({err}); connecting in data-channel mode",
      log_ice_state: "ICE state: {state}",
      log_ice_failed: "WebRTC ICE connection failed; check firewall or local proxy settings.",
      log_pc_state: "PeerConnection state: {state}",
      log_dc_ready: "WebRTC DataChannel ready — start speaking or typing!",
      log_dc_closed: "DataChannel closed",
      log_dc_err: "DataChannel error: {err}",
      log_session_open: "WebRTC session established (session={id})",
      log_disconnected: "WebRTC session disconnected",
      log_conn_failed: "Connection failed: {err}",
      log_mic_muted: "Local microphone muted",
      log_mic_unmuted: "Local microphone unmuted",
      log_reset_req: "Requested RWKV session state reset",
      log_no_dc: "DataChannel not connected yet. Click \"Start WebRTC\" and wait for connection.",
    },
  };

  function detectSystemLang() {
    const nav = String(navigator.language || navigator.userLanguage || "zh").toLowerCase();
    return nav.startsWith("zh") ? "zh" : "en";
  }

  let currentLang = "zh";
  try {
    const savedLang = localStorage.getItem("rwkv_duplex_lang");
    currentLang = savedLang === "zh" || savedLang === "en" ? savedLang : detectSystemLang();
  } catch (_) {
    currentLang = detectSystemLang();
  }

  function t(key, vars = null) {
    const table = I18N[currentLang] || I18N.zh;
    let str = table[key] !== undefined ? table[key] : (I18N.zh[key] || key);
    if (vars) {
      for (const [k, v] of Object.entries(vars)) {
        str = str.replaceAll(`{${k}}`, String(v));
      }
    }
    return str;
  }

  function fmtTime() {
    return new Date().toLocaleTimeString(currentLang === "en" ? "en-US" : "zh-CN", { hour12: false });
  }

  let pc = null;
  let dc = null;
  let localStream = null;
  let sessionId = null;
  let playbackTimer = null;
  let playbackStatsInFlight = false;
  let prevJbDelay = null;
  let prevJbEmitted = null;
  let lastBufferMs = null;
  let flushMuteTimer = null;
  let lastFlushedTurnId = -1;
  let speechRec = null;
  let connState = "idle"; // idle | connecting | connected
  let micMuted = false;
  let pidState = "init"; // init | frozen | active
  let fsmReasonMode = "waiting"; // waiting | disconnected | live
  let fsmReasonRaw = "";
  let healthBackendStr = "";
  let healthSpecSuffix = "";
  let healthSpecIsReadyPlaceholder = false;
  let healthTtsOptions = null;
  let healthTtsName = "";
  let activeTtsMode = "";
  let hasSessionStackMeta = false;
  let disconnecting = false;
  let lastContextEv = null;
  let latestRawContext = "";

  const bubbleMap = new Map(); // key: `${role}-${turnId}` -> { el, role, turnId, isFinal }
  const pendingRollbackTags = new Map(); // key: turnId -> rollback event arriving before bubble creation

  const btnConnect = $("btnConnect");
  const btnMuteMic = $("btnMuteMic");
  const btnDisconnect = $("btnDisconnect");
  const btnReset = $("btnReset");
  const btnLang = $("btnLang");
  const btnTheme = $("btnTheme");
  const selTts = $("selTts");
  const btnSendText = $("btnSendText");
  const btnBackchannel = $("btnBackchannel");
  const btnBargeIn = $("btnBargeIn");
  const btnClearLog = $("btnClearLog");
  const tabLog = $("tabLog");
  const tabContext = $("tabContext");
  const btnCopyCtx = $("btnCopyCtx");
  const btnExpandCtx = $("btnExpandCtx");
  const eventLogBox = $("eventLog");
  const contextView = $("contextView");
  const ctxPre = $("ctxPre");
  const ctxMeta = $("ctxMeta");
  const ctxTokensBadge = $("ctxTokensBadge");
  const ctxModal = $("ctxModal");
  const ctxModalPre = $("ctxModalPre");
  const ctxModalMeta = $("ctxModalMeta");
  const ctxModalTokens = $("ctxModalTokens");
  const btnModalCopyCtx = $("btnModalCopyCtx");
  const btnModalClose = $("btnModalClose");
  const txtInput = $("txtInput");
  const chkPidGate = $("chkPidGate");
  const chkBrowserAsr = $("chkBrowserAsr");
  const chkNoiseSuppression = $("chkNoiseSuppression");
  const chkEchoCancel = $("chkEchoCancel");
  const micModeBadge = $("micModeBadge");
  const rngNearfield = $("rngNearfield");
  const lblNearfield = $("lblNearfield");
  const remoteAudio = $("remoteAudio");

  const sysLightQuery = window.matchMedia ? window.matchMedia("(prefers-color-scheme: light)") : null;

  function getSystemTheme() {
    return sysLightQuery && sysLightQuery.matches ? "light" : "dark";
  }

  function refreshThemeButton() {
    if (!btnTheme) return;
    const isLight = (document.documentElement.getAttribute("data-theme") || "dark") === "light";
    btnTheme.textContent = isLight ? t("theme_to_dark") : t("theme_to_light");
    btnTheme.title = isLight ? t("theme_to_dark_title") : t("theme_to_light_title");
  }

  function applyTheme(theme, persist = false) {
    const mode = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", mode);
    if (persist) {
      try {
        localStorage.setItem("rwkv_duplex_theme", mode);
      } catch (_) {}
    }
    refreshThemeButton();
  }

  function refreshConnectButton() {
    if (!btnConnect) return;
    if (connState === "connecting") btnConnect.textContent = t("btn_connecting");
    else if (connState === "connected") btnConnect.textContent = t("btn_connected");
    else btnConnect.textContent = t("btn_connect");
  }

  function refreshMuteButton() {
    if (!btnMuteMic) return;
    btnMuteMic.textContent = micMuted ? t("btn_mic_muted") : t("btn_mic_on");
  }

  function refreshFsmReason() {
    const el = $("fsmReason");
    if (!el) return;
    if (fsmReasonMode === "waiting") el.textContent = t("fsm_waiting");
    else if (fsmReasonMode === "disconnected") el.textContent = t("fsm_disconnected");
    else el.textContent = fsmReasonRaw || t("fsm_waiting");
  }

  function refreshPidSub() {
    const sub = $("pidSub");
    if (!sub) return;
    if (pidState === "frozen") sub.textContent = t("pid_sub_frozen");
    else if (pidState === "active") sub.textContent = t("pid_sub_active");
    else sub.textContent = t("pid_sub_init");
  }

  function localizeTtsOptionLabel(opt) {
    const id = String(opt.id || "").toLowerCase();
    let base = opt.label || opt.id;
    if (id === "matcha") base = t("tts_matcha");
    else if (id === "kokoro") base = t("tts_kokoro");
    else if (id === "edge") base = t("tts_edge");
    return opt.available ? base : `${base} [${t("tts_not_downloaded")}]`;
  }

  function renderTtsOptions(preserveValue = true) {
    if (!selTts) return;
    const prevVal = preserveValue ? selTts.value : null;
    if (Array.isArray(healthTtsOptions) && healthTtsOptions.length > 0) {
      selTts.innerHTML = "";
      for (const opt of healthTtsOptions) {
        const o = document.createElement("option");
        o.value = opt.id;
        o.disabled = !opt.available;
        o.textContent = localizeTtsOptionLabel(opt);
        selTts.appendChild(o);
      }
      if (prevVal) selTts.value = prevVal;
    } else {
      Array.from(selTts.options).forEach((o) => {
        if (o.value === "matcha") o.textContent = t("tts_matcha");
        else if (o.value === "kokoro") o.textContent = t("tts_kokoro");
        else if (o.value === "edge") o.textContent = t("tts_edge");
      });
    }
  }

  function updateHeaderModelBadges(backendStr, specSuffix = "", isReadyPlaceholder = false) {
    healthBackendStr = String(backendStr || "").trim();
    healthSpecSuffix = specSuffix;
    healthSpecIsReadyPlaceholder = isReadyPlaceholder;

    const raw = healthBackendStr;
    const effSpec = isReadyPlaceholder ? t("ready") : specSuffix;
    const modelEl = $("modelBadge");
    const specEl = $("specBadge");
    const wrapEl = $("brandBadges");
    const fullText = effSpec ? `${raw} · ${effSpec}` : (raw || t("waiting_conn"));
    if (wrapEl) wrapEl.title = fullText;

    const parenMatch = raw.match(/\(([^)]+)\)/);
    const bracketMatch = raw.match(/\[([^\]]+)\]/);
    const modelShort = parenMatch
      ? parenMatch[1].replace(/\.(rwkvq|pth)$/i, "")
      : raw.replace(/\s*\[[^\]]+\]\s*/g, "").trim();
    const modePart = bracketMatch ? bracketMatch[1].replace(/\s*C\+\+\s*/i, "").trim() : "";
    const specParts = [];
    if (modePart) specParts.push(modePart);
    if (effSpec) specParts.push(effSpec);

    if (modelEl) {
      modelEl.textContent = modelShort || raw || t("waiting_conn");
      modelEl.title = fullText;
    }
    if (specEl) {
      if (specParts.length > 0) {
        specEl.textContent = specParts.join(" · ");
        specEl.title = fullText;
        specEl.classList.remove("hidden");
      } else {
        specEl.classList.add("hidden");
      }
    }
  }

  function updateMicModeBadge() {
    if (!micModeBadge) return;
    const ns = chkNoiseSuppression ? chkNoiseSuppression.checked : true;
    const aec = chkEchoCancel ? chkEchoCancel.checked : true;
    let label = t("mic_mode_aec_ns");
    let isRaw = false;
    if (!ns && !aec) {
      label = t("mic_mode_raw");
      isRaw = true;
    } else if (!ns && aec) {
      label = t("mic_mode_aec_only");
      isRaw = true;
    } else if (ns && !aec) {
      label = t("mic_mode_ns_only");
    }
    micModeBadge.textContent = label;
    micModeBadge.classList.toggle("raw", isRaw);
  }

  function refreshContextViewStrings() {
    if (!lastContextEv) {
      if (ctxMeta) ctxMeta.textContent = t("ctx_waiting");
      if (ctxModalMeta) ctxModalMeta.textContent = t("ctx_waiting");
      return;
    }
    renderContextSnapshot(lastContextEv, true);
  }

  function refreshExistingBubblesLang() {
    for (const item of bubbleMap.values()) {
      const roleSpan = item.el.querySelector(".b-role-label");
      const statusSpan = item.el.querySelector(".b-status");
      if (roleSpan) {
        roleSpan.textContent = `${item.role === "user" ? t("role_user") : t("role_assistant")} #${item.turnId}`;
      }
      if (statusSpan) {
        statusSpan.textContent = item.isFinal ? t("turn_done") : t("turn_streaming");
      }
    }
  }

  function applyLanguage(lang, persist = false) {
    currentLang = lang === "en" ? "en" : "zh";
    document.documentElement.setAttribute("data-lang", currentLang);
    document.documentElement.lang = currentLang === "en" ? "en" : "zh-CN";
    document.title = t("page_title");
    if (persist) {
      try {
        localStorage.setItem("rwkv_duplex_lang", currentLang);
      } catch (_) {}
    }

    document.querySelectorAll("[data-i18n]").forEach((el) => {
      el.textContent = t(el.dataset.i18n);
    });
    document.querySelectorAll("[data-i18n-title]").forEach((el) => {
      el.title = t(el.dataset.i18nTitle);
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      el.placeholder = t(el.dataset.i18nPlaceholder);
    });

    if (btnLang) {
      btnLang.textContent = t("lang_btn");
      btnLang.title = t("lang_btn_title");
    }

    refreshThemeButton();
    refreshConnectButton();
    refreshMuteButton();
    refreshFsmReason();
    refreshPidSub();
    updateMicModeBadge();
    renderTtsOptions(true);
    updateHeaderModelBadges(healthBackendStr, healthSpecSuffix, healthSpecIsReadyPlaceholder);
    if (!hasSessionStackMeta) {
      $("stackMeta").textContent = healthTtsName
        ? t("stack_meta_health", { tts: healthTtsName })
        : t("stack_meta_init");
    }
    refreshContextViewStrings();
    refreshExistingBubblesLang();
    if (speechRec) {
      speechRec.lang = currentLang === "en" ? "en-US" : "zh-CN";
    }
  }

  let savedTheme = null;
  try {
    savedTheme = localStorage.getItem("rwkv_duplex_theme");
  } catch (_) {}
  applyTheme(savedTheme === "light" || savedTheme === "dark" ? savedTheme : getSystemTheme(), false);

  if (sysLightQuery) {
    const onSysChange = () => {
      try {
        const curSaved = localStorage.getItem("rwkv_duplex_theme");
        if (curSaved !== "light" && curSaved !== "dark") {
          applyTheme(getSystemTheme(), false);
        }
      } catch (_) {}
    };
    if (typeof sysLightQuery.addEventListener === "function") {
      sysLightQuery.addEventListener("change", onSysChange);
    }
  }

  if (btnTheme) {
    btnTheme.addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      applyTheme(cur === "light" ? "dark" : "light", true);
    });
  }

  if (btnLang) {
    btnLang.addEventListener("click", () => {
      applyLanguage(currentLang === "en" ? "zh" : "en", true);
    });
  }

  function getMicAudioConstraints() {
    const ns = chkNoiseSuppression ? chkNoiseSuppression.checked : true;
    const aec = chkEchoCancel ? chkEchoCancel.checked : true;
    return {
      channelCount: 1,
      sampleRate: 48000,
      echoCancellation: aec,
      noiseSuppression: ns,
      autoGainControl: ns,
    };
  }

  try {
    const savedNs = localStorage.getItem("rwkv_duplex_ns");
    const savedAec = localStorage.getItem("rwkv_duplex_aec");
    if (chkNoiseSuppression && (savedNs === "0" || savedNs === "1")) {
      chkNoiseSuppression.checked = savedNs === "1";
    }
    if (chkEchoCancel && (savedAec === "0" || savedAec === "1")) {
      chkEchoCancel.checked = savedAec === "1";
    }
  } catch (_) {}

  // Apply initial i18n across all controls & labels
  applyLanguage(currentLang, false);

  async function applyLiveMicConstraints() {
    const c = getMicAudioConstraints();
    try {
      localStorage.setItem("rwkv_duplex_ns", c.noiseSuppression ? "1" : "0");
      localStorage.setItem("rwkv_duplex_aec", c.echoCancellation ? "1" : "0");
    } catch (_) {}
    updateMicModeBadge();

    if (!pc || !localStream) {
      addLog(
        t("log_mic_saved", {
          ns: c.noiseSuppression ? t("on") : t("off"),
          aec: c.echoCancellation ? t("on") : t("off"),
        }),
        "info"
      );
      return;
    }

    const oldTrack = localStream.getAudioTracks()[0];
    let hotApplied = false;
    if (oldTrack && typeof oldTrack.applyConstraints === "function") {
      try {
        await oldTrack.applyConstraints({
          echoCancellation: c.echoCancellation,
          noiseSuppression: c.noiseSuppression,
          autoGainControl: c.autoGainControl,
        });
        const actual = oldTrack.getSettings ? oldTrack.getSettings() : {};
        if (
          (actual.noiseSuppression === undefined || actual.noiseSuppression === c.noiseSuppression) &&
          (actual.echoCancellation === undefined || actual.echoCancellation === c.echoCancellation)
        ) {
          hotApplied = true;
        }
      } catch (_) {
        hotApplied = false;
      }
    }

    if (!hotApplied) {
      try {
        const newStream = await navigator.mediaDevices.getUserMedia({ audio: c });
        const newTrack = newStream.getAudioTracks()[0];
        if (newTrack) {
          newTrack.enabled = !micMuted;
          const sender = pc.getSenders().find((s) => s.track && s.track.kind === "audio");
          if (sender) {
            await sender.replaceTrack(newTrack);
          }
          localStream.getTracks().forEach((tr) => tr.stop());
          localStream = newStream;
          hotApplied = true;
        }
      } catch (err) {
        addLog(t("log_mic_switch_err", { err: err.message }), "rb");
        return;
      }
    }

    const curTrack = localStream.getAudioTracks()[0];
    const st = curTrack && curTrack.getSettings ? curTrack.getSettings() : c;
    addLog(
      t("log_mic_switched", {
        ns: st.noiseSuppression ?? c.noiseSuppression,
        agc: st.autoGainControl ?? c.autoGainControl,
        aec: st.echoCancellation ?? c.echoCancellation,
      }),
      "info"
    );
  }

  function addLog(msg, cls = "") {
    const el = document.createElement("div");
    el.className = `log-line ${cls}`;
    el.textContent = `[${fmtTime()}] ${msg}`;
    const box = $("eventLog");
    box.appendChild(el);
    box.scrollTop = box.scrollHeight;
  }

  function setFsmState(stateName) {
    document.querySelectorAll("#fsmPills .pill").forEach((pill) => {
      pill.classList.toggle("active", pill.dataset.state === stateName);
    });
  }

  function setConnectedUi(connected) {
    $("connDot").classList.toggle("connected", connected);
    btnConnect.disabled = connected;
    btnMuteMic.disabled = !connected || !localStream;
    btnDisconnect.disabled = !connected;
    btnReset.disabled = !connected;
    btnSendText.disabled = !connected;
    btnBackchannel.disabled = !connected;
    btnBargeIn.disabled = !connected;
  }

  function sendDc(obj) {
    if (dc && dc.readyState === "open") {
      dc.send(JSON.stringify(obj));
    }
  }

  function clearEmptyHint() {
    const hint = document.querySelector(".empty-hint");
    if (hint) hint.remove();
  }

  function upsertTranscript(ev) {
    clearEmptyHint();
    const key = `${ev.role}-${ev.turn_id}`;
    let item = bubbleMap.get(key);
    // Avoid creating an empty finalized assistant ghost bubble when barged in before first token
    if (
      !item &&
      ev.role === "assistant" &&
      ev.is_final &&
      !ev.committed_text &&
      !ev.speculative_text &&
      !ev.discarded_text
    ) {
      pendingRollbackTags.delete(ev.turn_id);
      return;
    }
    if (!item) {
      const el = document.createElement("div");
      el.className = `bubble ${ev.role}`;
      el.innerHTML = `<div class="bubble-role"><span class="b-role-label">${
        ev.role === "user" ? t("role_user") : t("role_assistant")
      } #${ev.turn_id}</span><span class="b-status"></span></div><div class="b-body"></div><div class="b-extra"></div>`;
      $("transcriptList").appendChild(el);
      item = { el, role: ev.role, turnId: ev.turn_id, isFinal: Boolean(ev.is_final) };
      bubbleMap.set(key, item);
      if (ev.role === "assistant" && pendingRollbackTags.has(ev.turn_id)) {
        const pend = pendingRollbackTags.get(ev.turn_id);
        pendingRollbackTags.delete(ev.turn_id);
        renderRollbackTagOnItem(item, pend);
      }
    }
    item.isFinal = Boolean(ev.is_final);
    const body = item.el.querySelector(".b-body");
    body.innerHTML = "";

    const committed = document.createElement("span");
    committed.textContent = ev.committed_text || "";
    body.appendChild(committed);

    if (ev.speculative_text) {
      const spec = document.createElement("span");
      spec.className = "text-spec";
      spec.textContent = ev.speculative_text;
      body.appendChild(spec);
    }
    if (ev.discarded_text) {
      const disc = document.createElement("span");
      disc.className = "text-disc";
      disc.textContent = ev.discarded_text;
      body.appendChild(disc);
    }

    const status = item.el.querySelector(".b-status");
    status.textContent = item.isFinal ? t("turn_done") : t("turn_streaming");
    const list = $("transcriptList");
    list.scrollTop = list.scrollHeight;
  }

  function renderRollbackTagOnItem(item, ev) {
    if (!item || (!ev.discarded_text && ev.kept_text)) return;
    const extra = item.el.querySelector(".b-extra");
    if (extra) {
      extra.innerHTML = `<span class="rb-tag">ROLLBACK snap=#${ev.target_snapshot_id} · played=${ev.played_ms}ms · DMA=${ev.restore_dma_ms}ms</span>`;
    }
  }

  function attachRollbackTag(ev) {
    if (!ev.discarded_text && ev.kept_text) return;
    const key = `assistant-${ev.turn_id}`;
    const item = bubbleMap.get(key);
    if (item) {
      renderRollbackTagOnItem(item, ev);
    } else {
      pendingRollbackTags.set(ev.turn_id, ev);
    }
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function highlightRwkvContext(raw) {
    let html = escapeHtml(raw);
    html = html.replace(/(^|\n)(System:)/g, '$1<span class="ctx-role-sys">$2</span>');
    html = html.replace(/(^|\n)(User:)/g, '$1<span class="ctx-role-user">$2</span>');
    html = html.replace(/(^|\n)(Assistant:)/g, '$1<span class="ctx-role-asst">$2</span>');
    html = html.replace(/(&lt;think&gt;[\s\S]*?&lt;\/think&gt;)/g, '<span class="ctx-tag-think">$1</span>');
    html = html.replace(
      /(\[(?:情绪:[^\]]+|Emotion:[^\]]+|笑声|哭泣|哼唱|laughter|crying|singing)\])/g,
      '<span class="ctx-tag-emo">$1</span>'
    );
    return html;
  }

  function clearFlushMute() {
    if (flushMuteTimer !== null) {
      clearTimeout(flushMuteTimer);
      flushMuteTimer = null;
    }
    remoteAudio.muted = false;
  }

  function renderContextSnapshot(ev, keepTime = false) {
    lastContextEv = { ...ev, _ts: keepTime && ev._ts ? ev._ts : fmtTime() };
    latestRawContext = ev.raw_context || "";
    const tokLabel = `${ev.elapsed_tokens || 0} tok`;
    const note = ev.note ? ` · ${ev.note}` : "";
    const metaText = `Turn #${ev.turn_id || 0} · ${tokLabel}${note} · ${t("ctx_updated")} ${lastContextEv._ts}`;
    const highlighted = highlightRwkvContext(latestRawContext || t("ctx_empty"));

    ctxTokensBadge.textContent = tokLabel;
    ctxMeta.textContent = metaText;
    ctxPre.innerHTML = highlighted;
    ctxPre.scrollTop = ctxPre.scrollHeight;

    ctxModalTokens.textContent = tokLabel;
    ctxModalMeta.textContent = metaText;
    ctxModalPre.innerHTML = highlighted;
    ctxModalPre.scrollTop = ctxModalPre.scrollHeight;
  }

  function setSideTab(tab) {
    const isCtx = tab === "context";
    tabLog.classList.toggle("active", !isCtx);
    tabContext.classList.toggle("active", isCtx);
    eventLogBox.classList.toggle("hidden", isCtx);
    contextView.classList.toggle("hidden", !isCtx);
    btnClearLog.classList.toggle("hidden", isCtx);
    btnCopyCtx.classList.toggle("hidden", !isCtx);
    btnExpandCtx.classList.toggle("hidden", !isCtx);
  }

  function copyLatestContext() {
    if (!latestRawContext) return;
    navigator.clipboard?.writeText(latestRawContext).then(() => {
      addLog(t("log_ctx_copied"), "info");
    }).catch(() => {});
  }

  function handleServerEvent(ev) {
    switch (ev.type) {
      case "session_info":
        hasSessionStackMeta = true;
        updateHeaderModelBadges(ev.backend, `L${ev.num_layers}/C${ev.hidden_size}`, false);
        $("stackMeta").textContent =
          `VAD: ${ev.vad_backend}\nASR: ${ev.asr_backend}\nTTS: ${ev.tts_backend}\n` +
          `State Snapshot: ${(ev.state_bytes_per_slot / (1024 * 1024)).toFixed(2)} MB/slot · TimeSlice=${ev.timeslice_ms}ms`;
        chkPidGate.checked = Boolean(ev.pid_gate_enabled);
        if (ev.nearfield_rms_threshold != null) {
          rngNearfield.value = String(ev.nearfield_rms_threshold);
          lblNearfield.textContent = Number(ev.nearfield_rms_threshold).toFixed(3);
        }
        if (selTts && ev.tts_backend) {
          const lower = String(ev.tts_backend).toLowerCase();
          if (lower.includes("matcha")) {
            selTts.value = "matcha";
            activeTtsMode = "matcha";
          } else if (lower.includes("kokoro")) {
            selTts.value = "kokoro";
            activeTtsMode = "kokoro";
          } else if (lower.includes("edge")) {
            selTts.value = "edge";
            activeTtsMode = "edge";
          }
        }
        addLog(t("log_loaded", { backend: ev.backend, tts: ev.tts_backend }), "info");
        break;

      case "tts_error":
        if (selTts && activeTtsMode) {
          selTts.value = activeTtsMode;
        }
        addLog(t("log_tts_fail", { msg: ev.message || t("log_unknown_err") }), "rb");
        break;

      case "state_transition":
        setFsmState(ev.new_state);
        fsmReasonMode = "live";
        fsmReasonRaw = ev.reason || ev.new_state;
        refreshFsmReason();
        if ($("fsmReason")) {
          $("fsmReason").title = `${ev.prev_state} -> ${ev.new_state} (${ev.reason || ""})`;
        }
        updatePidBadge(ev.pid_frozen, ev.skipped_silence_frames);
        addLog(`FSM ${ev.prev_state} -> ${ev.new_state} (${ev.reason})`, "fsm");
        if (
          speechRec &&
          ev.prev_state === "LISTENING" &&
          (ev.new_state === "SPEAKING" || ev.new_state === "IDLE")
        ) {
          try { speechRec.abort(); } catch (_) {}
        }
        break;

      case "vad_telemetry":
        updatePidBadge(ev.pid_frozen, ev.skipped_silence_frames);
        const pct = Math.min(100, Math.round(ev.prob * 100));
        $("vadMeter").style.width = `${pct}%`;
        $("vadProb").textContent = `${ev.prob.toFixed(2)} | rms ${ev.rms.toFixed(3)}`;
        break;

      case "transcript":
        upsertTranscript(ev);
        break;

      case "rollback":
        attachRollbackTag(ev);
        addLog(
          `ROLLBACK turn=#${ev.turn_id} snap=#${ev.target_snapshot_id} played=${ev.played_ms}ms DMA=${ev.restore_dma_ms}ms discarded="${ev.discarded_text}"`,
          "rb"
        );
        break;

      case "flush_audio": {
        if (flushMuteTimer !== null) {
          clearTimeout(flushMuteTimer);
          flushMuteTimer = null;
        }
        if (typeof ev.turn_id === "number") {
          lastFlushedTurnId = Math.max(lastFlushedTurnId, ev.turn_id);
        }
        remoteAudio.muted = true;
        const muteMs = Math.round(Math.max(40, Math.min(140, (lastBufferMs ?? 60) + 20)));
        flushMuteTimer = setTimeout(() => {
          flushMuteTimer = null;
          remoteAudio.muted = false;
        }, muteMs);
        addLog(`FLUSH_AUDIO turn=#${ev.turn_id} (${ev.reason}, mute=${muteMs}ms)`, "rb");
        break;
      }

      case "latency_metrics":
        if (ev.ttfa_ms != null) {
          if (typeof ev.turn_id === "number" && ev.turn_id > lastFlushedTurnId && flushMuteTimer !== null) {
            clearFlushMute();
          }
          $("mTtfa").textContent = `${ev.ttfa_ms} ms`;
        }
        if (ev.barge_in_ms != null) $("mBargeIn").textContent = `${ev.barge_in_ms} ms`;
        if (ev.rwkv_decode_ms_per_tok != null) $("mDecode").textContent = `${ev.rwkv_decode_ms_per_tok} ms/tok`;
        if (ev.ring_capture_ms != null) $("mCapture").textContent = `${ev.ring_capture_ms} ms`;
        if (ev.ring_restore_ms != null) $("mRestore").textContent = `${ev.ring_restore_ms} ms`;
        $("mRingSlots").textContent = `${ev.ring_used_slots} / ${ev.ring_capacity}`;
        if (ev.vram_used_mb != null && ev.vram_total_mb != null) {
          $("mVram").textContent = `${ev.vram_used_mb} / ${ev.vram_total_mb} MB`;
        }
        break;

      case "context_snapshot":
        renderContextSnapshot(ev);
        break;
    }
  }

  function updatePidBadge(frozen, skipped) {
    const el = $("pidStatus");
    el.textContent = frozen ? "FROZEN" : "ACTIVE";
    el.className = `pid-badge ${frozen ? "frozen" : "active"}`;
    $("pidSkipped").textContent = `skipped ${skipped} silence frames`;
    pidState = frozen ? "frozen" : "active";
    refreshPidSub();
  }

  function startBrowserAsr() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      addLog(t("log_no_web_speech"), "rb");
      chkBrowserAsr.checked = false;
      return;
    }
    speechRec = new SpeechRecognition();
    speechRec.lang = currentLang === "en" ? "en-US" : "zh-CN";
    speechRec.continuous = true;
    speechRec.interimResults = true;
    speechRec.onresult = (event) => {
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        const text = res[0].transcript.trim();
        if (text) {
          sendDc({ type: "browser_asr", text, is_final: res.isFinal, from_mic: true });
        }
      }
    };
    speechRec.onend = () => {
      if (chkBrowserAsr.checked && pc) {
        try { speechRec.start(); } catch (_) {}
      }
    };
    speechRec.start();
    addLog(t("log_browser_asr_on"), "info");
  }

  function stopBrowserAsr() {
    if (speechRec) {
      try { speechRec.onend = null; speechRec.stop(); } catch (_) {}
      speechRec = null;
    }
  }

  function stopPlaybackTelemetry() {
    if (playbackTimer) {
      clearInterval(playbackTimer);
      playbackTimer = null;
    }
    playbackStatsInFlight = false;
    prevJbDelay = null;
    prevJbEmitted = null;
    lastBufferMs = null;
  }

  function startPlaybackTelemetry() {
    stopPlaybackTelemetry();
    playbackTimer = setInterval(() => {
      if (!pc || !dc || dc.readyState !== "open" || playbackStatsInFlight) return;
      if (typeof pc.getStats !== "function") return;
      playbackStatsInFlight = true;
      pc.getStats()
        .then((stats) => {
          let bufferMs = null;
          stats.forEach((report) => {
            if (
              report.type === "inbound-rtp" &&
              (report.kind === "audio" || report.mediaType === "audio")
            ) {
              const delay = report.jitterBufferDelay;
              const emitted = report.jitterBufferEmittedCount;
              if (typeof delay === "number" && typeof emitted === "number" && emitted > 0) {
                if (
                  prevJbDelay !== null &&
                  prevJbEmitted !== null &&
                  emitted > prevJbEmitted &&
                  delay >= prevJbDelay
                ) {
                  bufferMs = ((delay - prevJbDelay) / (emitted - prevJbEmitted)) * 1000.0;
                } else {
                  bufferMs = (delay / emitted) * 1000.0;
                }
                prevJbDelay = delay;
                prevJbEmitted = emitted;
              } else if (typeof report.jitterBufferTargetDelay === "number") {
                bufferMs = report.jitterBufferTargetDelay * 1000.0;
              } else if (typeof report.jitterBufferMinimumDelay === "number") {
                bufferMs = report.jitterBufferMinimumDelay * 1000.0;
              }
            }
          });
          if (bufferMs !== null && Number.isFinite(bufferMs)) {
            const clamped = Math.round(Math.max(0, Math.min(400, bufferMs)) * 10) / 10;
            lastBufferMs = clamped;
            sendDc({ type: "playback_ack", buffer_ms: clamped });
          }
        })
        .catch(() => {})
        .finally(() => {
          playbackStatsInFlight = false;
        });
    }, 100);
  }

  async function connect() {
    if (connState !== "idle") return;
    btnConnect.disabled = true;
    connState = "connecting";
    micMuted = false;
    refreshMuteButton();
    refreshConnectButton();
    try {
      const micConstraints = getMicAudioConstraints();
      addLog(
        t("log_req_mic", {
          ns: micConstraints.noiseSuppression ? t("on") : t("off"),
          aec: micConstraints.echoCancellation ? t("on") : t("off"),
        }),
        "info"
      );
      localStream = await navigator.mediaDevices.getUserMedia({
        audio: micConstraints,
      });
      const trk = localStream.getAudioTracks()[0];
      const st = trk && trk.getSettings ? trk.getSettings() : micConstraints;
      addLog(
        t("log_mic_ready", {
          ns: st.noiseSuppression ?? micConstraints.noiseSuppression,
          agc: st.autoGainControl ?? micConstraints.autoGainControl,
          aec: st.echoCancellation ?? micConstraints.echoCancellation,
        }),
        "info"
      );
    } catch (err) {
      addLog(t("log_mic_unavail", { err: err.message }), "rb");
      localStream = null;
    }

    pc = new RTCPeerConnection({ iceServers: [] });
    pc.oniceconnectionstatechange = () => {
      addLog(t("log_ice_state", { state: pc.iceConnectionState }), "fsm");
      if (pc.iceConnectionState === "failed") {
        addLog(t("log_ice_failed"), "rb");
      }
    };
    pc.onconnectionstatechange = () => {
      if (!pc) return;
      const st = pc.connectionState;
      addLog(t("log_pc_state", { state: st }), "fsm");
      if (st === "failed" || st === "closed") {
        disconnect();
      }
    };

    dc = pc.createDataChannel("duplex-control");
    dc.onopen = () => {
      connState = "connected";
      setConnectedUi(true);
      refreshConnectButton();
      addLog(t("log_dc_ready"), "info");
      startPlaybackTelemetry();
      if (chkBrowserAsr.checked) startBrowserAsr();
    };
    dc.onclose = () => {
      stopPlaybackTelemetry();
      addLog(t("log_dc_closed"), "rb");
    };
    dc.onerror = (e) => {
      addLog(t("log_dc_err", { err: e.message || e }), "rb");
    };
    dc.onmessage = (evt) => {
      try {
        handleServerEvent(JSON.parse(evt.data));
      } catch (e) {
        console.error(e);
      }
    };

    pc.ontrack = (evt) => {
      if (evt.track.kind === "audio") {
        remoteAudio.srcObject = evt.streams[0] || new MediaStream([evt.track]);
        remoteAudio.play().catch(() => {});
      }
    };

    if (localStream) {
      localStream.getTracks().forEach((tr) => pc.addTrack(tr, localStream));
    } else {
      pc.addTransceiver("audio", { direction: "recvonly" });
    }

    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);

    await new Promise((resolve) => {
      if (pc.iceGatheringState === "complete") return resolve();
      const check = () => {
        if (pc.iceGatheringState === "complete") {
          pc.removeEventListener("icegatheringstatechange", check);
          resolve();
        }
      };
      pc.addEventListener("icegatheringstatechange", check);
      setTimeout(resolve, 1500);
    });

    const offerPayload = {
      sdp: pc.localDescription.sdp,
      type: pc.localDescription.type,
    };
    if (selTts && (Array.isArray(healthTtsOptions) || activeTtsMode)) {
      offerPayload.tts_backend = selTts.value;
    }
    const resp = await fetch("/api/offer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(offerPayload),
    });
    if (!resp.ok) {
      throw new Error(`Offer failed: ${resp.status} ${await resp.text()}`);
    }
    const answer = await resp.json();
    sessionId = answer.session_id;
    await pc.setRemoteDescription({ sdp: answer.sdp, type: answer.type });
    addLog(t("log_session_open", { id: sessionId }), "info");
  }

  function resetMetricCards() {
    $("mTtfa").textContent = "-- ms";
    $("mBargeIn").textContent = "-- ms";
    $("mDecode").textContent = "-- ms/tok";
    $("mCapture").textContent = "-- ms";
    $("mRestore").textContent = "-- ms";
    $("mRingSlots").textContent = "0 / 64";
  }

  async function disconnect(silent = false) {
    if (disconnecting) return;
    disconnecting = true;
    try {
      stopBrowserAsr();
      stopPlaybackTelemetry();
      clearFlushMute();
      lastFlushedTurnId = -1;
      pendingRollbackTags.clear();
      micMuted = false;
      refreshMuteButton();
      if (dc) { try { dc.close(); } catch (_) {} dc = null; }
      if (pc) {
        try {
          pc.onconnectionstatechange = null;
          pc.oniceconnectionstatechange = null;
          pc.close();
        } catch (_) {}
        pc = null;
      }
      if (localStream) {
        localStream.getTracks().forEach((tr) => tr.stop());
        localStream = null;
      }
      if (sessionId) {
        const sidToDelete = sessionId;
        sessionId = null;
        fetch(`/api/sessions/${sidToDelete}`, { method: "DELETE", keepalive: true }).catch(() => {});
      }
      connState = "idle";
      setConnectedUi(false);
      refreshConnectButton();
      setFsmState("IDLE");
      fsmReasonMode = "disconnected";
      refreshFsmReason();
      if (!silent) addLog(t("log_disconnected"));
    } finally {
      disconnecting = false;
    }
  }

  window.addEventListener("pagehide", () => {
    if (sessionId) {
      const sidToDelete = sessionId;
      sessionId = null;
      fetch(`/api/sessions/${sidToDelete}`, { method: "DELETE", keepalive: true }).catch(() => {});
    }
  });

  btnConnect.addEventListener("click", () => {
    connect().catch((err) => {
      addLog(t("log_conn_failed", { err: err.message }), "rb");
      disconnect();
    });
  });
  btnDisconnect.addEventListener("click", () => disconnect());
  btnMuteMic.addEventListener("click", () => {
    if (!localStream) return;
    micMuted = !micMuted;
    localStream.getAudioTracks().forEach((tr) => { tr.enabled = !micMuted; });
    refreshMuteButton();
    addLog(micMuted ? t("log_mic_muted") : t("log_mic_unmuted"), "info");
  });
  btnReset.addEventListener("click", () => {
    clearFlushMute();
    lastFlushedTurnId = -1;
    pendingRollbackTags.clear();
    bubbleMap.clear();
    $("transcriptList").innerHTML = "";
    resetMetricCards();
    sendDc({ type: "reset_session" });
    addLog(t("log_reset_req"), "info");
  });

  function sendInputText() {
    const val = txtInput.value.trim();
    if (!val) return;
    if (!dc || dc.readyState !== "open") {
      addLog(t("log_no_dc"), "rb");
      return;
    }
    txtInput.value = "";
    sendDc({ type: "text_turn", text: val });
  }

  btnSendText.addEventListener("click", sendInputText);
  txtInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") sendInputText();
  });

  btnBackchannel.addEventListener("click", () => {
    sendDc({ type: "browser_asr", text: t("backchannel_phrase"), is_final: true, from_mic: false });
  });

  btnBargeIn.addEventListener("click", () => {
    const val = txtInput.value.trim();
    if (val) txtInput.value = "";
    sendDc({ type: "force_barge_in", text: val || null });
  });

  chkPidGate.addEventListener("change", () => {
    sendDc({ type: "toggle_pid_gate", enabled: chkPidGate.checked });
  });

  if (chkNoiseSuppression) {
    chkNoiseSuppression.addEventListener("change", () => {
      applyLiveMicConstraints();
    });
  }
  if (chkEchoCancel) {
    chkEchoCancel.addEventListener("change", () => {
      applyLiveMicConstraints();
    });
  }

  rngNearfield.addEventListener("input", () => {
    const v = Number(rngNearfield.value);
    lblNearfield.textContent = v.toFixed(3);
    sendDc({ type: "set_nearfield_rms", threshold: v });
  });

  chkBrowserAsr.addEventListener("change", () => {
    if (chkBrowserAsr.checked && pc) startBrowserAsr();
    else stopBrowserAsr();
  });

  btnClearLog.addEventListener("click", () => {
    $("eventLog").innerHTML = "";
  });
  tabLog.addEventListener("click", () => setSideTab("log"));
  tabContext.addEventListener("click", () => setSideTab("context"));
  btnCopyCtx.addEventListener("click", copyLatestContext);
  btnModalCopyCtx.addEventListener("click", copyLatestContext);
  btnExpandCtx.addEventListener("click", () => ctxModal.classList.remove("hidden"));
  btnModalClose.addEventListener("click", () => ctxModal.classList.add("hidden"));
  ctxModal.addEventListener("click", (e) => {
    if (e.target === ctxModal) ctxModal.classList.add("hidden");
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") ctxModal.classList.add("hidden");
  });

  if (selTts) {
    selTts.addEventListener("change", async () => {
      const mode = selTts.value;
      if (dc && dc.readyState === "open") {
        addLog(t("log_tts_switching", { mode }), "info");
        sendDc({ type: "set_tts_backend", tts_backend: mode });
      } else {
        try {
          const r = await fetch("/api/tts", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ tts_backend: mode }),
          });
          const d = await r.json();
          if (!r.ok || !d.ok) {
            if (activeTtsMode) selTts.value = activeTtsMode;
            addLog(t("log_tts_fail", { msg: d.detail || r.status }), "rb");
          } else {
            activeTtsMode = d.tts_backend || mode;
            addLog(t("log_tts_selected", { name: d.tts_name }), "info");
          }
        } catch (err) {
          if (activeTtsMode) selTts.value = activeTtsMode;
          addLog(t("log_tts_req_fail", { err: err.message }), "rb");
        }
      }
    });
  }

  // Initial backend health check & populate available TTS options
  fetch("/api/health")
    .then((r) => r.json())
    .then((d) => {
      if (d.backend) {
        const hasDims = Boolean(d.num_layers && d.hidden_size);
        updateHeaderModelBadges(
          d.backend,
          hasDims ? `L${d.num_layers}/C${d.hidden_size}` : "",
          !hasDims
        );
      }
      if (Array.isArray(d.tts_options) && d.tts_options.length > 0) {
        healthTtsOptions = d.tts_options;
        renderTtsOptions(false);
        if (selTts && d.tts_backend) {
          selTts.value = d.tts_backend;
          activeTtsMode = d.tts_backend;
        }
      }
      if (d.tts_name) {
        healthTtsName = d.tts_name;
        if (!hasSessionStackMeta) {
          $("stackMeta").textContent = t("stack_meta_health", { tts: healthTtsName });
        }
      }
    })
    .catch(() => {});
})();
