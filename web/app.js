(() => {
  const $ = (id) => document.getElementById(id);

  let pc = null;
  let dc = null;
  let localStream = null;
  let sessionId = null;
  let playbackTimer = null;
  let audioCtx = null;
  let speechRec = null;
  let playedOffsetBaseMs = 0;

  const bubbleMap = new Map(); // key: `${role}-${turnId}` -> DOM element

  const btnConnect = $("btnConnect");
  const btnMuteMic = $("btnMuteMic");
  const btnDisconnect = $("btnDisconnect");
  const btnReset = $("btnReset");
  const btnTheme = $("btnTheme");
  const selTts = $("selTts");
  let micMuted = false;

  const sysLightQuery = window.matchMedia ? window.matchMedia("(prefers-color-scheme: light)") : null;

  function getSystemTheme() {
    return sysLightQuery && sysLightQuery.matches ? "light" : "dark";
  }

  function applyTheme(theme, persist = false) {
    const t = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", t);
    if (persist) {
      try {
        localStorage.setItem("rwkv_duplex_theme", t);
      } catch (_) {}
    }
    if (btnTheme) {
      btnTheme.textContent = t === "light" ? "☾ 深色" : "☀ 浅色";
      btnTheme.title = t === "light" ? "切换到深色主题（默认跟随系统）" : "切换到浅色主题（默认跟随系统）";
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

  function updateHeaderModelBadges(backendStr, specSuffix = "") {
    const raw = String(backendStr || "").trim();
    const modelEl = $("modelBadge");
    const specEl = $("specBadge");
    const wrapEl = $("brandBadges");
    const fullText = specSuffix ? `${raw} · ${specSuffix}` : raw;
    if (wrapEl) wrapEl.title = fullText;

    // Extract concise model name from e.g. "RWKV-Infer4CUDA (rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq) [NativeAudio + L2-Plugin C++]"
    const parenMatch = raw.match(/\(([^)]+)\)/);
    const bracketMatch = raw.match(/\[([^\]]+)\]/);
    let modelShort = parenMatch ? parenMatch[1].replace(/\.(rwkvq|pth)$/i, "") : raw.replace(/\s*\[[^\]]+\]\s*/g, "").trim();
    let modePart = bracketMatch ? bracketMatch[1].replace(/\s*C\+\+\s*/i, "").trim() : "";
    let specParts = [];
    if (modePart) specParts.push(modePart);
    if (specSuffix) specParts.push(specSuffix);

    if (modelEl) {
      modelEl.textContent = modelShort || raw || "等待连接...";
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
  let latestRawContext = "";
  const txtInput = $("txtInput");
  const chkPidGate = $("chkPidGate");
  const chkBrowserAsr = $("chkBrowserAsr");
  const chkNoiseSuppression = $("chkNoiseSuppression");
  const chkEchoCancel = $("chkEchoCancel");
  const micModeBadge = $("micModeBadge");
  const rngNearfield = $("rngNearfield");
  const lblNearfield = $("lblNearfield");
  const remoteAudio = $("remoteAudio");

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

  function updateMicModeBadge() {
    if (!micModeBadge) return;
    const ns = chkNoiseSuppression ? chkNoiseSuppression.checked : true;
    const aec = chkEchoCancel ? chkEchoCancel.checked : true;
    let label = "AEC + 降噪";
    let isRaw = false;
    if (!ns && !aec) {
      label = "原始音频 RAW";
      isRaw = true;
    } else if (!ns && aec) {
      label = "仅 AEC (无降噪)";
      isRaw = true;
    } else if (ns && !aec) {
      label = "仅降噪 (无 AEC)";
    }
    micModeBadge.textContent = label;
    micModeBadge.classList.toggle("raw", isRaw);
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
  updateMicModeBadge();

  async function applyLiveMicConstraints() {
    const c = getMicAudioConstraints();
    try {
      localStorage.setItem("rwkv_duplex_ns", c.noiseSuppression ? "1" : "0");
      localStorage.setItem("rwkv_duplex_aec", c.echoCancellation ? "1" : "0");
    } catch (_) {}
    updateMicModeBadge();

    if (!pc || !localStream) {
      addLog(
        `麦克风采集设置已更新 (降噪NS/AGC=${c.noiseSuppression ? "开" : "关"}, 回声消除AEC=${c.echoCancellation ? "开" : "关"})，通话时生效`,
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
          localStream.getTracks().forEach((t) => t.stop());
          localStream = newStream;
          hotApplied = true;
        }
      } catch (err) {
        addLog(`实时切换麦克风原始音频失败: ${err.message}`, "rb");
        return;
      }
    }

    const curTrack = localStream.getAudioTracks()[0];
    const st = curTrack && curTrack.getSettings ? curTrack.getSettings() : c;
    addLog(
      `已实时切换麦克风模式 (NS=${st.noiseSuppression ?? c.noiseSuppression}, AGC=${st.autoGainControl ?? c.autoGainControl}, AEC=${st.echoCancellation ?? c.echoCancellation})`,
      "info"
    );
  }

  function addLog(msg, cls = "") {
    const el = document.createElement("div");
    el.className = `log-line ${cls}`;
    const t = new Date().toLocaleTimeString("zh-CN", { hour12: false });
    el.textContent = `[${t}] ${msg}`;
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
    let el = bubbleMap.get(key);
    if (!el) {
      el = document.createElement("div");
      el.className = `bubble ${ev.role}`;
      el.innerHTML = `<div class="bubble-role"><span>${
        ev.role === "user" ? "用户" : "RWKV-7 助手"
      } #${ev.turn_id}</span><span class="b-status"></span></div><div class="b-body"></div><div class="b-extra"></div>`;
      $("transcriptList").appendChild(el);
      bubbleMap.set(key, el);
    }
    const body = el.querySelector(".b-body");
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

    const status = el.querySelector(".b-status");
    status.textContent = ev.is_final ? "完成" : "流式中...";
    const list = $("transcriptList");
    list.scrollTop = list.scrollHeight;
  }

  function attachRollbackTag(ev) {
    // Only show the red ROLLBACK pill when text was actually cut off (or interrupted before first word)
    if (!ev.discarded_text && ev.kept_text) return;
    const key = `assistant-${ev.turn_id}`;
    const el = bubbleMap.get(key);
    if (el) {
      const extra = el.querySelector(".b-extra");
      extra.innerHTML = `<span class="rb-tag">ROLLBACK snap=#${ev.target_snapshot_id} · played=${ev.played_ms}ms · DMA=${ev.restore_dma_ms}ms</span>`;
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
    html = html.replace(/(\[(?:情绪:[^\]]+|笑声|哭泣|哼唱)\])/g, '<span class="ctx-tag-emo">$1</span>');
    return html;
  }

  function renderContextSnapshot(ev) {
    latestRawContext = ev.raw_context || "";
    const tokLabel = `${ev.elapsed_tokens || 0} tok`;
    const note = ev.note ? ` · ${ev.note}` : "";
    const t = new Date().toLocaleTimeString("zh-CN", { hour12: false });
    const metaText = `Turn #${ev.turn_id || 0} · ${tokLabel}${note} · 更新于 ${t}`;
    const highlighted = highlightRwkvContext(latestRawContext || "(空上下文)");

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
      addLog("已复制 RWKV 原始上下文到剪贴板", "info");
    }).catch(() => {});
  }

  function handleServerEvent(ev) {
    switch (ev.type) {
      case "session_info":
        updateHeaderModelBadges(ev.backend, `L${ev.num_layers}/C${ev.hidden_size}`);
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
          if (lower.includes("matcha")) selTts.value = "matcha";
          else if (lower.includes("kokoro")) selTts.value = "kokoro";
          else if (lower.includes("edge")) selTts.value = "edge";
        }
        addLog(`已加载 ${ev.backend} (${ev.tts_backend})`, "info");
        break;

      case "tts_error":
        addLog(`TTS 切换失败: ${ev.message || "未知错误"}`, "rb");
        break;

      case "state_transition":
        setFsmState(ev.new_state);
        if ($("fsmReason")) {
          $("fsmReason").textContent = ev.reason || ev.new_state;
          $("fsmReason").title = `${ev.prev_state} -> ${ev.new_state} (${ev.reason || ""})`;
        }
        updatePidBadge(ev.pid_frozen, ev.skipped_silence_frames);
        addLog(`FSM ${ev.prev_state} -> ${ev.new_state} (${ev.reason})`, "fsm");
        // Reset Chrome Web Speech interim buffer after server auto-endpoints LISTENING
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

      case "flush_audio":
        // Immediately mute/reset jitter tail on browser side during barge-in
        remoteAudio.muted = true;
        setTimeout(() => { remoteAudio.muted = false; }, 120);
        addLog(`FLUSH_AUDIO turn=#${ev.turn_id} (${ev.reason})`, "rb");
        break;

      case "latency_metrics":
        if (ev.ttfa_ms != null) $("mTtfa").textContent = `${ev.ttfa_ms} ms`;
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
    const sub = $("pidSub");
    if (sub) {
      sub.textContent = frozen
        ? "静音段已冻结隐状态 (S_t = S_t-1)，零算力漂移"
        : "语音活跃中，RWKV 实时步进隐状态";
    }
  }

  function startBrowserAsr() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      addLog("当前浏览器不支持 Web Speech API，请使用本地 Zipformer 或文本输入。", "rb");
      chkBrowserAsr.checked = false;
      return;
    }
    speechRec = new SpeechRecognition();
    speechRec.lang = "zh-CN";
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
    addLog("浏览器 Web Speech 辅助识别已启动", "info");
  }

  function stopBrowserAsr() {
    if (speechRec) {
      try { speechRec.onend = null; speechRec.stop(); } catch (_) {}
      speechRec = null;
    }
  }

  async function connect() {
    btnConnect.disabled = true;
    btnConnect.textContent = "正在连接 WebRTC...";
    try {
      const micConstraints = getMicAudioConstraints();
      addLog(
        `正在请求麦克风权限 (降噪NS/AGC=${micConstraints.noiseSuppression ? "开" : "关"}, AEC=${micConstraints.echoCancellation ? "开" : "关"})...`,
        "info"
      );
      localStream = await navigator.mediaDevices.getUserMedia({
        audio: micConstraints,
      });
      const trk = localStream.getAudioTracks()[0];
      const st = trk && trk.getSettings ? trk.getSettings() : micConstraints;
      addLog(
        `麦克风已就绪 (NS=${st.noiseSuppression ?? micConstraints.noiseSuppression}, AGC=${st.autoGainControl ?? micConstraints.autoGainControl}, AEC=${st.echoCancellation ?? micConstraints.echoCancellation})`,
        "info"
      );
    } catch (err) {
      addLog(`麦克风不可用 (${err.message})，改用无麦数据通道模式连接`, "rb");
      localStream = null;
    }

    pc = new RTCPeerConnection({ iceServers: [] });
    pc.oniceconnectionstatechange = () => {
      addLog(`ICE 状态: ${pc.iceConnectionState}`, "fsm");
      if (pc.iceConnectionState === "failed") {
        addLog("WebRTC ICE 连接失败，请检查防火墙或本地代理设置。", "rb");
      }
    };
    pc.onconnectionstatechange = () => {
      addLog(`PeerConnection 状态: ${pc.connectionState}`, "fsm");
      if (pc.connectionState === "failed" || pc.connectionState === "closed") {
        setConnectedUi(false);
        btnConnect.textContent = "开始 WebRTC 通话";
      }
    };

    dc = pc.createDataChannel("duplex-control");
    dc.onopen = () => {
      setConnectedUi(true);
      btnConnect.textContent = "通话中 (WebRTC)";
      addLog("WebRTC DataChannel 已就绪，可以开始语音或文字对话！", "info");
      if (chkBrowserAsr.checked) startBrowserAsr();
    };
    dc.onclose = () => {
      addLog("DataChannel 已关闭", "rb");
    };
    dc.onerror = (e) => {
      addLog(`DataChannel 错误: ${e.message || e}`, "rb");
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
      localStream.getTracks().forEach((t) => pc.addTrack(t, localStream));
    } else {
      pc.addTransceiver("audio", { direction: "recvonly" });
    }

    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);

    // Wait for ICE gathering to finish (fast on localhost)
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

    const resp = await fetch("/api/offer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sdp: pc.localDescription.sdp,
        type: pc.localDescription.type,
        tts_backend: selTts ? selTts.value : "matcha",
      }),
    });
    if (!resp.ok) {
      throw new Error(`Offer failed: ${resp.status} ${await resp.text()}`);
    }
    const answer = await resp.json();
    sessionId = answer.session_id;
    await pc.setRemoteDescription({ sdp: answer.sdp, type: answer.type });
    addLog(`WebRTC 会话已建立 (session=${sessionId})`, "info");
  }

  async function disconnect() {
    stopBrowserAsr();
    if (playbackTimer) { clearInterval(playbackTimer); playbackTimer = null; }
    if (dc) { try { dc.close(); } catch (_) {} dc = null; }
    if (pc) { try { pc.close(); } catch (_) {} pc = null; }
    if (localStream) {
      localStream.getTracks().forEach((t) => t.stop());
      localStream = null;
    }
    if (sessionId) {
      fetch(`/api/sessions/${sessionId}`, { method: "DELETE" }).catch(() => {});
      sessionId = null;
    }
    setConnectedUi(false);
    btnConnect.textContent = "开始 WebRTC 通话";
    setFsmState("IDLE");
    if ($("fsmReason")) $("fsmReason").textContent = "已断开";
    addLog("已挂断 WebRTC 会话");
  }

  btnConnect.addEventListener("click", () => {
    connect().catch((err) => {
      addLog(`连接失败: ${err.message}`, "rb");
      disconnect();
    });
  });
  btnDisconnect.addEventListener("click", () => disconnect());
  btnMuteMic.addEventListener("click", () => {
    if (!localStream) return;
    micMuted = !micMuted;
    localStream.getAudioTracks().forEach((t) => { t.enabled = !micMuted; });
    btnMuteMic.textContent = micMuted ? "麦克风: 静音" : "麦克风: 开";
    addLog(micMuted ? "已静音本地麦克风" : "已开启本地麦克风", "info");
  });
  btnReset.addEventListener("click", () => {
    bubbleMap.clear();
    $("transcriptList").innerHTML = "";
    sendDc({ type: "reset_session" });
    addLog("已请求重置 RWKV 会话状态", "info");
  });

  function sendInputText() {
    const val = txtInput.value.trim();
    if (!val) return;
    if (!dc || dc.readyState !== "open") {
      addLog("尚未建立 DataChannel 连接，请先点击“开始 WebRTC 通话”并等待通道就绪。", "rb");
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
    sendDc({ type: "browser_asr", text: "嗯，对", is_final: true, from_mic: false });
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
        addLog(`正在热切换 TTS -> ${mode}...`, "info");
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
            addLog(`TTS 切换失败: ${d.detail || r.status}`, "rb");
          } else {
            addLog(`已选择 TTS: ${d.tts_name}`, "info");
          }
        } catch (err) {
          addLog(`TTS 切换请求失败: ${err.message}`, "rb");
        }
      }
    });
  }

  // Initial backend health check & populate available TTS options
  fetch("/api/health")
    .then((r) => r.json())
    .then((d) => {
      if (d.backend) {
        const spec = (d.num_layers && d.hidden_size) ? `L${d.num_layers}/C${d.hidden_size}` : "就绪";
        updateHeaderModelBadges(d.backend, spec);
      }
      if (selTts && Array.isArray(d.tts_options) && d.tts_options.length > 0) {
        selTts.innerHTML = "";
        for (const opt of d.tts_options) {
          const o = document.createElement("option");
          o.value = opt.id;
          o.disabled = !opt.available;
          o.textContent = opt.available ? opt.label : `${opt.label} [未下载]`;
          selTts.appendChild(o);
        }
        if (d.tts_backend) {
          selTts.value = d.tts_backend;
        }
      }
      if (d.tts_name) {
        $("stackMeta").textContent = `当前默认 TTS: ${d.tts_name}\nVAD / ASR / State 信息将在连接后显示`;
      }
    })
    .catch(() => {});
})();
