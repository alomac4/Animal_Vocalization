(function () {
  "use strict";

  const SESSION_TOKEN_KEY = "bark.desktop.session-token";
  const allowedTypes = new Set(["video/mp4", "video/quicktime", "video/webm", "application/octet-stream"]);
  const stages = {
    uploading: ["Uploading video…", "Sending the selected bytes to this server."],
    queued: ["Waiting for the inference worker…", "This server processes one job at a time."],
    validating: ["Checking the clip and audio…", "Validating media clocks and preparing bark proposals."],
    detecting: ["Finding and tracking dogs…", "Running dog detection, crop processing, and breed appearance classification."],
    rendering: ["Rendering the processed video…", "Applying stable dog IDs and preparing the result."],
    ready: ["Inference complete", "The report and processed video are ready."],
  };
  const state = {
    token: "", health: null, job: null, activeJobId: null, processedUrl: null, analysisUrl: null,
    sourceUrl: null, pollTimer: null, uploadController: null, currentFile: null, activeRun: null,
    sourceDuration: null, fileBaseValid: false, fileValid: false, runs: [],
  };
  const byId = id => document.getElementById(id);
  const elements = {
    connectionForm: byId("connectionForm"), token: byId("token"), connectButton: byId("connectButton"),
    forgetButton: byId("forgetButton"), connectionBadge: byId("connectionBadge"), uploadSection: byId("uploadSection"),
    serverModeBadge: byId("serverModeBadge"), serverReadiness: byId("serverReadiness"), readinessState: byId("readinessState"),
    readinessModel: byId("readinessModel"), readinessDevice: byId("readinessDevice"), readinessScope: byId("readinessScope"),
    readinessModels: byId("readinessModels"), readinessAudio: byId("readinessAudio"), readinessLimits: byId("readinessLimits"),
    uploadForm: byId("uploadForm"), videoFile: byId("videoFile"), fileLabel: byId("fileLabel"),
    sourceInspector: byId("sourceInspector"), sourcePreview: byId("sourcePreview"), sourceName: byId("sourceName"),
    sourceSize: byId("sourceSize"), sourceType: byId("sourceType"), sourceDuration: byId("sourceDuration"),
    sourceValidation: byId("sourceValidation"), runLabel: byId("runLabel"),
    analyzeButton: byId("analyzeButton"), progressSection: byId("progressSection"), progressTitle: byId("progressTitle"),
    progressDetail: byId("progressDetail"), progressFill: byId("progressFill"), message: byId("message"),
    activeJobLabel: byId("activeJobLabel"), cancelJobButton: byId("cancelJobButton"),
    resultSection: byId("resultSection"), processedVideo: byId("processedVideo"), analysisVideo: byId("analysisVideo"),
    analysisPlaybackPanel: byId("analysisPlaybackPanel"), downloadVideo: byId("downloadVideo"), eventList: byId("eventList"),
    barkCountBadge: byId("barkCountBadge"), timelineNote: byId("timelineNote"), metricGrid: byId("metricGrid"),
    stageMetrics: byId("stageMetrics"), audioReport: byId("audioReport"), visualReport: byId("visualReport"),
    dogReport: byId("dogReport"), uncertaintyReport: byId("uncertaintyReport"), newAnalysisButton: byId("newAnalysisButton"),
    downloadReportButton: byId("downloadReportButton"), downloadJsonlButton: byId("downloadJsonlButton"),
    downloadCsvButton: byId("downloadCsvButton"), deleteResultButton: byId("deleteResultButton"),
    runChecklist: byId("runChecklist"), sessionHistorySection: byId("sessionHistorySection"),
    sessionHistoryBody: byId("sessionHistoryBody"), clearHistoryButton: byId("clearHistoryButton"),
  };

  function sessionGet() {
    try { return window.sessionStorage.getItem(SESSION_TOKEN_KEY) || ""; } catch (_) { return ""; }
  }
  function sessionSet(value) {
    try {
      if (value) window.sessionStorage.setItem(SESSION_TOKEN_KEY, value);
      else window.sessionStorage.removeItem(SESSION_TOKEN_KEY);
    } catch (_) { /* Private browser modes may reject storage; memory still works. */ }
  }
  function finite(value) { return typeof value === "number" && Number.isFinite(value); }
  function object(value) { return value !== null && typeof value === "object" && !Array.isArray(value) ? value : null; }
  function number(value) { return finite(value) ? value : null; }
  function text(value, fallback = "Not reported") {
    return typeof value === "string" && value.trim() ? value.trim() : fallback;
  }
  function label(value) { return String(value).replaceAll("_", " ").replace(/\b\w/g, part => part.toUpperCase()); }
  function formatSeconds(value, digits = 3) { return finite(value) ? `${value.toFixed(digits)} s` : "N/A"; }
  function formatBytes(value) {
    if (!finite(value) || value < 0) return "N/A";
    const units = ["B", "KiB", "MiB", "GiB"];
    let amount = value; let unit = 0;
    while (amount >= 1024 && unit < units.length - 1) { amount /= 1024; unit += 1; }
    return `${amount.toFixed(unit ? 1 : 0)} ${units[unit]}`;
  }
  function formatTime(value) {
    if (!finite(value) || value < 0) return "Unknown";
    const milliseconds = Math.round(value * 1000);
    const minutes = Math.floor(milliseconds / 60000);
    const seconds = Math.floor((milliseconds % 60000) / 1000);
    const millis = milliseconds % 1000;
    return `${minutes}:${String(seconds).padStart(2, "0")}.${String(millis).padStart(3, "0")}`;
  }

  async function api(path, options = {}) {
    if (!state.token) throw new Error("Enter the API token first.");
    const headers = new Headers(options.headers || {});
    headers.set("Authorization", `Bearer ${state.token}`);
    const response = await fetch(path, {
      ...options, headers, cache: "no-store", credentials: "omit", referrerPolicy: "no-referrer",
    });
    if (!response.ok) {
      let detail = "";
      try { detail = text((await response.json()).detail, ""); } catch (_) { detail = ""; }
      if (response.status === 401) throw new Error("The API token was rejected.");
      if (response.status === 413) throw new Error("The video is larger than this server allows.");
      if (response.status === 429) throw new Error("The inference worker is busy. Clear or finish another job first.");
      throw new Error(detail || `Server request failed (${response.status}).`);
    }
    return response;
  }

  function showMessage(message, success = false) {
    elements.message.textContent = message;
    elements.message.classList.toggle("success", success);
    elements.message.hidden = !message;
  }
  function refreshAnalyzeAvailability() {
    const busy = Boolean(state.activeJobId || state.uploadController);
    elements.analyzeButton.disabled = busy || !state.token || !state.fileValid;
  }
  function setInferenceBusy(busy) {
    elements.videoFile.disabled = busy;
    elements.runLabel.disabled = busy;
    elements.cancelJobButton.disabled = !busy;
    refreshAnalyzeAvailability();
  }
  function setConnected(connected) {
    elements.connectionBadge.textContent = connected ? "Connected locally" : "Not connected";
    elements.connectionBadge.className = `badge ${connected ? "connected" : "neutral"}`;
    elements.uploadSection.hidden = !connected;
    elements.serverReadiness.hidden = !connected;
    elements.serverModeBadge.hidden = !connected;
    refreshAnalyzeAvailability();
  }
  function renderReadiness(health) {
    const visualReady = health.weights_available === true && health.breed_weights_available === true;
    const distanceEnabled = health.distance_enabled === true || object(health.distance_estimation) !== null;
    const depthReady = !distanceEnabled || health.distance_backend !== "depth_pro"
      || (health.depth_weights_available === true && health.depth_python_available === true);
    const ready = visualReady && depthReady;
    elements.readinessState.textContent = ready ? "Configured" : "Needs review";
    elements.readinessState.classList.toggle("warning", !ready);
    elements.readinessModel.textContent = text(health.model, "Unnamed local model");
    elements.readinessDevice.textContent = `${text(health.device, "Unknown device")} · input ${finite(health.imgsz) ? health.imgsz : "?"} px`;
    elements.readinessScope.textContent = label(health.detection_scope || "full_clip");
    elements.readinessModels.textContent = visualReady
      ? `Dog + breed weights ready${health.upscaler_weights_available ? " · neural upscaler ready" : ""}`
      : `Dog weights ${health.weights_available ? "ready" : "missing"} · breed weights ${health.breed_weights_available ? "ready" : "missing"}`;
    elements.readinessAudio.textContent = health.audio_visual_enabled
      ? `Audio enabled · matching ${health.bark_attribution_enabled ? "enabled" : "off"}${distanceEnabled ? ` · ${label(health.distance_backend)} distance` : ""}`
      : "Audio analysis off";
    elements.readinessLimits.textContent = `${formatBytes(health.max_upload_bytes)} · ${finite(health.max_duration_seconds) ? health.max_duration_seconds : "?"} s max · ${finite(health.retention_seconds) ? health.retention_seconds : "?"} s retention`;
    elements.serverModeBadge.textContent = health.detection_scope === "bark_intervals" ? "Bark-frame inference" : "Full-clip inference";
  }
  function setProgress(job) {
    const stage = stages[job.status] || ["Running inference…", "Waiting for the current server stage."];
    elements.progressTitle.textContent = stage[0];
    elements.progressDetail.textContent = stage[1];
    const progress = finite(job.progress) ? Math.max(0, Math.min(1, job.progress)) : 0;
    elements.progressFill.style.width = `${Math.round(progress * 100)}%`;
    elements.progressFill.parentElement.setAttribute("aria-valuenow", String(Math.round(progress * 100)));
  }
  function revokeMedia() {
    for (const key of ["processedUrl", "analysisUrl"]) {
      if (state[key]) URL.revokeObjectURL(state[key]);
      state[key] = null;
    }
    elements.processedVideo.removeAttribute("src");
    elements.analysisVideo.removeAttribute("src");
    elements.processedVideo.load();
    elements.analysisVideo.load();
    elements.downloadVideo.hidden = true;
    elements.analysisPlaybackPanel.hidden = true;
  }
  function clearSource() {
    if (state.sourceUrl) URL.revokeObjectURL(state.sourceUrl);
    state.sourceUrl = null; state.currentFile = null; state.sourceDuration = null; state.activeRun = null;
    state.fileBaseValid = false; state.fileValid = false;
    elements.sourcePreview.removeAttribute("src"); elements.sourcePreview.load();
    elements.sourceInspector.hidden = true; elements.videoFile.value = "";
    elements.fileLabel.textContent = "Choose a video";
    refreshAnalyzeAvailability();
  }
  function resetResult() {
    if (state.pollTimer) window.clearTimeout(state.pollTimer);
    state.pollTimer = null;
    state.activeJobId = null;
    state.job = null;
    revokeMedia();
    elements.eventList.replaceChildren();
    elements.metricGrid.replaceChildren();
    elements.stageMetrics.replaceChildren();
    elements.resultSection.hidden = true;
    elements.progressSection.hidden = true;
    elements.downloadJsonlButton.hidden = true;
    elements.downloadCsvButton.hidden = true;
    elements.runChecklist.replaceChildren();
    elements.activeJobLabel.textContent = "Waiting for a server job ID.";
    setInferenceBusy(false);
    showMessage("");
  }
  function validateSourceDuration() {
    const maximum = number(state.health && state.health.max_duration_seconds);
    const tooLong = state.sourceDuration !== null && maximum !== null && state.sourceDuration > maximum + .001;
    state.fileValid = state.fileBaseValid && !tooLong;
    elements.sourceDuration.textContent = state.sourceDuration === null ? "Unavailable in browser" : formatSeconds(state.sourceDuration, 2);
    elements.sourceValidation.textContent = tooLong
      ? `This preview is longer than the server's ${maximum}-second limit.`
      : state.fileBaseValid
        ? "Ready to upload. Browser preview support does not guarantee model/media compatibility."
        : "This file type or size is outside the server's published limits.";
    elements.sourceValidation.classList.toggle("validation-error", !state.fileValid);
    refreshAnalyzeAvailability();
  }
  function inspectSourceFile(file) {
    if (state.sourceUrl) URL.revokeObjectURL(state.sourceUrl);
    state.currentFile = file; state.sourceDuration = null;
    const extensionAllowed = /\.(mp4|mov|webm)$/i.test(file.name);
    const typeAllowed = !file.type || allowedTypes.has(file.type) || extensionAllowed;
    const maximum = number(state.health && state.health.max_upload_bytes);
    state.fileBaseValid = typeAllowed && (maximum === null || file.size <= maximum);
    state.sourceUrl = URL.createObjectURL(file);
    elements.sourcePreview.src = state.sourceUrl;
    elements.sourceInspector.hidden = false;
    elements.fileLabel.textContent = file.name;
    elements.sourceName.textContent = file.name;
    elements.sourceSize.textContent = formatBytes(file.size);
    elements.sourceType.textContent = text(file.type, "Browser type unavailable");
    elements.sourceDuration.textContent = "Checking…";
    elements.sourceValidation.textContent = "Checking browser metadata against server limits.";
    elements.sourceValidation.classList.remove("validation-error");
    elements.sourcePreview.load();
    validateSourceDuration();
  }

  async function connect(token) {
    state.token = token.trim();
    elements.connectButton.disabled = true;
    showMessage("");
    try {
      const response = await api("/health");
      state.health = await response.json();
      sessionSet(state.token);
      setConnected(true);
      renderReadiness(state.health);
      if (state.currentFile) {
        const maximum = number(state.health.max_upload_bytes);
        const extensionAllowed = /\.(mp4|mov|webm)$/i.test(state.currentFile.name);
        state.fileBaseValid = (!state.currentFile.type || allowedTypes.has(state.currentFile.type) || extensionAllowed)
          && (maximum === null || state.currentFile.size <= maximum);
        validateSourceDuration();
      }
      showMessage(`Connected to ${text(state.health.model, "the local model")} on ${text(state.health.device, "the configured device")}.`, true);
    } catch (error) {
      state.token = "";
      sessionSet("");
      setConnected(false);
      showMessage(error instanceof Error ? error.message : "Could not connect to the local server.");
    } finally {
      elements.connectButton.disabled = false;
    }
  }

  async function pollJob(jobId) {
    if (state.activeJobId !== jobId) return;
    try {
      const response = await api(`/jobs/${encodeURIComponent(jobId)}`);
      const job = await response.json();
      if (state.activeJobId !== jobId) return;
      state.job = job;
      setProgress(job);
      if (job.status === "failed") throw new Error(text(job.error, "Inference did not finish. Try a shorter or supported video."));
      if (job.status === "ready") {
        elements.progressSection.hidden = true;
        await renderResult(job);
        if (state.activeJobId === jobId) state.activeJobId = null;
        setInferenceBusy(false);
        return;
      }
      state.pollTimer = window.setTimeout(() => pollJob(jobId), 750);
    } catch (error) {
      if (state.activeJobId !== jobId) return;
      state.activeJobId = null;
      elements.progressSection.hidden = true;
      refreshAnalyzeAvailability();
      showMessage(error instanceof Error ? error.message : "Could not read the inference result.");
    }
  }

  async function loadAuthenticatedVideo(path, target, key) {
    const response = await api(path);
    const blob = await response.blob();
    if (state[key]) URL.revokeObjectURL(state[key]);
    state[key] = URL.createObjectURL(blob);
    target.src = state[key];
    return state[key];
  }

  function barkAnalysis(job) {
    const audioVisual = object(job.audio_visual);
    return object(audioVisual && audioVisual.bark_analysis);
  }
  function barkEvents(job) {
    const bark = barkAnalysis(job);
    return bark && Array.isArray(bark.events) ? bark.events.filter(event => object(event)) : [];
  }

  function audioBreedSummary(event, bark) {
    const nested = object(event.audio_breed) || object(event.audio) || {};
    const breed = event.audio_breed_label || (typeof event.audio_breed === "string" ? event.audio_breed : null)
      || nested.label || nested.breed || nested.predicted_breed || nested.predicted_label || nested.top_label
      || event.breed_label || bark.audio_breed || bark.audio_breed_label;
    const family = event.audio_breed_family || event.audio_family || event.breed_family || nested.family
      || nested.predicted_family || bark.audio_breed_family || bark.audio_family || bark.breed_family;
    const confidence = number(event.audio_breed_confidence) ?? number(nested.confidence)
      ?? number(nested.score) ?? number(event.breed_confidence);
    const weights = object(event.audio_breed_weights) || object(event.breed_weights)
      || object(nested.weights) || object(nested.class_weights);
    let ranked = weights ? Object.entries(weights).filter(([, value]) => finite(value)).sort((a, b) => b[1] - a[1]).slice(0, 3) : [];
    const publishedRanking = Array.isArray(event.audio_breed_ranking) ? event.audio_breed_ranking
      : Array.isArray(nested.ranking) ? nested.ranking : Array.isArray(nested.rankings) ? nested.rankings : [];
    if (!ranked.length) ranked = publishedRanking.map(row => {
      const value = object(row);
      return [value && (value.label || value.breed || value.family), value && (value.score ?? value.confidence)];
    }).filter(([name, value]) => typeof name === "string" && finite(value)).slice(0, 3);
    if (!breed && !family && !ranked.length) return "Audio breed/family: not reported";
    const parts = [];
    if (breed) parts.push(`experimental audio label ${text(breed)}`);
    if (family) parts.push(`five-class family ${text(family)}`);
    if (confidence !== null) parts.push(`score ${confidence.toFixed(3)}`);
    if (ranked.length) parts.push(`evidence ${ranked.map(([name, value]) => `${name} ${(value * 100).toFixed(1)}%`).join(", ")}`);
    return parts.join(" · ");
  }

  async function seekEvent(event, bark) {
    if (!finite(event.seek_seconds)) return;
    let video = elements.processedVideo;
    if (bark.seek_target === "analysis_playback" && typeof bark.seek_path === "string") {
      if (!state.analysisUrl) await loadAuthenticatedVideo(bark.seek_path, elements.analysisVideo, "analysisUrl");
      elements.analysisPlaybackPanel.hidden = false;
      video = elements.analysisVideo;
    }
    try {
      video.currentTime = event.seek_seconds;
      await video.play();
      video.scrollIntoView({ behavior: "smooth", block: "center" });
    } catch (_) {
      showMessage("The video loaded, but the browser could not begin playback automatically. Press play to continue.");
    }
  }

  function renderTimeline(job) {
    const bark = barkAnalysis(job);
    const events = barkEvents(job);
    elements.eventList.replaceChildren();
    const count = Number.isSafeInteger(bark && bark.bark_count) ? bark.bark_count : events.length;
    elements.barkCountBadge.textContent = String(count);
    if (!bark || bark.status !== "ready") {
      elements.timelineNote.textContent = bark && bark.status === "missing_audio"
        ? "This video has no analyzable audio track." : "Bark timing was unavailable; the processed video may still be reviewed.";
      return;
    }
    const boundary = bark.boundary_status === "coarse_model_window" ? "coarse audio windows" : "unvalidated frame-level SED boundaries";
    const seekCaveat = bark.seek_target === "original_video"
      ? " The processed video is constant-cadence, so seeking it is best-effort and can drift from a variable-frame-rate source."
      : "";
    elements.timelineNote.textContent = `Original presentation clock · ${boundary}. Times show millisecond display precision, not millisecond model accuracy.${seekCaveat}`;
    if (!events.length) {
      const item = document.createElement("li");
      item.className = "event-static";
      item.textContent = "No possible bark intervals were reported. This does not rule out distant or overlapping barks.";
      elements.eventList.append(item);
      return;
    }
    events.forEach((event, index) => {
      const item = document.createElement("li");
      item.className = "event";
      const canSeek = bark.seek_status === "available" && finite(event.seek_seconds);
      const control = document.createElement(canSeek ? "button" : "div");
      control.className = canSeek ? "event-button" : "event-static";
      if (canSeek) control.type = "button";
      const timing = document.createElement("span");
      timing.className = "event-time";
      timing.textContent = `#${index + 1}  ${formatTime(event.start_seconds)} – ${formatTime(event.end_seconds)}`;
      const duration = document.createElement("span");
      duration.className = "event-meta";
      duration.textContent = `${formatSeconds(event.end_seconds - event.start_seconds)} · ${canSeek ? "click to seek" : "seeking unavailable"}`;
      const attribution = document.createElement("span");
      attribution.className = "event-meta";
      const hint = object(event.attribution);
      attribution.textContent = hint && Number.isSafeInteger(hint.suggested_dog_id)
        ? `Suggested barking dog: Dog #${hint.suggested_dog_id} via ${label(hint.method || "experimental match")} — not confirmed`
        : `Suggested barking dog: unknown / abstained${hint && hint.reason ? ` (${label(hint.reason)})` : ""}`;
      if (hint && finite(hint.visual_depth_metres) && finite(hint.acoustic_distance_metres)) {
        attribution.textContent += ` · Depth Pro ≈ ${hint.visual_depth_metres.toFixed(1)} m · bark-level estimate ≈ ${hint.acoustic_distance_metres.toFixed(1)} m (uncalibrated agreement check)`;
      }
      const audio = document.createElement("span");
      audio.className = "event-meta";
      audio.textContent = audioBreedSummary(event, bark);
      const visualFamily = event.visual_breed_family || event.visual_compatibility_family
        || (hint && (hint.visual_breed_family || hint.visual_compatibility_family));
      if (visualFamily) audio.textContent += ` · visual compatibility family ${text(visualFamily)} (not identity)`;
      control.append(timing, duration, attribution, audio);
      if (canSeek) control.addEventListener("click", () => seekEvent(event, bark));
      item.append(control);
      elements.eventList.append(item);
    });
    if (bark.events_truncated) {
      const item = document.createElement("li");
      item.className = "event-static";
      item.textContent = "Additional bark intervals were omitted from the public report limit.";
      elements.eventList.append(item);
    }
  }

  function metric(title, value, note) {
    const card = document.createElement("article");
    card.className = "metric";
    const heading = document.createElement("span");
    heading.textContent = title;
    const numberElement = document.createElement("strong");
    numberElement.textContent = value;
    const detail = document.createElement("span");
    detail.textContent = note;
    card.append(heading, numberElement, detail);
    return card;
  }
  function renderMetrics(job) {
    const performance = object(job.performance) || {};
    const bark = barkAnalysis(job);
    const total = number(job.processing_seconds) ?? number(performance.total_seconds);
    const videoSeconds = number(bark && bark.timeline_duration_seconds) ?? number(performance.video_seconds);
    const barkCount = Number.isSafeInteger(bark && bark.bark_count) ? bark.bark_count : null;
    const frames = number(performance.frames) ?? number(job.frames);
    const source = number(job.processing_seconds) !== null ? "complete server job" : "visual worker only";
    elements.metricGrid.replaceChildren(
      metric("Total processing", formatSeconds(total, 2), source),
      metric("Per source minute", total !== null && videoSeconds && videoSeconds > 0 ? formatSeconds(total / videoSeconds * 60, 2) : "N/A", "processing seconds for 60 seconds of source video"),
      metric("Per bark interval", total !== null && barkCount && barkCount > 0 ? formatSeconds(total / barkCount, 3) : "N/A", barkCount === 0 ? "no bark intervals were reported" : "total time divided by reported bark intervals"),
      metric("Per decoded frame", total !== null && frames && frames > 0 ? formatSeconds(total / frames, 4) : "N/A", frames ? `${frames} frames in the worker report` : "frame count unavailable"),
    );
    elements.stageMetrics.replaceChildren();
    const timings = Object.entries(performance).filter(([name, value]) => name.endsWith("_seconds") && name !== "video_seconds" && finite(value));
    if (!timings.length) {
      const note = document.createElement("p");
      note.className = "fine-print";
      note.textContent = "Detailed worker timings were not supplied for this run.";
      elements.stageMetrics.append(note);
      return;
    }
    timings.forEach(([name, value]) => {
      const term = document.createElement("dt");
      term.textContent = label(name.replace(/_seconds$/, ""));
      const description = document.createElement("dd");
      description.textContent = formatSeconds(value, 4);
      elements.stageMetrics.append(term, description);
    });
  }

  function paragraph(parent, title, value) {
    const row = document.createElement("p");
    const strong = document.createElement("strong");
    strong.textContent = `${title}: `;
    row.append(strong, document.createTextNode(value));
    parent.append(row);
  }
  function list(parent, values) {
    const ul = document.createElement("ul");
    values.forEach(value => {
      const li = document.createElement("li");
      li.textContent = value;
      ul.append(li);
    });
    parent.append(ul);
  }
  function renderReport(job) {
    const bark = barkAnalysis(job);
    const events = barkEvents(job);
    const performance = object(job.performance) || {};
    const audioVisual = object(job.audio_visual);
    elements.audioReport.replaceChildren();
    paragraph(elements.audioReport, "Status", bark ? label(bark.status) : text(audioVisual && audioVisual.status, "Not enabled"));
    paragraph(elements.audioReport, "Bark intervals", Number.isSafeInteger(bark && bark.bark_count) ? String(bark.bark_count) : "Not available");
    paragraph(elements.audioReport, "Boundary method", bark && bark.boundary_status ? label(bark.boundary_status) : "Not reported");
    const audioLabels = [...new Set(events.map(event => audioBreedSummary(event, bark || {})).filter(value => !value.endsWith("not reported")))];
    paragraph(elements.audioReport, "Audio breed / family (experimental)", audioLabels.length ? audioLabels.join("; ") : "No audio breed/family field was published by this run");

    elements.visualReport.replaceChildren();
    paragraph(elements.visualReport, "Pipeline", text(state.health && state.health.pipeline, "Dog boxes, tracked identities, then breed crops"));
    paragraph(elements.visualReport, "Detection scope", label(job.detection_scope || performance.detection_scope || "full_clip"));
    if (finite(performance.bark_detection_interval_count)) {
      paragraph(elements.visualReport, "Private visual gate",
        `${performance.bark_detection_interval_count} high-recall dog-activity region(s); ${performance.bark_interval_count || 0} strict public bark interval(s)`);
    }
    paragraph(elements.visualReport, "Frames analyzed", finite(performance.analyzed_frames)
      ? `${performance.analyzed_frames} analyzed; ${performance.skipped_detection_frames || 0} skipped by the bark gate` : `${job.frames || 0} decoded frames`);
    paragraph(elements.visualReport, "Detections", `${job.detection_count || 0} raw dog detections → ${job.tracked_dog_count || 0} reported dog identities`);
    paragraph(elements.visualReport, "Breed appearance", `${job.breed_labeled_track_count || 0} of ${job.tracked_dog_count || 0} reported identities had a visual breed label`);
    paragraph(elements.visualReport, "Meaning", "These are visible candidate dogs. They are not automatically suggested as the dog that barked.");

    elements.dogReport.replaceChildren();
    const dogs = Array.isArray(job.dog_statistics) ? job.dog_statistics : [];
    if (!dogs.length) {
      paragraph(elements.dogReport, "Result", "No stable dog track was reported. This is not evidence that no dog was present.");
    } else {
      const table = document.createElement("table");
      table.className = "dog-table";
      const head = document.createElement("thead");
      const header = document.createElement("tr");
      ["Dog", "Visual breed", "Known votes", "Observed"].forEach(value => {
        const th = document.createElement("th"); th.textContent = value; header.append(th);
      });
      head.append(header);
      const body = document.createElement("tbody");
      dogs.forEach(dog => {
        const row = document.createElement("tr");
        [text(dog.name, `Dog #${dog.dog_id || "?"}`), text(dog.breed, "Unknown"), String(dog.known_votes ?? "—"), String(dog.observed_frames ?? dog.votes ?? "—")].forEach(value => {
          const td = document.createElement("td"); td.textContent = value; row.append(td);
        });
        body.append(row);
      });
      table.append(head, body);
      elements.dogReport.append(table);
    }

    elements.uncertaintyReport.replaceChildren();
    const suggestions = events.filter(event => Number.isSafeInteger(object(event.attribution) && event.attribution.suggested_dog_id)).length;
    const matchingStatus = bark && bark.matching_status;
    const uncertainty = [
      "Bark timing and audio breed/family output are experimental and uncalibrated.",
      "A visual breed label describes appearance compatibility; it does not identify the individual vocalizer.",
      suggestions ? `${suggestions} event(s) have experimental dog suggestions. These are hypotheses, not confirmed sources.` : "The vocalizing dog remains unknown unless a separately validated attribution is explicitly reported.",
      "Visible motion, camera motion, panting, and other dogs can confound mouth-motion evidence.",
      "No detected bark does not rule out distant, quiet, or overlapping barking.",
    ];
    if (matchingStatus === "unavailable") uncertainty.push("Barking-dog matching was unavailable for this clip; every visible dog remains only a candidate.");
    if (bark && bark.boundary_status === "coarse_model_window") uncertainty.push("Event boundaries are coarse model windows, not exact bark onset/offset labels.");
    if (bark && bark.events_truncated) uncertainty.push("The event list is truncated by the public report limit.");
    if (performance.bark_gate_status === "frame_count_mismatch") uncertainty.push("Video/audio frame clocks disagreed; dog boxes were withheld for safety.");
    list(elements.uncertaintyReport, uncertainty);
  }

  function exportPath(job, kind) {
    const audioVisual = object(job.audio_visual);
    const exports = object(audioVisual && audioVisual.exports);
    const path = exports && exports[kind];
    const expected = `/jobs/${encodeURIComponent(job.id)}/audio-visual/${kind}`;
    return path === expected ? path : null;
  }
  function saveBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url; link.download = filename; link.rel = "noopener";
    document.body.append(link); link.click(); link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  }
  async function downloadAuthenticatedExport(kind) {
    if (!state.job) return;
    const path = exportPath(state.job, kind);
    if (!path) { showMessage(`${kind.toUpperCase()} export is unavailable for this run.`); return; }
    const response = await api(path);
    saveBlob(await response.blob(), `bark-events-${state.job.id}.${kind}`);
  }
  function workbenchReport(job) {
    const run = state.activeRun || {};
    return {
      schema_version: "desktop_inference_workbench_v1",
      generated_at: new Date().toISOString(),
      run: { label: run.label || null, source_name: run.name || null, source_bytes: run.size ?? null,
        source_type: run.type || null, browser_duration_seconds: run.duration ?? null },
      server: state.health,
      job,
      warnings: [
        "Experimental research output; not a confirmed barking-dog identity.",
        "Displayed timestamp precision is not boundary accuracy.",
        "Distance and breed fields are approximate supporting evidence only.",
      ],
    };
  }
  function addChecklistItem(listElement, status, message) {
    const item = document.createElement("li");
    item.className = status; item.textContent = message; listElement.append(item);
  }
  function renderChecklist(job) {
    const listElement = document.createElement("ul");
    listElement.className = "checklist";
    const health = state.health || {}; const performance = object(job.performance) || {};
    const bark = barkAnalysis(job); const events = barkEvents(job);
    const suggestions = events.filter(event => Number.isSafeInteger(object(event.attribution) && event.attribution.suggested_dog_id)).length;
    const visualReady = health.weights_available === true && health.breed_weights_available === true;
    addChecklistItem(listElement, visualReady ? "pass" : "warn", visualReady
      ? "Configured dog and breed model files were available to the server."
      : "One or more configured visual model files were unavailable; review server readiness.");
    addChecklistItem(listElement, performance.bark_gate_status === "frame_count_mismatch" ? "warn" : "pass",
      job.detection_scope === "bark_intervals"
        ? `${performance.analyzed_frames ?? "Unknown"} frames were analyzed across ${performance.bark_detection_interval_count ?? performance.bark_interval_count ?? "unknown"} private gate region(s); boxes were rendered only on ${performance.bark_interval_count ?? "unknown"} strict bark interval(s).`
        : "The visual detector analyzed the full clip rather than bark-selected frames.");
    addChecklistItem(listElement, bark && bark.status === "ready" ? "pass" : "warn", bark && bark.status === "ready"
      ? `${bark.bark_count} possible bark interval(s) were published with ${label(bark.boundary_status || "unknown boundaries")}.`
      : "Bark analysis was not ready; do not interpret this run as zero barks.");
    addChecklistItem(listElement, suggestions ? "pass" : "", suggestions
      ? `${suggestions} experimental dog suggestion(s) survived the configured gates; none are confirmed identities.`
      : "No dog suggestion survived, so source identity remains unknown / abstained.");
    const depthEnabled = health.distance_enabled === true || object(health.distance_estimation) !== null;
    addChecklistItem(listElement, depthEnabled && performance.depth_frames > 0 ? "pass" : depthEnabled ? "warn" : "",
      depthEnabled ? `${performance.depth_frames || 0} frame(s) received Depth Pro estimates; only bark-frame evidence may support matching.`
        : "Distance estimation was disabled for this run.");
    const exportsReady = Boolean(exportPath(job, "jsonl") && exportPath(job, "csv"));
    addChecklistItem(listElement, exportsReady ? "pass" : "", exportsReady
      ? "Authenticated JSONL and CSV event exports are available until job deletion or expiration."
      : "Structured event exports were not published for this run.");
    elements.runChecklist.replaceChildren(listElement);
  }
  function renderHistory() {
    elements.sessionHistoryBody.replaceChildren();
    state.runs.forEach(run => {
      const row = document.createElement("tr");
      [run.label, run.file, formatSeconds(run.processing, 2), String(run.barks), String(run.dogs), String(run.suggestions)].forEach(value => {
        const cell = document.createElement("td"); cell.textContent = value; row.append(cell);
      });
      elements.sessionHistoryBody.append(row);
    });
    elements.sessionHistorySection.hidden = state.runs.length === 0;
  }
  function recordRun(job) {
    if (state.runs.some(run => run.id === job.id)) return;
    const bark = barkAnalysis(job); const events = barkEvents(job); const run = state.activeRun || {};
    state.runs.unshift({ id: job.id, label: run.label || `Run ${state.runs.length + 1}`,
      file: run.name || "Unnamed source", processing: number(job.processing_seconds),
      barks: Number.isSafeInteger(bark && bark.bark_count) ? bark.bark_count : "N/A",
      dogs: Array.isArray(job.dog_statistics) ? job.dog_statistics.length : 0,
      suggestions: events.filter(event => Number.isSafeInteger(object(event.attribution) && event.attribution.suggested_dog_id)).length });
    state.runs=state.runs.slice(0,20);renderHistory();
  }

  async function renderResult(job) {
    try {
      const videoPath = typeof job.video_path === "string" ? job.video_path : `/jobs/${encodeURIComponent(job.id)}/video`;
      const url = await loadAuthenticatedVideo(videoPath, elements.processedVideo, "processedUrl");
      if (!state.job || state.job.id !== job.id) { revokeMedia(); return; }
      elements.downloadVideo.href = url;
      elements.downloadVideo.hidden = false;
      renderTimeline(job);
      renderMetrics(job);
      renderReport(job);
      renderChecklist(job);
      recordRun(job);
      elements.downloadJsonlButton.hidden = exportPath(job, "jsonl") === null;
      elements.downloadCsvButton.hidden = exportPath(job, "csv") === null;
      elements.resultSection.hidden = false;
      showMessage("Inference complete. Review the video, event timing, and uncertainty report below.", true);
      elements.resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (error) {
      if (!state.job || state.job.id !== job.id) return;
      showMessage(error instanceof Error ? error.message : "The report completed, but the processed video could not be loaded.");
    }
  }

  async function deleteJob(jobId) {
    if (typeof jobId !== "string" || !jobId) return;
    await api(`/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
  }
  async function cancelActiveInference(announce = true) {
    const controller = state.uploadController; const jobId = state.activeJobId || (state.job && state.job.id);
    state.uploadController = null; state.activeJobId = null;
    if (state.pollTimer) window.clearTimeout(state.pollTimer);
    state.pollTimer = null;
    if (controller) controller.abort();
    if (jobId) {
      try { await deleteJob(jobId); } catch (_) { /* Cancellation remains local if the job already disappeared. */ }
    }
    resetResult(); setInferenceBusy(false);
    if (announce) showMessage("Inference canceled and the temporary server job was removed.", true);
  }
  async function discardReadyResult({ clearSelected = false } = {}) {
    const jobId = state.job && state.job.id;
    if (jobId) await deleteJob(jobId);
    resetResult();
    if (clearSelected) clearSource();
  }

  elements.connectionForm.addEventListener("submit", event => {
    event.preventDefault();
    connect(elements.token.value);
  });
  elements.forgetButton.addEventListener("click", async () => {
    if (state.activeJobId || state.uploadController || state.job) await cancelActiveInference(false);
    resetResult(); clearSource();
    state.token = "";
    state.health = null;
    elements.token.value = "";
    sessionSet("");
    setConnected(false);
    showMessage("The session token was forgotten.", true);
  });
  elements.videoFile.addEventListener("change", () => {
    const file = elements.videoFile.files && elements.videoFile.files[0];
    if (file) inspectSourceFile(file); else clearSource();
  });
  elements.sourcePreview.addEventListener("loadedmetadata", () => {
    state.sourceDuration = finite(elements.sourcePreview.duration) ? elements.sourcePreview.duration : null;
    validateSourceDuration();
  });
  elements.sourcePreview.addEventListener("error", () => {
    state.sourceDuration = null; validateSourceDuration();
  });
  const dropZone = elements.videoFile.closest(".drop-zone");
  ["dragenter", "dragover"].forEach(name => dropZone.addEventListener(name, event => {
    event.preventDefault(); dropZone.classList.add("dragging");
  }));
  ["dragleave", "drop"].forEach(name => dropZone.addEventListener(name, event => {
    event.preventDefault(); dropZone.classList.remove("dragging");
  }));
  dropZone.addEventListener("drop", event => {
    const files = event.dataTransfer && event.dataTransfer.files;
    if (files && files.length) {
      const transfer = new DataTransfer();
      transfer.items.add(files[0]);
      elements.videoFile.files = transfer.files;
      inspectSourceFile(files[0]);
    }
  });
  elements.uploadForm.addEventListener("submit", async event => {
    event.preventDefault();
    const file = elements.videoFile.files && elements.videoFile.files[0];
    if (!file) { showMessage("Choose a video first."); return; }
    if (!state.fileValid) { showMessage("The selected video is outside the published file or duration limits."); return; }
    try {
      if (state.job && state.job.id) await deleteJob(state.job.id);
    } catch (error) {
      showMessage(error instanceof Error ? error.message : "The previous temporary result could not be removed."); return;
    }
    resetResult();
    state.activeRun={ label: elements.runLabel.value.trim(), name: file.name, size: file.size,
      type: file.type || null, duration: state.sourceDuration };
    const controller = new AbortController(); state.uploadController = controller;
    setInferenceBusy(true);
    elements.progressSection.hidden = false;
    setProgress({ status: "uploading", progress: 0 });
    try {
      const contentType = allowedTypes.has(file.type) ? file.type : "application/octet-stream";
      const response = await api("/jobs", { method: "POST", body: file, signal: controller.signal,
        headers: { "Content-Type": contentType } });
      const job = await response.json();
      if (state.uploadController !== controller) return;
      state.uploadController = null; state.activeJobId = job.id;
      state.job = job;
      elements.activeJobLabel.textContent = `Temporary job ${String(job.id).slice(0,8)}…`;
      setInferenceBusy(true);
      setProgress(job);
      await pollJob(job.id);
    } catch (error) {
      if (error && typeof error === "object" && error.name === "AbortError") return;
      state.uploadController = null; state.activeJobId = null;
      elements.progressSection.hidden = true;
      setInferenceBusy(false);
      showMessage(error instanceof Error ? error.message : "The video could not be uploaded.");
    }
  });
  elements.cancelJobButton.addEventListener("click", () => cancelActiveInference());
  elements.downloadReportButton.addEventListener("click", () => {
    if (!state.job) return;
    saveBlob(new Blob([JSON.stringify(workbenchReport(state.job), null, 2)], { type: "application/json" }),
      `bark-workbench-${state.job.id}.json`);
  });
  elements.downloadJsonlButton.addEventListener("click", () => downloadAuthenticatedExport("jsonl").catch(error =>
    showMessage(error instanceof Error ? error.message : "JSONL download failed.")));
  elements.downloadCsvButton.addEventListener("click", () => downloadAuthenticatedExport("csv").catch(error =>
    showMessage(error instanceof Error ? error.message : "CSV download failed.")));
  elements.deleteResultButton.addEventListener("click", async () => {
    try { await discardReadyResult(); showMessage("Temporary result deleted. The selected source remains local for another run.", true); }
    catch (error) { showMessage(error instanceof Error ? error.message : "The temporary result could not be deleted."); }
  });
  elements.newAnalysisButton.addEventListener("click", async () => {
    try {
      await discardReadyResult({ clearSelected: true }); elements.runLabel.value = "";
      elements.uploadSection.scrollIntoView({ behavior: "smooth", block: "center" });
    } catch (error) { showMessage(error instanceof Error ? error.message : "The temporary result could not be deleted."); }
  });
  elements.clearHistoryButton.addEventListener("click", () => { state.runs=[];renderHistory(); });
  window.addEventListener("beforeunload", () => {
    if (state.uploadController) state.uploadController.abort();
    revokeMedia(); if (state.sourceUrl) URL.revokeObjectURL(state.sourceUrl);
  });

  const restored = sessionGet();
  if (restored) {
    elements.token.value = restored;
    connect(restored);
  } else {
    setConnected(false);
  }
}());
