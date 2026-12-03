"use strict";

const POLL_MS = 1000;
const REVIEW_MARGIN_S = 120;
const EEG_WINDOW_S = 20;
const REVIEW_EEG_BEFORE_S = 5;
const EEG_UV_PER_ROW = 100;
const RECENT_ALARMS = 20;
const LIVE_LABEL = "SIMULATED LIVE – replay of recorded EEG";
const NOT_COMPUTED = "not yet computed";
const PAGE_TITLES = {overview: "Overview", alarms: "Alarm history", settings: "Alarm settings"};
const ALARM_STATE_LABELS = {
  "ongoing": "Ongoing · unacknowledged",
  "ongoing-acknowledged": "Ongoing · acknowledged",
  "resolved-unacknowledged": "Resolved · unacknowledged",
  "resolved": "Resolved",
};

// Browsers keep audio suspended until the first click or key press on the page (wired at the bottom).
const audio = new AudioContext();

let station = null;       // latest /api/state
let page = "overview";    // sidebar page: "overview", "alarms" or "settings"
let openPatient = null;   // subject id shown in the patient view, null on a sidebar page
let review = null;        // {alarmId, eegFrom} while reviewing a past alarm, null while live
let muted = false;

const $ = (id) => document.getElementById(id);
const needsAck = (alarm) => alarm.acknowledged_at === null;
const color = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const allAlarms = () => station.beds.flatMap((bed) => bed.alarms.map((alarm) => ({bed, alarm})));
const presetOf = (key) => station.presets.find((preset) => preset.key === key);
const presetLabel = (key) => presetOf(key)?.label ?? key;

// Retrospective figures of a preset; a figure missing from operating_points.csv is shown as not yet computed.
const known = (value) => value !== null && value !== undefined;
const percent = (value) => (known(value) ? `${Math.round(100 * value)}%` : NOT_COMPUTED);
const faRate = (preset) => (known(preset.fa_per_h) ? `${preset.fa_per_h.toFixed(2)} FA/h` : `FA/h ${NOT_COMPUTED}`);
function perDay(preset) {
  return known(preset.fa_per_h) ? `about ${(preset.fa_per_h * 24).toFixed(1)}` : NOT_COMPUTED;
}
function perShift(preset, nBabies) {
  return known(preset.fa_per_h) ? `about ${Math.round(preset.fa_per_h * station.shift_h * nBabies)}` : NOT_COMPUTED;
}

// Asks before a change to Fewer alarms; returns false if the user cancels.
function confirmPreset(key) {
  return key !== "fewer" || window.confirm(
    "Fewer alarms will miss more seizures.\n\n"
    + `Retrospectively it caught ${percent(presetOf("fewer").sensitivity)} of seizures, `
    + `against ${percent(presetOf("balanced").sensitivity)} for Balanced. Switch anyway?`);
}

async function changePreset(subjectId, key, select) {
  select.blur();   // lets the next poll redraw the cards
  if (!confirmPreset(key)) {
    select.value = select.dataset.current;
    return;
  }
  try {
    await api("/api/settings", {subject_id: subjectId, preset: key});
  } catch (error) {
    console.error(error);
    select.value = select.dataset.current;
  }
}

function formatRec(seconds) {
  const total = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = String(Math.floor((total % 3600) / 60)).padStart(2, "0");
  const secs = String(total % 60).padStart(2, "0");
  return hours ? `${hours}:${minutes}:${secs}` : `${minutes}:${secs}`;
}

const formatClock = (epochSeconds) => new Date(epochSeconds * 1000).toLocaleTimeString([], {hour12: false});

// Alarms latch: one that resolves before anyone acknowledges it keeps demanding attention.
function alarmState(alarm) {
  if (needsAck(alarm)) {
    return alarm.ongoing ? "ongoing" : "resolved-unacknowledged";
  }
  return alarm.ongoing ? "ongoing-acknowledged" : "resolved";
}

function cardAlarmState(bed) {
  const states = bed.alarms.map(alarmState);
  return ["ongoing", "resolved-unacknowledged", "ongoing-acknowledged"].find((s) => states.includes(s)) ?? null;
}

const stateLabel = (state) => `<span class="state state-${state}">${ALARM_STATE_LABELS[state]}</span>`;

function statusText(bed) {
  return bed.status === "ended"
    ? `Recording ended · rec ${formatRec(bed.duration_s)}`
    : `Monitoring · rec ${formatRec(bed.monitored_s)} / ${formatRec(bed.duration_s)}`;
}

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  if (!response.ok) {
    throw new Error(`${path}: HTTP ${response.status}`);
  }
  return response.json();
}

async function poll() {
  $("wall-clock").textContent = formatClock(Date.now() / 1000);
  try {
    station = await api("/api/state");
    $("connection-error").hidden = true;
    renderHeader();
    renderAlarmBar();
    renderDashboard();
    renderAlarmHistory();
    renderSettings();
    if (openPatient !== null) {
      await refreshPatient();
    }
    soundAlarm();
  } catch (error) {
    console.error(error);
    $("connection-error").hidden = false;
  }
  setTimeout(poll, POLL_MS);
}

function acknowledgeButton(subjectId, alarmId) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "Acknowledge";
  button.onclick = (event) => {
    event.stopPropagation();
    api("/api/acknowledge", {subject_id: subjectId, alarm_id: alarmId});
  };
  return button;
}

// Called once per poll: beeps every second while any alarm, on any patient, is unacknowledged.
function soundAlarm() {
  if (!allAlarms().some(({alarm}) => needsAck(alarm)) || muted || audio.state !== "running") {
    return;
  }
  const oscillator = audio.createOscillator();
  const gain = audio.createGain();
  oscillator.frequency.value = 880;
  gain.gain.value = 0.15;
  oscillator.connect(gain).connect(audio.destination);
  oscillator.start();
  oscillator.stop(audio.currentTime + 0.25);
}

function renderHeader() {
  const sound = $("sound-status");
  sound.className = "sound-status";
  if (muted) {
    sound.textContent = "Sound muted";
    sound.classList.add("warning");
  } else if (audio.state !== "running") {
    const alarming = allAlarms().some(({alarm}) => needsAck(alarm));
    sound.textContent = "Sound blocked · click to enable";
    sound.classList.add(alarming ? "blocked-alarm" : "warning");
  } else {
    sound.textContent = "Sound on";
  }
  const live = station.beds.some((bed) => bed.status === "monitoring");
  $("live-indicator").classList.toggle("ended", !live);
  $("live-label").textContent = live ? LIVE_LABEL : "MONITORING ENDED";
  const unit = $("unit-preset");
  if (unit.options.length === 0) {
    unit.replaceChildren(...station.presets.map((preset) => new Option(preset.label, preset.key)));
  }
  if (document.activeElement !== unit) {
    unit.value = station.unit_default;
    unit.dataset.current = station.unit_default;
  }
  $("demo-speed").hidden = station.speed === 1;
  $("demo-speed").textContent = `Demo replay at ${station.speed}× speed`;
}

function renderAlarmBar() {
  const unacknowledged = allAlarms()
    .filter(({alarm}) => needsAck(alarm))
    .sort((a, b) => a.alarm.notified_at - b.alarm.notified_at);
  $("alarm-bar").replaceChildren(...unacknowledged.map(({bed, alarm}) => {
    const item = document.createElement("div");
    item.className = "alarm-item";
    item.innerHTML = `
      ${stateLabel(alarmState(alarm))}
      <span class="patient-name">Patient ${bed.subject_id}</span>
      <span>Seizure alarm notified at clock ${formatClock(alarm.notified_at)}
        · rec ${formatRec(alarm.notified_s)}</span>
      <span class="actions"><button type="button">Review</button></span>`;
    item.querySelector("button").onclick = () => showReview(bed.subject_id, alarm);
    item.querySelector(".actions").append(acknowledgeButton(bed.subject_id, alarm.id));
    return item;
  }));
}

// Overview

function renderDashboard() {
  const alarms = allAlarms();
  const ongoing = alarms.filter(({alarm}) => alarm.ongoing).length;
  const unacknowledged = alarms.filter(({alarm}) => needsAck(alarm)).length;
  $("count-patients").textContent = station.beds.length;
  $("count-monitoring").textContent = station.beds.filter((bed) => bed.status === "monitoring").length;
  $("count-ongoing").textContent = ongoing;
  $("count-unacknowledged").textContent = unacknowledged;
  $("count-alarms").textContent = alarms.length;
  $("metric-ongoing").classList.toggle("alert", ongoing > 0);
  $("metric-unacknowledged").classList.toggle("alert", unacknowledged > 0);
  // A card's dropdown would close under the user if its card were rebuilt while it is open.
  if (!$("cards").contains(document.activeElement)) {
    $("cards").replaceChildren(...station.beds.map(renderCard));
  }
  renderDetections();
  renderActivity(alarms);
  requestAnimationFrame(() => drawTimeline($("timeline")));
}

function renderCard(bed) {
  const card = document.createElement("article");
  const state = cardAlarmState(bed);
  card.className = state ? `card alarm-${state}` : "card";
  card.classList.toggle("ended", bed.status === "ended");

  const score = bed.scores.at(-1)?.[1] ?? null;
  const lastAlarm = bed.alarms.at(-1);
  card.innerHTML = `
    <header>
      <h2>Patient ${bed.subject_id}</h2>
      ${state ? stateLabel(state) : ""}
    </header>
    <p class="card-status">${statusText(bed)}</p>
    <div class="progress"><span style="width: ${(100 * bed.monitored_s) / bed.duration_s}%"></span></div>
    ${bed.trace ? '<canvas class="card-eeg"></canvas>' : '<div class="no-eeg">EEG not available locally</div>'}
    <canvas class="card-score"></canvas>
    <dl class="card-metrics">
      <div><dt>Model score</dt>
        <dd class="${score !== null && score >= bed.threshold ? "above-threshold" : ""}">
          ${score === null ? "–" : score.toFixed(2)}</dd></div>
      <div><dt>Threshold</dt><dd>${bed.threshold.toFixed(2)}</dd></div>
      <div><dt>Alarms</dt><dd>${bed.alarms.length}</dd></div>
      <div><dt>Last alarm</dt><dd>${lastAlarm ? formatClock(lastAlarm.notified_at) : "–"}</dd></div>
    </dl>
    <div class="card-preset">
      <label>Alarm setting <select class="preset-select"></select></label>
      <p class="preset-line">${presetLabel(bed.preset)} · ${faRate(presetOf(bed.preset))}</p>
    </div>`;
  const select = card.querySelector(".preset-select");
  select.append(new Option(`Use unit default (${presetLabel(station.unit_default)})`, ""),
                ...station.presets.map((preset) => new Option(preset.label, preset.key)));
  select.value = bed.override ?? "";
  select.dataset.current = select.value;
  select.onclick = (event) => event.stopPropagation();
  select.onchange = () => changePreset(bed.subject_id, select.value || null, select);
  card.querySelector(".card-preset").onclick = (event) => event.stopPropagation();
  card.onclick = () => showLive(bed.subject_id);

  // Canvases must be in the document before they can be measured.
  requestAnimationFrame(() => {
    if (bed.trace) {
      drawEeg(card.querySelector(".card-eeg"), bed.trace, station.card_channels,
              bed.monitored_s - station.card_eeg_s, bed.monitored_s, false);
    }
    drawScores(card.querySelector(".card-score"), bed.scores, bed.alarms, bed.threshold,
               bed.monitored_s - station.score_window_s, bed.monitored_s, false);
  });
  return card;
}

function renderDetections() {
  const most = Math.max(1, ...station.beds.map((bed) => bed.alarms.length));
  $("detections").replaceChildren(...station.beds.map((bed) => {
    const row = document.createElement("li");
    row.innerHTML = `
      <span>P${bed.subject_id}</span>
      <span class="bar"><span style="width: ${(100 * bed.alarms.length) / most}%"></span></span>
      <span>${bed.alarms.length}</span>`;
    return row;
  }));
}

function renderActivity(alarms) {
  const recent = [...alarms]
    .sort((a, b) => b.alarm.notified_at - a.alarm.notified_at)
    .slice(0, RECENT_ALARMS);
  $("activity-empty").hidden = recent.length > 0;
  $("activity").replaceChildren(...recent.map(({bed, alarm}) => {
    const item = document.createElement("li");
    item.innerHTML = `
      <span><strong>Patient ${bed.subject_id}</strong> ${stateLabel(alarmState(alarm))}</span>
      <span class="ack-slot"></span>
      <span class="times">Clock ${formatClock(alarm.notified_at)}
        · detected rec ${formatRec(alarm.start_s)}–${formatRec(alarm.end_s)}</span>`;
    if (needsAck(alarm)) {
      item.querySelector(".ack-slot").append(acknowledgeButton(bed.subject_id, alarm.id));
    }
    item.onclick = () => showReview(bed.subject_id, alarm);
    return item;
  }));
}

// Alarm settings

function renderSettings() {
  const nBabies = station.beds.length;
  $("settings-babies").textContent = nBabies;
  $("presets").replaceChildren(...station.presets.map((preset) => {
    const users = station.beds.filter((bed) => bed.preset === preset.key).length;
    const ci = known(preset.sensitivity_ci_low) && known(preset.sensitivity_ci_high)
      ? `${percent(preset.sensitivity_ci_low)}–${percent(preset.sensitivity_ci_high)}` : NOT_COMPUTED;
    const card = document.createElement("article");
    card.className = "preset-card";
    card.classList.toggle("unit-default", preset.key === station.unit_default);
    card.innerHTML = `
      <header>
        <h2>${preset.label}</h2>
        ${preset.key === station.unit_default ? '<span class="badge">Unit default</span>' : ""}
      </header>
      <p class="preset-rate">${faRate(preset)} <span class="muted">(target ${preset.fa_target} FA/h)</span></p>
      <p>${perDay(preset)} false alarms per baby per day, on average</p>
      <p>catches ${percent(preset.sensitivity)} of seizures (retrospective estimate)</p>
      <p>${perShift(preset, nBabies)} false alarms per ${station.shift_h}-hour shift across the
        ${nBabies} babies shown</p>
      <p class="muted details">Sensitivity 95% CI ${ci}${known(preset.n_detected) && known(preset.n_events)
        ? ` · ${preset.n_detected} of ${preset.n_events} seizures detected` : ""}
        · 2-of-3 expert reference · actual cross-fitted rate pooled over 79 babies; individual babies vary widely</p>
      ${preset.key === "fewer" ? '<p class="preset-warning">Will miss more seizures.</p>' : ""}
      <p class="muted">In use for ${users} of ${nBabies} babies</p>`;
    return card;
  }));
  $("settings-log-empty").hidden = station.settings_log.length > 0;
  $("settings-log").replaceChildren(...[...station.settings_log].reverse().map((entry) => {
    const item = document.createElement("li");
    item.innerHTML = `<span class="times">Clock ${formatClock(entry.at)} · rec ${formatRec(entry.replay_s)}</span>
      <span></span>`;
    item.lastElementChild.textContent = entry.change;
    return item;
  }));
}

// Patient view

function showLive(subjectId) {
  openPatient = subjectId;
  review = null;
  showView();
  refreshPatient();
}

function showReview(subjectId, alarm) {
  openPatient = subjectId;
  review = {alarmId: alarm.id, eegFrom: Math.max(0, alarm.start_s - REVIEW_EEG_BEFORE_S)};
  showView();
  refreshPatient();
}

function showPage(name) {
  page = name;
  openPatient = null;
  review = null;
  showView();
  if (station) {
    renderDashboard();   // canvases drawn while the overview was hidden have no size
  }
}

function showView() {
  $("dashboard").hidden = openPatient !== null || page !== "overview";
  $("alarms").hidden = openPatient !== null || page !== "alarms";
  $("settings").hidden = openPatient !== null || page !== "settings";
  $("patient").hidden = openPatient === null;
  $("page-title").textContent = PAGE_TITLES[page];
  for (const item of document.querySelectorAll(".nav-item")) {
    item.classList.toggle("active", item.dataset.page === page);
  }
  $("review-banner").hidden = review === null;
  $("review-hint").hidden = review === null;
  window.scrollTo(0, 0);
}

async function refreshPatient() {
  const subjectId = openPatient;
  const bed = station.beds.find((b) => b.subject_id === subjectId);
  const eegFrom = review ? review.eegFrom : bed.monitored_s - EEG_WINDOW_S;
  const patient = await api(`/api/patient/${subjectId}?eeg_from=${eegFrom}&eeg_to=${eegFrom + EEG_WINDOW_S}`);
  if (subjectId === openPatient) {   // ignore a response for a patient the user has already left
    renderPatient(patient, eegFrom);
  }
}

function renderPatient(patient, eegFrom) {
  const alarm = review && patient.alarms[review.alarmId];
  $("patient-title").textContent = `Patient ${patient.subject_id}`;
  $("patient-info").textContent = `${statusText(patient)} · held-out fold ${patient.fold} · `
    + `${patient.postprocessing} · ${presetLabel(patient.preset)} · threshold ${patient.threshold.toFixed(3)}`;
  if (alarm) {
    $("review-text").textContent = `Reviewing alarm ${alarm.id + 1}: detected rec ${formatRec(alarm.start_s)}`
      + `–${formatRec(alarm.end_s)}, notified at clock ${formatClock(alarm.notified_at)}.`;
  }

  const scoreFrom = alarm ? alarm.start_s - REVIEW_MARGIN_S : Math.max(0, patient.monitored_s - station.score_window_s);
  const scoreTo = alarm ? alarm.end_s + REVIEW_MARGIN_S : Math.max(scoreFrom + 60, patient.monitored_s);
  const scoreChart = $("score-chart");
  $("score-range").textContent = `rec ${formatRec(scoreFrom)} – ${formatRec(scoreTo)}`;
  const xOf = drawScores(scoreChart, patient.scores, patient.alarms, patient.threshold, scoreFrom, scoreTo, true);
  if (alarm) {
    const context = scoreChart.getContext("2d");
    context.strokeStyle = color("--muted");
    context.strokeRect(xOf(eegFrom), 1, xOf(eegFrom + EEG_WINDOW_S) - xOf(eegFrom), scoreChart.clientHeight - 2);
  }
  // In review, a click on the score chart centres the EEG window on that time.
  scoreChart.onclick = alarm && ((event) => {
    const t = scoreFrom + (event.offsetX / scoreChart.clientWidth) * (scoreTo - scoreFrom);
    review.eegFrom = Math.max(0, t - EEG_WINDOW_S / 2);
    refreshPatient();
  });

  const eegTo = eegFrom + EEG_WINDOW_S;
  $("eeg-chart").hidden = patient.eeg === null;
  $("eeg-missing").hidden = patient.eeg !== null;
  $("eeg-range").textContent = `rec ${formatRec(eegFrom)} – ${formatRec(eegTo)}`;
  if (patient.eeg) {
    drawEeg($("eeg-chart"), patient.eeg, patient.channels, eegFrom, eegTo, true);
  }
  renderHistory(patient);
}

function renderHistory(patient) {
  $("history-empty").hidden = patient.alarms.length > 0;
  $("history").replaceChildren(...patient.alarms.map((alarm) => historyRow(patient.subject_id, alarm, false)));
}

function renderAlarmHistory() {
  const alarms = allAlarms().sort((a, b) => b.alarm.notified_at - a.alarm.notified_at);
  $("all-alarms-empty").hidden = alarms.length > 0;
  $("all-alarms").replaceChildren(...alarms.map(({bed, alarm}) => historyRow(bed.subject_id, alarm, true)));
}

function historyRow(subjectId, alarm, withPatient) {
  const row = document.createElement("tr");
  row.classList.toggle("selected", openPatient === subjectId && review?.alarmId === alarm.id);
  row.innerHTML = `
    ${withPatient ? `<td>Patient ${subjectId}</td>` : ""}
    <td>${alarm.id + 1}</td>
    <td>${stateLabel(alarmState(alarm))}</td>
    <td>${formatRec(alarm.start_s)} – ${formatRec(alarm.end_s)}</td>
    <td>${formatRec(alarm.notified_s)}</td>
    <td>${formatClock(alarm.notified_at)}</td>
    <td>${presetLabel(alarm.preset)}</td>
    <td class="ack-slot">${needsAck(alarm) ? "" : formatClock(alarm.acknowledged_at)}</td>`;
  if (needsAck(alarm)) {
    row.querySelector(".ack-slot").append(acknowledgeButton(subjectId, alarm.id));
  }
  row.onclick = () => showReview(subjectId, alarm);
  return row;
}

// Drawing

function prepareCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const {width, height} = canvas.getBoundingClientRect();
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const context = canvas.getContext("2d");
  context.scale(ratio, ratio);
  context.font = "11px system-ui, sans-serif";
  return {context, width, height};
}

// Draws a line through [x, y] points, lifting the pen at nulls (ineligible windows, recording gaps).
function strokeWithGaps(context, points) {
  context.beginPath();
  let penDown = false;
  for (const [x, y] of points) {
    if (y === null) {
      penDown = false;
    } else {
      penDown ? context.lineTo(x, y) : context.moveTo(x, y);
      penDown = true;
    }
  }
  context.stroke();
}

// Recording-time labels along the bottom edge, at a round step giving at most six labels.
function drawTimeAxis(context, fromS, toS, xOf, y) {
  const step = [5, 10, 30, 60, 120, 300, 600, 1800].find((s) => (toS - fromS) / s <= 6) ?? 3600;
  context.fillStyle = color("--muted");
  context.textAlign = "center";
  for (let t = Math.ceil(Math.max(0, fromS) / step) * step; t <= toS; t += step) {
    if (xOf(t) > 20 && xOf(t) < context.canvas.clientWidth - 20) {   // a label at the edge would be cut off
      context.fillText(formatRec(t), xOf(t), y);
    }
  }
  context.textAlign = "left";
}

function drawEeg(canvas, eeg, labels, fromS, toS, withLabels) {
  const {context, width, height} = prepareCanvas(canvas);
  const left = withLabels ? 60 : 44;
  const plotHeight = withLabels ? height - 16 : height;
  const rowHeight = plotHeight / labels.length;
  const xOf = (t) => left + ((t - fromS) / (toS - fromS)) * (width - left);

  context.strokeStyle = color("--grid");
  for (let t = Math.ceil(fromS); t <= toS; t += 1) {
    context.beginPath();
    context.moveTo(xOf(t), 0);
    context.lineTo(xOf(t), plotHeight);
    context.stroke();
  }
  if (withLabels) {
    drawTimeAxis(context, fromS, toS, xOf, height - 3);
  }

  context.lineWidth = 1;
  labels.forEach((label, row) => {
    const middle = rowHeight * (row + 0.5);
    context.fillStyle = color("--muted");
    context.fillText(label, 4, middle + 4);
    context.strokeStyle = color("--trace");
    // Clip each channel to its own row so high-amplitude seizure activity does not cover its neighbours.
    context.save();
    context.beginPath();
    context.rect(left, row * rowHeight, width - left, rowHeight);
    context.clip();
    strokeWithGaps(context, eeg.data[row].map((value, i) => [
      xOf(eeg.start_s + i / eeg.fs),
      value === null ? null : middle - (value / EEG_UV_PER_ROW) * rowHeight,
    ]));
    context.restore();
  });
}

function drawScores(canvas, scores, alarms, threshold, fromS, toS, withLabels) {
  const {context, width, height: canvasHeight} = prepareCanvas(canvas);
  const height = withLabels ? canvasHeight - 16 : canvasHeight;
  const visible = scores.filter(([t]) => t >= fromS && t <= toS);
  const values = visible.map(([, score]) => score).filter((score) => score !== null);
  const top = Math.max(threshold * 2, ...values) + 0.5;
  const bottom = Math.min(-1, ...values);
  const xOf = (t) => ((t - fromS) / (toS - fromS)) * width;
  const yOf = (score) => height - ((score - bottom) / (top - bottom)) * height;

  for (const alarm of alarms) {
    context.fillStyle = color("--alarm-bg");
    context.fillRect(xOf(alarm.start_s), 0, xOf(alarm.end_s) - xOf(alarm.start_s), height);
    context.fillStyle = color("--alarm");
    context.fillRect(xOf(alarm.notified_s) - 1, 0, 2, height);
  }

  context.strokeStyle = color("--threshold");
  context.setLineDash([6, 4]);
  context.beginPath();
  context.moveTo(0, yOf(threshold));
  context.lineTo(width, yOf(threshold));
  context.stroke();
  context.setLineDash([]);
  context.fillStyle = color("--threshold");
  context.textAlign = "right";
  context.fillText(`threshold ${threshold.toFixed(2)}`, width - 4, yOf(threshold) - 3);
  context.textAlign = "left";
  if (withLabels) {
    drawTimeAxis(context, fromS, toS, xOf, canvasHeight - 3);
  } else {
    context.fillStyle = color("--muted");
    context.fillText(`last ${Math.round((toS - fromS) / 60)} min`, 2, 10);
  }

  context.strokeStyle = color("--score");
  context.lineWidth = 1.5;
  strokeWithGaps(context, visible.map(([t, score]) => [xOf(t), score === null ? null : yOf(score)]));
  return xOf;
}

// One lane per patient on a shared recording-time axis that grows with monitoring; a click on a
// detected interval opens it for review.
function drawTimeline(canvas) {
  const {context, width, height} = prepareCanvas(canvas);
  const left = 34;
  const rowHeight = (height - 16) / station.beds.length;
  const toS = Math.max(600, ...station.beds.map((bed) => bed.monitored_s));
  const xOf = (t) => left + (t / toS) * (width - left - 8);
  const barWidth = (alarm) => Math.max(3, xOf(alarm.end_s) - xOf(alarm.start_s));

  station.beds.forEach((bed, row) => {
    const top = row * rowHeight;
    context.fillStyle = color("--muted");
    context.fillText(`P${bed.subject_id}`, 2, top + rowHeight / 2 + 4);
    context.fillStyle = color("--grid");
    context.fillRect(left, top + rowHeight / 2 - 2, xOf(bed.monitored_s) - left, 4);
    context.fillStyle = color("--alarm");
    for (const alarm of bed.alarms) {
      context.fillRect(xOf(alarm.start_s), top + 3, barWidth(alarm), rowHeight - 6);
    }
  });
  drawTimeAxis(context, 0, toS, xOf, height - 3);

  canvas.onclick = (event) => {
    const bed = station.beds[Math.floor(event.offsetY / rowHeight)];
    const alarm = bed?.alarms.find((a) => event.offsetX >= xOf(a.start_s) - 3
                                          && event.offsetX <= xOf(a.start_s) + barWidth(a) + 3);
    if (alarm) {
      showReview(bed.subject_id, alarm);
    }
  };
}

// Wiring

for (const event of ["pointerdown", "keydown"]) {
  document.addEventListener(event, () => audio.resume());
}
for (const item of document.querySelectorAll(".nav-item")) {
  item.onclick = () => showPage(item.dataset.page);
}
$("back").onclick = () => showPage(page);
$("unit-preset").onchange = () => changePreset(null, $("unit-preset").value, $("unit-preset"));
$("live").onclick = () => showLive(openPatient);
$("mute").onclick = () => {
  muted = !muted;
  $("mute").textContent = muted ? "Unmute" : "Mute";
  if (station) {
    renderHeader();
  }
};

poll();
