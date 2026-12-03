"use strict";

const POLL_MS = 1000;
const REVIEW_MARGIN_S = 120;
// Design choices for the demonstration, not derived from data:
const ESCALATE_AFTER_S = 120;   // wall-clock seconds an alarm may stay unacknowledged before it escalates
const EPISODE_GAP_S = 600;      // alarms of one bed starting within 10 min of the previous one's end = one episode
const LEVEL_FLOOR = -1;         // detector level bar: score -1 (SVC margin) is empty, the alarm level sits at 75%
const LEVEL_ALARM_AT = 0.75;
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
let eegWindowS = 20;
const openDetails = new Set();   // subject ids whose card details drawer is open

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

const bedLabel = (bed) => `Bed ${bed.bed_number}`;
const bedOf = (subjectId) => station.beds.find((bed) => bed.subject_id === subjectId);
const delayS = (alarm) => alarm.notified_s - alarm.start_s;
const formatDelay = (seconds) => `${Math.round(seconds)} s`;
const waitedS = (alarm) => Date.now() / 1000 - alarm.notified_at;
const escalated = (alarm) => needsAck(alarm) && waitedS(alarm) >= ESCALATE_AFTER_S;
const FEEDBACK_LABELS = {true_seizure: "True seizure", false_alarm: "False alarm"};

// Episode number (1, 2, ...) of each alarm id: alarms starting within EPISODE_GAP_S of the previous one's end.
function episodes(bed) {
  const numbers = new Map();
  let episode = 0;
  let lastEnd = -Infinity;
  for (const alarm of [...bed.alarms].sort((a, b) => a.start_s - b.start_s)) {
    if (alarm.start_s - lastEnd > EPISODE_GAP_S) {
      episode += 1;
    }
    lastEnd = Math.max(lastEnd, alarm.end_s);
    numbers.set(alarm.id, episode);
  }
  return numbers;
}

// What a nurse needs to know at a glance. Order matters: an ongoing alarm outranks a signal problem.
function bedStatus(bed) {
  if (bed.status === "ended") return {key: "ended", text: "Recording ended"};
  if (bed.alarms.some((alarm) => alarm.ongoing)) return {key: "seizure", text: "SEIZURE ALARM"};
  if (bed.signal.usable === false) {
    return {key: "no-signal", text: `No usable signal since rec ${formatRec(bed.signal.bad_since_s)}`};
  }
  if (bed.signal.usable === null) return {key: "waiting", text: "Waiting for first EEG"};
  if (bed.above_threshold) return {key: "confirming", text: "Above alarm level · confirming"};
  return {key: "ok", text: "No seizure detected"};
}

// Lower sorts first: beds still monitoring before ended recordings; within each group, alarms needing
// attention, then signal problems, then the rest; bed number breaks ties.
function cardPriority(bed) {
  return (bed.status === "ended" ? 10 : 0) + alarmPriority(bed);
}

function alarmPriority(bed) {
  const state = cardAlarmState(bed);
  const status = bedStatus(bed).key;
  if (state === "ongoing") return 0;
  if (state === "resolved-unacknowledged") return 1;
  if (state === "ongoing-acknowledged") return 2;
  if (status === "no-signal") return 3;
  if (status === "confirming") return 4;
  return status === "ended" ? 6 : 5;
}

function levelPercent(score, threshold) {
  if (score === null) return 0;
  const fraction = ((score - LEVEL_FLOOR) / (threshold - LEVEL_FLOOR)) * LEVEL_ALARM_AT;
  return 100 * Math.min(1, Math.max(0, fraction));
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
// Escalated alarms (unacknowledged for ESCALATE_AFTER_S) add a second, higher beep.
function soundAlarm() {
  if (!allAlarms().some(({alarm}) => needsAck(alarm)) || muted || audio.state !== "running") {
    return;
  }
  beep(880, 0);
  if (allAlarms().some(({alarm}) => escalated(alarm))) {
    beep(1320, 0.35);
  }
}

function beep(frequency, delay) {
  const oscillator = audio.createOscillator();
  const gain = audio.createGain();
  oscillator.frequency.value = frequency;
  gain.gain.value = 0.15;
  oscillator.connect(gain).connect(audio.destination);
  oscillator.start(audio.currentTime + delay);
  oscillator.stop(audio.currentTime + delay + 0.25);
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

// One row per bed and episode with unacknowledged alarms; repeated alerts of an episode are merged.
function renderAlarmBar() {
  const groups = [];
  for (const bed of station.beds) {
    const numbers = episodes(bed);
    const byEpisode = new Map();
    for (const alarm of bed.alarms.filter(needsAck)) {
      const episode = numbers.get(alarm.id);
      byEpisode.set(episode, [...(byEpisode.get(episode) ?? []), alarm]);
    }
    for (const [episode, alarms] of byEpisode) {
      alarms.sort((a, b) => a.notified_at - b.notified_at);
      groups.push({bed, episode, alarms, first: alarms[0], latest: alarms.at(-1)});
    }
  }
  groups.sort((a, b) => escalated(b.first) - escalated(a.first) || a.first.notified_at - b.first.notified_at);
  $("alarm-bar").replaceChildren(...groups.map(({bed, alarms, first, latest}) => {
    const item = document.createElement("div");
    const isEscalated = escalated(first);
    const ongoing = alarms.find((alarm) => alarm.ongoing);
    item.className = isEscalated ? "alarm-item escalated" : "alarm-item";
    item.innerHTML = `
      ${stateLabel(alarmState(ongoing ?? latest))}
      <span class="patient-name">${bedLabel(bed)} <span class="muted">EEG record ${bed.subject_id}</span></span>
      <span>Seizure alarm${alarms.length > 1 ? ` · ${alarms.length} alerts in this episode` : ""}
        · first notified clock ${formatClock(first.notified_at)} · rec ${formatRec(first.notified_s)}</span>
      <span class="ack-timer">${isEscalated ? "ESCALATED · " : ""}unacknowledged ${formatRec(waitedS(first))}</span>
      <span class="actions"><button type="button">Review</button></span>`;
    item.querySelector("button").onclick = () => showReview(bed.subject_id, ongoing ?? latest);
    const acknowledge = document.createElement("button");
    acknowledge.type = "button";
    acknowledge.textContent = alarms.length > 1 ? `Acknowledge all ${alarms.length}` : "Acknowledge";
    acknowledge.onclick = (event) => {
      event.stopPropagation();
      for (const alarm of alarms) {
        api("/api/acknowledge", {subject_id: bed.subject_id, alarm_id: alarm.id});
      }
    };
    item.querySelector(".actions").append(acknowledge);
    return item;
  }));
}

// Overview

function renderDashboard() {
  const alarms = allAlarms();
  const ongoing = alarms.filter(({alarm}) => alarm.ongoing).length;
  const unacknowledged = alarms.filter(({alarm}) => needsAck(alarm)).length;
  const noSignal = station.beds.filter((bed) => bedStatus(bed).key === "no-signal").length;
  const waiting = alarms.filter(({alarm}) => needsAck(alarm)).map(({alarm}) => waitedS(alarm));
  const longest = waiting.length ? Math.max(...waiting) : null;
  $("count-monitoring").textContent =
    `${station.beds.filter((bed) => bed.status === "monitoring").length} / ${station.beds.length}`;
  $("count-ongoing").textContent = ongoing;
  $("count-unacknowledged").textContent = unacknowledged;
  $("count-last-hour").textContent = alarms.filter(({alarm}) => alarm.notified_s > station.replay_s - 3600).length;
  $("count-no-signal").textContent = noSignal;
  $("longest-unacknowledged").textContent = longest === null ? "–" : formatRec(longest);
  $("metric-longest").classList.toggle("alert", longest !== null && longest >= ESCALATE_AFTER_S);
  $("metric-ongoing").classList.toggle("alert", ongoing > 0);
  $("metric-unacknowledged").classList.toggle("alert", unacknowledged > 0);
  $("metric-signal").classList.toggle("warn", noSignal > 0);
  // A card's dropdown would close under the user if its card were rebuilt while it is open.
  if (document.activeElement?.tagName !== "SELECT" || !$("cards").contains(document.activeElement)) {
    const sorted = [...station.beds].sort((a, b) => cardPriority(a) - cardPriority(b) || a.bed_number - b.bed_number);
    $("cards").replaceChildren(...sorted.map(renderCard));
  }
  renderDetections();
  renderActivity(alarms);
  requestAnimationFrame(() => drawTimeline($("timeline")));
}

function renderCard(bed) {
  const card = document.createElement("article");
  const state = cardAlarmState(bed);
  const status = bedStatus(bed);
  card.className = state ? `card alarm-${state}` : "card";
  card.classList.toggle("ended", bed.status === "ended");
  card.classList.toggle("no-signal", status.key === "no-signal");
  card.classList.toggle("escalated", bed.alarms.some(escalated));

  const score = bed.scores.at(-1)?.[1] ?? null;
  const lastAlarm = bed.alarms.at(-1);
  const oldestUnacknowledged = bed.alarms.filter(needsAck).sort((a, b) => a.notified_at - b.notified_at)[0];
  card.innerHTML = `
    <header>
      <h2>${bedLabel(bed)} <span class="record">EEG record ${bed.subject_id}</span></h2>
      ${state ? stateLabel(state) : ""}
    </header>
    <p class="bed-status status-${status.key}">${status.text}</p>
    ${oldestUnacknowledged ? `<p class="ack-timer">${escalated(oldestUnacknowledged) ? "ESCALATED · " : ""}`
      + `unacknowledged ${formatRec(waitedS(oldestUnacknowledged))}</p>` : ""}
    <div class="level" title="Detector output relative to this baby's alarm level. Not a probability.">
      <span class="level-fill level-${status.key}" style="width: ${levelPercent(score, bed.threshold)}%"></span>
      <span class="level-mark" style="left: ${100 * LEVEL_ALARM_AT}%"></span>
    </div>
    <p class="level-caption muted">Detector level · line = alarm level</p>
    <p class="card-status">${statusText(bed)}</p>
    <div class="progress"><span style="width: ${(100 * bed.monitored_s) / bed.duration_s}%"></span></div>
    ${bed.trace ? '<canvas class="card-eeg"></canvas>' : '<div class="no-eeg">EEG not available locally</div>'}
    <canvas class="card-score"></canvas>
    <dl class="card-metrics">
      <div><dt>Alarms</dt><dd>${bed.alarms.length}</dd></div>
      <div><dt>Last alarm</dt><dd>${lastAlarm ? formatClock(lastAlarm.notified_at) : "–"}</dd></div>
    </dl>
    <details class="details-drawer">
      <summary>Details</summary>
      <dl class="card-metrics">
        <div><dt>Model score</dt><dd>${score === null ? "–" : score.toFixed(2)}</dd></div>
        <div><dt>Threshold</dt><dd>${bed.threshold.toFixed(2)}</dd></div>
        <div><dt>Held-out fold</dt><dd>${bed.fold}</dd></div>
      </dl>
      <p class="muted">Model score: smoothed T-BD-S3 output, not a probability. Threshold: this setting's
        threshold chosen on the other four folds, never on this baby's own labels.</p>
    </details>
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
  const details = card.querySelector(".details-drawer");
  details.open = openDetails.has(bed.subject_id);
  details.onclick = (event) => event.stopPropagation();
  details.ontoggle = () => (details.open ? openDetails.add(bed.subject_id) : openDetails.delete(bed.subject_id));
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
  $("detections").replaceChildren(...[...station.beds].sort((a, b) => a.bed_number - b.bed_number).map((bed) => {
    const row = document.createElement("li");
    row.innerHTML = `
      <span>${bedLabel(bed)}</span>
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
      <span><strong>${bedLabel(bed)}</strong> <span class="muted">episode ${episodes(bed).get(alarm.id)}</span>
        ${stateLabel(alarmState(alarm))}</span>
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
  const eegFrom = review ? review.eegFrom : bed.monitored_s - eegWindowS;
  const patient = await api(`/api/patient/${subjectId}?eeg_from=${eegFrom}&eeg_to=${eegFrom + eegWindowS}`);
  if (subjectId === openPatient) {   // ignore a response for a patient the user has already left
    renderPatient(patient, eegFrom);
  }
}

function renderPatient(patient, eegFrom) {
  const alarm = review && patient.alarms[review.alarmId];
  const status = bedStatus(patient);
  $("patient-title").textContent = `${bedLabel(patient)} · EEG record ${patient.subject_id}`;
  $("patient-status").textContent = status.text;
  $("patient-status").className = `bed-status status-${status.key}`;
  $("patient-info").textContent = `${statusText(patient)} · alarm setting ${presetLabel(patient.preset)}`;
  $("patient-tech").textContent = `held-out fold ${patient.fold} · ${patient.postprocessing}`
    + ` · threshold ${patient.threshold.toFixed(3)}`;
  if (alarm) {
    $("review-text").textContent = `Reviewing alarm ${alarm.id + 1} (episode ${episodes(patient).get(alarm.id)}):`
      + ` detected rec ${formatRec(alarm.start_s)}–${formatRec(alarm.end_s)},`
      + ` notified at clock ${formatClock(alarm.notified_at)}.`;
    $("review-delay").textContent = `Alert ${formatDelay(delayS(alarm))} after the detected start`
      + ` (24 s minimum duration + 1.75 s look-ahead at the earliest).`;
    $("review-channels").innerHTML = alarm.channels.length
      ? `Highest detector output on <strong class="driving">${alarm.channels.join(", ")}</strong>`
        + ' <span class="muted">(the alarm score is the maximum over channels)</span>'
      : "";
    for (const [id, verdict] of [["fb-true", "true_seizure"], ["fb-false", "false_alarm"]]) {
      $(id).classList.toggle("chosen", alarm.feedback === verdict);
      $(id).onclick = async () => {
        await api("/api/feedback", {subject_id: patient.subject_id, alarm_id: alarm.id,
                                    verdict: alarm.feedback === verdict ? null : verdict});
        refreshPatient();
      };
    }
  }

  const scoreFrom = alarm ? alarm.start_s - REVIEW_MARGIN_S : Math.max(0, patient.monitored_s - station.score_window_s);
  const scoreTo = alarm ? alarm.end_s + REVIEW_MARGIN_S : Math.max(scoreFrom + 60, patient.monitored_s);
  const scoreChart = $("score-chart");
  $("score-range").textContent = `rec ${formatRec(scoreFrom)} – ${formatRec(scoreTo)}`;
  const xOf = drawScores(scoreChart, patient.scores, patient.alarms, patient.threshold, scoreFrom, scoreTo, true);
  if (alarm) {
    const context = scoreChart.getContext("2d");
    context.strokeStyle = color("--muted");
    context.strokeRect(xOf(eegFrom), 1, xOf(eegFrom + eegWindowS) - xOf(eegFrom), scoreChart.clientHeight - 2);
  }
  // In review, a click on the score chart centres the EEG window on that time.
  scoreChart.onclick = alarm && ((event) => {
    const t = scoreFrom + (event.offsetX / scoreChart.clientWidth) * (scoreTo - scoreFrom);
    review.eegFrom = Math.max(0, t - eegWindowS / 2);
    refreshPatient();
  });

  const eegTo = eegFrom + eegWindowS;
  const highlight = new Set(alarm ? alarm.channels : []);
  $("eeg-highlight-key").hidden = highlight.size === 0;
  $("eeg-chart").hidden = patient.eeg === null;
  $("eeg-missing").hidden = patient.eeg !== null;
  $("eeg-range").textContent = `rec ${formatRec(eegFrom)} – ${formatRec(eegTo)}`;
  if (patient.eeg) {
    drawEeg($("eeg-chart"), patient.eeg, patient.channels, eegFrom, eegTo, true, highlight);
  }
  renderHistory(patient);
}

function renderHistory(patient) {
  $("history-empty").hidden = patient.alarms.length > 0;
  const numbers = episodes(patient);
  $("history").replaceChildren(...patient.alarms.map((alarm) => historyRow(patient, alarm, false, numbers)));
}

function renderAlarmHistory() {
  const alarms = allAlarms().sort((a, b) => b.alarm.notified_at - a.alarm.notified_at);
  $("all-alarms-empty").hidden = alarms.length > 0;
  $("all-alarms-total").textContent = `${alarms.length} alarms in total`;
  const numbers = new Map(station.beds.map((bed) => [bed.subject_id, episodes(bed)]));
  $("all-alarms").replaceChildren(...alarms.map(({bed, alarm}) =>
    historyRow(bed, alarm, true, numbers.get(bed.subject_id))));
}

function historyRow(bed, alarm, withPatient, numbers) {
  const subjectId = bed.subject_id;
  const row = document.createElement("tr");
  row.classList.toggle("selected", openPatient === subjectId && review?.alarmId === alarm.id);
  row.innerHTML = `
    ${withPatient ? `<td>${bedLabel(bed)} <span class="muted">(${subjectId})</span></td>` : ""}
    <td>${alarm.id + 1}</td>
    <td>${numbers.get(alarm.id)}</td>
    <td>${stateLabel(alarmState(alarm))}</td>
    <td>${formatRec(alarm.start_s)} – ${formatRec(alarm.end_s)}</td>
    <td>${formatRec(alarm.notified_s)}</td>
    <td>${formatDelay(delayS(alarm))}</td>
    <td>${formatClock(alarm.notified_at)}</td>
    <td>${presetLabel(alarm.preset)}</td>
    <td>${FEEDBACK_LABELS[alarm.feedback] ?? "–"}</td>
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

function drawEeg(canvas, eeg, labels, fromS, toS, withLabels, highlight = new Set()) {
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
    const driving = highlight.has(label);
    context.fillStyle = driving ? color("--alarm") : color("--muted");
    context.font = driving ? "bold 11px system-ui, sans-serif" : "11px system-ui, sans-serif";
    context.fillText(label, 4, middle + 4);
    context.font = "11px system-ui, sans-serif";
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
  // Cards keep their two labels in a strip above the plot so the trace never runs through them.
  const plotTop = withLabels ? 0 : 13;
  const height = withLabels ? canvasHeight - 16 : canvasHeight;
  const visible = scores.filter(([t]) => t >= fromS && t <= toS);
  const values = visible.map(([, score]) => score).filter((score) => score !== null);
  const top = Math.max(threshold * 2, ...values) + 0.5;
  const bottom = Math.min(-1, ...values);
  const xOf = (t) => ((t - fromS) / (toS - fromS)) * width;
  const yOf = (score) => height - ((score - bottom) / (top - bottom)) * (height - plotTop);

  for (const alarm of alarms) {
    context.fillStyle = color("--alarm-bg");
    context.fillRect(xOf(alarm.start_s), plotTop, xOf(alarm.end_s) - xOf(alarm.start_s), height - plotTop);
    context.fillStyle = color("--alarm");
    context.fillRect(xOf(alarm.notified_s) - 1, plotTop, 2, height - plotTop);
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
  if (withLabels) {
    context.fillText(`alarm level ${threshold.toFixed(2)}`, width - 4, yOf(threshold) - 3);
    context.textAlign = "left";
    drawTimeAxis(context, fromS, toS, xOf, canvasHeight - 3);
  } else {
    // Label strip: "- - alarm level" on the right, the time span on the left.
    context.fillText("alarm level", width - 4, 10);
    const keyRight = width - 8 - context.measureText("alarm level").width;
    context.strokeStyle = color("--threshold");
    context.setLineDash([4, 3]);
    context.beginPath();
    context.moveTo(keyRight - 16, 6.5);
    context.lineTo(keyRight, 6.5);
    context.stroke();
    context.setLineDash([]);
    context.textAlign = "left";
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
    context.fillText(`B${bed.bed_number}`, 2, top + rowHeight / 2 + 4);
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
$("eeg-window").onchange = () => {
  eegWindowS = Number($("eeg-window").value);
  refreshPatient();
};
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
