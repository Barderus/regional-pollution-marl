"use strict";

const REGION_ORDER = ["Northeast", "Midwest", "South", "West"];
const POLLUTANT_ORDER = ["PM2.5", "CO2", "Nitrate-N", "Lead"];
const POLLUTANT_NAMES = {
  "PM2.5": "PM2.5",
  "CO2": "Shared CO₂",
  "Nitrate-N": "Nitrate-N",
  "Lead": "Lead in soil",
};
const ACTION_NAMES = {
  "maintain": "Maintain",
  "develop_Agriculture": "Develop · Agriculture",
  "develop_Manufacturing": "Develop · Manufacturing",
  "develop_Energy": "Develop · Energy",
  "develop_Technology": "Develop · Technology",
  "develop_Services": "Develop · Services",
  "mitigate_prevention": "Mitigate · Prevention",
  "mitigate_cleanup": "Mitigate · Cleanup",
  "mitigate_containment": "Mitigate · Lead containment",
  "mitigate_balanced": "Mitigate · Balanced",
  "prepare_small": "Prepare · Small investment",
  "prepare_large": "Prepare · Large investment",
};

const state = { manifest: null, episode: null, policyId: null, frameIndex: 0, timer: null };
const el = (id) => document.getElementById(id);
const policySelect = el("policy-select");
const episodeSelect = el("episode-select");
const timeline = el("timeline");

function number(value, digits = 1) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  return Number(value).toLocaleString(undefined, { maximumFractionDigits: digits });
}

function labelAction(action) {
  if (!action) return "No action at initial state";
  if (ACTION_NAMES[action]) return ACTION_NAMES[action];
  if (action.startsWith("assist_")) {
    const pieces = action.split("_");
    const tier = pieces.pop();
    pieces.shift();
    const recipient = pieces.join(" ");
    return `Assist · ${recipient} · ${tier}`;
  }
  return action.replaceAll("_", " ");
}

function makeRegionCard(card) {
  const name = card.dataset.region;
  card.innerHTML = `
    <div class="region-head">
      <div><div class="region-name"></div><div class="region-risk">Regional risk <strong class="risk-value">—</strong></div></div>
      <span class="region-state">Active</span>
    </div>
    <div class="economy-row">
      <div class="economy-stat"><span>Currency</span><strong class="currency-value">—</strong></div>
      <div class="economy-stat"><span>Income</span><strong class="income-value">—</strong></div>
      <div class="economy-stat"><span>Disaster readiness</span><strong class="dpi-value">—</strong></div>
    </div>
    <div class="edi-row"><span class="edi-label">EDI</span><div class="edi-progress"><span></span></div><strong class="edi-number">—</strong></div>
    <div class="damage-row"><span>Pollution productivity <b class="productivity-factor">—</b></span><span>Risk regression loss <b class="risk-damage">—</b></span><span>Disaster EDI loss <b class="event-damage">—</b></span></div>
    <div class="pollutant-list"></div>
    <div class="action-row">
      <div><div class="action-label">ACTION THIS YEAR</div><div class="action-value">—</div></div>
      <div><div class="action-label">REWARD</div><div class="reward-value">—</div></div>
    </div>
    <div class="spending-row"><span>Development <b class="development-spend">—</b></span><span>Mitigation <b class="mitigation-spend">—</b></span></div>
    <div class="countdown-note"></div>
  `;
  card.querySelector(".region-name").textContent = name;
  const pollutantList = card.querySelector(".pollutant-list");
  for (const key of POLLUTANT_ORDER) {
    const row = document.createElement("div");
    row.className = "pollutant-row";
    row.dataset.key = key;
    row.innerHTML = `<div class="pollutant-name"></div><div class="pollutant-progress" aria-hidden="true"><span></span></div><div class="pollutant-value"></div>`;
    row.querySelector(".pollutant-name").textContent = POLLUTANT_NAMES[key];
    pollutantList.appendChild(row);
  }
}

function populateSelectors(manifest) {
  const policyById = new Map();
  for (const item of manifest.episodes) {
    if (!policyById.has(item.id)) policyById.set(item.id, item.label);
  }
  policySelect.replaceChildren(...Array.from(policyById, ([id, label]) => {
    const option = document.createElement("option");
    option.value = id;
    option.textContent = label;
    return option;
  }));
  state.policyId = policySelect.value;
  updateEpisodeChoices();
}

function updateEpisodeChoices() {
  const options = state.manifest.episodes.filter((item) => item.id === state.policyId);
  episodeSelect.replaceChildren(...options.map((item, index) => {
    const option = document.createElement("option");
    option.value = item.file;
    const detail = `${item.seed} · ${item.years} years${item.collapse ? " · collapse" : ""}`;
    option.textContent = `Seed ${detail}`;
    if (index === 0) option.selected = true;
    return option;
  }));
  if (options.length) loadEpisode(options[0]);
}

async function loadEpisode(manifestEntry) {
  stopPlayback();
  try {
    const response = await fetch(`data/${encodeURIComponent(manifestEntry.file)}`);
    if (!response.ok) throw new Error(`Could not load ${manifestEntry.file} (${response.status})`);
    state.episode = await response.json();
    state.frameIndex = 0;
    timeline.max = String(state.episode.frames.length - 1);
    timeline.value = "0";
    el("policy-kind").textContent = `${state.episode.metadata.policy_kind} · ${state.episode.metadata.environment_version}`;
    el("header-policy").textContent = state.episode.metadata.policy;
    el("header-seed").textContent = state.episode.metadata.evaluation_seed;
    el("total-years").textContent = String(state.episode.metadata.actual_years);
    el("source-note").textContent = `${state.episode.metadata.external_CO2_condition} external CO₂ · recorded values`;
    renderFrame();
  } catch (error) {
    showError(error.message);
  }
}

function showError(message) {
  let banner = document.querySelector(".error-banner");
  if (!banner) {
    banner = document.createElement("div");
    banner.className = "error-banner";
    document.querySelector("main").prepend(banner);
  }
  banner.textContent = `${message}. Start a local server from the repository root: python -m http.server 8000`;
}

function renderFrame() {
  if (!state.episode) return;
  const metadata = state.episode.metadata;
  const frame = state.episode.frames[state.frameIndex];
  if (!frame) return;
  const risk = Number(frame.global_risk);
  const threshold = Number(frame.global_risk_threshold);
  el("current-year").textContent = frame.year;
  el("year-badge").textContent = frame.year;
  timeline.value = String(state.frameIndex);
  el("global-risk-value").textContent = number(risk, 3);
  el("global-risk-bar").style.width = `${Math.max(0, Math.min(100, risk * 100))}%`;
  el("global-risk-marker").style.left = `${Math.max(0, Math.min(100, threshold * 100))}%`;
  el("global-threshold").textContent = number(threshold, 2);
  el("global-countdown").textContent = frame.global_collapse_countdown === null
    ? "No active countdown" : `Countdown · ${frame.global_collapse_countdown} years`;
  el("average-edi").textContent = number(frame.average_EDI, 1);
  el("average-edi-bar").style.width = `${Math.max(0, Math.min(100, frame.average_EDI))}%`;
  const status = el("episode-status");
  status.textContent = frame.global_collapsed ? "Global collapse" : "Active";
  status.className = `status-value ${frame.global_collapsed ? "status-collapse" : "status-safe"}`;
  const collapsedRegions = frame.regions.filter((region) => region.collapsed).length;
  el("episode-status-note").textContent = collapsedRegions
    ? `${collapsedRegions} region${collapsedRegions === 1 ? "" : "s"} collapsed`
    : "No regional collapse recorded";
  renderCatastrophe(metadata, frame);
  renderTransfers(frame.transfer_ledger || []);
  const regionMap = new Map(frame.regions.map((region) => [region.id, region]));
  document.querySelectorAll(".region-card").forEach((card) => {
    const region = regionMap.get(card.dataset.region);
    if (region) renderRegion(card, region);
  });
  renderTrend();
  const play = el("play-button");
  play.innerHTML = state.timer ? "Ⅱ <span>Pause</span>" : "▶ <span>Play</span>";
  play.setAttribute("aria-label", state.timer ? "Pause episode" : "Play episode");
}

function renderCatastrophe(metadata, frame) {
  const scheduled = metadata.catastrophe_triggered;
  if (!scheduled) {
    el("catastrophe-name").textContent = "No event";
    el("catastrophe-detail").textContent = "No catastrophe recorded in this episode.";
    el("catastrophe-year").textContent = "—";
    return;
  }
  const year = Number(metadata.catastrophe_year);
  const happened = frame.year >= year;
  el("catastrophe-name").textContent = `${metadata.catastrophe_hazard} · ${metadata.catastrophe_severity}`;
  el("catastrophe-detail").textContent = `${happened ? "Occurred" : "Scheduled"} in ${metadata.catastrophe_regions.join(", ")}`;
  el("catastrophe-year").textContent = happened ? `Year ${year}` : `Year ${year} ahead`;
}

function renderTransfers(transfers) {
  const panel = el("transfer-panel");
  const list = el("transfer-list");
  list.replaceChildren();
  if (!transfers.length) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  for (const transfer of transfers) {
    const item = document.createElement("span");
    item.className = "transfer-item";
    item.textContent = `${transfer.donor} → ${transfer.recipient}: `;
    const amount = document.createElement("strong");
    amount.textContent = `${number(transfer.amount_credited, 1)} credited`;
    item.append(amount);
    const cost = document.createElement("span");
    cost.textContent = ` (${number(transfer.amount_debited, 1)} debited; ${number(transfer.transaction_cost, 1)} fee)`;
    item.append(cost);
    list.append(item);
  }
}

function renderRegion(card, region) {
  const risk = Number(region.regional_risk);
  const hue = Math.round(145 * (1 - Math.max(0, Math.min(1, risk))));
  card.style.setProperty("--risk-hue", String(hue));
  card.classList.toggle("collapsed", Boolean(region.collapsed));
  card.classList.toggle("inactive", !region.active);
  card.querySelector(".risk-value").textContent = number(risk, 3);
  const statePill = card.querySelector(".region-state");
  statePill.textContent = region.collapsed ? "Collapsed" : region.active ? "Active" : "Inactive";
  statePill.classList.toggle("collapsed-state", Boolean(region.collapsed));
  card.querySelector(".currency-value").textContent = `${number(region.currency, 1)} units`;
  card.querySelector(".income-value").textContent = `${number(region.income, 1)} units`;
  card.querySelector(".income-value").title = region.income_label;
  card.querySelector(".dpi-value").textContent = number(region.DPI, 1);
  card.querySelector(".edi-progress span").style.width = `${Math.max(0, Math.min(100, region.EDI))}%`;
  card.querySelector(".edi-number").textContent = number(region.EDI, 1);
  const growth = region.growth_effects;
  card.querySelector(".productivity-factor").textContent = growth.pollution_productivity_factor === null
    ? "—" : number(growth.pollution_productivity_factor, 3);
  card.querySelector(".risk-damage").textContent = growth.risk_regression_edi_points === null
    ? "—" : `${number(growth.risk_regression_edi_points, 3)} EDI`;
  card.querySelector(".event-damage").textContent = growth.catastrophe_edi_loss_points === null
    ? "—" : `${number(growth.catastrophe_edi_loss_points, 3)} EDI`;
  for (const key of POLLUTANT_ORDER) {
    const pollutant = region.pollutants[key];
    const row = card.querySelector(`.pollutant-row[data-key="${key}"]`);
    row.dataset.category = pollutant.category;
    row.querySelector(".pollutant-name").innerHTML = "";
    row.querySelector(".pollutant-name").textContent = POLLUTANT_NAMES[key];
    const unitLabel = document.createElement("small");
    unitLabel.textContent = pollutant.category;
    row.querySelector(".pollutant-name").append(unitLabel);
    row.querySelector(".pollutant-progress span").style.width = `${Math.max(0, Math.min(100, pollutant.score * 100))}%`;
    row.querySelector(".pollutant-progress").title = `Severity score ${number(pollutant.score, 3)} on the model's 0–1 display scale`;
    row.querySelector(".pollutant-value").textContent = `${number(pollutant.value, 3)} ${pollutant.unit}`;
  }
  const action = region.action;
  const actionValue = card.querySelector(".action-value");
  if (!action) actionValue.textContent = "Initial state";
  else if (action.selected === action.executed) actionValue.textContent = labelAction(action.executed);
  else actionValue.textContent = `${labelAction(action.selected)} → ${labelAction(action.executed)}`;
  card.querySelector(".reward-value").textContent = !action || action.reward === null
    ? "Not applicable" : number(action.reward, 3);
  card.querySelector(".development-spend").textContent = `${number(region.spending.development, 1)} units`;
  card.querySelector(".mitigation-spend").textContent = `${number(region.spending.mitigation, 1)} units`;
  const countdown = card.querySelector(".countdown-note");
  countdown.textContent = region.collapse_countdown === null
    ? "" : `Regional collapse countdown: ${region.collapse_countdown} year${region.collapse_countdown === 1 ? "" : "s"}`;
}

function renderTrend() {
  const frames = state.episode.frames;
  const metric = el("chart-metric").value;
  const title = metric === "CO2_ppm" ? "Shared atmospheric CO₂" : "Global pollution risk";
  el("trend-title").textContent = title;
  const svg = el("trend-chart");
  const width = 900, height = 190;
  const left = 56, right = 16, top = 13, bottom = 28;
  const plotWidth = width - left - right, plotHeight = height - top - bottom;
  const values = frames.map((frame) => Number(metric === "CO2_ppm" ? frame.regions[0].pollutants.CO2.value : frame.global_risk));
  let min = metric === "global_risk" ? 0 : Math.min(...values);
  let max = metric === "global_risk" ? 1 : Math.max(...values);
  if (max - min < 1e-9) { min -= 1; max += 1; }
  if (metric === "CO2_ppm") {
    const pad = Math.max(5, (max - min) * 0.12);
    min = Math.max(0, min - pad); max += pad;
  }
  const x = (index) => left + (frames.length < 2 ? 0 : index * plotWidth / (frames.length - 1));
  const y = (value) => top + (max - value) * plotHeight / (max - min);
  const path = values.map((value, index) => `${index === 0 ? "M" : "L"}${x(index).toFixed(2)},${y(value).toFixed(2)}`).join(" ");
  const area = `${path} L${x(values.length - 1)},${top + plotHeight} L${x(0)},${top + plotHeight} Z`;
  const midpoint = Math.floor((frames.length - 1) / 2);
  const ticks = [min, min + (max - min) / 2, max];
  const yGrid = ticks.map((value) => `<line class="chart-grid" x1="${left}" y1="${y(value)}" x2="${width - right}" y2="${y(value)}"/><text class="chart-axis-label" x="${left - 9}" y="${y(value) + 3}" text-anchor="end">${formatAxis(value, metric)}</text>`).join("");
  const xLabels = [0, midpoint, frames.length - 1].map((index) => `<text class="chart-axis-label" x="${x(index)}" y="${height - 6}" text-anchor="middle">Year ${frames[index].year}</text>`).join("");
  let thresholdLine = "";
  if (metric === "global_risk") {
    const threshold = frames[0].global_risk_threshold;
    thresholdLine = `<line class="chart-threshold" x1="${left}" y1="${y(threshold)}" x2="${width - right}" y2="${y(threshold)}"/><text class="chart-axis-label" x="${width - right - 2}" y="${y(threshold) - 5}" text-anchor="end">collapse threshold</text>`;
  }
  svg.innerHTML = `<defs><linearGradient id="chart-fill" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="#73d0bd"/><stop offset="100%" stop-color="#73d0bd" stop-opacity="0"/></linearGradient></defs>${yGrid}${xLabels}${thresholdLine}<path class="chart-area" d="${area}"/><path class="chart-path" d="${path}"/><circle class="chart-dot" cx="${x(state.frameIndex)}" cy="${y(values[state.frameIndex])}" r="5"/>`;
  el("chart-scale-note").textContent = metric === "CO2_ppm"
    ? `CO₂ axis is scaled to this recording’s range (${number(min, 1)}–${number(max, 1)} ppm); pollutant bars use the model’s recorded 0–1 severity scores.`
    : "Risk uses the environment’s 0–1 scale; the dashed line is its recorded global-collapse threshold. No transitions are recalculated in the browser.";
}

function formatAxis(value, metric) {
  return metric === "CO2_ppm" ? `${number(value, 0)}` : Number(value).toFixed(1);
}

function stopPlayback() {
  if (state.timer) window.clearInterval(state.timer);
  state.timer = null;
  if (state.episode) renderFrame();
}

function advance() {
  if (!state.episode) return;
  if (state.frameIndex >= state.episode.frames.length - 1) {
    stopPlayback();
    return;
  }
  state.frameIndex += 1;
  renderFrame();
}

function togglePlayback() {
  if (state.timer) { stopPlayback(); return; }
  if (!state.episode || state.frameIndex >= state.episode.frames.length - 1) state.frameIndex = 0;
  const speed = Number(el("speed-select").value);
  state.timer = window.setInterval(advance, 1000 / speed);
  renderFrame();
}

async function start() {
  document.querySelectorAll(".region-card").forEach(makeRegionCard);
  try {
    const response = await fetch("data/manifest.json");
    if (!response.ok) throw new Error(`Could not load episode manifest (${response.status})`);
    state.manifest = await response.json();
    if (!state.manifest.episodes?.length) throw new Error("No episode recordings are listed in the manifest");
    populateSelectors(state.manifest);
  } catch (error) {
    showError(error.message);
  }
}

policySelect.addEventListener("change", () => {
  state.policyId = policySelect.value;
  updateEpisodeChoices();
});
episodeSelect.addEventListener("change", () => {
  const entry = state.manifest.episodes.find((item) => item.file === episodeSelect.value);
  if (entry) loadEpisode(entry);
});
timeline.addEventListener("input", () => {
  stopPlayback();
  state.frameIndex = Number(timeline.value);
  renderFrame();
});
el("play-button").addEventListener("click", togglePlayback);
el("previous-button").addEventListener("click", () => { stopPlayback(); state.frameIndex = Math.max(0, state.frameIndex - 1); renderFrame(); });
el("next-button").addEventListener("click", () => { stopPlayback(); advance(); });
el("restart-button").addEventListener("click", () => { stopPlayback(); state.frameIndex = 0; renderFrame(); });
el("speed-select").addEventListener("change", () => { if (state.timer) { stopPlayback(); togglePlayback(); } });
el("chart-metric").addEventListener("change", renderTrend);

start();
