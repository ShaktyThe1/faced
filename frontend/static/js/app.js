/**
 * FaceAttend – Admin Dashboard JavaScript
 * ----------------------------------------
 * Handles login, section navigation, API calls, and live camera feeds.
 */

'use strict';

const API = '/api';
let TOKEN = localStorage.getItem('fa_token') || '';
let wsConnections = {};  // camera_id → WebSocket
let personsCache = [];   // [{id, name, ...}] for tag dropdowns
let tagsCache = [];      // active tags from /tags (all scopes)
const PLAYBACK_ID = 'playback';  // reserved stream id used by the playback modal

// ── Utility ──────────────────────────────────────────────────────────────────

/** Escape a value for safe injection into innerHTML. */
function esc(v) {
  if (v == null) return '';
  return String(v)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

async function apiFetch(path, opts = {}) {
  const headers = { 'Content-Type': 'application/json', ...(opts.headers || {}) };
  if (TOKEN) headers['Authorization'] = `Bearer ${TOKEN}`;
  const res = await fetch(API + path, { ...opts, headers });
  if (res.status === 401) { logout(); return null; }
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || res.statusText);
  }
  return res.status === 204 ? null : res.json();
}

function fmtTs(ts) {
  if (!ts) return '–';
  return new Date(ts).toLocaleString();
}

function showToast(msg, type = 'success') {
  const el = document.createElement('div');
  el.className = `toast align-items-center text-white bg-${type} border-0 show position-fixed bottom-0 end-0 m-3`;
  el.style.zIndex = 9999;
  el.innerHTML = `<div class="d-flex"><div class="toast-body">${msg}</div>
    <button type="button" class="btn-close btn-close-white me-2 m-auto" onclick="this.closest('.toast').remove()"></button></div>`;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

// ── Auth ─────────────────────────────────────────────────────────────────────

async function doLogin() {
  const u = document.getElementById('login-username').value;
  const p = document.getElementById('login-password').value;
  try {
    const data = await fetch(`${API}/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username: u, password: p }),
    });
    if (!data.ok) throw new Error('Invalid credentials');
    const json = await data.json();
    TOKEN = json.access_token;
    localStorage.setItem('fa_token', TOKEN);
    document.getElementById('login-overlay').classList.add('d-none');
    loadDashboard();
  } catch (e) {
    const err = document.getElementById('login-error');
    err.textContent = e.message;
    err.classList.remove('d-none');
  }
}

function logout() {
  TOKEN = '';
  localStorage.removeItem('fa_token');
  document.getElementById('login-overlay').classList.remove('d-none');
  Object.values(wsConnections).forEach(ws => ws.close());
  wsConnections = {};
}

// ── Navigation ────────────────────────────────────────────────────────────────

const SECTIONS = ['dashboard', 'cameras', 'persons', 'attendance', 'alerts', 'reports', 'geo-zones'];

function showSection(name) {
  SECTIONS.forEach(s => {
    document.getElementById(`section-${s}`).classList.toggle('d-none', s !== name);
    document.getElementById(`nav-${s}`).classList.toggle('active', s !== name ? false : true);
  });
  // Close WebSocket connections when navigating away from cameras
  if (name !== 'cameras') {
    Object.values(wsConnections).forEach(ws => ws.close());
    wsConnections = {};
  }
  const loaders = { dashboard: loadDashboard, cameras: loadCameras, persons: loadPersons,
                    attendance: loadAttendance, alerts: loadAlerts, 'geo-zones': loadGeoZones };
  if (loaders[name]) loaders[name]();
}

// ── Dashboard ─────────────────────────────────────────────────────────────────

async function loadDashboard() {
  try {
    const [persons, cameras, todayLogs, alerts] = await Promise.all([
      apiFetch('/persons'),
      apiFetch('/cameras'),
      apiFetch('/attendance/today'),
      apiFetch('/alerts?unacknowledged_only=true&limit=500'),
    ]);
    if (!persons) return;

    document.getElementById('stat-persons').textContent = persons.length;
    document.getElementById('stat-cameras').textContent =
      cameras.filter(c => c.status === 'ACTIVE').length;
    document.getElementById('stat-today').textContent = todayLogs.length;
    document.getElementById('stat-alerts').textContent = alerts.length;

    const badge = document.getElementById('alert-badge');
    if (alerts.length > 0) {
      badge.textContent = alerts.length;
      badge.classList.remove('d-none');
    } else {
      badge.classList.add('d-none');
    }

    const tbody = document.getElementById('today-table-body');
    tbody.innerHTML = todayLogs.map(log => `
      <tr>
        <td>${esc(log.person_name) || '?'}</td>
        <td><span class="badge badge-${esc(log.event)}">${esc(log.event)}</span></td>
        <td>${esc(fmtTs(log.timestamp))}</td>
        <td>${esc(log.camera_name) || '–'}</td>
        <td>${log.confidence != null ? (log.confidence * 100).toFixed(1) + '%' : '–'}</td>
      </tr>
    `).join('');
  } catch (e) {
    console.error('Dashboard load error:', e);
  }
}

// ── Person tagging ────────────────────────────────────────────────────────────

async function refreshTags() {
  try { tagsCache = (await apiFetch('/tags')) || []; } catch (e) { tagsCache = []; }
  return tagsCache;
}

/** Tags in effect for a given view (camera-specific + global). */
function tagsForCamera(camId) {
  return tagsCache.filter(t => t.camera_id === null || t.camera_id === camId);
}

async function tagPerson(personId, camId) {
  if (!personId) return;
  try {
    await apiFetch('/tags', {
      method: 'POST',
      body: JSON.stringify({ person_id: personId, camera_id: camId || null }),
    });
    await refreshTags();
    renderTaggedBanner(camId);
    loadCameras();
    showToast('Person tagged – shown on screen until the tag is removed');
  } catch (e) { showToast(e.message, 'danger'); }
}

async function untagPerson(personId, camId) {
  try {
    let url = `/tags?person_id=${encodeURIComponent(personId)}`;
    if (camId) url += `&camera_id=${encodeURIComponent(camId)}`;
    await apiFetch(url, { method: 'DELETE' });
    await refreshTags();
    renderTaggedBanner(camId);
    loadCameras();
    showToast('Tag removed');
  } catch (e) { showToast(e.message, 'danger'); }
}

/** Show the pinned "tagged person" banner for a live/playback view. */
function renderTaggedBanner(camId) {
  const container = document.getElementById(`live-${camId}`);
  if (!container) return;
  const tags = tagsForCamera(camId);
  let banner = container.querySelector('.tag-banner');
  if (!tags.length) { if (banner) banner.remove(); return; }
  if (!banner) {
    banner = document.createElement('div');
    banner.className = 'tag-banner';
    container.appendChild(banner);
  }
  banner.innerHTML = tags.map(t => `
    <span class="badge bg-info text-dark me-1">
      <i class="bi bi-pin-angle-fill"></i> ${esc(t.person_name)}
      <a href="#" class="text-dark ms-1" title="Remove tag"
         onclick="untagPerson('${esc(t.person_id)}', ${t.camera_id ? `'${esc(t.camera_id)}'` : 'null'});return false;">
        <i class="bi bi-x-circle"></i></a>
    </span>`).join('');
}

// ── Cameras ───────────────────────────────────────────────────────────────────

async function loadCameras() {
  const [cameras, persons] = await Promise.all([
    apiFetch('/cameras'),
    apiFetch('/persons'),
    refreshTags(),
  ]);
  if (!cameras) return;
  personsCache = persons || [];
  const grid = document.getElementById('cameras-grid');
  grid.innerHTML = cameras.map(cam => `
    <div class="col-md-4">
      <div class="card bg-secondary p-3">
        <div class="camera-card-live mb-2" id="live-${esc(cam.id)}">
          <div class="text-center text-white-50 p-4" id="live-placeholder-${esc(cam.id)}">
            <i class="bi bi-camera-video-off fs-2"></i>
            <div class="small mt-1">Stream not started</div>
          </div>
        </div>
        <div class="fw-bold">${esc(cam.name)}</div>
        <div class="text-white-50 small">${esc(cam.zone) || 'No zone'} · ${esc(cam.location) || 'No location'}</div>
        <div class="text-white-50 small">Source: <code>${esc(cam.source)}</code></div>
        <div class="text-white-50 small">${esc(cam.fps)} FPS · ${esc(cam.width)}×${esc(cam.height)}</div>
        <div class="mt-1">
          <span class="badge ${cam.status === 'ACTIVE' ? 'bg-success' : 'bg-secondary'}">${esc(cam.status)}</span>
        </div>
        <div class="input-group input-group-sm mt-2">
          <span class="input-group-text bg-dark text-info border-secondary" title="Tag a person to pin them on this screen">
            <i class="bi bi-pin-angle"></i>
          </span>
          <select class="form-select form-select-sm bg-dark text-light border-secondary"
                  id="tag-select-${esc(cam.id)}" onchange="tagPerson(this.value, '${esc(cam.id)}')">
            <option value="">Tag person…</option>
            ${personsCache.map(p => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join('')}
          </select>
        </div>
        ${tagsForCamera(cam.id).map(t => `
          <span class="badge bg-info text-dark mt-2 me-1">
            <i class="bi bi-pin-angle-fill"></i> ${esc(t.person_name)}
            <a href="#" class="text-dark ms-1" title="Remove tag"
               onclick="untagPerson('${esc(t.person_id)}', ${t.camera_id ? `'${esc(t.camera_id)}'` : 'null'});return false;">
              <i class="bi bi-x-circle"></i></a>
          </span>`).join('')}
        <div class="d-flex gap-2 mt-2">
          <button class="btn btn-success btn-sm flex-fill" onclick="startCamera('${esc(cam.id)}')">
            <i class="bi bi-play-fill"></i> Start
          </button>
          <button class="btn btn-warning btn-sm flex-fill" onclick="stopCamera('${esc(cam.id)}')">
            <i class="bi bi-stop-fill"></i> Stop
          </button>
          <button class="btn btn-danger btn-sm" onclick="deleteCamera('${esc(cam.id)}')">
            <i class="bi bi-trash"></i>
          </button>
        </div>
      </div>
    </div>
  `).join('');
}

async function addCamera() {
  const payload = {
    name: document.getElementById('cam-name').value,
    source: document.getElementById('cam-source').value || '0',
    zone: document.getElementById('cam-zone').value || null,
    location: document.getElementById('cam-location').value || null,
    fps: parseInt(document.getElementById('cam-fps').value) || 15,
    width: parseInt(document.getElementById('cam-width').value) || 640,
    height: parseInt(document.getElementById('cam-height').value) || 480,
  };
  try {
    await apiFetch('/cameras', { method: 'POST', body: JSON.stringify(payload) });
    bootstrap.Modal.getInstance(document.getElementById('modal-add-camera')).hide();
    showToast('Camera added');
    loadCameras();
  } catch (e) { showToast(e.message, 'danger'); }
}

async function startCamera(id) {
  try {
    await apiFetch(`/cameras/${id}/start`, { method: 'POST' });
    showToast('Camera started');
    connectLiveStream(id);
    loadCameras();
  } catch (e) { showToast(e.message, 'danger'); }
}

async function stopCamera(id) {
  try {
    if (wsConnections[id]) { wsConnections[id].close(); delete wsConnections[id]; }
    await apiFetch(`/cameras/${id}/stop`, { method: 'POST' });
    showToast('Camera stopped');
    loadCameras();
  } catch (e) { showToast(e.message, 'danger'); }
}

async function deleteCamera(id) {
  if (!confirm('Delete this camera?')) return;
  try {
    await apiFetch(`/cameras/${id}`, { method: 'DELETE' });
    showToast('Camera deleted');
    loadCameras();
  } catch (e) { showToast(e.message, 'danger'); }
}

function connectLiveStream(cameraId) {
  if (wsConnections[cameraId]) wsConnections[cameraId].close();
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/ws/stream/${cameraId}`);
  wsConnections[cameraId] = ws;

  // Route frames to the playback modal when this is the active playback stream
  const pbContainer = document.getElementById(`live-${PLAYBACK_ID}`);
  const isPlayback = !!(pbContainer && pbContainer.dataset.cameraId === cameraId);
  const containerId = isPlayback ? PLAYBACK_ID : cameraId;

  ws.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    const container = document.getElementById(`live-${containerId}`);
    if (!container) { ws.close(); return; }

    // Handle reconnecting status (no frame data)
    if (data.status === 'reconnecting' || !data.frame) {
      let placeholder = document.getElementById(`live-placeholder-${containerId}`);
      if (!placeholder) {
        container.innerHTML = `<div class="text-center text-white-50 p-4" id="live-placeholder-${containerId}">
          <i class="bi bi-arrow-repeat fs-2 spin"></i>
          <div class="small mt-1">Reconnecting to camera...</div>
        </div>`;
      }
      return;
    }

    let img = container.querySelector('img');
    if (!img) {
      container.innerHTML = '';
      img = document.createElement('img');
      img.alt = isPlayback ? 'Playback feed' : 'Live feed';
      const overlay = document.createElement('div');
      overlay.className = 'overlay text-white';
      overlay.id = `overlay-${containerId}`;
      container.appendChild(img);
      container.appendChild(overlay);
    }
    img.src = `data:image/jpeg;base64,${data.frame}`;
    const ol = document.getElementById(`overlay-${containerId}`);
    if (ol) {
      ol.innerHTML = data.faces.map(f =>
        f.is_tagged
          ? `<span class="face-tag tagged">★ ${esc(f.name)} (${(f.confidence*100).toFixed(0)}%)</span>`
          : `<span class="face-tag">${esc(f.name)} (${(f.confidence*100).toFixed(0)}%)</span>`
      ).join(' ');
    }
    // Keep the tagged-person banner in sync while the stream runs
    if (data.tagged) {
      const names = data.tagged.map(t => t.person_name).sort().join('|');
      const prev = container.dataset.taggedNames || '';
      if (names !== prev) {
        container.dataset.taggedNames = names;
        refreshTags().then(() => renderTaggedBanner(containerId));
      }
    }
  };

  ws.onerror = () => {};  // onclose handles reconnection

  ws.onclose = () => {
    delete wsConnections[cameraId];
    // Auto-reconnect after 2 seconds if the container still exists (camera page is still open)
    const container = document.getElementById(`live-${containerId}`);
    if (isPlayback) {
      // Reconnect only while the playback modal is still showing this stream
      if (container && container.dataset.cameraId === cameraId &&
          document.getElementById('modal-playback').classList.contains('show')) {
        setTimeout(() => connectLiveStream(cameraId), 2000);
      }
      return;
    }
    if (container && document.getElementById('section-cameras') && !document.getElementById('section-cameras').classList.contains('d-none')) {
      setTimeout(() => connectLiveStream(cameraId), 2000);
    }
  };
}

// ── Playback ──────────────────────────────────────────────────────────────────
// Plays a recorded video file / stream URL through the same annotation
// pipeline as live cameras, so tags stay on screen during playback too.

async function startPlayback() {
  const source = document.getElementById('playback-source').value.trim();
  if (!source) { showToast('Enter a video file path or URL', 'warning'); return; }
  try {
    await refreshTags();
    // Register the playback stream (reuses an existing one with the same id)
    const res = await apiFetch('/cameras', {
      method: 'POST',
      body: JSON.stringify({ name: 'Playback', source, fps: 15 }),
    });
    await apiFetch(`/cameras/${res.id}/start`, { method: 'POST' });
    const container = document.getElementById(`live-${PLAYBACK_ID}`);
    if (container) container.dataset.cameraId = res.id;
    renderTaggedBanner(PLAYBACK_ID);
    connectLiveStream(res.id);
    showToast('Playback started – tags apply here too');
  } catch (e) { showToast(e.message, 'danger'); }
}

async function stopPlayback() {
  const container = document.getElementById(`live-${PLAYBACK_ID}`);
  const camId = container ? container.dataset.cameraId : null;
  if (camId && wsConnections[camId]) { wsConnections[camId].close(); delete wsConnections[camId]; }
  if (camId) {
    try { await apiFetch(`/cameras/${camId}`, { method: 'DELETE' }); } catch (e) { /* already gone */ }
    delete container.dataset.cameraId;
  }
  const el = document.getElementById(`live-${PLAYBACK_ID}`);
  if (el) {
    el.innerHTML = `<div class="text-center text-white-50 p-4" id="live-placeholder-${PLAYBACK_ID}">
      <i class="bi bi-camera-video-off fs-2"></i>
      <div class="small mt-1">Playback not started</div>
    </div>`;
  }
  loadCameras();
}

// ── Persons ───────────────────────────────────────────────────────────────────

async function loadPersons() {
  const persons = await apiFetch('/persons');
  if (!persons) return;
  personsCache = persons;
  const tbody = document.getElementById('persons-table-body');
  tbody.innerHTML = persons.map(p => `
    <tr>
      <td>${esc(p.name)}</td>
      <td>${esc(p.employee_id) || '–'}</td>
      <td>${esc(p.department) || '–'}</td>
      <td>${esc(p.email) || '–'}</td>
      <td><span class="badge ${p.is_active ? 'bg-success' : 'bg-secondary'}">${p.is_active ? 'Active' : 'Inactive'}</span></td>
      <td>
        <button class="btn btn-sm btn-danger" onclick="deletePerson('${esc(p.id)}')">
          <i class="bi bi-trash"></i>
        </button>
      </td>
    </tr>
  `).join('');
}

async function addPerson() {
  const name = document.getElementById('p-name').value.trim();
  if (!name) { showToast('Name is required', 'danger'); return; }
  try {
    const person = await apiFetch('/persons', {
      method: 'POST',
      body: JSON.stringify({
        name,
        employee_id: document.getElementById('p-empid').value || null,
        department: document.getElementById('p-dept').value || null,
        email: document.getElementById('p-email').value || null,
      }),
    });
    // Upload photo if provided
    const photoFile = document.getElementById('p-photo').files[0];
    if (photoFile && person) {
      const fd = new FormData();
      fd.append('file', photoFile);
      const res = await fetch(`${API}/persons/${person.id}/photo`, {
        method: 'POST',
        headers: { 'Authorization': `Bearer ${TOKEN}` },
        body: fd,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        showToast(err.detail || 'Photo upload failed', 'warning');
      }
    }
    bootstrap.Modal.getInstance(document.getElementById('modal-add-person')).hide();
    showToast('Person added');
    loadPersons();
  } catch (e) { showToast(e.message, 'danger'); }
}

async function deletePerson(id) {
  if (!confirm('Delete this person and all their data?')) return;
  try {
    await apiFetch(`/persons/${id}`, { method: 'DELETE' });
    showToast('Person deleted');
    loadPersons();
  } catch (e) { showToast(e.message, 'danger'); }
}

// ── Attendance ────────────────────────────────────────────────────────────────

async function loadAttendance() {
  const start = document.getElementById('filter-start').value;
  const end = document.getElementById('filter-end').value;
  let url = '/attendance?limit=500';
  if (start) url += `&start=${start}T00:00:00`;
  if (end) url += `&end=${end}T23:59:59`;

  const logs = await apiFetch(url);
  if (!logs) return;
  const tbody = document.getElementById('attendance-table-body');
  tbody.innerHTML = logs.map(log => `
    <tr>
      <td>${esc(log.person_name) || '?'}</td>
      <td><span class="badge badge-${esc(log.event)}">${esc(log.event)}</span></td>
      <td>${esc(fmtTs(log.timestamp))}</td>
      <td>${esc(log.camera_name) || '–'}</td>
      <td>${log.confidence != null ? (log.confidence * 100).toFixed(1) + '%' : '–'}</td>
      <td>${esc(log.notes) || ''}</td>
    </tr>
  `).join('');
}

// ── Alerts ────────────────────────────────────────────────────────────────────

async function loadAlerts() {
  const unacked = document.getElementById('alerts-unacked-only').checked;
  const alerts = await apiFetch(`/alerts?unacknowledged_only=${unacked}&limit=200`);
  if (!alerts) return;
  const tbody = document.getElementById('alerts-table-body');
  tbody.innerHTML = alerts.map(a => `
    <tr class="${a.is_acknowledged ? 'opacity-50' : ''}">
      <td><span class="badge bg-warning text-dark">${esc(a.alert_type)}</span></td>
      <td>${esc(a.message)}</td>
      <td>${esc(a.person_name) || '–'}</td>
      <td>${esc(a.camera_name || a.camera_id) || '–'}</td>
      <td>${esc(fmtTs(a.created_at))}</td>
      <td>
        ${!a.is_acknowledged ? `<button class="btn btn-sm btn-outline-light" onclick="ackAlert('${esc(a.id)}')">Ack</button>` : '<span class="text-success small">Acked</span>'}
      </td>
    </tr>
  `).join('');
}

async function ackAlert(id) {
  try {
    await apiFetch(`/alerts/${id}/acknowledge`, { method: 'POST' });
    showToast('Alert acknowledged');
    loadAlerts();
    loadDashboard();
  } catch (e) { showToast(e.message, 'danger'); }
}

async function ackAllAlerts() {
  try {
    const res = await apiFetch('/alerts/acknowledge-all', { method: 'POST' });
    showToast(`Acknowledged ${res ? res.acknowledged : 0} alerts`);
    loadAlerts();
    loadDashboard();
  } catch (e) { showToast(e.message, 'danger'); }
}

// ── Geo-Zones ─────────────────────────────────────────────────────────────────

async function loadGeoZones() {
  const zones = await apiFetch('/geo-zones');
  if (!zones) return;
  const tbody = document.getElementById('geo-zones-table-body');
  tbody.innerHTML = zones.map(z => `
    <tr>
      <td>${esc(z.name)}</td>
      <td>${esc(z.latitude.toFixed(5))}, ${esc(z.longitude.toFixed(5))}</td>
      <td>${esc(z.radius_meters)} m</td>
      <td><span class="badge ${z.is_active ? 'bg-success' : 'bg-secondary'}">${z.is_active ? 'Active' : 'Inactive'}</span></td>
      <td>${esc(z.description) || '–'}</td>
      <td>
        <button class="btn btn-sm btn-danger" onclick="deleteGeoZone('${esc(z.id)}')">
          <i class="bi bi-trash"></i>
        </button>
      </td>
    </tr>
  `).join('');
}

async function addGeoZone() {
  const payload = {
    name: document.getElementById('gz-name').value.trim(),
    latitude: parseFloat(document.getElementById('gz-lat').value),
    longitude: parseFloat(document.getElementById('gz-lon').value),
    radius_meters: parseFloat(document.getElementById('gz-radius').value) || 100,
    description: document.getElementById('gz-desc').value || null,
  };
  if (!payload.name || isNaN(payload.latitude) || isNaN(payload.longitude)) {
    showToast('Name, latitude and longitude are required', 'warning');
    return;
  }
  try {
    await apiFetch('/geo-zones', { method: 'POST', body: JSON.stringify(payload) });
    bootstrap.Modal.getInstance(document.getElementById('modal-add-geozone')).hide();
    showToast('Geo-zone added');
    loadGeoZones();
  } catch (e) { showToast(e.message, 'danger'); }
}

async function deleteGeoZone(id) {
  if (!confirm('Delete this geo-zone?')) return;
  try {
    await apiFetch(`/geo-zones/${id}`, { method: 'DELETE' });
    showToast('Geo-zone deleted');
    loadGeoZones();
  } catch (e) { showToast(e.message, 'danger'); }
}

async function checkGeoLocation() {
  const lat = parseFloat(document.getElementById('gz-check-lat').value);
  const lon = parseFloat(document.getElementById('gz-check-lon').value);
  const out = document.getElementById('gz-check-result');
  if (isNaN(lat) || isNaN(lon)) { showToast('Enter valid coordinates', 'warning'); return; }
  try {
    const res = await apiFetch('/geo-zones/check', {
      method: 'POST',
      body: JSON.stringify({ latitude: lat, longitude: lon }),
    });
    if (!res) return;
    out.className = `alert mt-2 ${res.is_inside ? 'alert-success' : 'alert-danger'}`;
    out.textContent = res.is_inside
      ? `Inside geo-zone (distance: ${res.distance_meters} m)`
      : `Outside all geo-zones (nearest: ${res.distance_meters} m)`;
    out.classList.remove('d-none');
  } catch (e) { showToast(e.message, 'danger'); }
}

// ── Reports ───────────────────────────────────────────────────────────────────

async function downloadReport(format) {
  // Validate format to prevent URL injection
  const safeFormat = ['csv', 'excel', 'pdf'].includes(format) ? format : 'pdf';
  const extensions = { csv: 'csv', excel: 'xlsx', pdf: 'pdf' };
  const start = document.getElementById('report-start').value;
  const end = document.getElementById('report-end').value;
  if (!start || !end) { showToast('Please select a date range', 'warning'); return; }
  // Build URL from validated/typed inputs only (date inputs produce YYYY-MM-DD)
  const url = `${API}/reports/${encodeURIComponent(safeFormat)}?start=${encodeURIComponent(start)}&end=${encodeURIComponent(end)}`;
  // Fetch as blob to pass auth header
  try {
    const res = await fetch(url, { headers: { 'Authorization': `Bearer ${TOKEN}` } });
    if (!res.ok) throw new Error(await res.text());
    const blob = await res.blob();
    const blobUrl = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = blobUrl;
    link.download = `attendance_${start}_${end}.${extensions[safeFormat]}`;
    link.click();
    URL.revokeObjectURL(blobUrl);
  } catch (e) { showToast(e.message, 'danger'); }
}

// ── Init ──────────────────────────────────────────────────────────────────────

window.addEventListener('DOMContentLoaded', () => {
  // Set default dates for filters
  const today = new Date().toISOString().split('T')[0];
  const week = new Date(Date.now() - 7 * 86400000).toISOString().split('T')[0];
  ['filter-start', 'report-start'].forEach(id => {
    const el = document.getElementById(id); if (el) el.value = week;
  });
  ['filter-end', 'report-end'].forEach(id => {
    const el = document.getElementById(id); if (el) el.value = today;
  });

  // Playback modal: stop the stream when closed; show tags while open
  const playbackModal = document.getElementById('modal-playback');
  if (playbackModal) {
    playbackModal.addEventListener('hidden.bs.modal', () => stopPlayback());
    playbackModal.addEventListener('shown.bs.modal', () => {
      refreshTags().then(() => renderTaggedBanner(PLAYBACK_ID));
    });
  }

  if (TOKEN) {
    document.getElementById('login-overlay').classList.add('d-none');
    loadDashboard();
  }

  // Poll dashboard every 30 s
  setInterval(() => {
    const dash = document.getElementById('section-dashboard');
    if (!dash.classList.contains('d-none')) loadDashboard();
  }, 30000);
});
