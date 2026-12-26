"""100% offline zero-scroll HTML5/Canvas/JS cockpit UI for the Offline Drone Web GCS.

Safety & offline guarantees:
- Zero external scripts, stylesheets, fonts, CDNs, or tile URLs (no ``http://`` or
  ``https://`` strings anywhere in the rendered HTML).
- Launch controls start locked and follow the server's per-command gates.
"""

from __future__ import annotations

_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Offline Drone Ground Control Station</title>
  <style>
    :root {
      --bg: #080d13;
      --surface: #101822;
      --surface-2: #0b121a;
      --border: #223142;
      --border-hi: #354b63;
      --text: #eaf1f8;
      --muted: #8ea4bc;
      --accent: #38bdf8;
      --good: #22c55e;
      --warn: #f59e0b;
      --danger: #ef4444;
      --radius: 10px;
    }
    * { box-sizing: border-box; }
    html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; font-size: 13px; overflow-x: hidden; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }

    /* Sticky Top Action & Status Bar */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 30;
      background: rgba(11, 17, 25, 0.96);
      border-bottom: 1px solid var(--border);
      padding: 8px 14px 6px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .topbar-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .brand {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 7px;
      font-weight: 800;
      font-size: 15px;
      letter-spacing: 0.03em;
    }
    .brand-title { color: #f8fafc; margin-right: 4px; }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 3px 9px;
      border-radius: 999px;
      font-weight: 700;
      font-size: 11px;
      letter-spacing: 0.03em;
      background: #1a2636;
      border: 1px solid var(--border-hi);
      color: #dbe7f3;
      white-space: nowrap;
    }
    .pill.good { background: #0f3120; border-color: #22c55e; color: #86efac; }
    .pill.warn { background: #3a260b; border-color: #f59e0b; color: #fde68a; }
    .pill.danger { background: #461218; border-color: #ef4444; color: #fecaca; }
    .pill.info { background: #0c2c44; border-color: #38bdf8; color: #bae6fd; }
    .pill.pulse { animation: pulseAlert 1.1s infinite; }
    @keyframes pulseAlert {
      0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.7); }
      50% { box-shadow: 0 0 0 5px rgba(239, 68, 68, 0.0); }
    }

    .action-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }
    button {
      border: 1px solid transparent;
      border-radius: 7px;
      padding: 7px 12px;
      font-weight: 700;
      font-size: 12px;
      cursor: pointer;
      color: #fff;
      background: #27486a;
      transition: filter 0.12s ease, transform 0.06s ease;
      white-space: nowrap;
    }
    button:hover:not(:disabled) { filter: brightness(1.13); }
    button:active:not(:disabled) { transform: translateY(1px); }
    button:disabled { opacity: 0.36; cursor: not-allowed; }
    .btn-sm { padding: 5px 9px; font-size: 11px; border-radius: 6px; }
    .btn-xs { padding: 3px 7px; font-size: 10.5px; border-radius: 5px; font-weight: 700; }
    .btn-start { background: #15803d; border-color: #22c55e; }
    .btn-hold { background: #b45309; border-color: #f59e0b; }
    .btn-ret { background: #0369a1; border-color: #38bdf8; }
    .btn-rtl { background: #dc2626; border-color: #f87171; letter-spacing: 0.02em; }
    .btn-rtl:not(:disabled) { box-shadow: 0 0 0 1px rgba(248, 113, 113, 0.45), 0 0 12px rgba(220, 38, 38, 0.35); }
    .btn-land { background: #7f1d1d; border-color: #b91c1c; }
    .btn-sec { background: #263445; border-color: #3a4f66; color: #e2ecf6; }
    .btn-mode-active { background: #0c4a6e !important; border-color: #38bdf8 !important; color: #e0f2fe !important; }

    .status-ribbon {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      font-size: 11.5px;
      color: var(--muted);
      border-top: 1px solid #182330;
      padding-top: 4px;
    }

    /* Flight Instruments Strip */
    .shell {
      max-width: 1580px;
      margin: 0 auto;
      padding: 10px 14px 14px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .instruments {
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(0, 1.05fr) minmax(0, 0.95fr) minmax(0, 1.42fr) minmax(0, 1.05fr);
      gap: 8px;
    }
    @media (max-width: 1120px) { .instruments { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
    @media (max-width: 680px) { .instruments { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    .inst-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 8px 10px;
      display: flex;
      flex-direction: column;
      gap: 4px;
      min-width: 0;
    }
    .inst-card.timer-urgent {
      border-color: #ef4444;
      box-shadow: 0 0 0 1px rgba(239, 68, 68, 0.45);
    }
    .timer-controls {
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
      align-items: center;
      margin-top: 2px;
    }
    .inst-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
      font-size: 10.5px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--muted);
    }
    .inst-main {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 6px;
      min-width: 0;
    }
    .inst-val {
      font-size: 20px;
      font-weight: 800;
      line-height: 1.1;
      color: #f8fafc;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .inst-val.stale { color: #fca5a5; font-size: 16px; }
    .inst-sub {
      font-size: 11px;
      color: var(--muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .inst-badge {
      font-size: 11px;
      font-weight: 700;
      padding: 1px 6px;
      border-radius: 5px;
      background: #172331;
      color: #cbd5e1;
      white-space: nowrap;
    }
    .inst-badge.good { background: #0f3120; color: #86efac; }
    .inst-badge.warn { background: #3a260b; color: #fde68a; }
    .inst-badge.danger { background: #461218; color: #fca5a5; }
    .meter-track {
      position: relative;
      height: 5px;
      background: #0a1017;
      border: 1px solid #1e2d3d;
      border-radius: 999px;
      overflow: hidden;
    }
    .meter-fill {
      height: 100%;
      width: 0%;
      background: var(--accent);
      border-radius: 999px;
      transition: width 0.2s ease, background-color 0.2s ease;
    }
    .meter-tick {
      position: absolute;
      top: -1px;
      bottom: -1px;
      width: 2px;
      background: #fbbf24;
      display: none;
    }

    /* Main 2-Column Cockpit */
    .cockpit {
      display: grid;
      grid-template-columns: minmax(0, 1.02fr) minmax(0, 1.18fr);
      gap: 10px;
      align-items: start;
    }
    @media (max-width: 1024px) { .cockpit { grid-template-columns: minmax(0, 1fr); } }
    .col { display: flex; flex-direction: column; gap: 10px; min-width: 0; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      min-width: 0;
    }
    .card-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
    }
    h3 {
      margin: 0;
      font-size: 12px;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--accent);
      display: flex;
      align-items: center;
      gap: 7px;
    }

    /* Camera Feed */
    .cam-wrap {
      position: relative;
      background: #05080b;
      border: 1px solid var(--border);
      border-radius: 8px;
      min-height: 240px;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }
    .cam-wrap.expanded {
      position: fixed;
      inset: 14px;
      z-index: 60;
      background: #04070b;
      border: 2px solid var(--accent);
      box-shadow: 0 0 0 100vmax rgba(0, 0, 0, 0.78);
    }
    #camImg {
      width: 100%;
      height: auto;
      max-height: 365px;
      object-fit: contain;
      display: block;
    }
    .cam-wrap.expanded #camImg {
      max-height: calc(100vh - 48px);
    }
    .cam-close-btn {
      display: none;
      position: absolute;
      top: 10px;
      right: 10px;
      z-index: 61;
    }
    .cam-wrap.expanded .cam-close-btn { display: inline-flex; }

    .banner {
      padding: 8px 10px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      font-size: 12px;
      line-height: 1.35;
      word-break: break-word;
    }
    .banner.found {
      background: #0d331d;
      border-color: #22c55e;
      color: #dcfce7;
      font-weight: 700;
    }
    .banner.alert {
      background: #3d1217;
      border-color: #ef4444;
      color: #fecaca;
      font-weight: 700;
    }
    .qr-code-chip {
      display: inline-block;
      padding: 2px 8px;
      margin-right: 6px;
      border-radius: 5px;
      background: #16a34a;
      color: #fff;
      font-size: 14px;
      font-weight: 900;
      letter-spacing: 0.08em;
    }

    /* RC Stick Gauges & Pre-Arm Matrix */
    .rc-bars {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
    }
    @media (max-width: 560px) { .rc-bars { grid-template-columns: 1fr; } }
    .rc-bar-box {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 6px 8px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .rc-bar-head {
      display: flex;
      justify-content: space-between;
      font-size: 11px;
      color: var(--muted);
    }
    .rc-track {
      position: relative;
      height: 8px;
      background: #060a0f;
      border: 1px solid #1f2e3f;
      border-radius: 999px;
      overflow: hidden;
    }
    .rc-fill {
      height: 100%;
      width: 0%;
      background: #38bdf8;
      border-radius: 999px;
      transition: width 0.12s linear;
    }
    .rc-fs-mark {
      position: absolute;
      left: 6.25%; /* (975-900)/(2100-900) */
      top: 0;
      bottom: 0;
      width: 2px;
      background: #ef4444;
    }
    .pill-grid {
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
    }

    /* Right Column Main Tabs */
    .main-tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 8px;
    }
    .main-tab-btn {
      background: #15202e;
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 7px 12px;
      border-radius: 7px;
      font-size: 12px;
      font-weight: 700;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .main-tab-btn.active {
      background: #0c3554;
      color: #f0f9ff;
      border-color: #38bdf8;
    }
    .main-panel { display: none; flex-direction: column; gap: 8px; min-width: 0; }
    .main-panel.active { display: flex; }

    /* Map & Geofence */
    .map-toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }
    .map-tools-group {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 5px;
    }
    canvas#mapCanvas {
      width: 100%;
      height: auto;
      aspect-ratio: 660 / 390;
      max-height: 410px;
      background: #070b10;
      border: 1px solid var(--border);
      border-radius: 8px;
      cursor: crosshair;
      display: block;
    }
    .sub-tabs { display: flex; gap: 5px; flex-wrap: wrap; }
    .tab-btn {
      background: #16212f;
      color: var(--muted);
      padding: 5px 10px;
      border-radius: 6px;
      border: 1px solid var(--border);
      font-size: 11.5px;
      font-weight: 600;
    }
    .tab-btn.active { background: #0284c7; color: #fff; border-color: #38bdf8; }
    .form-panel {
      display: none;
      flex-direction: column;
      gap: 8px;
      background: var(--surface-2);
      padding: 9px;
      border-radius: 8px;
      border: 1px solid var(--border);
      min-width: 0;
    }
    .form-panel.active { display: flex; }
    .form-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
      gap: 8px;
    }
    .form-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: flex-end; min-width: 0; }
    label {
      font-size: 11px;
      color: var(--muted);
      display: flex;
      flex-direction: column;
      gap: 3px;
      min-width: 0;
    }
    label.inline-check {
      flex-direction: row;
      align-items: center;
      gap: 5px;
      font-size: 11.5px;
      color: var(--text);
      padding: 4px 7px;
      background: #16212f;
      border: 1px solid var(--border);
      border-radius: 6px;
      cursor: pointer;
    }
    input, select {
      background: #070c12;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 5px;
      padding: 6px 8px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12.5px;
      width: 100%;
      min-width: 0;
    }
    input[type="checkbox"] { width: auto; margin: 0; accent-color: #38bdf8; }
    .status-msg { font-size: 11.5px; color: var(--muted); min-height: 16px; line-height: 1.35; }
    .hint { font-size: 11.5px; color: #fbbf24; line-height: 1.35; }

    /* Diagnostics & Logs */
    .diag-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 8px;
    }
    .diag-box {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 8px 9px;
      display: flex;
      flex-direction: column;
      gap: 3px;
      font-size: 11.5px;
    }
    .diag-title { font-size: 10.5px; font-weight: 800; color: var(--accent); text-transform: uppercase; letter-spacing: 0.05em; }
    .log-box {
      background: #060a0f;
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 8px 10px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11.5px;
      height: 330px;
      overflow-y: auto;
      line-height: 1.5;
    }
    .log-px { color: #fcd34d; }
    .log-tr { color: #93c5fd; }
    .btn-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
    .launch-panel { display: grid; gap: 7px; background: var(--surface-2); border: 1px solid var(--border); border-radius: 7px; padding: 9px; }
    .launch-panel input { width: 145px; margin-left: auto; }
    .launch-panel .hint { color: var(--muted); }
    .launch-buttons { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
    .launch-buttons button { padding: 9px 4px; }
    @media (max-width: 480px) { .launch-buttons { grid-template-columns: 1fr 1fr; } }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-row">
      <div class="brand">
        <span class="brand-title">OFFLINE DRONE GCS</span>
        <span id="stateBadge" class="pill">CONNECTING</span>
        <span id="armBadge" class="pill">UNKNOWN</span>
        <span id="modeBadge" class="pill">--</span>
        <span id="piHealthBadge" class="pill">PI: --</span>
        <span id="topTimerPill" class="pill mono" title="SAE ADDC 5-Minute Mission Clock">ADDC 05:00</span>
      </div>
      <div class="action-bar">
        <button id="btnStart" class="btn-start" onclick="sendCmd('start_mission')">Start Mission</button>
        <button id="btnHold" class="btn-hold" onclick="sendCmd('hold')">Hold Position</button>
        <button id="btnResume" class="btn-start" onclick="sendCmd('resume')">Resume Search</button>
        <button id="btnReturnGuided" class="btn-ret" onclick="sendCmd('return_guided')">Return to Start &amp; Land</button>
        <button id="btnRtl" class="btn-rtl" onclick="confirmRtl()">RTL (Pixhawk)</button>
        <button id="btnLandNow" class="btn-land" onclick="confirmLand()" disabled>Land Here</button>
      </div>
    </div>
    <div class="status-ribbon">
      <span id="stateReason" class="mono">Status: Connecting to Raspberry Pi...</span>
      <span id="cmdStatus" class="mono">Waiting for Pixhawk status</span>
    </div>
  </header>

  <div class="shell">
    <!-- Dedicated Flight Instruments Strip -->
    <section class="instruments" aria-label="Flight Instruments">
      <div class="inst-card">
        <div class="inst-head">
          <span>Altitude (Rel)</span>
          <span id="instVz" class="inst-badge mono">Vz --</span>
        </div>
        <div class="inst-main">
          <span id="instAltVal" class="inst-val mono">-- m</span>
          <span id="instAltTarget" class="inst-badge mono">TGT --</span>
        </div>
        <div class="meter-track">
          <div id="instAltBar" class="meter-fill"></div>
          <div id="instAltTick" class="meter-tick"></div>
        </div>
        <div id="instAltSub" class="inst-sub mono">Limits: -- to -- m</div>
      </div>

      <div class="inst-card">
        <div class="inst-head">
          <span>Distance &amp; Fence</span>
          <span id="instFenceBadge" class="inst-badge mono">Fence --</span>
        </div>
        <div class="inst-main">
          <span id="instDistHome" class="inst-val mono">-- m</span>
          <span id="instBoxDist" class="inst-badge mono">Box --</span>
        </div>
        <div id="instDistSub" class="inst-sub mono">Peak 0.0m · Path 0.0m</div>
      </div>

      <div class="inst-card">
        <div class="inst-head">
          <span>Speed &amp; Heading</span>
          <span id="instHdg" class="inst-badge mono">HDG --°</span>
        </div>
        <div class="inst-main">
          <span id="instSpeedVal" class="inst-val mono">-- m/s</span>
          <span id="instCovBadge" class="inst-badge info mono">COV --%</span>
        </div>
        <div id="instCovSub" class="inst-sub mono">Waypoints: -- / --</div>
      </div>

      <div id="instTimerCard" class="inst-card">
        <div class="inst-head">
          <span title="The Pi starts this countdown when Start Mission is accepted. At zero, return to Start and land.">ADDC 5:00 Timer</span>
          <span id="instTimerRem" class="inst-badge mono">READY 5:00</span>
        </div>
        <div class="inst-main">
          <span id="instTimerVal" class="inst-val mono">05:00</span>
          <span id="instTimerMax" class="inst-badge mono">+00:00 / 05:00</span>
        </div>
        <div class="meter-track">
          <div id="instTimerBar" class="meter-fill"></div>
        </div>
        <div class="timer-controls">
          <button id="btnTimerStart" class="btn-start btn-xs" onclick="toggleAddcMissionTimer()" title="Local practice only. Use Start Mission to start the Pi timer.">Practice</button>
          <button id="btnTimerPrep" class="btn-sec btn-xs" onclick="startAddcPrepTimer()">2:00 Prep</button>
          <button id="btnTimerReset" class="btn-sec btn-xs" onclick="resetAddcTimer()">Reset</button>
          <button id="btnTimerSound" class="btn-sec btn-xs" onclick="toggleTimerSound()" title="Toggle offline audio cues">Beep ON</button>
        </div>
      </div>

      <div class="inst-card">
        <div class="inst-head">
          <span>Power &amp; Link</span>
          <span id="instRtt" class="inst-badge mono">WIFI --</span>
        </div>
        <div class="inst-main">
          <span id="instBattVal" class="inst-val mono">-- V</span>
          <span id="instBattCell" class="inst-badge mono">-- V/c</span>
        </div>
        <div id="instLinkSub" class="inst-sub mono">GPS -- · Sats --</div>
      </div>
    </section>

    <!-- 2-Column Zero-Scroll Cockpit -->
    <main class="cockpit">
      <!-- LEFT COLUMN: Live Camera + QR + RC Arm / Pre-Arm Cockpit -->
      <div class="col">
        <section class="card">
          <div class="card-head">
            <h3>
              <span>Downward Camera &amp; Detections</span>
              <span id="lockPill" class="pill good" style="display:none;">COORD LOCKED</span>
            </h3>
            <div class="btn-row">
              <button class="btn-sec btn-sm" onclick="toggleCamFullscreen()">Fullscreen</button>
              <button class="btn-sec btn-sm" onclick="refreshStream()">Reload Stream</button>
            </div>
          </div>
          <div id="camWrap" class="cam-wrap">
            <button class="btn-rtl btn-sm cam-close-btn" onclick="toggleCamFullscreen()">Close Fullscreen (Esc)</button>
            <img id="camImg" src="/stream.mjpg" alt="Waiting for downward camera stream...">
          </div>
          <div id="visionLine" class="status-msg mono">FPS: cam -- / stream -- / yolo -- | Box hits: 0 | Offset: none</div>
          <div id="scanDiagnostics" class="status-msg mono"></div>
          <div id="qrBanner" class="banner mono">QR MODE: BURST CAPTURE ONLY | QR STATUS: WAITING FOR BOX</div>
        </section>

        <section class="card">
          <div class="card-head">
            <h3>
              <span>Flight controls &amp; preflight</span>
              <span id="readyStatePill" class="pill warn">CHECKING</span>
            </h3>
            <div class="btn-row">
              <button id="btnModeStab" class="btn-sec btn-sm" onclick="sendCmd('mode_stabilize')">STABILIZE</button>
              <button id="btnModeAltHold" class="btn-sec btn-sm" onclick="sendCmd('mode_alt_hold')">ALT_HOLD</button>
              <button id="btnModeLoiter" class="btn-sec btn-sm" onclick="sendCmd('mode_loiter')">LOITER</button>
            </div>
          </div>

          <div class="launch-panel" role="group" aria-label="Ground launch">
            <div class="btn-row">
              <h3>Ground launch</h3>
              <span id="groundState" class="pill">UNKNOWN</span>
              <input id="launchCode" type="password" placeholder="Ground launch code" aria-label="Pi session code"
                     autocomplete="off" spellcheck="false" maxlength="12" oninput="renderLaunch()" disabled>
            </div>
            <div class="launch-buttons">
              <button id="btnModeGuided" class="btn-ret" onclick="confirmLaunch('mode_guided')" disabled>Set GUIDED</button>
              <button id="btnArm" class="btn-hold" onclick="confirmLaunch('arm')" disabled>Arm</button>
              <button id="btnTakeoff5m" class="btn-start" onclick="confirmLaunch('takeoff_5m')" disabled>Take off 5 m</button>
              <button id="btnDisarm" class="btn-land" onclick="confirmLaunch('disarm')" disabled>Disarm</button>
            </div>
            <div id="launchHint" class="hint">Waiting for flight status.</div>
          <div id="launchChecks" class="hint mono" style="white-space:pre-line"></div>
            <div id="launchResult" class="hint mono" role="status" hidden></div>
          </div>

          <div class="rc-bars">
            <div class="rc-bar-box">
              <div class="rc-bar-head mono">
                <span>RC CH3 Throttle (FS &lt; 975us)</span>
                <span id="rcCh3Val">-- us</span>
              </div>
              <div class="rc-track">
                <div class="rc-fs-mark" title="975us Failsafe Threshold"></div>
                <div id="rcCh3Fill" class="rc-fill"></div>
              </div>
            </div>
            <div class="rc-bar-box">
              <div class="rc-bar-head mono">
                <span>RC CH5 Flight Mode Switch</span>
                <span id="rcCh5Val">-- us</span>
              </div>
              <div class="rc-track">
                <div id="rcCh5Fill" class="rc-fill"></div>
              </div>
            </div>
          </div>

          <div id="armStatusBanner" class="banner mono">Keep the RC transmitter in hand and stay clear of the propellers.</div>
          <div id="readinessPanel" class="pill-grid"></div>
          <div id="readinessHint" class="hint">Remove propellers for bench checks.</div>
        </section>
      </div>

      <!-- RIGHT COLUMN: Tabbed Cockpit (Default: Live Map & Geofence above the fold) -->
      <div class="col">
        <section class="card">
          <div class="main-tabs">
            <button id="mainTabMap" class="main-tab-btn active" onclick="selectMainTab('map')">Live Map &amp; Geofence</button>
            <button id="mainTabPreflight" class="main-tab-btn" onclick="selectMainTab('preflight')">
              <span>Pre-Flight GO / NO-GO</span>
              <span id="preflightTabPill" class="pill warn" style="padding:1px 6px;font-size:10px;">NO-GO</span>
            </button>
            <button id="mainTabSetup" class="main-tab-btn" onclick="selectMainTab('setup')">
              <span>Flight Limits &amp; QR Setup</span>
              <span id="setupPendingPill" class="pill good" style="padding:1px 6px;font-size:10px;">OK</span>
            </button>
            <button id="mainTabLogs" class="main-tab-btn" onclick="selectMainTab('logs')">
              <span>Events &amp; Diagnostics</span>
              <span id="logCountPill" class="pill" style="padding:1px 6px;font-size:10px;">0</span>
            </button>
          </div>

          <!-- TAB 1: LIVE MAP & GEOFENCE (DEFAULT VISIBLE ABOVE THE FOLD) -->
          <div id="mainPanelMap" class="main-panel active">
            <div class="map-toolbar">
              <div class="map-tools-group">
                <button class="btn-sec btn-sm" onclick="stepMapZoom(-1)" title="Zoom In">+</button>
                <button class="btn-sec btn-sm" onclick="stepMapZoom(1)" title="Zoom Out">-</button>
                <select id="mapZoom" onchange="drawMap()" style="width:auto;padding:4px 6px;font-size:11.5px;">
                  <option value="35">35m</option>
                  <option value="60" selected>60m</option>
                  <option value="100">100m</option>
                  <option value="180">180m</option>
                  <option value="400">400m</option>
                  <option value="1000">1000m (1km)</option>
                  <option value="3000">3000m (3km)</option>
                </select>
                <button id="btnMapCenter" class="btn-sec btn-sm" onclick="cycleMapCenter()">Center: Auto</button>
                <label class="inline-check"><input id="chkRings" type="checkbox" checked onchange="drawMap()"> Rings</label>
              </div>
              <div class="map-tools-group">
                <span id="fenceLockBadge" class="pill">EDITABLE</span>
                <button id="btnQuickGpsFence" class="btn-start btn-sm" onclick="quickFenceAtGps()">Quick 40m Fence at Drone GPS</button>
              </div>
            </div>

            <canvas id="mapCanvas" width="660" height="390"></canvas>
            <div id="planInfo" class="status-msg mono">Plan: not configured | GPS: waiting for satellite fix...</div>
            <div id="asgsLegend" class="status-msg mono" style="display:none;font-size:10.5px;padding-top:2px;">
              ASGS Grid: <span style="color:#94a3b8;">■ Grey=Unscanned</span> ·
              <span style="color:#60a5fa;">■ Blue=Scanning</span> ·
              <span style="color:#4ade80;">■ Green=Clear</span> ·
              <span style="color:#facc15;">■ Yellow=Re-observe</span> ·
              <span style="color:#fb923c;">■ Orange=Possible Box</span> ·
              <span style="color:#f87171;">■ Red=Confirmed Box</span> ·
              <span style="color:#c084fc;">■ Purple=QR Verified</span>
            </div>

            <div class="sub-tabs">
              <button id="tabGridCells" class="tab-btn active" onclick="selectTab('grid_cells')">1. Grid Cells (5m / 10m)</button>
              <button id="tabCircle" class="tab-btn" onclick="selectTab('circle')">2. Circle (Lat/Lon + Radius/Dia)</button>
              <button id="tabPoly" class="tab-btn" onclick="selectTab('poly')">3. Polygon (4+ Lat/Lon Edges)</button>
              <button id="tabGrid" class="tab-btn" onclick="selectTab('grid')">4. Clickable Map Grid</button>
            </div>

            <div id="panelGridCells" class="form-panel active">
              <div class="form-grid">
                <label>Grid Cell Size
                  <select id="gridCellSize" onchange="changeGridCellSize(this.value)">
                    <option value="5" selected>5 m x 5 m Cells (Default)</option>
                    <option value="10">10 m x 10 m Cells</option>
                  </select>
                </label>
                <div class="btn-row" style="align-self:end;">
                  <button class="btn-sec btn-sm" onclick="clearGridCells()">Clear Grid</button>
                  <button id="btnSaveGridCells" class="btn-ret btn-sm" onclick="submitGridCells()">Save Grid Geofence</button>
                </div>
              </div>
              <div id="gridCellsInfo" class="status-msg mono">Tap or drag on the map above to paint one hole-free connected region (works with or without tiles).</div>
            </div>

            <div id="panelCircle" class="form-panel">
              <div class="form-grid">
                <label>Center Lat <input id="cLat" type="number" step="any" placeholder="17.2830574"></label>
                <label>Center Lon <input id="cLon" type="number" step="any" placeholder="78.5529811"></label>
                <label>Size Type
                  <select id="cSizeMode">
                    <option value="radius" selected>Radius (m)</option>
                    <option value="diameter">Diameter (m)</option>
                  </select>
                </label>
                <label>Metres <input id="cSizeVal" type="number" step="0.5" value="25"></label>
              </div>
              <div class="btn-row">
                <button class="btn-sec btn-sm" onclick="fillCurrentGpsCircle()">Use Drone Current GPS</button>
                <button id="btnSaveCircle" class="btn-ret btn-sm" onclick="submitCircle()">Save Circle Geofence</button>
              </div>
            </div>

            <div id="panelPoly" class="form-panel">
              <div id="polyRows"></div>
              <div class="btn-row">
                <button class="btn-sec btn-sm" onclick="addPolyRow()">+ Add Edge</button>
                <button class="btn-sec btn-sm" onclick="fillDefaultSquarePoly()">Make 30m Box Around GPS</button>
                <button id="btnSavePoly" class="btn-ret btn-sm" onclick="submitPolygon()">Save Polygon Geofence</button>
              </div>
            </div>

            <div id="panelGrid" class="form-panel">
              <div class="form-grid">
                <label>Grid Draw Mode
                  <select id="gridShapeMode" onchange="drawMap()">
                    <option value="grid_polygon" selected>Click 3+ Polygon Corners on Map</option>
                    <option value="grid_circle">Click Center Point + Radius/Dia</option>
                  </select>
                </label>
                <label>Circle Size Type
                  <select id="gridSizeMode">
                    <option value="radius" selected>Radius (m)</option>
                    <option value="diameter">Diameter (m)</option>
                  </select>
                </label>
                <label>Metres <input id="gridSizeVal" type="number" step="0.5" value="25" oninput="drawMap()"></label>
              </div>
              <div class="btn-row">
                <button class="btn-sec btn-sm" onclick="undoGridPoint()">Undo Point</button>
                <button class="btn-sec btn-sm" onclick="clearGridDraft()">Clear Draft</button>
                <button id="btnSaveGrid" class="btn-ret btn-sm" onclick="submitGridGeofence()">Save Clicked Geofence</button>
              </div>
              <div id="gridDraftInfo" class="status-msg mono">Click anywhere on the grid above to place points (0,0 = drone GPS/EKF origin).</div>
            </div>
            <div id="fenceStatus" class="status-msg mono"></div>
          </div>

          <!-- TAB 2: PRE-FLIGHT GO / NO-GO -->
          <div id="mainPanelPreflight" class="main-panel">
            <div id="preflightOverallBanner" class="banner alert mono">NO-GO: Waiting for pre-flight checks...</div>
            <div style="overflow-x:auto;">
              <table style="width:100%;border-collapse:collapse;font-size:12px;">
                <thead>
                  <tr style="border-bottom:1px solid var(--border);color:var(--muted);text-align:left;">
                    <th style="padding:6px 8px;">Check</th>
                    <th style="padding:6px 8px;width:90px;">Status</th>
                    <th style="padding:6px 8px;">Measured / Detail</th>
                  </tr>
                </thead>
                <tbody id="preflightTableBody"></tbody>
              </table>
            </div>
          </div>

          <!-- TAB 3: FLIGHT LIMITS & QR SETUP -->
          <div id="mainPanelSetup" class="main-panel">
            <div class="card-head">
              <h3><span>Flight Limits &amp; QR Rule</span><span id="cfgLockBadge" class="pill">EDITABLE</span></h3>
              <button class="btn-sec btn-sm" onclick="fillFiveMinTest()">5-Min Test (300s)</button>
            </div>
            <div id="setupPendingBanner" class="banner" style="display:none;"></div>
            <div class="form-panel active">
              <div class="form-grid">
                <label>Max Side Speed (m/s) <input id="cfgMaxH" type="number" step="0.1" placeholder="3.0"></label>
                <label>Search Speed (m/s) <input id="cfgSearchSpd" type="number" step="0.1" placeholder="2.0"></label>
                <label>Max Climb/Drop (m/s) <input id="cfgMaxV" type="number" step="0.1" placeholder="1.5"></label>
                <label>Fence Safety Margin (m) <input id="cfgMargin" type="number" step="0.5" placeholder="2.0"></label>
                <label>Min Alt (m) <input id="cfgMinAlt" type="number" step="0.5" placeholder="1.5"></label>
                <label>Search Alt (m) <input id="cfgSearchAlt" type="number" step="0.5" placeholder="5.5"></label>
                <label>Max Alt (m) <input id="cfgMaxAlt" type="number" step="0.5" placeholder="20.0"></label>
                <label>QR minimum height (m) <input id="cfgQrAlt" type="number" step="0.5" placeholder="2.0"></label>
                <label title="An optional shorter search limit. The Pi still enforces the mission deadline during approach and QR scanning.">Search limit (s) <input id="cfgMaxTime" type="number" step="10" placeholder="300"></label>
                <label>Mount from nadir (90 = horizontal) <input id="cfgCamPitch" type="number" step="1" max="90" placeholder="90"></label>
                <label style="grid-column: span 2;">Search Algorithm
                  <select id="cfgSearchAlgo">
                    <option value="lawnmower">Lawn Mower Grid Search</option>
                    <option value="zigzag" selected>Zigzag Search</option>
                    <option value="asgs">Adaptive Stabilized Grid Search (ASGS)</option>
                  </select>
                </label>
              </div>
              <div class="form-grid" style="margin-top:4px;">
                <label style="grid-column: span 2;">QR Pattern (Regex) <input id="cfgQrRegex" type="text" placeholder="^(\\d{2})$"></label>
                <label>Capture Group <input id="cfgQrGroup" type="number" min="0" value="1"></label>
                <label>Case Match
                  <select id="cfgQrCase">
                    <option value="true" selected>Exact Case</option>
                    <option value="false">Ignore Case</option>
                  </select>
                </label>
              </div>
              <div class="btn-row">
                <button class="btn-sec btn-sm" onclick="fillTwoDigitQr()">Plain 2-Digit QR (e.g. 12)</button>
                <button class="btn-sec btn-sm" onclick="fillPrefixedQr()">Prefixed QR (COMP:12)</button>
              </div>
              <div class="form-row">
                <label style="flex:1;min-width:160px;">Sample QR Text to Test <input id="cfgQrSample" type="text" placeholder="e.g. 12 or COMP:12"></label>
                <button class="btn-sec" onclick="testQrRegex()">Test Sample QR</button>
                <button id="btnSaveFlightCfg" class="btn-ret" onclick="submitFlightConfig()">Save Flight Limits &amp; QR Rule</button>
              </div>
              <div id="cfgStatus" class="status-msg mono"></div>
            </div>
          </div>

          <!-- TAB 3: EVENTS & SYSTEM DIAGNOSTICS -->
          <div id="mainPanelLogs" class="main-panel">
            <div class="diag-grid">
              <div class="diag-box">
                <div class="diag-title">Raspberry Pi Health</div>
                <div id="diagPi" class="mono">CPU: -- | Temp: -- | Power: --</div>
              </div>
              <div class="diag-box">
                <div class="diag-title">Camera &amp; ISP</div>
                <div id="diagCam" class="mono">Profile: -- | Exp: -- | Sharp: --</div>
              </div>
              <div class="diag-box">
                <div class="diag-title">Detector &amp; Lock</div>
                <div id="diagDet" class="mono">Backend: -- | YOLO: -- | Lock: --</div>
              </div>
              <div class="diag-box">
                <div class="diag-title">Pixhawk &amp; EKF</div>
                <div id="diagPx" class="mono">HB Age: -- | EKF: -- | HDOP: --</div>
              </div>
              <div class="diag-box">
                <div class="diag-title">Pixhawk primary battery</div>
                <div id="diagBattery" class="mono">Waiting for voltage</div>
              </div>
            </div>
            <h3>Recent Mission Transitions &amp; Pixhawk Status</h3>
            <div id="logBox" class="log-box">Waiting for updates...</div>
          </div>
        </section>
      </div>
    </main>
  </div>

  <script>
    let latestState = null;
    let activeMainTab = 'map';
    let activeTab = 'grid_cells';
    let mapCenterMode = 'auto'; // 'auto' | 'drone' | 'field'
    let gridDraftPoints = [];
    let gridCellSizeM = 5;
    let selectedGridCells = new Map(); // key "r,c" -> [r, c]
    let gridCellsLoadedOnce = false;
    function gridOffset() {
      const b = latestState?.map?.boundary;
      return b?.grid_offset_ne ? b.grid_offset_ne : [0, 0];
    }
    let gridDragMode = null; // 'paint' | 'erase' | null
    let hoverNE = null;
    let cfgPopulatedOnce = false;
    const tileCache = new Map();

    async function postJson(url, bodyObj) {
      const res = await fetch(url, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(bodyObj),
      });
      const raw = await res.text();
      let data = {};
      try {
        data = raw ? JSON.parse(raw) : {};
      } catch (_) {
        data = { error: raw || ('Server returned HTTP ' + res.status) };
      }
      const text = data.message || data.error || ('Request failed (HTTP ' + res.status + ')');
      return { ok: Boolean(data.ok), text: String(text) };
    }

    function selectMainTab(name) {
      activeMainTab = name;
      ['map', 'preflight', 'setup', 'logs'].forEach(t => {
        const cap = t.charAt(0).toUpperCase() + t.slice(1);
        document.getElementById('mainTab' + cap).classList.toggle('active', t === name);
        document.getElementById('mainPanel' + cap).classList.toggle('active', t === name);
      });
      if (name === 'map') drawMap();
    }

    function selectTab(name) {
      activeTab = name;
      const tabMap = {
        grid_cells: ['tabGridCells', 'panelGridCells'],
        circle: ['tabCircle', 'panelCircle'],
        poly: ['tabPoly', 'panelPoly'],
        grid: ['tabGrid', 'panelGrid'],
      };
      Object.entries(tabMap).forEach(([k, ids]) => {
        document.getElementById(ids[0]).classList.toggle('active', k === name);
        document.getElementById(ids[1]).classList.toggle('active', k === name);
      });
      drawMap();
    }

    function toggleCamFullscreen() {
      document.getElementById('camWrap').classList.toggle('expanded');
    }
    document.addEventListener('keydown', evt => {
      if (evt.key === 'Escape') {
        document.getElementById('camWrap').classList.remove('expanded');
      }
    });

    function stepMapZoom(delta) {
      const sel = document.getElementById('mapZoom');
      const next = Math.max(0, Math.min(sel.options.length - 1, sel.selectedIndex + delta));
      sel.selectedIndex = next;
      drawMap();
    }

    function cycleMapCenter() {
      const order = ['auto', 'drone', 'field'];
      mapCenterMode = order[(order.indexOf(mapCenterMode) + 1) % order.length];
      const labels = { auto: 'Center: Auto', drone: 'Center: Drone', field: 'Center: Field' };
      document.getElementById('btnMapCenter').textContent = labels[mapCenterMode];
      drawMap();
    }

    function activeGpsReference() {
      const m = latestState && latestState.map;
      const p = latestState && latestState.telemetry && latestState.telemetry.position;
      const g = latestState && latestState.telemetry && latestState.telemetry.gps;
      if (m && m.origin && (m.origin.lat_deg !== 0 || m.origin.lon_deg !== 0)) {
        return { lat: m.origin.lat_deg, lon: m.origin.lon_deg, source: 'Geofence Origin' };
      }
      if (p && p.lat_deg != null && p.lon_deg != null && (p.lat_deg !== 0 || p.lon_deg !== 0)) {
        return { lat: p.lat_deg, lon: p.lon_deg, source: 'Drone GPS' };
      }
      if (g && g.lat_deg != null && g.lon_deg != null && (g.lat_deg !== 0 || g.lon_deg !== 0)) {
        return { lat: g.lat_deg, lon: g.lon_deg, source: 'Raw GPS' };
      }
      if (m && m.tiles_meta && m.tiles_meta.center_lat != null && m.tiles_meta.center_lon != null) {
        return { lat: m.tiles_meta.center_lat, lon: m.tiles_meta.center_lon, source: 'Cached Offline Map' };
      }
      const cLat = parseFloat(document.getElementById('cLat').value);
      const cLon = parseFloat(document.getElementById('cLon').value);
      if (Number.isFinite(cLat) && Number.isFinite(cLon)) {
        return { lat: cLat, lon: cLon, source: 'Entered Center' };
      }
      return null;
    }

    function activeViewCenterNE() {
      const m = latestState && latestState.map;
      if (!m || !m.drone_ne) return [0.0, 0.0];
      if ((activeTab === 'grid' || activeTab === 'grid_cells') && mapCenterMode === 'auto') return [0.0, 0.0];
      if (mapCenterMode === 'field') return [0.0, 0.0];
      const armed = Boolean(latestState && latestState.telemetry && latestState.telemetry.armed);
      if (mapCenterMode === 'drone' || (mapCenterMode === 'auto' && armed)) {
        return [m.drone_ne[0] || 0.0, m.drone_ne[1] || 0.0];
      }
      return [0.0, 0.0];
    }

    function latLonToWorldPx(lat, lon, zoom) {
      const clamped = Math.max(-85.05112878, Math.min(85.05112878, lat));
      const sinLat = Math.sin(clamped * Math.PI / 180.0);
      const scale = 256 * Math.pow(2, zoom);
      const x = ((lon + 180.0) / 360.0) * scale;
      const y = (0.5 - Math.log((1 + sinLat) / (1 - sinLat)) / (4 * Math.PI)) * scale;
      return [x, y];
    }

    function neToLatLon(northM, eastM, originLat, originLon) {
      const dLat = (northM / 111320.0);
      const cosLat = Math.max(0.1, Math.cos(originLat * Math.PI / 180.0));
      const dLon = eastM / (111320.0 * cosLat);
      return [originLat + dLat, originLon + dLon];
    }

    function getCachedTileImg(z, x, y) {
      const key = `${z}/${x}/${y}`;
      let entry = tileCache.get(key);
      if (!entry) {
        const img = new Image();
        entry = { img, status: 'loading', key };
        img.onload = () => { entry.status = 'ready'; drawMap(); };
        img.onerror = () => { entry.status = 'missing'; drawMap(); };
        img.src = `/tiles/${z}/${x}/${y}.png`;
        tileCache.set(key, entry);
      }
      return entry;
    }

    function initPolyRows(count = 4) {
      const box = document.getElementById('polyRows');
      box.innerHTML = '';
      for (let i = 0; i < count; i++) addPolyRow();
    }
    function addPolyRow(lat = '', lon = '') {
      const box = document.getElementById('polyRows');
      const idx = box.children.length + 1;
      const row = document.createElement('div');
      row.className = 'form-row';
      row.style.marginBottom = '4px';
      row.innerHTML = `<span class="mono" style="width:26px;color:#8ea4bc">#${idx}</span>
        <input class="p-lat" type="number" step="any" placeholder="Lat" value="${lat}" style="flex:1;min-width:110px;">
        <input class="p-lon" type="number" step="any" placeholder="Lon" value="${lon}" style="flex:1;min-width:110px;">
        <button class="btn-sec btn-sm" onclick="this.parentElement.remove()">x</button>`;
      box.appendChild(row);
    }
    initPolyRows(4);

    function refreshStream() {
      const img = document.getElementById('camImg');
      img.src = '/stream.mjpg?t=' + Date.now();
    }

    let commandNoticeUntil = 0;
    function showCommandStatus(d) {
      const msg = document.getElementById('cmdStatus');
      if (d.mission_state === 'EMERGENCY') {
        msg.textContent = d.telemetry.mode === 'RTL' ? 'Pixhawk RTL active. Pi guidance ended.' : 'Pi control stopped. Verify mode on RC.';
        msg.style.color = '#fca5a5';
      } else if (Date.now() >= commandNoticeUntil) {
        if (d.start_pending) {
          msg.textContent = 'Start received. Waiting for flight loop.';
          msg.style.color = '#fde68a';
        } else if (d.mission_state === 'AWAIT_START' || d.mission_state === 'SEARCHING') {
          msg.textContent = d.mission_state === 'AWAIT_START'
            ? (d.start_blocker || 'Ready. Press Start Mission to fly the grid.')
            : 'Search active. Hold pauses the search. RTL ends it.';
          msg.style.color = (d.start_result || '').startsWith('Start Mission accepted') ||
            (!d.start_result && !d.start_blocker) ? '#86efac' : '#fde68a';
        } else {
          msg.textContent = 'Keep the RC pilot ready. Hardware RTL stops Pi control.';
          msg.style.color = '#8ea4bc';
        }
      }
    }

    const launchButtons = {
      mode_guided: ['btnModeGuided', 'Switch the disarmed aircraft to GUIDED?'],
      arm: ['btnArm', 'Arm motors now? Propellers may spin. Confirm the area is clear and the RC pilot is ready.'],
      takeoff_5m: ['btnTakeoff5m', 'Take off to 5 m above home now? Confirm the airspace is clear and the RC pilot is ready.'],
      disarm: ['btnDisarm', 'Confirm the aircraft is stationary on the ground. Disarm the motors now?'],
    };
    let launchSending = false;
    let launchExpiry = null;
    let launchOnline = false;
    let launchError = '';
    function renderLaunch() {
      const d = latestState;
      const panel = launchOnline && d && d.launch;
      const tel = d && d.telemetry;
      const state = panel && tel ? tel.landed_state : null;
      const code = document.getElementById('launchCode');
      const hint = document.getElementById('launchHint');
      const checks = document.getElementById('launchChecks');
      const notes = [];
      if (panel) {
        const rd = d.readiness;
        const config = Object.entries(rd.arming_parameters || {}).map(([key, val]) => key + '=' + val);
        if (config.length) notes.push('Pixhawk · ' + config.join(' · '));
        if (rd.arming_checks_disabled) notes.push(rd.prearm_warning);
        if (panel.enabled && state === 1 && !tel.armed) {
          if (tel.mode !== 'GUIDED') notes.push('Step 1 · Set GUIDED and wait for mode confirmation.');
          const ch3 = tel.rc?.ch3_thr_us;
          if (ch3 != null && (ch3 < 975 || ch3 > 1150)) {
            notes.push('Arm blocked · CH3 is ' + ch3 + ' µs. Expected low throttle (975–1150 µs).');
          }
          if (!rd.arming_checks_disabled && rd.prearm_warning) notes.push(rd.prearm_warning);
          notes.push('Step 2 · Arm requires GUIDED. Takeoff and Disarm unlock after confirmed arming on the ground.');
        }
      }
      checks.textContent = notes.join('\\n');
      checks.hidden = !notes.length;
      checks.style.color = panel && d.readiness.arming_checks_disabled ? '#fca5a5' : '#fde68a';
      const result = document.getElementById('launchResult');
      const ground = document.getElementById('groundState');
      ground.textContent = panel && !panel.enabled ? 'OFF' :
        (['UNKNOWN', 'ON GROUND', 'IN AIR', 'TAKING OFF', 'LANDING'][state] || 'UNKNOWN');
      ground.className = 'pill ' + (state === 1 ? 'good' : (state === 2 ? 'info' : 'warn'));
      code.disabled = !panel || !panel.enabled;
      const hasCode = !code.disabled && code.value.length === 12;
      for (const [cmd, [id, prompt]] of Object.entries(launchButtons)) {
        const btn = document.getElementById(id);
        btn.disabled = !hasCode || launchSending || !d.allowed_commands[cmd];
        btn.title = panel ? (panel.blockers[cmd] || (hasCode ? prompt : 'Enter the Pi session code.')) : 'Offline';
      }
      const next = tel && tel.armed ? 'takeoff_5m' : (tel && tel.mode === 'GUIDED' ? 'arm' : 'mode_guided');
      if (!panel) hint.textContent = 'Launch locked. Waiting for fresh dashboard status.';
      else if (!panel.enabled) hint.textContent = panel.blockers.arm;
      else if (d.mission_state === 'EMERGENCY') hint.textContent = 'Pi control stopped. Pilot takeover required.';
      else if (d.flight_metrics.land_requested || state === 4) {
        hint.textContent = state === 1 && tel.armed ? 'Confirm touchdown before disarming.' : 'LAND requested. Verify the flight mode and touchdown.';
      }
      else if (d.mission_state === 'AWAIT_START') hint.textContent = d.start_blocker || 'Press Start Mission above. No code needed for search.';
      else if (!hasCode) hint.textContent = 'Ground launch only. Enter the 12-character code printed on the Pi.';
      else if (panel.pending || launchSending) hint.textContent = 'Check flight mode, armed state and altitude before continuing.';
      else if (state >= 2) hint.textContent = 'Use Land Here to land. Start Mission begins a separate search.';
      else hint.textContent = panel.blockers[next] || ({
        mode_guided: 'Select GUIDED while disarmed.',
        arm: 'Keep the RC transmitter in hand. Arm only when clear to fly.',
        takeoff_5m: 'Take off to 5 m above home or disarm on the ground.',
      })[next];
      if (Date.now() >= commandNoticeUntil) launchError = '';
      result.textContent = panel ? (launchError || panel.result) : '';
      result.style.color = launchError ? '#fca5a5' : '#fde68a';
      result.hidden = !result.textContent;
    }

    async function confirmLaunch(cmd) {
      const [id, prompt] = launchButtons[cmd];
      if (document.getElementById(id).disabled || !confirm(prompt)) return;
      launchSending = true;
      launchError = '';
      renderLaunch();
      try {
        launchError = await sendCmd(cmd, {launch_code: document.getElementById('launchCode').value,
                                          confirmed: true, status_time: latestState.timestamp_mono});
      } finally {
        launchSending = false;
      }
    }

    async function sendCmd(cmd, fields = {}) {
      const msg = document.getElementById('cmdStatus');
      let error = '';
      commandNoticeUntil = Date.now() + 3000;
      if (cmd === 'start_mission') document.getElementById('btnStart').disabled = true;
      msg.textContent = `Sending ${cmd}...`;
      msg.style.color = '#8ea4bc';
      try {
        const res = await postJson('/api/command', {command: cmd, ...fields});
        commandNoticeUntil = Date.now() + (res.ok ? (cmd === 'start_mission' ? 0 : 1000) : 5000);
        msg.textContent = res.text;
        msg.style.color = res.ok ? '#fde68a' : '#fca5a5';
        if (!res.ok) error = res.text;
      } catch (err) {
        msg.textContent = 'Connection error: ' + String(err);
        msg.style.color = '#fca5a5';
        error = 'Could not confirm delivery. Check Pixhawk before retrying.';
      }
      pollStatus();
      return error;
    }

    function confirmRtl() {
      const alt = latestState && latestState.telemetry && latestState.telemetry.position && latestState.telemetry.position.relative_alt_m;
      const dist = latestState && latestState.flight_metrics && latestState.flight_metrics.distance_from_home_m;
      const mode = latestState && latestState.telemetry ? latestState.telemetry.mode : '--';
      const altStr = alt != null ? `${alt.toFixed(1)} m` : 'unknown';
      const distStr = dist != null ? `${dist.toFixed(1)} m` : 'unknown';
      const msg = `End this mission and hand control to Pixhawk RTL? Search cannot resume in this session.\\n\\nCurrent Mode: ${mode}\\nAltitude: ${altStr} | Distance from Home: ${distStr}\\n\\nPixhawk climbs to RTL_ALT, flies Home, lands, and Pi permanently stops GUIDED velocity control.`;
      if (confirm(msg)) {
        sendCmd('rtl');
      }
    }
    function confirmLand() {
      const alt = latestState && latestState.telemetry && latestState.telemetry.position && latestState.telemetry.position.relative_alt_m;
      const altStr = alt != null ? `${alt.toFixed(1)} m` : 'unknown';
      if (confirm(`Command LAND immediately at current location (Altitude: ${altStr})?`)) {
        sendCmd('land_now');
      }
    }

    function fillCurrentGpsCircle() {
      const gps = latestState && latestState.telemetry && latestState.telemetry.position;
      const raw = latestState && latestState.telemetry && latestState.telemetry.gps;
      const lat = (gps && gps.lat_deg != null) ? gps.lat_deg : (raw ? raw.lat_deg : null);
      const lon = (gps && gps.lon_deg != null) ? gps.lon_deg : (raw ? raw.lon_deg : null);
      if (lat == null || lon == null) {
        document.getElementById('fenceStatus').textContent = 'No GPS fix received yet.';
        return;
      }
      document.getElementById('cLat').value = lat.toFixed(7);
      document.getElementById('cLon').value = lon.toFixed(7);
    }

    function fillDefaultSquarePoly() {
      const gps = latestState && latestState.telemetry && latestState.telemetry.position;
      const raw = latestState && latestState.telemetry && latestState.telemetry.gps;
      const lat = (gps && gps.lat_deg != null) ? gps.lat_deg : (raw ? raw.lat_deg : null);
      const lon = (gps && gps.lon_deg != null) ? gps.lon_deg : (raw ? raw.lon_deg : null);
      if (lat == null || lon == null) {
        document.getElementById('fenceStatus').textContent = 'No GPS fix received yet.';
        return;
      }
      const dLat = 15.0 / 111320.0;
      const dLon = 15.0 / (111320.0 * Math.max(0.1, Math.cos(lat * Math.PI / 180.0)));
      const pts = [
        [lat + dLat, lon - dLon],
        [lat + dLat, lon + dLon],
        [lat - dLat, lon + dLon],
        [lat - dLat, lon - dLon],
      ];
      const box = document.getElementById('polyRows');
      box.innerHTML = '';
      pts.forEach(p => addPolyRow(p[0].toFixed(7), p[1].toFixed(7)));
    }

    async function postGeofence(bodyObj) {
      const st = document.getElementById('fenceStatus');
      st.textContent = 'Applying geofence...';
      st.style.color = '#8ea4bc';
      try {
        const res = await postJson('/api/geofence', bodyObj);
        st.textContent = res.text;
        st.style.color = res.ok ? '#86efac' : '#fca5a5';
      } catch (err) {
        st.textContent = 'Connection error: ' + String(err);
        st.style.color = '#fca5a5';
      }
      pollStatus();
    }

    function fillFiveMinTest() {
      document.getElementById('cfgMaxTime').value = '300';
      document.getElementById('cfgStatus').textContent = 'Preset loaded: 5-minute (300s) autonomous search test. Click Save Flight Limits & QR Rule.';
      document.getElementById('cfgStatus').style.color = '#93c5fd';
    }

    function fillTwoDigitQr() {
      document.getElementById('cfgQrRegex').value = '^(\\\\d{2})$';
      document.getElementById('cfgQrGroup').value = '1';
      if (!document.getElementById('cfgQrSample').value) {
        document.getElementById('cfgQrSample').value = '12';
      }
      document.getElementById('cfgStatus').textContent = 'Preset loaded: plain 2-digit QR (e.g. 12). Click Save Flight Limits & QR Rule.';
      document.getElementById('cfgStatus').style.color = '#93c5fd';
    }

    function fillPrefixedQr() {
      document.getElementById('cfgQrRegex').value = '^COMP:(\\\\d{2})$';
      document.getElementById('cfgQrGroup').value = '1';
      if (!document.getElementById('cfgQrSample').value) {
        document.getElementById('cfgQrSample').value = 'COMP:12';
      }
      document.getElementById('cfgStatus').textContent = 'Preset loaded: COMP:XX format. Click Save Flight Limits & QR Rule.';
      document.getElementById('cfgStatus').style.color = '#93c5fd';
    }

    async function testQrRegex() {
      const st = document.getElementById('cfgStatus');
      const regexVal = document.getElementById('cfgQrRegex').value.trim();
      const sampleVal = document.getElementById('cfgQrSample').value;
      if (!regexVal) {
        st.textContent = 'Please click "Plain 2-Digit QR (e.g. 12)" or type a QR pattern first.';
        st.style.color = '#fbbf24';
        return;
      }
      if (!sampleVal) {
        st.textContent = 'Please type a sample QR text (for example 12) in Sample QR Text.';
        st.style.color = '#fbbf24';
        return;
      }
      try {
        const res = await postJson('/api/test_qr_regex', {
          qr_regex: regexVal,
          qr_capture_group: parseInt(document.getElementById('cfgQrGroup').value || '1', 10),
          case_sensitive: document.getElementById('cfgQrCase').value === 'true',
          sample_text: sampleVal,
        });
        st.textContent = res.text;
        st.style.color = res.ok ? '#86efac' : '#fca5a5';
      } catch (err) {
        st.textContent = 'Test failed: ' + String(err);
        st.style.color = '#fca5a5';
      }
    }

    async function submitFlightConfig() {
      const st = document.getElementById('cfgStatus');
      const maxH = parseFloat(document.getElementById('cfgMaxH').value);
      const searchSpd = parseFloat(document.getElementById('cfgSearchSpd').value);
      const maxV = parseFloat(document.getElementById('cfgMaxV').value);
      const margin = parseFloat(document.getElementById('cfgMargin').value);
      const minAlt = parseFloat(document.getElementById('cfgMinAlt').value);
      const searchAlt = parseFloat(document.getElementById('cfgSearchAlt').value);
      const maxAlt = parseFloat(document.getElementById('cfgMaxAlt').value);
      const qrRegex = document.getElementById('cfgQrRegex').value.trim();
      if ([maxH, searchSpd, maxV, margin, minAlt, searchAlt, maxAlt].some(v => !Number.isFinite(v)) || !qrRegex) {
        st.textContent = 'Please fill all Speed, Altitude, Safety Margin, and QR Pattern fields (only QR Scan Alt is optional).';
        st.style.color = '#fbbf24';
        return;
      }
      st.textContent = 'Saving limits & QR rule...';
      st.style.color = '#8ea4bc';
      const qrAltRaw = document.getElementById('cfgQrAlt').value.trim();
      const maxTimeRaw = document.getElementById('cfgMaxTime').value.trim();
      const camPitchRaw = document.getElementById('cfgCamPitch').value.trim();
      const payload = {
        max_horizontal_speed_mps: maxH,
        search_speed_mps: searchSpd,
        max_vertical_speed_mps: maxV,
        boundary_margin_m: margin,
        min_altitude_m: minAlt,
        search_altitude_m: searchAlt,
        max_altitude_m: maxAlt,
        qr_scan_altitude_m: qrAltRaw === '' ? null : parseFloat(qrAltRaw),
        max_search_time_s: maxTimeRaw === '' ? null : parseFloat(maxTimeRaw),
        camera_pitch_deg: camPitchRaw === '' ? 90.0 : parseFloat(camPitchRaw),
        search_algorithm: document.getElementById('cfgSearchAlgo').value || 'zigzag',
        qr_regex: qrRegex,
        qr_capture_group: parseInt(document.getElementById('cfgQrGroup').value || '1', 10),
        case_sensitive: document.getElementById('cfgQrCase').value === 'true',
        example_payload: document.getElementById('cfgQrSample').value.trim() || null,
      };
      try {
        const res = await postJson('/api/flight_config', payload);
        st.textContent = res.text;
        st.style.color = res.ok ? '#86efac' : '#fca5a5';
      } catch (err) {
        st.textContent = 'Save failed: ' + String(err);
        st.style.color = '#fca5a5';
      }
      pollStatus();
    }

    function submitCircle() {
      const clat = parseFloat(document.getElementById('cLat').value);
      const clon = parseFloat(document.getElementById('cLon').value);
      const val = parseFloat(document.getElementById('cSizeVal').value);
      if (!Number.isFinite(clat) || !Number.isFinite(clon)) {
        document.getElementById('fenceStatus').textContent = 'Enter Center Lat and Center Lon (or click Use Drone Current GPS once GPS locks).';
        document.getElementById('fenceStatus').style.color = '#fbbf24';
        return;
      }
      if (!Number.isFinite(val) || val <= 0) {
        document.getElementById('fenceStatus').textContent = 'Radius / Diameter must be greater than 0 metres.';
        document.getElementById('fenceStatus').style.color = '#fbbf24';
        return;
      }
      const mode = document.getElementById('cSizeMode').value;
      const payload = { shape: 'circle', center_lat: clat, center_lon: clon };
      payload[mode === 'diameter' ? 'diameter_m' : 'radius_m'] = val;
      postGeofence(payload);
    }

    function submitPolygon() {
      const rows = Array.from(document.getElementById('polyRows').children);
      const vertices = rows.map(r => [
        parseFloat(r.querySelector('.p-lat').value),
        parseFloat(r.querySelector('.p-lon').value),
      ]).filter(p => Number.isFinite(p[0]) && Number.isFinite(p[1]));
      if (vertices.length < 3) {
        document.getElementById('fenceStatus').textContent = 'Enter at least 3 valid [Lat, Lon] polygon corners.';
        document.getElementById('fenceStatus').style.color = '#fbbf24';
        return;
      }
      postGeofence({ shape: 'polygon', vertices });
    }

    function quickFenceAtGps() {
      const gps = latestState && latestState.telemetry && latestState.telemetry.position;
      const raw = latestState && latestState.telemetry && latestState.telemetry.gps;
      const lat = (gps && gps.lat_deg != null && gps.lat_deg !== 0) ? gps.lat_deg : (raw && raw.lat_deg !== 0 ? raw.lat_deg : null);
      const lon = (gps && gps.lon_deg != null && gps.lon_deg !== 0) ? gps.lon_deg : (raw && raw.lon_deg !== 0 ? raw.lon_deg : null);
      if (lat == null || lon == null) {
        const st = document.getElementById('fenceStatus');
        st.textContent = 'Waiting for outdoors GPS fix before placing 40m geofence at drone GPS (TX manual arming in STABILIZE still works right now).';
        st.style.color = '#fbbf24';
        return;
      }
      selectMainTab('map');
      selectTab('circle');
      document.getElementById('cLat').value = lat.toFixed(7);
      document.getElementById('cLon').value = lon.toFixed(7);
      document.getElementById('cSizeMode').value = 'radius';
      document.getElementById('cSizeVal').value = '40';
      postGeofence({ shape: 'circle', center_lat: lat, center_lon: lon, radius_m: 40.0 });
    }

    function submitGridGeofence() {
      const mode = document.getElementById('gridShapeMode').value;
      const origin = (latestState && latestState.map && latestState.map.origin) || null;
      const pos = latestState && latestState.telemetry && latestState.telemetry.position;
      const gps = latestState && latestState.telemetry && latestState.telemetry.gps;
      const olat = origin ? origin.lat_deg : ((pos && pos.lat_deg != null) ? pos.lat_deg : (gps ? gps.lat_deg : null));
      const olon = origin ? origin.lon_deg : ((pos && pos.lon_deg != null) ? pos.lon_deg : (gps ? gps.lon_deg : null));
      if (mode === 'grid_circle') {
        if (gridDraftPoints.length < 1) {
          document.getElementById('fenceStatus').textContent = 'Click center point on the grid first.';
          return;
        }
        const szMode = document.getElementById('gridSizeMode').value;
        const szVal = parseFloat(document.getElementById('gridSizeVal').value);
        const body = { shape: 'grid_circle', center_ne: gridDraftPoints[gridDraftPoints.length - 1] };
        if (olat != null && olon != null) { body.origin_lat = olat; body.origin_lon = olon; }
        body[szMode === 'diameter' ? 'diameter_m' : 'radius_m'] = szVal;
        postGeofence(body);
      } else {
        const body = { shape: 'grid_polygon', vertices_ne: gridDraftPoints };
        if (olat != null && olon != null) { body.origin_lat = olat; body.origin_lon = olon; }
        postGeofence(body);
      }
    }

    function cellKey(r, c) { return `${r},${c}`; }

    function cellFromNE(northM, eastM) {
      const s = Math.max(1, Number(gridCellSizeM) || 5);
      const [n, e] = gridOffset();
      return [Math.floor((northM - n) / s), Math.floor((eastM - e) / s)];
    }

    function changeGridCellSize(val) {
      const next = Number(val) === 10 ? 10 : 5;
      if (next !== gridCellSizeM) {
        gridCellSizeM = next;
        selectedGridCells.clear();
        validateGridCellsClient();
        drawMap();
      }
    }

    function clearGridCells() {
      selectedGridCells.clear();
      validateGridCellsClient();
      drawMap();
    }

    function validateGridCellsClient() {
      const infoEl = document.getElementById('gridCellsInfo');
      if (selectedGridCells.size === 0) {
        infoEl.textContent = `Grid (${gridCellSizeM}m cells): Tap or drag on map to select cells (0 selected).`;
        infoEl.style.color = '#8ea4bc';
        return { ok: false, reason: 'Grid selection is empty.' };
      }
      const cells = Array.from(selectedGridCells.values());
      const startKey = cellKey(cells[0][0], cells[0][1]);
      const visited = new Set([startKey]);
      const q = [cells[0]];
      while (q.length > 0) {
        const [r, c] = q.shift();
        for (const [nr, nc] of [[r - 1, c], [r + 1, c], [r, c - 1], [r, c + 1]]) {
          const nk = cellKey(nr, nc);
          if (selectedGridCells.has(nk) && !visited.has(nk)) {
            visited.add(nk);
            q.push([nr, nc]);
          }
        }
      }
      if (visited.size !== selectedGridCells.size) {
        infoEl.textContent = `Invalid grid (${selectedGridCells.size} cells): Disconnected regions detected; select ONE single connected area.`;
        infoEl.style.color = '#fca5a5';
        return { ok: false, reason: 'Disconnected regions.' };
      }
      let minR = Infinity, maxR = -Infinity, minC = Infinity, maxC = -Infinity;
      for (const [r, c] of cells) {
        if (r < minR) minR = r; if (r > maxR) maxR = r;
        if (c < minC) minC = c; if (c > maxC) maxC = c;
      }
      minR -= 1; maxR += 1; minC -= 1; maxC += 1;
      const exterior = new Set([cellKey(minR, minC)]);
      const eq = [[minR, minC]];
      while (eq.length > 0) {
        const [r, c] = eq.shift();
        for (const [nr, nc] of [[r - 1, c], [r + 1, c], [r, c - 1], [r, c + 1]]) {
          if (nr < minR || nr > maxR || nc < minC || nc > maxC) continue;
          const nk = cellKey(nr, nc);
          if (selectedGridCells.has(nk) || exterior.has(nk)) continue;
          exterior.add(nk);
          eq.push([nr, nc]);
        }
      }
      for (let r = minR + 1; r < maxR; r++) {
        for (let c = minC + 1; c < maxC; c++) {
          const k = cellKey(r, c);
          if (!selectedGridCells.has(k) && !exterior.has(k)) {
            infoEl.textContent = `Invalid grid (${selectedGridCells.size} cells): Contains an interior hole; fill enclosed cells.`;
            infoEl.style.color = '#fca5a5';
            return { ok: false, reason: 'Contains an interior hole.' };
          }
        }
      }
      for (let vr = minR + 1; vr <= maxR; vr++) {
        for (let vc = minC + 1; vc <= maxC; vc++) {
          const bl = selectedGridCells.has(cellKey(vr - 1, vc - 1));
          const br = selectedGridCells.has(cellKey(vr - 1, vc));
          const tl = selectedGridCells.has(cellKey(vr, vc - 1));
          const tr = selectedGridCells.has(cellKey(vr, vc));
          if ((bl && tr && !br && !tl) || (br && tl && !bl && !tr)) {
            infoEl.textContent = `Invalid grid (${selectedGridCells.size} cells): Diagonal pinch corner; add adjacent cell to connect edge-to-edge.`;
            infoEl.style.color = '#fca5a5';
            return { ok: false, reason: 'Diagonal pinch corner.' };
          }
        }
      }
      const areaM2 = selectedGridCells.size * gridCellSizeM * gridCellSizeM;
      infoEl.textContent = `Valid connected hole-free grid: ${selectedGridCells.size} x ${gridCellSizeM}m cells (~${areaM2} m²). Click Save Grid Geofence.`;
      infoEl.style.color = '#86efac';
      return { ok: true };
    }

    function submitGridCells() {
      const check = validateGridCellsClient();
      const st = document.getElementById('fenceStatus');
      if (!check.ok) {
        st.textContent = check.reason;
        st.style.color = '#fca5a5';
        return;
      }
      const b = latestState?.map?.boundary;
      const anchor = b?.grid_offset_ne && b.grid_meta.origin_gps;
      const gpsRef = anchor ? {lat: anchor[0], lon: anchor[1]} : activeGpsReference();
      const body = {
        shape: 'grid_cells',
        cell_size_m: gridCellSizeM,
        cells: Array.from(selectedGridCells.values()),
      };
      if (gpsRef) {
        body.origin_lat = gpsRef.lat;
        body.origin_lon = gpsRef.lon;
      }
      postGeofence(body);
    }

    function undoGridPoint() { gridDraftPoints.pop(); updateGridDraftText(); drawMap(); }
    function clearGridDraft() { gridDraftPoints = []; updateGridDraftText(); drawMap(); }
    function updateGridDraftText() {
      document.getElementById('gridDraftInfo').textContent =
        `Draft grid points (${gridDraftPoints.length}): ` +
        gridDraftPoints.map(p => `[N=${p[0].toFixed(1)}m, E=${p[1].toFixed(1)}m]`).join(' ');
    }

    const canvas = document.getElementById('mapCanvas');
    const ctx = canvas.getContext('2d');
    function canvasToNE(evt) {
      const rect = canvas.getBoundingClientRect();
      const clientX = evt.touches && evt.touches[0] ? evt.touches[0].clientX : evt.clientX;
      const clientY = evt.touches && evt.touches[0] ? evt.touches[0].clientY : evt.clientY;
      const px = (clientX - rect.left) * (canvas.width / rect.width);
      const py = (clientY - rect.top) * (canvas.height / rect.height);
      const halfM = parseFloat(document.getElementById('mapZoom').value) || 60;
      const scale = (Math.min(canvas.width, canvas.height) / 2 - 22) / halfM;
      const cx = canvas.width / 2;
      const cy = canvas.height / 2;
      const [vn, ve] = activeViewCenterNE();
      const east = ve + (px - cx) / scale;
      const north = vn + (cy - py) / scale;
      return [north, east];
    }
    function applyGridCellBrush(ne, mode) {
      const [r, c] = cellFromNE(ne[0], ne[1]);
      const k = cellKey(r, c);
      if (mode === 'paint') selectedGridCells.set(k, [r, c]);
      else if (mode === 'erase') selectedGridCells.delete(k);
      validateGridCellsClient();
    }
    canvas.addEventListener('mousedown', evt => {
      if (activeTab !== 'grid_cells') return;
      const canEdit = !latestState || !latestState.allowed_commands || latestState.allowed_commands.set_geofence;
      if (!canEdit) return;
      const ne = canvasToNE(evt);
      const [r, c] = cellFromNE(ne[0], ne[1]);
      gridDragMode = selectedGridCells.has(cellKey(r, c)) ? 'erase' : 'paint';
      applyGridCellBrush(ne, gridDragMode);
      drawMap();
    });
    window.addEventListener('mouseup', () => { gridDragMode = null; });
    canvas.addEventListener('mousemove', evt => {
      hoverNE = canvasToNE(evt);
      if (activeTab === 'grid_cells' && gridDragMode) {
        applyGridCellBrush(hoverNE, gridDragMode);
      }
      drawMap();
    });
    canvas.addEventListener('touchstart', evt => {
      if (activeTab !== 'grid_cells') return;
      const canEdit = !latestState || !latestState.allowed_commands || latestState.allowed_commands.set_geofence;
      if (!canEdit) return;
      evt.preventDefault();
      const ne = canvasToNE(evt);
      hoverNE = ne;
      const [r, c] = cellFromNE(ne[0], ne[1]);
      gridDragMode = selectedGridCells.has(cellKey(r, c)) ? 'erase' : 'paint';
      applyGridCellBrush(ne, gridDragMode);
      drawMap();
    }, {passive: false});
    canvas.addEventListener('touchmove', evt => {
      if (activeTab !== 'grid_cells' || !gridDragMode) return;
      evt.preventDefault();
      hoverNE = canvasToNE(evt);
      applyGridCellBrush(hoverNE, gridDragMode);
      drawMap();
    }, {passive: false});
    window.addEventListener('touchend', () => { gridDragMode = null; });
    canvas.addEventListener('click', evt => {
      if (activeTab !== 'grid') return;
      const canEdit = latestState && latestState.allowed_commands && latestState.allowed_commands.set_geofence;
      if (!canEdit) return;
      const pt = canvasToNE(evt);
      if (document.getElementById('gridShapeMode').value === 'grid_circle') {
        gridDraftPoints = [[Math.round(pt[0] * 10) / 10, Math.round(pt[1] * 10) / 10]];
      } else {
        gridDraftPoints.push([Math.round(pt[0] * 10) / 10, Math.round(pt[1] * 10) / 10]);
      }
      updateGridDraftText();
      drawMap();
    });

    function drawMap() {
      if (activeMainTab !== 'map') return;
      const w = canvas.width, h = canvas.height;
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = '#070b10';
      ctx.fillRect(0, 0, w, h);

      const halfM = parseFloat(document.getElementById('mapZoom').value) || 60;
      const scale = (Math.min(w, h) / 2 - 22) / halfM;
      const cx = w / 2, cy = h / 2;
      const [viewN, viewE] = activeViewCenterNE();
      const toPx = (n, e) => [cx + (e - viewE) * scale, cy - (n - viewN) * scale];

      const mdata = latestState && latestState.map;
      const gpsRef = activeGpsReference();
      let tilesDrawn = 0;
      const missingTiles = [];

      // Offline pre-cached Web Mercator satellite tiles anchored to view center
      if (gpsRef && mdata && mdata.tiles_cached) {
        let z = halfM <= 55 ? 19 : (halfM <= 140 ? 18 : (halfM <= 320 ? 17 : (halfM <= 800 ? 16 : (halfM <= 1800 ? 15 : 14))));
        if (mdata.tiles_meta && mdata.tiles_meta.min_zoom != null && mdata.tiles_meta.max_zoom != null) {
          z = Math.max(mdata.tiles_meta.min_zoom, Math.min(mdata.tiles_meta.max_zoom, z));
        }
        const [vLat, vLon] = neToLatLon(viewN, viewE, gpsRef.lat, gpsRef.lon);
        const metersPerWorldPx = (156543.03392 * Math.cos(vLat * Math.PI / 180.0)) / Math.pow(2, z);
        const tileScreenSize = 256.0 * metersPerWorldPx * scale;
        const [refWx, refWy] = latLonToWorldPx(vLat, vLon, z);
        const minTx = Math.floor((refWx - (cx / (metersPerWorldPx * scale))) / 256.0);
        const maxTx = Math.floor((refWx + ((w - cx) / (metersPerWorldPx * scale))) / 256.0);
        const minTy = Math.floor((refWy - (cy / (metersPerWorldPx * scale))) / 256.0);
        const maxTy = Math.floor((refWy + ((h - cy) / (metersPerWorldPx * scale))) / 256.0);
        const maxIdx = Math.pow(2, z) - 1;
        for (let tx = Math.max(0, minTx); tx <= Math.min(maxIdx, maxTx); tx++) {
          for (let ty = Math.max(0, minTy); ty <= Math.min(maxIdx, maxTy); ty++) {
            const ent = getCachedTileImg(z, tx, ty);
            if (ent.status === 'ready') {
              const sx = cx + ((tx * 256.0) - refWx) * metersPerWorldPx * scale;
              const sy = cy + ((ty * 256.0) - refWy) * metersPerWorldPx * scale;
              ctx.drawImage(ent.img, sx, sy, tileScreenSize + 0.5, tileScreenSize + 0.5);
              tilesDrawn++;
            } else if (ent.status === 'missing') {
              missingTiles.push(`${z}/${tx}/${ty}`);
            }
          }
        }
        if (tilesDrawn > 0) {
          ctx.fillStyle = 'rgba(7, 11, 16, 0.22)';
          ctx.fillRect(0, 0, w, h);
        }
      } else if (gpsRef) {
        const z = halfM <= 140 ? 18 : 17;
        const nPow = Math.pow(2, z);
        const cTx = Math.floor(((gpsRef.lon + 180.0) / 360.0) * nPow);
        const latR = Math.max(-85.0511, Math.min(85.0511, gpsRef.lat)) * Math.PI / 180.0;
        const cTy = Math.floor((1.0 - Math.log(Math.tan(latR) + 1.0 / Math.cos(latR)) / Math.PI) / 2.0 * nPow);
        missingTiles.push(`${z}/${cTx}/${cTy}`);
      }

      // Metric grid lines
      const step = halfM <= 50 ? 5 : (halfM <= 150 ? 10 : (halfM <= 450 ? 50 : (halfM <= 1200 ? 100 : 500)));
      const minE = Math.floor((viewE - halfM * 1.6) / step) * step;
      const maxE = Math.ceil((viewE + halfM * 1.6) / step) * step;
      const minN = Math.floor((viewN - halfM * 1.3) / step) * step;
      const maxN = Math.ceil((viewN + halfM * 1.3) / step) * step;
      ctx.strokeStyle = tilesDrawn > 0 ? 'rgba(255,255,255,0.16)' : '#16212e';
      ctx.lineWidth = 1;
      for (let e = minE; e <= maxE; e += step) {
        const [px] = toPx(0, e);
        ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
      }
      for (let n = minN; n <= maxN; n += step) {
        const [, py] = toPx(n, 0);
        ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(w, py); ctx.stroke();
      }

      // Origin axes
      const [ox, oy] = toPx(0, 0);
      ctx.strokeStyle = tilesDrawn > 0 ? 'rgba(255,255,255,0.32)' : '#2b3d52';
      ctx.beginPath(); ctx.moveTo(ox, 0); ctx.lineTo(ox, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, oy); ctx.lineTo(w, oy); ctx.stroke();
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '11px monospace';
      ctx.fillText('N (+)', Math.min(w - 42, Math.max(8, ox + 5)), 14);
      ctx.fillText('E (+)', w - 38, Math.min(h - 10, Math.max(20, oy - 5)));

      // Distance Range Rings around Home (or origin)
      if (document.getElementById('chkRings').checked) {
        const anchor = (mdata && mdata.home_ne) ? mdata.home_ne : [0.0, 0.0];
        const [rx, ry] = toPx(anchor[0], anchor[1]);
        const rings = halfM <= 180 ? [25, 50, 100] : (halfM <= 500 ? [50, 100, 250] : [250, 500, 1000, 2000]);
        ctx.save();
        ctx.setLineDash([4, 5]);
        ctx.strokeStyle = tilesDrawn > 0 ? 'rgba(186, 230, 253, 0.42)' : 'rgba(56, 189, 248, 0.28)';
        ctx.lineWidth = 1;
        ctx.fillStyle = '#bae6fd';
        ctx.font = '10px monospace';
        for (const r of rings) {
          const rPx = r * scale;
          if (rPx < 14 || rPx > Math.max(w, h) * 1.4) continue;
          ctx.beginPath(); ctx.arc(rx, ry, rPx, 0, Math.PI * 2); ctx.stroke();
          ctx.fillText(`${r}m`, rx + 4, ry - rPx + 11);
        }
        ctx.restore();
      }

      // Interactive 5m/10m grid cell overlay (works with or without tiles and before GPS/mdata)
      if (activeTab === 'grid_cells') {
        const s = Math.max(1, Number(gridCellSizeM) || 5);
        const [offsetN, offsetE] = gridOffset();
        const gsMinE = Math.floor((viewE - offsetE - halfM * 1.6) / s) * s;
        const gsMaxE = Math.ceil((viewE - offsetE + halfM * 1.6) / s) * s;
        const gsMinN = Math.floor((viewN - offsetN - halfM * 1.3) / s) * s;
        const gsMaxN = Math.ceil((viewN - offsetN + halfM * 1.3) / s) * s;
        ctx.strokeStyle = tilesDrawn > 0 ? 'rgba(56, 189, 248, 0.24)' : 'rgba(56, 189, 248, 0.14)';
        ctx.lineWidth = 1;
        for (let e = gsMinE; e <= gsMaxE; e += s) {
          const [gx] = toPx(0, e + offsetE);
          ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke();
        }
        for (let n = gsMinN; n <= gsMaxN; n += s) {
          const [, gy] = toPx(n + offsetN, 0);
          ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
        }
        const cellBoxPx = s * scale;
        for (const [r, c] of selectedGridCells.values()) {
          const [tlx, tly] = toPx(offsetN + (r + 1) * s, offsetE + c * s);
          ctx.fillStyle = 'rgba(56, 189, 248, 0.30)';
          ctx.fillRect(tlx, tly, cellBoxPx, cellBoxPx);
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 1.3;
          ctx.strokeRect(tlx, tly, cellBoxPx, cellBoxPx);
        }
        if (hoverNE) {
          const [hr, hc] = cellFromNE(hoverNE[0], hoverNE[1]);
          const [hx, hy] = toPx(offsetN + (hr + 1) * s, offsetE + hc * s);
          ctx.strokeStyle = '#fbbf24';
          ctx.lineWidth = 1.5;
          ctx.strokeRect(hx, hy, cellBoxPx, cellBoxPx);
        }
      }

      if (mdata) {
        const asgsLegendEl = document.getElementById('asgsLegend');
        if (Array.isArray(mdata.asgs_cells) && mdata.asgs_cells.length > 0) {
          if (asgsLegendEl) asgsLegendEl.style.display = 'block';
          const aCellPx = Math.max(3, (mdata.asgs_cell_size_m || 2.5) * scale);
          const fillPalette = {
            grey: 'rgba(148, 163, 184, 0.20)',
            blue: 'rgba(59, 130, 246, 0.46)',
            green: 'rgba(34, 197, 94, 0.38)',
            yellow: 'rgba(234, 179, 8, 0.44)',
            orange: 'rgba(249, 115, 22, 0.56)',
            red: 'rgba(239, 68, 68, 0.62)',
            purple: 'rgba(168, 85, 247, 0.66)',
          };
          const strokePalette = {
            grey: 'rgba(148, 163, 184, 0.34)',
            blue: '#60a5fa',
            green: 'rgba(74, 222, 128, 0.55)',
            yellow: '#facc15',
            orange: '#fb923c',
            red: '#f87171',
            purple: '#c084fc',
          };
          for (const entry of mdata.asgs_cells) {
            const [cn, ce, stColor] = entry;
            const [px, py] = toPx(cn, ce);
            ctx.fillStyle = fillPalette[stColor] || fillPalette.grey;
            ctx.fillRect(px - aCellPx / 2, py - aCellPx / 2, aCellPx, aCellPx);
            ctx.strokeStyle = strokePalette[stColor] || strokePalette.grey;
            ctx.lineWidth = (stColor === 'orange' || stColor === 'red' || stColor === 'purple' || stColor === 'blue') ? 1.4 : 0.8;
            ctx.strokeRect(px - aCellPx / 2, py - aCellPx / 2, aCellPx, aCellPx);
          }
        } else {
          if (asgsLegendEl) asgsLegendEl.style.display = 'none';
          // Classic coverage grid cells
          const cellPx = Math.max(2, (mdata.cell_size_m || 1.0) * scale);
          for (const [cn, ce, vis] of (mdata.coverage_cells || [])) {
            const [px, py] = toPx(cn, ce);
            ctx.fillStyle = vis ? 'rgba(34,197,94,0.34)' : 'rgba(100,116,139,0.16)';
            ctx.fillRect(px - cellPx / 2, py - cellPx / 2, cellPx, cellPx);
          }
        }

        // Safe inward area preview (2m inward margin)
        if (mdata.safe_preview && Array.isArray(mdata.safe_preview.points_ne)) {
          const spPx = Math.max(2, (mdata.safe_preview.step_m || 2.0) * scale);
          ctx.fillStyle = 'rgba(245, 158, 11, 0.17)';
          for (const [sn, se] of mdata.safe_preview.points_ne) {
            const [spx, spy] = toPx(sn, se);
            ctx.fillRect(spx - spPx / 2, spy - spPx / 2, spPx, spPx);
          }
        }

        // Saved geofence boundary
        const b = mdata.boundary;
        if (b && b.shape === 'circle' && b.center_ne) {
          const [bx, by] = toPx(b.center_ne[0], b.center_ne[1]);
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 2;
          ctx.beginPath(); ctx.arc(bx, by, b.radius_m * scale, 0, Math.PI * 2); ctx.stroke();
          if (b.safe_radius_m > 0) {
            ctx.setLineDash([5, 5]);
            ctx.strokeStyle = '#f59e0b';
            ctx.beginPath(); ctx.arc(bx, by, b.safe_radius_m * scale, 0, Math.PI * 2); ctx.stroke();
            ctx.setLineDash([]);
          }
        } else if (b && b.shape === 'polygon' && b.vertices_ne && b.vertices_ne.length >= 3) {
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 2;
          ctx.beginPath();
          b.vertices_ne.forEach((v, i) => {
            const [vx, vy] = toPx(v[0], v[1]);
            if (i === 0) ctx.moveTo(vx, vy); else ctx.lineTo(vx, vy);
          });
          ctx.closePath(); ctx.stroke();
        }

        // Lawnmower waypoints
        const wps = mdata.waypoints || [];
        if (wps.length > 0) {
          ctx.strokeStyle = 'rgba(232, 121, 249, 0.85)';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          wps.forEach((wp, i) => {
            const [wx, wy] = toPx(wp[0], wp[1]);
            if (i === 0) ctx.moveTo(wx, wy); else ctx.lineTo(wx, wy);
          });
          ctx.stroke();
          const curIdx = mdata.current_waypoint_index || 0;
          if (curIdx < wps.length && !latestState.vision.box_coord_locked) {
            const [tx, ty] = toPx(wps[curIdx][0], wps[curIdx][1]);
            ctx.fillStyle = '#f0abfc';
            ctx.beginPath(); ctx.arc(tx, ty, 5, 0, Math.PI * 2); ctx.fill();
          }
        }

        // Live Flight Breadcrumb Trail
        const trail = mdata.flight_trail || [];
        if (trail.length >= 2) {
          ctx.save();
          ctx.strokeStyle = '#22d3ee';
          ctx.lineWidth = 2.2;
          ctx.lineJoin = 'round';
          ctx.lineCap = 'round';
          ctx.beginPath();
          trail.forEach((pt, i) => {
            const [px, py] = toPx(pt[0], pt[1]);
            if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
          });
          ctx.stroke();
          ctx.restore();
        }

        // Home marker
        if (mdata.home_ne) {
          const [hx, hy] = toPx(mdata.home_ne[0], mdata.home_ne[1]);
          ctx.fillStyle = '#0c4a6e';
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.arc(hx, hy, 8, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
          ctx.fillStyle = '#f0f9ff';
          ctx.font = 'bold 10px monospace';
          ctx.fillText('H', hx - 3, hy + 3.5);
        }

        // Locked Target Box + 45-deg QR viewing standoff point
        if (mdata.target_box_ne && latestState.vision.box_coord_locked) {
          const [tx, ty] = toPx(mdata.target_box_ne[0], mdata.target_box_ne[1]);
          if (mdata.target_approach_ne) {
            const [ax, ay] = toPx(mdata.target_approach_ne[0], mdata.target_approach_ne[1]);
            ctx.setLineDash([4, 3]);
            ctx.strokeStyle = '#38bdf8';
            ctx.lineWidth = 1.6;
            ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(tx, ty); ctx.stroke();
            ctx.setLineDash([]);
            ctx.fillStyle = '#38bdf8';
            ctx.beginPath(); ctx.arc(ax, ay, 4.5, 0, Math.PI * 2); ctx.fill();
            ctx.font = 'bold 10px monospace';
            ctx.fillText('QR PT', ax + 6, ay - 4);
          }
          ctx.fillStyle = '#22c55e';
          ctx.fillRect(tx - 6, ty - 6, 12, 12);
          ctx.strokeStyle = '#dcfce7';
          ctx.lineWidth = 1.2;
          ctx.strokeRect(tx - 6, ty - 6, 12, 12);
          ctx.fillStyle = '#86efac';
          ctx.font = 'bold 11px monospace';
          const reading = latestState.mission_state === 'QR_SCANNING';
          ctx.fillText(reading ? 'READING QR' : latestState.vision.target_visible ? 'LOCKED BOX' : 'LAST SEEN', tx + 9, ty + 4);
        }

        // Drone directional arrow
        if (mdata.drone_ne) {
          const [dn, de, yawDeg] = mdata.drone_ne;
          const [dx, dy] = toPx(dn, de);
          ctx.save();
          ctx.translate(dx, dy);
          ctx.rotate((yawDeg || 0) * Math.PI / 180.0);
          ctx.fillStyle = '#fbbf24';
          ctx.strokeStyle = '#0f172a';
          ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.moveTo(0, -11); ctx.lineTo(8, 9); ctx.lineTo(0, 4.5); ctx.lineTo(-8, 9); ctx.closePath();
          ctx.fill(); ctx.stroke();
          ctx.restore();
        }
      }

      // Clickable Grid draft overlay
      if (activeTab === 'grid' && gridDraftPoints.length > 0) {
        ctx.strokeStyle = '#a3e635';
        ctx.lineWidth = 2;
        if (document.getElementById('gridShapeMode').value === 'grid_circle') {
          const cpt = gridDraftPoints[gridDraftPoints.length - 1];
          const [gx, gy] = toPx(cpt[0], cpt[1]);
          const val = parseFloat(document.getElementById('gridSizeVal').value) || 20;
          const rM = document.getElementById('gridSizeMode').value === 'diameter' ? val / 2.0 : val;
          ctx.setLineDash([4, 4]);
          ctx.beginPath(); ctx.arc(gx, gy, Math.max(1, rM * scale), 0, Math.PI * 2); ctx.stroke();
          ctx.setLineDash([]);
        } else {
          ctx.beginPath();
          gridDraftPoints.forEach((pt, idx) => {
            const [gx, gy] = toPx(pt[0], pt[1]);
            if (idx === 0) ctx.moveTo(gx, gy); else ctx.lineTo(gx, gy);
          });
          if (gridDraftPoints.length >= 3) ctx.closePath();
          ctx.stroke();
          gridDraftPoints.forEach((pt, idx) => {
            const [gx, gy] = toPx(pt[0], pt[1]);
            ctx.fillStyle = '#a3e635';
            ctx.beginPath(); ctx.arc(gx, gy, 4, 0, Math.PI * 2); ctx.fill();
            ctx.fillText(String(idx + 1), gx + 6, gy - 4);
          });
        }
      }

      // Metric scale bar (bottom-left)
      const barM = halfM <= 50 ? 10 : (halfM <= 150 ? 20 : (halfM <= 450 ? 100 : (halfM <= 1200 ? 250 : 500)));
      const barPx = barM * scale;
      ctx.fillStyle = 'rgba(8, 13, 19, 0.85)';
      ctx.fillRect(10, h - 26, barPx + 48, 19);
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(16, h - 13); ctx.lineTo(16 + barPx, h - 13); ctx.stroke();
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '11px monospace';
      ctx.fillText(`${barM} m`, 22 + barPx, h - 9);

      // Top-left GPS / Tile status HUD pill
      ctx.font = '11px monospace';
      let hudText = 'Indoors / No GPS 3D Fix yet - Grid active for click preview';
      let hudColor = '#fbbf24';
      if (missingTiles.length > 0) {
        const extra = missingTiles.length > 1 ? ` (+${missingTiles.length - 1})` : '';
        hudText = `tile missing ${missingTiles[0]}${extra} | count=${mdata && mdata.tiles_count != null ? mdata.tiles_count : 0}`;
        if (mdata && mdata.tiles_covers_drone === false) {
          hudText += ` (outside ${mdata.tiles_distance_km}km from cache!)`;
        }
        hudColor = '#fca5a5';
      } else if (gpsRef) {
        const cntStr = mdata && mdata.tiles_count != null ? `${mdata.tiles_count} tiles` : 'tiles';
        const tileNote = tilesDrawn > 0 ? `Offline Sat (${cntStr})` : (mdata && mdata.tiles_cached ? 'Loading tiles...' : 'No offline tiles');
        hudText = `${gpsRef.source}: ${gpsRef.lat.toFixed(6)}, ${gpsRef.lon.toFixed(6)} | ${tileNote}`;
        hudColor = tilesDrawn > 0 ? '#86efac' : '#93c5fd';
      }
      const hudW = Math.min(w - 20, Math.max(240, ctx.measureText(hudText).width + 16));
      ctx.fillStyle = 'rgba(8, 13, 19, 0.85)';
      ctx.fillRect(10, 8, hudW, 21);
      ctx.fillStyle = hudColor;
      ctx.fillText(hudText, 18, 22);

      if (hoverNE) {
        let gpsCur = '';
        if (gpsRef) {
          const [glat, glon] = neToLatLon(hoverNE[0], hoverNE[1], gpsRef.lat, gpsRef.lon);
          gpsCur = ` (${glat.toFixed(6)}, ${glon.toFixed(6)})`;
        }
        const curText = `Cursor: N=${hoverNE[0].toFixed(1)}m, E=${hoverNE[1].toFixed(1)}m${gpsCur}`;
        const pl = (latestState && latestState.map && latestState.map.planner);
        const planStr = pl ? `${pl.strategy} | WP ${pl.waypoints_completed}/${pl.total_waypoints} | spacing ${pl.strip_spacing_m}m | ${pl.coverage_pct}% | ${pl.unobserved_cells} unseen` : 'Plan: waiting for geofence';
        document.getElementById('planInfo').textContent = `${planStr} | ${curText}`;
      }
    }

    function fmtSec(s) {
      const v = Math.max(0, Math.round(s || 0));
      return String(Math.floor(v / 60)).padStart(2, '0') + ':' + String(v % 60).padStart(2, '0');
    }

    // Practice and prep run locally. Accepted missions use the Pi's clock.
    const addcTimer = {
      mode: 'idle', // 'idle' | 'prep' | 'mission'
      running: false,
      durationS: 300,
      elapsedS: 0,
      lastTickMs: 0,
      soundEnabled: true,
      autoStartedMission: false,
      completedFrozen: false,
      prepDoneAlert: false,
      lastCueSec: -1,
      stopLabel: '',
      expired: false,
      missionDurationS: 300,
      prepDurationS: 120,
    };
    let audioCtx = null;

    function playTimerBeep(freqHz, durationMs, count = 1, gapMs = 90) {
      if (!addcTimer.soundEnabled) return;
      try {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (!Ctx) return;
        if (!audioCtx) audioCtx = new Ctx();
        if (audioCtx.state === 'suspended') audioCtx.resume();
        const now = audioCtx.currentTime;
        for (let i = 0; i < count; i++) {
          const osc = audioCtx.createOscillator();
          const gain = audioCtx.createGain();
          osc.type = 'sine';
          osc.frequency.value = freqHz;
          gain.gain.value = 0.08;
          osc.connect(gain);
          gain.connect(audioCtx.destination);
          const tStart = now + i * ((durationMs + gapMs) / 1000.0);
          const tEnd = tStart + durationMs / 1000.0;
          osc.start(tStart);
          osc.stop(tEnd);
        }
      } catch (_) {}
    }

    function startAddcMissionTimer(initialElapsedS = 0, autoFromBackend = false) {
      addcTimer.mode = 'mission';
      addcTimer.durationS = addcTimer.missionDurationS || 300;
      addcTimer.elapsedS = Math.max(0, Number(initialElapsedS) || 0);
      addcTimer.running = true;
      addcTimer.autoStartedMission = Boolean(autoFromBackend);
      addcTimer.completedFrozen = false;
      addcTimer.prepDoneAlert = false;
      addcTimer.lastCueSec = -1;
      addcTimer.lastTickMs = performance.now();
      if (!autoFromBackend) playTimerBeep(880, 110, 1);
      renderAddcTimer();
    }

    function toggleAddcMissionTimer() {
      if (addcTimer.autoStartedMission) return;
      if (addcTimer.mode !== 'mission') {
        startAddcMissionTimer(0, false);
        return;
      }
      if (addcTimer.running) {
        addcTimer.running = false;
      } else {
        if (addcTimer.elapsedS >= addcTimer.durationS) {
          addcTimer.elapsedS = 0;
          addcTimer.lastCueSec = -1;
        }
        addcTimer.running = true;
        addcTimer.completedFrozen = false;
        addcTimer.lastTickMs = performance.now();
      }
      renderAddcTimer();
    }

    function startAddcPrepTimer() {
      if (addcTimer.autoStartedMission) return;
      addcTimer.mode = 'prep';
      addcTimer.durationS = addcTimer.prepDurationS || 120;
      addcTimer.elapsedS = 0;
      addcTimer.running = true;
      addcTimer.autoStartedMission = false;
      addcTimer.completedFrozen = false;
      addcTimer.prepDoneAlert = false;
      addcTimer.lastCueSec = -1;
      addcTimer.lastTickMs = performance.now();
      playTimerBeep(660, 90, 1);
      renderAddcTimer();
    }

    function resetAddcTimer() {
      if (addcTimer.autoStartedMission) return;
      addcTimer.mode = 'idle';
      addcTimer.durationS = addcTimer.missionDurationS || 300;
      addcTimer.elapsedS = 0;
      addcTimer.running = false;
      addcTimer.autoStartedMission = false;
      addcTimer.completedFrozen = false;
      addcTimer.prepDoneAlert = false;
      addcTimer.lastCueSec = -1;
      renderAddcTimer();
    }

    function toggleTimerSound() {
      addcTimer.soundEnabled = !addcTimer.soundEnabled;
      const btn = document.getElementById('btnTimerSound');
      btn.textContent = addcTimer.soundEnabled ? 'Beep ON' : 'Muted';
      if (addcTimer.soundEnabled) playTimerBeep(780, 70, 1);
    }

    function syncAddcTimerFromBackend(fm, missionState) {
      addcTimer.missionDurationS = fm.mission_limit_s || fm.uav_phase_target_s || 300;
      addcTimer.prepDurationS = fm.prep_window_s || 120;
      if (fm.timer_active || fm.timer_completed) {
        const justFinished = addcTimer.autoStartedMission && !addcTimer.completedFrozen && fm.timer_completed;
        if (!addcTimer.autoStartedMission) addcTimer.lastCueSec = -1;
        addcTimer.mode = 'mission';
        addcTimer.durationS = addcTimer.missionDurationS;
        addcTimer.autoStartedMission = true;
        addcTimer.elapsedS = fm.search_elapsed_s || 0;
        addcTimer.lastTickMs = performance.now();
        addcTimer.running = Boolean(fm.timer_active);
        addcTimer.completedFrozen = Boolean(fm.timer_completed);
        addcTimer.expired = Boolean(fm.timer_expired);
        addcTimer.stopLabel = fm.land_requested ? 'LAND REQUESTED'
          : missionState === 'EMERGENCY' ? 'PI STOPPED'
          : missionState === 'FAILSAFE' ? 'FAILSAFE'
          : addcTimer.expired ? 'TIME UP · RETURN' : 'RETURN TO START';
        if (justFinished && addcTimer.expired && addcTimer.lastCueSec !== 0) playTimerBeep(440, 240, 3, 100);
        else if (justFinished && missionState === 'MISSION_COMPLETE') playTimerBeep(988, 120, 2, 70);
      } else if (addcTimer.autoStartedMission) {
        addcTimer.autoStartedMission = false;
        resetAddcTimer();
      } else if (addcTimer.mode === 'idle') {
        addcTimer.durationS = addcTimer.missionDurationS;
      }
      renderAddcTimer();
    }

    function tickAddcTimer() {
      if (!addcTimer.running) return;
      const nowMs = performance.now();
      const dtS = Math.max(0, (nowMs - addcTimer.lastTickMs) / 1000.0);
      addcTimer.lastTickMs = nowMs;
      addcTimer.elapsedS += dtS;
      const remS = Math.max(0, addcTimer.durationS - addcTimer.elapsedS);
      const remInt = Math.ceil(remS);

      if (remInt !== addcTimer.lastCueSec) {
        addcTimer.lastCueSec = remInt;
        if (addcTimer.mode === 'prep') {
          if (remInt === 30) playTimerBeep(740, 100, 1);
          else if (remInt <= 5 && remInt >= 1) playTimerBeep(880, 60, 1);
          else if (remInt === 0) {
            addcTimer.running = false;
            addcTimer.prepDoneAlert = true;
            addcTimer.elapsedS = addcTimer.durationS;
            playTimerBeep(1046, 130, 3, 80);
          }
        } else if (addcTimer.mode === 'mission') {
          if (remInt === 60) playTimerBeep(784, 110, 2, 80);
          else if (remInt === 30) playTimerBeep(880, 120, 2, 70);
          else if (remInt <= 5 && remInt >= 1) playTimerBeep(988, 70, 1);
          else if (remInt === 0) {
            addcTimer.running = false;
            addcTimer.elapsedS = addcTimer.durationS;
            playTimerBeep(440, 240, 3, 100);
          }
        }
      }
      renderAddcTimer();
    }

    function renderAddcTimer() {
      const dur = Math.max(1, addcTimer.durationS || 300);
      const el = Math.max(0, Math.min(dur, addcTimer.elapsedS));
      const rem = Math.ceil(Math.max(0, dur - el));
      const pct = Math.max(0, Math.min(100, (el / dur) * 100));

      const card = document.getElementById('instTimerCard');
      const valEl = document.getElementById('instTimerVal');
      const maxEl = document.getElementById('instTimerMax');
      const remEl = document.getElementById('instTimerRem');
      const tBar = document.getElementById('instTimerBar');
      const btnStart = document.getElementById('btnTimerStart');
      const btnPrep = document.getElementById('btnTimerPrep');
      const topPill = document.getElementById('topTimerPill');

      valEl.textContent = fmtSec(rem);
      tBar.style.width = `${pct.toFixed(1)}%`;

      btnStart.disabled = btnPrep.disabled = document.getElementById('btnTimerReset').disabled = addcTimer.autoStartedMission;

      card.classList.remove('timer-urgent');
      btnStart.classList.remove('pulse');

      if (addcTimer.mode === 'prep') {
        maxEl.textContent = `PREP +${fmtSec(el)} / ${fmtSec(dur)}`;
        btnStart.textContent = 'Practice';
        btnStart.className = 'btn-start btn-xs' + (addcTimer.prepDoneAlert ? ' pulse' : '');
        btnPrep.className = 'btn-hold btn-xs';
        if (addcTimer.prepDoneAlert || rem <= 0) {
          remEl.textContent = 'PREP DONE!';
          remEl.className = 'inst-badge good mono';
          tBar.style.background = '#22c55e';
          topPill.textContent = 'PREP DONE';
          topPill.className = 'pill good mono';
        } else {
          remEl.textContent = '2:00 PREP';
          remEl.className = 'inst-badge warn mono';
          tBar.style.background = '#f59e0b';
          topPill.textContent = `PREP ${fmtSec(rem)}`;
          topPill.className = 'pill warn mono';
        }
        return;
      }

      btnPrep.className = 'btn-sec btn-xs';
      maxEl.textContent = `+${fmtSec(Math.floor(el))} / ${fmtSec(dur)}`;

      if (addcTimer.mode === 'idle') {
        btnStart.textContent = 'Practice';
        btnStart.className = 'btn-start btn-xs';
        remEl.textContent = `READY ${fmtSec(dur)}`;
        remEl.className = 'inst-badge mono';
        tBar.style.background = '#38bdf8';
        topPill.textContent = `ADDC ${fmtSec(dur)}`;
        topPill.className = 'pill mono';
      } else if (addcTimer.completedFrozen) {
        btnStart.textContent = 'Pi timer';
        btnStart.className = 'btn-start btn-xs';
        remEl.textContent = addcTimer.stopLabel;
        remEl.className = 'inst-badge warn mono';
        tBar.style.background = '#f59e0b';
        topPill.textContent = addcTimer.stopLabel;
        topPill.className = 'pill warn mono';
      } else if (rem <= 0) {
        btnStart.textContent = addcTimer.autoStartedMission ? 'Pi timer' : 'Practice';
        btnStart.className = 'btn-rtl btn-xs';
        remEl.textContent = 'TIME UP!';
        remEl.className = 'inst-badge danger mono';
        tBar.style.background = '#ef4444';
        card.classList.add('timer-urgent');
        topPill.textContent = 'TIME UP 00:00';
        topPill.className = 'pill danger pulse mono';
      } else {
        btnStart.textContent = addcTimer.autoStartedMission ? 'Pi timer' : (addcTimer.running ? 'Pause' : 'Resume');
        btnStart.className = (addcTimer.running ? 'btn-hold' : 'btn-start') + ' btn-xs';
        if (rem <= 30) {
          remEl.textContent = addcTimer.running ? 'FINAL 30s!' : 'PAUSED';
          remEl.className = 'inst-badge danger mono';
          tBar.style.background = '#ef4444';
          card.classList.add('timer-urgent');
          topPill.textContent = `ADDC ${fmtSec(rem)}`;
          topPill.className = 'pill danger pulse mono';
        } else if (rem <= 60) {
          remEl.textContent = addcTimer.running ? 'FINAL 60s' : 'PAUSED';
          remEl.className = 'inst-badge warn mono';
          tBar.style.background = '#f59e0b';
          topPill.textContent = `ADDC ${fmtSec(rem)}`;
          topPill.className = 'pill warn mono';
        } else {
          remEl.textContent = addcTimer.running ? (addcTimer.autoStartedMission ? 'MISSION LIVE' : 'PRACTICE') : 'PAUSED';
          remEl.className = 'inst-badge good mono';
          tBar.style.background = '#22c55e';
          topPill.textContent = `ADDC ${fmtSec(rem)}`;
          topPill.className = 'pill good mono';
        }
      }
    }

    function fmtAge(ageS) {
      if (ageS == null) return 'NO DATA';
      return `${Number(ageS).toFixed(1)}s`;
    }

    function updateRcBar(fillId, valId, usVal, checkFailsafe, rcAgeS, rcStale) {
      const fill = document.getElementById(fillId);
      const valEl = document.getElementById(valId);
      const ageStr = fmtAge(rcAgeS);
      if (rcAgeS == null || usVal == null) {
        valEl.textContent = 'STALE (NO DATA)';
        valEl.style.color = '#fca5a5';
        fill.style.width = '0%';
        fill.style.background = '#ef4444';
        return;
      }
      if (rcStale) {
        valEl.textContent = `STALE (${ageStr})`;
        valEl.style.color = '#fca5a5';
        fill.style.width = '0%';
        fill.style.background = '#ef4444';
        return;
      }
      if (usVal === 0 || usVal === 65535) {
        valEl.textContent = `${usVal} us (NO LINK, ${ageStr})`;
        valEl.style.color = '#fca5a5';
        fill.style.width = '0%';
        fill.style.background = '#ef4444';
        return;
      }
      valEl.textContent = `${usVal} us (${ageStr})`;
      const pct = Math.max(0, Math.min(100, ((usVal - 900) / 1200) * 100));
      fill.style.width = `${pct.toFixed(1)}%`;
      if (checkFailsafe && usVal < 975) {
        valEl.style.color = '#fca5a5';
        fill.style.background = '#ef4444';
      } else {
        valEl.style.color = '#e2e8f0';
        fill.style.background = checkFailsafe ? '#22c55e' : '#38bdf8';
      }
    }

    async function pollStatus() {
      const t0 = performance.now();
      let d = null;
      let rtt = 0;
      try {
        const res = await fetch('/api/status', {cache: 'no-store'});
        d = await res.json();
        rtt = Math.round(performance.now() - t0);
      } catch (netErr) {
        launchOnline = false;
        renderLaunch();
        const rttEl = document.getElementById('instRtt');
        rttEl.textContent = 'WIFI OFFLINE';
        rttEl.className = 'inst-badge danger mono';
        return;
      }

      try {
        if (latestState && d.timestamp_mono < latestState.timestamp_mono && launchOnline) return;
        latestState = d;
        launchOnline = rtt < 2000;
        clearTimeout(launchExpiry);
        launchExpiry = setTimeout(() => { launchOnline = false; renderLaunch(); }, 2000);
        renderLaunch();
        const tel = d.telemetry || {};
        const ages = tel.ages_s || {};
        const stale = tel.stale || {};

        // Topbar badges
        const sb = document.getElementById('stateBadge');
        sb.textContent = d.mission_state + (d.remote_hold_active ? ' (OPERATOR HOLD)' : (d.inspection_rejected ? ' (INSPECTION REJECTED)' : ''));
        sb.className = 'pill ' + (['FAILSAFE','EMERGENCY'].includes(d.mission_state) ? 'danger' : (['MISSION_COMPLETE','SEARCHING','QR_SCANNING','READY'].includes(d.mission_state) ? 'good' : 'warn'));

        const ab = document.getElementById('armBadge');
        if (stale.heartbeat) {
          ab.textContent = ages.heartbeat == null ? 'HB NO DATA' : `HB STALE ${fmtAge(ages.heartbeat)}`;
          ab.className = 'pill danger pulse';
        } else {
          ab.textContent = tel.armed ? 'ARMED' : 'DISARMED';
          ab.className = 'pill ' + (tel.armed ? 'danger pulse' : 'good');
        }

        const mb = document.getElementById('modeBadge');
        mb.textContent = stale.heartbeat ? `${tel.mode || 'UNKNOWN'} (STALE)` : (tel.mode || 'UNKNOWN');
        mb.className = 'pill ' + (stale.heartbeat ? 'danger' : (tel.mode === 'GUIDED' ? 'info' : (['RTL','LAND'].includes(tel.mode) ? 'danger' : '')));

        // Pi Health badge & under-voltage alert
        const sys = d.system || {};
        const piBadge = document.getElementById('piHealthBadge');
        const tempStr = sys.temp_c != null ? `${sys.temp_c.toFixed(0)}°C` : '--°C';
        const cpuStr = sys.cpu_percent != null ? `${sys.cpu_percent.toFixed(0)}%` : '--%';
        if (sys.under_voltage_now || sys.throttled_now) {
          piBadge.className = 'pill danger pulse';
          piBadge.textContent = `PI ${sys.under_voltage_now ? 'UNDER-VOLT' : 'THROTTLED'} ${sys.throttled_hex || ''} (${tempStr})`;
        } else if (sys.under_voltage_occurred || sys.throttled_occurred) {
          piBadge.className = 'pill warn';
          piBadge.textContent = `PI ${sys.under_voltage_occurred ? 'PAST DIP' : 'PAST THROTTLE'} ${sys.throttled_hex || ''} · ${tempStr}`;
        } else if (sys.temp_c != null && sys.temp_c >= 75) {
          piBadge.className = 'pill warn';
          piBadge.textContent = `PI HOT ${tempStr} · ${cpuStr}`;
        } else {
          piBadge.className = 'pill good';
          piBadge.textContent = `PI ${tempStr} · ${cpuStr}`;
        }

        // Instrument 1: Altitude (always shows age or STALE)
        const pos = tel.position || {};
        const fc = d.flight_config || {};
        const alt = pos.relative_alt_m;
        const altEl = document.getElementById('instAltVal');
        const altAge = ages.altitude;
        const altStale = Boolean(stale.altitude) || alt == null;
        if (alt == null || stale.altitude) {
          altEl.textContent = altAge == null ? 'NO DATA' : `STALE (${fmtAge(altAge)})`;
          altEl.className = 'inst-val mono stale';
        } else {
          altEl.textContent = `${alt.toFixed(2)} m`;
          altEl.className = 'inst-val mono';
        }
        const vz = pos.climb_rate_mps;
        const vzEl = document.getElementById('instVz');
        if (vz == null || stale.altitude) {
          vzEl.textContent = altAge == null ? 'STALE' : `STALE ${fmtAge(altAge)}`;
          vzEl.className = 'inst-badge danger mono';
        } else {
          const arrow = vz > 0.1 ? '↑' : (vz < -0.1 ? '↓' : '→');
          vzEl.textContent = `${arrow} ${vz >= 0 ? '+' : ''}${vz.toFixed(1)} m/s (${fmtAge(altAge)})`;
          vzEl.className = 'inst-badge mono ' + (Math.abs(vz) > 1.2 ? 'warn' : 'good');
        }
        const tgtAlt = pos.target_alt_m;
        document.getElementById('instAltTarget').textContent = tgtAlt != null ? `TGT ${tgtAlt.toFixed(1)}m` : 'TGT --';
        const minA = fc.min_altitude_m != null ? fc.min_altitude_m : 0;
        const maxA = fc.max_altitude_m != null ? fc.max_altitude_m : 20;
        document.getElementById('instAltSub').textContent =
          `Band ${fc.min_altitude_m ?? '--'}–${fc.max_altitude_m ?? '--'}m · Age ${fmtAge(altAge)}${altStale ? ' [STALE]' : ''}`;
        const altBar = document.getElementById('instAltBar');
        const altPct = alt != null && maxA > 0 ? Math.max(0, Math.min(100, (alt / maxA) * 100)) : 0;
        altBar.style.width = `${altPct.toFixed(1)}%`;
        altBar.style.background = (alt != null && (alt > maxA || (tel.armed && alt < minA))) ? '#ef4444' : '#38bdf8';
        const altTick = document.getElementById('instAltTick');
        if (tgtAlt != null && maxA > 0) {
          altTick.style.display = 'block';
          altTick.style.left = `${Math.max(0, Math.min(100, (tgtAlt / maxA) * 100)).toFixed(1)}%`;
        } else {
          altTick.style.display = 'none';
        }

        // Instrument 2: Distance & Geofence
        const fm = d.flight_metrics || {};
        const dHome = fm.distance_from_home_m;
        const dMax = fm.max_distance_from_home_m;
        const dTot = fm.total_distance_flown_m;
        const dBox = fm.distance_to_box_m;
        const dFence = fm.distance_to_fence_m;
        const distEl = document.getElementById('instDistHome');
        if (stale.local_pos) {
          distEl.textContent = ages.local_pos == null ? 'NO LOCAL POS' : `STALE (${fmtAge(ages.local_pos)})`;
          distEl.className = 'inst-val mono stale';
        } else {
          distEl.textContent = dHome == null ? `0.0 m (${fmtAge(ages.local_pos)})` : `${dHome.toFixed(1)} m`;
          distEl.className = 'inst-val mono';
        }
        const fBadge = document.getElementById('instFenceBadge');
        if (dFence == null || stale.local_pos) {
          fBadge.textContent = d.readiness.geofence_ok ? 'Fence · WAIT POS' : 'Fence UNSET';
          fBadge.className = 'inst-badge warn mono';
        } else {
          fBadge.textContent = `Fence ${dFence >= 0 ? '+' : ''}${dFence.toFixed(1)}m`;
          fBadge.className = 'inst-badge mono ' + (dFence <= 0 ? 'danger' : (dFence < 4 ? 'warn' : 'good'));
        }
        const bBadge = document.getElementById('instBoxDist');
        bBadge.textContent = dBox == null ? 'Box NONE' : `Box ${dBox.toFixed(1)}m`;
        bBadge.className = 'inst-badge mono ' + (dBox != null ? 'good' : '');
        document.getElementById('instDistSub').textContent =
          `Peak ${dMax == null ? '0.0' : dMax.toFixed(1)}m · Path ${dTot == null ? '0.0' : dTot.toFixed(1)}m · NED ${fmtAge(ages.local_pos)}`;

        // Instrument 3: Speed, Heading & Coverage
        const spd = pos.ground_speed_mps;
        const spdEl = document.getElementById('instSpeedVal');
        const attAge = ages.attitude;
        const navStale = Boolean(stale.attitude) && Boolean(stale.local_pos) && Boolean(stale.vfr_hud);
        if (spd == null || navStale) {
          spdEl.textContent = ages.local_pos == null && ages.vfr_hud == null ? 'NO DATA' : `STALE (${fmtAge(ages.local_pos ?? ages.vfr_hud)})`;
          spdEl.className = 'inst-val mono stale';
        } else {
          spdEl.textContent = `${spd.toFixed(1)} m/s`;
          spdEl.className = 'inst-val mono';
        }
        const hdgEl = document.getElementById('instHdg');
        if (pos.yaw_deg == null || stale.attitude) {
          hdgEl.textContent = stale.attitude ? `HDG STALE (${fmtAge(attAge)})` : 'HDG NO DATA';
          hdgEl.className = 'inst-badge danger mono';
        } else {
          hdgEl.textContent = `HDG ${Math.round(pos.yaw_deg)}° (${fmtAge(attAge)})`;
          hdgEl.className = 'inst-badge good mono';
        }
        const pl = d.map && d.map.planner;
        document.getElementById('instCovBadge').textContent = `COV ${pl ? pl.coverage_pct : '0'}%`;
        document.getElementById('instCovSub').textContent = pl ? `${pl.strategy} · ${pl.unobserved_cells}/${pl.total_cells} unseen · Pass ${pl.revisit_passes_done + 1}` : 'No active search plan';

        // Instrument 4: SAE ADDC 5-Minute Mission Timer
        syncAddcTimerFromBackend(fm, d.mission_state);

        // Instrument 5: Battery, GPS & Wi-Fi Link (never silent blanks — marks STALE with age)
        const bat = tel.battery || {};
        const bv = bat.voltage_v;
        const bp = bat.remaining_pct;
        const battEl = document.getElementById('instBattVal');
        const battAge = ages.battery;
        const voltageSample = (v, age) => v == null ? '--' : `${v.toFixed(3)} V (${fmtAge(age)})`;
        document.getElementById('diagBattery').textContent =
          `SYS_STATUS ${voltageSample(bat.sys_voltage_v, bat.sys_age_s)} | ` +
          `BATTERY_STATUS #0 ${voltageSample(bat.pack_voltage_v, bat.pack_age_s)} | ` +
          `Source ${bat.source || '--'} | Pi reserve ${bat.reserve_v ?? '--'} V`;
        if (stale.battery || bv == null) {
          battEl.textContent = battAge == null ? 'NO BATT DATA' : `STALE (${fmtAge(battAge)})`;
          battEl.className = 'inst-val mono stale';
        } else {
          battEl.textContent = `${bv.toFixed(2)} V${bp == null ? '' : ' (' + bp + '%)'}`;
          battEl.className = 'inst-val mono';
        }
        const cellEl = document.getElementById('instBattCell');
        if (stale.battery || bat.per_cell_v == null) {
          cellEl.textContent = `STALE (${fmtAge(battAge)})`;
          cellEl.className = 'inst-badge danger mono';
        } else {
          cellEl.textContent = `${bat.per_cell_v.toFixed(2)} V/c (${fmtAge(battAge)})`;
          const resCell = bat.reserve_cell_v || 3.5;
          cellEl.className = 'inst-badge mono ' + (bat.per_cell_v <= resCell ? 'danger' : (bat.per_cell_v <= resCell + 0.15 ? 'warn' : 'good'));
        }
        const rttEl = document.getElementById('instRtt');
        rttEl.textContent = `WIFI ${rtt}ms`;
        rttEl.className = 'inst-badge mono ' + (rtt > 150 ? 'warn' : 'good');
        const g = tel.gps || {};
        const gpsAge = ages.gps;
        const hdopStr = g.hdop != null ? ` HDOP ${g.hdop}` : '';
        document.getElementById('instLinkSub').textContent =
          (stale.gps ? `GPS STALE (${fmtAge(gpsAge)}): ` : `GPS ${fmtAge(gpsAge)}: `) +
          `${g.fix_type_name || 'NO_GPS'} (${g.satellites_visible ?? 0} sat)${hdopStr}`;

        // RC Bars & Arming Cockpit
        const rc = tel.rc;
        const ch3 = rc ? rc.ch3_thr_us : null;
        const ch5 = rc ? rc.ch5_mode_us : null;
        updateRcBar('rcCh3Fill', 'rcCh3Val', ch3, true, ages.rc, Boolean(stale.rc));
        updateRcBar('rcCh5Fill', 'rcCh5Val', ch5, false, ages.rc, Boolean(stale.rc));

        // Highlight active manual mode button
        document.getElementById('btnModeStab').classList.toggle('btn-mode-active', tel.mode === 'STABILIZE');
        document.getElementById('btnModeAltHold').classList.toggle('btn-mode-active', tel.mode === 'ALT_HOLD');
        document.getElementById('btnModeLoiter').classList.toggle('btn-mode-active', tel.mode === 'LOITER');

        const armBanner = document.getElementById('armStatusBanner');
        if (stale.heartbeat) {
          armBanner.className = 'banner alert mono';
          armBanner.textContent = 'Pixhawk heartbeat missing or stale. Verify the aircraft directly.';
        } else if (tel.armed) {
          armBanner.className = 'banner found mono';
          armBanner.textContent = `ARMED in ${tel.mode}. Keep clear of propellers. Disarm only after touchdown.`;
        } else if (stale.rc) {
          armBanner.className = 'banner alert mono';
          armBanner.textContent = `RC TELEMETRY STALE (${fmtAge(ages.rc)}): requesting RC_CHANNELS (65) via MAVLink...`;
        } else if (rc && (ch3 === 0 || ch3 === 65535)) {
          armBanner.className = 'banner alert mono';
          armBanner.textContent = `RC FAILSAFE CAUSE: Pixhawk sees CH3=${ch3} (no RC link on RCIN! Check FlySky RX bind, PPM/iBUS/SBUS port & RX power).`;
        } else if (rc && ch3 != null && ch3 > 0 && ch3 < 975) {
          armBanner.className = 'banner alert mono';
          armBanner.textContent = `Low RC throttle signal (${ch3} µs). Check the RC link and calibration before arming.`;
        } else if (tel.required_fresh_ok === false && tel.stale_reasons && tel.stale_reasons.length > 0) {
          armBanner.className = 'banner alert mono';
          armBanner.textContent = `STALE TELEMETRY BLOCKING START: ${tel.stale_reasons.join(', ')}`;
        } else {
          armBanner.className = 'banner mono';
          const rcNote = rc ? `CH3=${ch3}us CH5=${ch5}us (${fmtAge(ages.rc)})` : 'RC waiting';
          armBanner.textContent = `DISARMED in ${tel.mode}. ${rcNote}. Keep the RC pilot ready.`;
        }

        // Pre-flight readiness matrix
        const rd = d.readiness;
        if (rd) {
          const mkPill = (label, ok, warnOnly = false) =>
            `<span class="pill ${ok ? 'good' : (warnOnly ? 'warn' : 'danger')}">${ok ? 'OK' : (warnOnly ? 'WAIT' : 'CHECK')}: ${label}</span>`;
          document.getElementById('readinessPanel').innerHTML = [
            mkPill('Pixhawk', rd.heartbeat_ok),
            mkPill(`Mode ${rd.mode}`, rd.indoor_mode_ok || rd.mode === 'GUIDED', true),
            mkPill('RC TX', rd.rc_ok),
            mkPill('Battery', rd.battery_ok),
            mkPill(`Cam/${rd.detector_backend} ${rd.camera_pitch_deg}°`, rd.camera_ok),
            mkPill('GPS/EKF (Outdoors)', rd.gps_ok && rd.ekf_ok, true),
            mkPill('Geofence+QR', rd.geofence_ok && rd.qr_rule_ok, true),
          ].join('');
          const rp = document.getElementById('readyStatePill');
          const rh = document.getElementById('readinessHint');
          if (d.map.drone_inside_safe === false && !tel.armed) {
            rp.className = 'pill danger'; rp.textContent = 'OUTSIDE SAFE INSET';
            rh.style.color = '#fca5a5';
            rh.textContent = 'Check the saved grid and launch location. Start is blocked outside the safe inset.';
          } else if (rd.outdoor_ready) {
            rp.className = 'pill good'; rp.textContent = 'OUTDOOR READY';
            rh.style.color = '#86efac';
            rh.textContent = 'Start Mission is a separate action. Use it only when ready to begin the search from a stable GUIDED hover.';
          } else if (rd.indoor_ready) {
            rp.className = 'pill info'; rp.textContent = 'INDOOR READY';
            rh.style.color = '#93c5fd';
            rh.textContent = 'Remove propellers for bench checks. Web launch requires GPS and an aligned geofence.';
          } else {
            rp.className = 'pill danger'; rp.textContent = 'CHECK ITEMS';
            rh.style.color = '#fbbf24';
            rh.textContent = rd.prearm_warning || 'Resolve the highlighted checks before arming. Remove propellers for bench checks.';
          }
        }

        // Vision & QR
        document.getElementById('stateReason').textContent = 'Status: ' + d.status_reason;
        const off = d.vision.ground_offset_m;
        const lockPill = document.getElementById('lockPill');
        lockPill.style.display = d.vision.box_coord_locked ? 'inline-flex' : 'none';
        const readingQr = d.mission_state === 'QR_SCANNING';
        lockPill.textContent = readingQr ? 'READING QR' : d.vision.target_visible ? 'COORD LOCKED' : 'LAST SEEN';
        lockPill.className = 'pill ' + (readingQr ? 'info' : d.vision.target_visible ? 'good' : 'warn');
        const cFps = d.vision.camera_fps != null ? d.vision.camera_fps.toFixed(1) : '--';
        const sFps = d.vision.stream_fps != null ? d.vision.stream_fps.toFixed(1) : '--';
        const yFps = d.vision.yolo_fps != null ? d.vision.yolo_fps.toFixed(1) : '--';
        const camInfo = d.camera || {};
        const expTag = camInfo.exposure_us != null ? ` | Exp ${camInfo.exposure_us}us G${camInfo.analogue_gain ?? '--'}` : '';
        const sharpTag = camInfo.sharpness_last != null ? ` | Sharp ${Math.round(camInfo.sharpness_last)}` : '';
        document.getElementById('visionLine').textContent =
          `FPS: cam ${cFps} / stream ${sFps} / yolo ${yFps}${expTag}${sharpTag} | Box: ${d.vision.box_hits}/${d.vision.box_window} (${d.vision.box_confidence ?? '--'}) | ` +
          `Pitch ${d.vision.camera_pitch_deg ?? 0}° | Offset: ${off ? `fwd=${off.forward_m}m right=${off.right_m}m` : 'none'}`;

        const qb = document.getElementById('qrBanner');
        const inspection = d.inspection;
        const center = d.map?.target_box_ne;
        const signals = [
          center && ('Box N ' + center[0] + ' E ' + center[1] + ' m'),
          center && ('Range ' + (fm.distance_to_box_m ?? '--') + ' m'),
          center && inspection && ('Orbit ' + inspection.orbit_deg + ' / 720 deg'),
          inspection?.depression_deg != null && ('QR depression ' + inspection.depression_deg.toFixed(1)
             + ' deg / ' + inspection.projected_px.toFixed(0) + ' px'),
          inspection && ('RTL ' + inspection.rtl), inspection?.rtl_check,
          fm.stop_source, 'FC ' + tel.mode, !tel.required_fresh_ok && 'STALE TELEMETRY',
          d.first_start_blocker && 'First start rejection ' + d.first_start_blocker.reason,
          fm.boundary_inhibit && 'BOUNDARY INHIBIT',
          'Fence outer ' + (fm.outer_distance_m ?? '--') + ' m / inner ' + (dFence ?? '--') + ' m',
          'Preview frames ' + (d.qr.preview_scans ?? 0), 'Mission bursts ' + d.qr.qr_attempts,
          d.qr.preview_detail?.stage && 'Preview ' + Object.entries(d.qr.preview_detail)
            .filter(([key,value]) => value != null && value !== false)
            .map(([key,value]) => key + ' ' + value).join(' / '),
          d.qr.last_gate, 'Stale frames ' + (d.qr.stale_frames ?? 0),
          ...Object.entries(d.qr.vision || {}).filter(([k,v]) => v != null)
            .map(([k,v]) => k.replaceAll('_',' ') + ' ' + JSON.stringify(v)),
          d.qr.trace && 'Trace drops ' + d.qr.trace.dropped
        ];
        document.getElementById('scanDiagnostics').textContent = signals.filter(Boolean).join(' | ');
        if (d.qr.two_digit_code) {
          qb.className = 'banner found mono';
          const saveStatus = d.qr.save_failed ? 'SAVE FAILED' : d.qr.saved_result_id == null ? 'SAVING' : `SAVED #${d.qr.saved_result_id}`;
          const chip = document.createElement('span');
          chip.className = 'qr-code-chip';
          chip.textContent = d.qr.two_digit_code;
          qb.replaceChildren(chip, 'MISSION QR ' + saveStatus + ' (raw=' + (d.qr.decoded_text || '') + ')');
        } else if (center && inspection?.depression_deg != null) {
          qb.className = 'banner mono';
          qb.textContent = d.status_reason + ' | Mission bursts ' + d.qr.qr_attempts;
        } else if (d.qr.step_altitudes_m?.length && ['BOX_DETECTED', 'TARGET_ALIGNMENT', 'QR_SCANNING', 'RESULT_VALIDATION'].includes(d.mission_state)) {
          qb.className = 'banner mono';
          const heights = d.qr.step_altitudes_m, index = d.qr.step_index;
          const log = d.qr.attempt_log || [], last = log[log.length - 1];
          const detail = last ? `Last frame at ${last.altitude_m} m · ${last.outcome} · ${last.decoder || last.stream} · ${last.ppm ?? '--'} px/module · sharpness ${last.blur}` : (readingQr ? 'Capturing box crop' : 'Waiting for scan position');
          qb.textContent = `${lockPill.textContent} · Scan ${index + 1}/${heights.length} at ${heights[index].toFixed(2)} m | ${detail}`;
        } else if (d.qr_batch_status && ['SUCCESS_VERIFIED', 'SUCCESS_SINGLE_IMAGE'].includes(d.qr_batch_status.verification_status) && d.qr_batch_status.decoded_payload) {
          qb.className = 'banner found mono';
          qb.textContent = `QR STATUS: DECODED (${d.qr_batch_status.verification_status}) | PAYLOAD: ${d.qr_batch_status.decoded_payload} | SOURCE SEQUENCE: ${d.qr_batch_status.global_sequence || '--'} | PROCESSING TIME: ${Math.round(d.qr_batch_status.processing_time_ms || 0)} ms`;
        } else if (d.qr_batch_status && ['QUEUED', 'PROCESSING'].includes(d.qr_batch_status.verification_status)) {
          qb.className = 'banner mono';
          qb.textContent = `QR STATUS: DECODING SAVED IMAGE | BUFFER: ${d.qr_batch_status.buffer_count || 0}/${d.qr_batch_status.buffer_capacity || 30} | ${d.qr_batch_status.images_processed || 0}/${d.qr_batch_status.images_captured || 0} processed | queue=${d.qr_batch_status.queue_len || 0}`;
        } else if (d.qr_batch_status && ['AMBIGUOUS_RESULT', 'QR_DETECTED_NOT_DECODED', 'QR_NOT_FOUND', 'PROCESSING_TIMEOUT', 'PROCESSING_FAILED'].includes(d.qr_batch_status.verification_status)) {
          qb.className = 'banner mono';
          qb.textContent = `QR STATUS: DECODING FAILED (${d.qr_batch_status.verification_status}) | REASON: ${d.qr_batch_status.failure_reason || 'none'}`;
        } else if (d.qr_batch_status && d.qr_batch_status.capture_trigger_state === 'INSPECTION_REJECTED') {
          const rj = d.qr_batch_status.inspection_rejected || d.inspection_rejected || {};
          qb.className = 'banner warn mono';
          qb.textContent = `QR STATUS: INSPECTION REJECTED (${rj.target_id || 'target'}) | CLEARANCE: ${rj.inner_clearance_m ?? '--'}m / REQ: ${rj.required_clearance_m ?? '--'}m | ${rj.reason || 'geofence'} | BUFFER: ${d.qr_batch_status.buffer_count || 0}/${d.qr_batch_status.buffer_capacity || 30}`;
        } else if (d.qr_batch_status && d.qr_batch_status.capture_trigger_state === 'ROLLING_CAPTURE_ACTIVE') {
          qb.className = 'banner mono';
          qb.textContent = `QR STATUS: ROLLING CAPTURE ACTIVE | BUFFER: ${d.qr_batch_status.buffer_count}/${d.qr_batch_status.buffer_capacity} | LATEST PHOTO: ${d.qr_batch_status.global_sequence} | REPLACED SLOT: ${d.qr_batch_status.replaced_slot ? String(d.qr_batch_status.replaced_slot).padStart(2, '0') : '--'}`;
        } else if (d.mission_state === 'QR_SCANNING') {
          qb.className = 'banner mono';
          const cd = d.qr_batch_status?.capture_diag || {};
          const unsat = Array.isArray(cd.unsatisfied_conditions) && cd.unsatisfied_conditions.length ? ` | WAIT: ${cd.unsatisfied_conditions.join(', ')}` : '';
          const werr = cd.last_worker_error ? ` | ERR: ${cd.last_worker_error}` : '';
          qb.textContent = `QR STATUS: ${cd.capture_ready ? 'CAPTURING' : 'ALIGNING/SETTLING'} | BUFFER: ${d.qr_batch_status?.buffer_count || 0}/${d.qr_batch_status?.buffer_capacity || 30} (bursts=${d.qr.qr_attempts})${unsat}${werr}`;
        } else if (d.qr_batch_status && d.qr_batch_status.capture_trigger_state === 'STABILIZING') {
          qb.className = 'banner mono';
          qb.textContent = `QR STATUS: STABILIZING | BUFFER: ${d.qr_batch_status.buffer_count || 0}/${d.qr_batch_status.buffer_capacity || 30}`;
        } else if (['BOX_DETECTED', 'TARGET_LOCK', 'TARGET_ALIGNMENT', 'TARGET_APPROACH', 'ORBIT_1', 'ORBIT_2', 'CENTER_REFINEMENT', 'QR_VIEWPOINT_CALCULATION'].includes(d.mission_state)) {
          qb.className = 'banner mono';
          qb.textContent = `QR STATUS: WAITING FOR INSPECTION VIEWPOINT | BUFFER: ${d.qr_batch_status?.buffer_count || 0}/${d.qr_batch_status?.buffer_capacity || 30}`;
        } else if (d.qr_batch_status && d.qr_batch_status.capture_trigger_state === 'BOX_CONFIRMED') {
          const gate = d.qr_batch_status.navigation_ready ? 'READY' : `APPROACH BLOCKED (${d.qr_batch_status.approach_gate_reason || 'safety_gate'})`;
          qb.className = 'banner mono';
          qb.textContent = `QR STATUS: BOX CONFIRMED | ${gate} | BUFFER: ${d.qr_batch_status.buffer_count || 0}/${d.qr_batch_status.buffer_capacity || 30}`;
        } else if (d.qr.live_qr_text) {
          qb.className = 'banner mono';
          qb.textContent = 'BURST RESULT | ' + d.qr.live_qr_text + ' | ' + (d.qr.live_qr_note || '');
        } else {
          qb.className = 'banner mono';
          qb.textContent = `QR MODE: BURST CAPTURE ONLY | QR STATUS: WAITING FOR BOX | BUFFER: ${d.qr_batch_status?.buffer_count || 0}/${d.qr_batch_status?.buffer_capacity || 30}`;
        }

        // Command enable/disable gating
        const ac = d.allowed_commands;
        showCommandStatus(d);
        document.getElementById('btnStart').title = d.start_blocker || 'Start search and Pi timer';
        document.getElementById('btnModeStab').disabled = !ac.set_manual_mode;
        document.getElementById('btnModeAltHold').disabled = !ac.set_manual_mode;
        document.getElementById('btnModeLoiter').disabled = !ac.set_manual_mode;
        document.getElementById('btnStart').disabled = !ac.start_mission;
        document.getElementById('btnHold').disabled = !ac.hold;
        document.getElementById('btnResume').disabled = !ac.resume;
        document.getElementById('btnReturnGuided').disabled = !ac.return_guided;
        document.getElementById('btnRtl').disabled = !ac.rtl;
        document.getElementById('btnLandNow').disabled = !ac.land_now;

        const lockB = document.getElementById('fenceLockBadge');
        lockB.textContent = ac.set_geofence ? 'EDITABLE (DISARMED)' :
          (d.mission_state === 'EMERGENCY' ? 'PI CONTROL STOPPED' : (tel.armed ? 'LOCKED IN FLIGHT' : 'LOCKED'));
        lockB.className = 'pill ' + (ac.set_geofence ? 'good' : 'danger');
        ['btnSaveCircle','btnSavePoly','btnSaveGrid','btnSaveGridCells','btnSaveFlightCfg','btnQuickGpsFence'].forEach(id => {
          document.getElementById(id).disabled = !ac.set_geofence;
        });
        if (!gridCellsLoadedOnce && d.map && d.map.boundary && d.map.boundary.grid_meta) {
          const gm = d.map.boundary.grid_meta;
          gridCellsLoadedOnce = true;
          if (gm.cell_size_m === 5 || gm.cell_size_m === 10) {
            gridCellSizeM = gm.cell_size_m;
            document.getElementById('gridCellSize').value = String(gm.cell_size_m);
          }
          if (Array.isArray(gm.cells)) {
            selectedGridCells.clear();
            gm.cells.forEach(pair => {
              if (Array.isArray(pair) && pair.length === 2) {
                selectedGridCells.set(cellKey(pair[0], pair[1]), [pair[0], pair[1]]);
              }
            });
            validateGridCellsClient();
          }
        }

        const cfgLock = document.getElementById('cfgLockBadge');
        cfgLock.textContent = lockB.textContent;
        cfgLock.className = 'pill ' + (ac.set_geofence ? 'good' : 'danger');

        // Populate Flight Limits once + update setup pending badge
        if (fc) {
          if (!cfgPopulatedOnce) {
            cfgPopulatedOnce = true;
            if (fc.max_horizontal_speed_mps != null) document.getElementById('cfgMaxH').value = fc.max_horizontal_speed_mps;
            if (fc.search_speed_mps != null) document.getElementById('cfgSearchSpd').value = fc.search_speed_mps;
            if (fc.max_vertical_speed_mps != null) document.getElementById('cfgMaxV').value = fc.max_vertical_speed_mps;
            if (fc.boundary_margin_m != null) document.getElementById('cfgMargin').value = fc.boundary_margin_m;
            if (fc.min_altitude_m != null) document.getElementById('cfgMinAlt').value = fc.min_altitude_m;
            if (fc.search_altitude_m != null) document.getElementById('cfgSearchAlt').value = fc.search_altitude_m;
            if (fc.max_altitude_m != null) document.getElementById('cfgMaxAlt').value = fc.max_altitude_m;
            if (fc.qr_scan_altitude_m != null) document.getElementById('cfgQrAlt').value = fc.qr_scan_altitude_m;
            if (fc.max_search_time_s != null) document.getElementById('cfgMaxTime').value = fc.max_search_time_s;
            if (fc.camera_pitch_deg != null) document.getElementById('cfgCamPitch').value = fc.camera_pitch_deg;
            if (fc.search_algorithm != null) document.getElementById('cfgSearchAlgo').value = fc.search_algorithm;
            if (fc.qr_regex != null) document.getElementById('cfgQrRegex').value = fc.qr_regex;
            if (fc.qr_capture_group != null) document.getElementById('cfgQrGroup').value = fc.qr_capture_group;
            document.getElementById('cfgQrCase').value = fc.qr_case_sensitive === false ? 'false' : 'true';
            if (fc.example_payload != null) document.getElementById('cfgQrSample').value = fc.example_payload;
          }
          const items = fc.pending_items || [];
          const setupPill = document.getElementById('setupPendingPill');
          if (items.length === 0) {
            setupPill.className = 'pill good';
            setupPill.textContent = 'OK';
          } else {
            setupPill.className = 'pill warn';
            setupPill.textContent = `${items.length} pending`;
          }
          const pend = document.getElementById('setupPendingBanner');
          if (items.length === 1 && items[0] === 'geofence boundary is not configured') {
            pend.style.display = 'block';
            pend.className = 'banner';
            pend.style.color = '#93c5fd';
            pend.textContent = 'Autonomous Standby: Field geofence not set yet (manual FlySky TX arming & STABILIZE/ALT_HOLD work right now). Outdoors, click "Quick 40m Fence at Drone GPS" on the Live Map tab.';
          } else if (items.length > 0) {
            pend.style.display = 'block';
            pend.className = 'banner alert';
            pend.textContent = 'Still needed before READY: ' + items.join(' | ');
          } else {
            pend.style.display = 'none';
          }
        }

        // Pre-Flight GO / NO-GO checklist (11 checks)
        const pf = d.preflight;
        if (pf && Array.isArray(pf.checks)) {
          const pfPill = document.getElementById('preflightTabPill');
          const pfBanner = document.getElementById('preflightOverallBanner');
          if (pf.overall_go) {
            pfPill.className = 'pill good';
            pfPill.textContent = `GO ${pf.go_count}/${pf.total_checks}`;
            pfBanner.className = 'banner found mono';
            pfBanner.textContent = `All ${pf.total_checks} preflight checks passed. Verify Pixhawk and RC status before flight.`;
          } else {
            pfPill.className = 'pill danger';
            pfPill.textContent = `NO-GO (${pf.no_go_count})`;
            pfBanner.className = 'banner alert mono';
            pfBanner.textContent = `NO-GO — ${pf.no_go_count} OF ${pf.total_checks} CHECKS REQUIRE ATTENTION`;
          }
          document.getElementById('preflightTableBody').innerHTML = pf.checks.map(item => {
            const pillCls = item.go ? 'pill good' : 'pill danger';
            const pillTxt = item.go ? 'GO' : 'NO-GO';
            const lbl = String(item.label || item.id).replace(/</g, '&lt;');
            const det = String(item.detail || '--').replace(/</g, '&lt;');
            return `<tr style="border-bottom:1px solid #16212e;">
              <td style="padding:6px 8px;font-weight:700;">${lbl}</td>
              <td style="padding:6px 8px;"><span class="${pillCls}">${pillTxt}</span></td>
              <td class="mono" style="padding:6px 8px;color:var(--muted);">${det}</td>
            </tr>`;
          }).join('');
        }

        // Diagnostics Tab
        document.getElementById('diagPi').textContent =
          `CPU ${cpuStr} | Temp ${tempStr} | Power ${sys.throttled_hex || 'n/a'} ${sys.under_voltage_now || sys.under_voltage_occurred ? '(CHECK 5V)' : sys.throttled_now || sys.throttled_occurred ? '(THROTTLING FLAG)' : ''}`;
        const prof = camInfo.profile || camInfo.backend || 'camera';
        const fbNote = camInfo.fallback_reason ? ` | FB: ${camInfo.fallback_reason}` : '';
        document.getElementById('diagCam').textContent =
          `${prof} @ ${cFps}fps | Exp ${camInfo.exposure_us ?? '--'}us G${camInfo.analogue_gain ?? '--'} | Luma ${camInfo.mean_luma ?? '--'}${fbNote}`;
        document.getElementById('diagDet').textContent =
          `${rd ? rd.detector_backend : '--'} @ ${yFps}fps | Locked: ${d.vision.box_coord_locked ? 'YES' : 'NO'} | Trail: ${(d.map && d.map.flight_trail) ? d.map.flight_trail.length : 0} pts`;
        const staleTags = Object.keys(stale).filter(k => stale[k]);
        document.getElementById('diagPx').textContent =
          `HB ${fmtAge(ages.heartbeat)} | EKF ${d.telemetry.ekf_detail || 'WAIT'} | HDOP ${g.hdop ?? '--'} | Stale: ${staleTags.length ? staleTags.join(',') : 'none'}`;

        // Event log
        const rows = [];
        if (d.last_start_blocker) {
          rows.push(`<div class="log-tr">[LAST START BLOCKER] ${d.last_start_blocker.replace(/</g,'&lt;')}</div>`);
        }
        if (d.start_result && !d.start_result.startsWith('Start Mission accepted')) {
          rows.push(`<div class="log-tr">[START] ${d.start_result.replace(/</g,'&lt;')}</div>`);
        }
        for (const t of (d.transitions || []).slice().reverse()) {
          rows.push(`<div class="log-tr">[t=+${t.t_mono}s] ${String(t.from).replace(/</g,'&lt;')} -&gt; ${String(t.to).replace(/</g,'&lt;')}: ${String(t.reason).replace(/</g,'&lt;')}</div>`);
        }
        for (const s of (d.telemetry.statustext_recent || []).slice().reverse()) {
          rows.push(`<div class="log-px">[PIXHAWK] ${String(s).replace(/</g,'&lt;')}</div>`);
        }
        document.getElementById('logCountPill').textContent = String(rows.length);
        document.getElementById('logBox').innerHTML = rows.join('') || 'No events yet.';

        drawMap();
      } catch (uiErr) {
        console.error('Web GCS UI render error:', uiErr);
        const cs = document.getElementById('cmdStatus');
        if (cs) {
          cs.textContent = 'UI Render Error: ' + String(uiErr);
          cs.style.color = '#fca5a5';
        }
      }
    }

    renderAddcTimer();
    setInterval(tickAddcTimer, 200);
    setInterval(pollStatus, 250);
    pollStatus();
  </script>
</body>
</html>
"""
