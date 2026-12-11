"""Interactive HTML5 7-Stage Case 05 SEM Image Formation Animation Builder.

Consumes real un-clamped per-electron life-history trajectories, material interface
crossings, 3D detector bounding boxes, and literal ``+1`` single-electron pixel count
data from ``case05_animation_payload.json.gz`` (or reconstructed HDF5 bundles) to
render a self-contained single-file educational & scientific animation webpage.
"""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
from typing import Any

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VSEM_EB_SS Case 05 — 單電子完整生命史、介面穿越與 +1 計數成像動畫</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #08101c;
      --card: #0f1b2e;
      --card2: #16253f;
      --border: #2a3f62;
      --fg: #e8eef7;
      --muted: #98aec9;
      --primary: #38bdf8;
      --primary-fg: #061424;
      --gold: #f5b942;
      --green: #34d399;
      --pink: #f472b6;
      --purple: #a78bfa;
      --red: #f87171;
    }
    html.light {
      color-scheme: light;
      --bg: #f1f5f9;
      --card: #ffffff;
      --card2: #e2e8f0;
      --border: #cbd5e1;
      --fg: #0f172a;
      --muted: #475569;
      --primary: #0284c7;
      --primary-fg: #ffffff;
      --gold: #b45309;
      --green: #059669;
      --pink: #db2777;
      --purple: #7c3aed;
      --red: #dc2626;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 12px 16px 24px 16px;
      background: var(--bg);
      color: var(--fg);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", sans-serif;
      font-size: 13px;
      line-height: 1.45;
    }
    .header-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 14px;
      margin-bottom: 10px;
    }
    .header-title { font-size: 16px; font-weight: 700; color: var(--fg); }
    .header-sub { font-size: 12px; color: var(--muted); font-family: monospace; margin-top: 2px; }
    .controls-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px 12px;
      margin-bottom: 10px;
    }
    button, select {
      background: var(--card2);
      color: var(--fg);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 5px 10px;
      font-size: 12px;
      cursor: pointer;
    }
    button.active {
      background: var(--primary);
      color: var(--primary-fg);
      border-color: var(--primary);
      font-weight: 700;
    }
    button:hover, select:hover { border-color: var(--primary); }
    .stage-tabs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
    .stage-tab { padding: 6px 10px; border-radius: 8px; }
    .main-grid {
      display: grid;
      grid-template-columns: minmax(640px, 1.55fr) minmax(360px, 1fr);
      gap: 12px;
      align-items: start;
    }
    @media (max-width: 1180px) {
      .main-grid { grid-template-columns: 1fr; }
    }
    .panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
    }
    canvas { display: block; width: 100%; height: auto; border-radius: 8px; }
    .pill-row { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; }
    .info-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 6px;
      margin-top: 8px;
    }
    .stat-box {
      background: var(--card2);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 6px 8px;
    }
    .stat-label { font-size: 11px; color: var(--muted); }
    .stat-val { font-size: 13px; font-weight: 700; font-family: monospace; color: var(--primary); }
    .bio-wrap {
      margin-top: 12px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
    }
    .bio-header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 8px;
    }
    .table-scroll {
      max-height: 270px;
      overflow: auto;
      border: 1px solid var(--border);
      border-radius: 8px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-family: monospace;
      font-size: 11.5px;
    }
    th, td {
      padding: 5px 8px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      white-space: nowrap;
    }
    th {
      position: sticky;
      top: 0;
      background: var(--card2);
      color: var(--primary);
      z-index: 1;
    }
    tr.ic-row { background: rgba(245, 185, 66, 0.14); font-weight: 600; }
    tr.term-row { background: rgba(52, 211, 153, 0.14); font-weight: 600; }
    .ticker-box {
      margin-top: 8px;
      background: var(--card2);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 6px 8px;
      font-family: monospace;
      font-size: 11px;
      max-height: 110px;
      overflow: auto;
    }
    .formula-box {
      margin-top: 8px;
      background: var(--card2);
      border-left: 3px solid var(--gold);
      border-radius: 6px;
      padding: 8px 10px;
      font-family: monospace;
      font-size: 11.5px;
      white-space: pre-wrap;
    }
  </style>
</head>
<body>
  <div class="header-bar">
    <div>
      <div class="header-title">VSEM_EB_SS Case 05 (6T-SRAM MEOL) · 完整電子生命史 × 真實 3D 腔體投影 × 單電子 (+1) 逐顆成像</div>
      <div class="header-sub" id="metaSub">Loading dataset...</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <button id="btnThemeToggle">切換淺/深色</button>
    </div>
  </div>

  <div class="controls-row">
    <button id="btnPlayPause" class="active">⏸ 暫停</button>
    <button id="btnRestart">⏮ 重播</button>
    <span style="color:var(--muted);">速度</span>
    <button class="speed-btn" data-speed="0.5">0.5×</button>
    <button class="speed-btn active" data-speed="1">1×</button>
    <button class="speed-btn" data-speed="2">2×</button>
    <input id="timeSlider" type="range" min="0" max="42" step="0.05" value="0" style="width:210px;" />
    <span id="timeReadout" style="font-family:monospace;font-weight:700;">00.0s / 42.0s</span>
    <span style="margin-left:8px;color:var(--muted);">工作條件</span>
    <select id="condSelect"></select>
    <span style="color:var(--muted);">探測器視角</span>
    <select id="viewSelect">
      <option value="InLens_Total">In-Lens / TTL (全頻譜)</option>
      <option value="InLens_SE">In-Lens SE (&le;50 eV)</option>
      <option value="InLens_BSE_50V">In-Lens BSE (&gt;50 eV)</option>
      <option value="ETD">ETD 側向閃爍體 (+220 V)</option>
      <option value="BSE_Annular">4Q 環形 BSE (A+B+C+D)</option>
      <option value="BSE_Low">低角 BSE (Front/Rear)</option>
      <option value="All_Detected">All Detected 總計數</option>
    </select>
  </div>

  <div class="stage-tabs" id="stageTabs"></div>

  <div class="main-grid">
    <div class="panel">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
        <div class="pill-row" id="speciesPills"></div>
        <div style="display:flex;gap:6px;align-items:center;">
          <button id="btnZoomToggle">視角：全腔體 (z=−145..+360 nm)</button>
        </div>
      </div>
      <canvas id="stageCanvas" width="960" height="580"></canvas>
      <div id="narrativeBox" style="margin-top:8px;font-size:12.5px;color:var(--fg);"></div>
      <div id="formulaBox" class="formula-box"></div>
    </div>

    <div class="panel">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;gap:6px;flex-wrap:wrap;">
        <strong style="color:var(--primary);">右圖：單電子 (+1 計數) 逐顆累加 SEM 監視器</strong>
        <div style="display:flex;gap:5px;">
          <button id="btnCountReplay" class="active">+1 逐電子累積回放</button>
          <button id="btnScaleMode">顯示：原始整數計數 (+N e⁻)</button>
        </div>
      </div>
      <canvas id="semMonitorCanvas" width="448" height="448" style="cursor:crosshair;border:1px solid var(--border);"></canvas>
      <div class="info-grid">
        <div class="stat-box"><div class="stat-label">累積影格數</div><div class="stat-val" id="statFrames">—</div></div>
        <div class="stat-box"><div class="stat-label">總累加命中電子</div><div class="stat-val" id="statHits">—</div></div>
        <div class="stat-box"><div class="stat-label">選定像素原始計數</div><div class="stat-val" id="statPixCount">—</div></div>
        <div class="stat-box"><div class="stat-label">像素物理座標</div><div class="stat-val" id="statPixNm">—</div></div>
      </div>
      <div style="margin-top:8px;display:grid;grid-template-columns:1fr 1fr;gap:8px;">
        <div>
          <div style="font-size:11px;color:var(--muted);margin-bottom:3px;" id="zoomTitle">7×7 局部整數計數矩陣</div>
          <canvas id="zoomGridCanvas" width="280" height="175" style="border:1px solid var(--border);"></canvas>
        </div>
        <div>
          <div style="font-size:11px;color:var(--muted);margin-bottom:3px;" id="profTitle">水平掃描線計數剖面</div>
          <canvas id="lineProfileCanvas" width="280" height="175" style="border:1px solid var(--border);"></canvas>
        </div>
      </div>
      <div class="ticker-box" id="hitTickerBox">等待單電子到達串流...</div>
    </div>
  </div>

  <div class="bio-wrap">
    <div class="bio-header">
      <div>
        <strong style="color:var(--gold);font-size:14px;">單顆電子完整生命史、材料介質與介面穿越稽核器 (Stage A 真實未截斷軌跡)</strong>
        <div style="font-size:12px;color:var(--muted);" id="bioSummaryLine">請選擇任一軌跡查看完整出生至消滅／探測事件鏈</div>
      </div>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <span style="color:var(--muted);">篩選軌跡</span>
        <select id="trackSelect" style="max-width:420px;"></select>
        <button id="btnNextTrack">下一顆電子 ⏭</button>
      </div>
    </div>
    <div id="bioMediaLine" style="font-family:monospace;font-size:12px;color:var(--green);margin-bottom:6px;"></div>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Step</th>
            <th>時間 t (ns)</th>
            <th>3D 座標 (x, y, z) nm</th>
            <th>事件類型</th>
            <th>物理作用機制</th>
            <th>能量變化 E_in → E_out</th>
            <th>介質 / 介面穿越 (From → To)</th>
          </tr>
        </thead>
        <tbody id="bioTableBody"></tbody>
      </table>
    </div>
  </div>

  <script>
  const CASE05_GZ_B64 = "__CASE05_ANIMATION_GZ_B64__";
  (async () => {
    const _bin = Uint8Array.from(atob(CASE05_GZ_B64), (c) => c.charCodeAt(0));
    const _stream = new Blob([_bin]).stream().pipeThrough(new DecompressionStream("gzip"));
    const CASE05_RAW = JSON.parse(await new Response(_stream).text());

  const STAGES = [
    {
      badge: "① GEN",
      short: "① 一次電子束掃描",
      title: "階段 1 · [GEN] ZrO/W 場發射電子槍、浸沒磁鏡與光柵步進掃描",
      formula: "I_beam · τ_dwell → BeamEvent(ix, iy, t_scan, x, y, z=+210 nm, dir=(0,0,-1), E₀)",
      narrative: "蕭特基電子槍發出聚焦一次電子束 (PE)，在 X/Y 偏轉線圈驅動下以光柵順序逐像素掃描 540×540 nm 視場 (6T-SRAM MEOL 3×3 陣列)。每幀每一像素射出 1 顆一次電子並保留完整高斯束斑參數。"
    },
    {
      badge: "② SIM",
      short: "② 試片介面與 1:1 散射",
      title: "階段 2 · [SIM] 6 層試片 1:1 剖面、Mott/Penn 散射與精確介面穿越紀錄",
      formula: "BIRTH → INELASTIC_PLASMON / ELASTIC / BOUNDARY_CROSS (From_Mat → To_Mat) → AUGER / XRAY",
      narrative: "本階段完全關閉合成線條，將比例尺鎖定於 1:1 試片微觀深度 (z = −145..+45 nm)，真實疊加 Case 05 未截斷蒙地卡羅軌跡與金色介面穿越節點 (Vacuum ↔ W ↔ Si₃N₄ ↔ SiO₂ ↔ Si₀.₇₅Ge₀.₂₅ ↔ Si)。可在下方生命史稽核表逐點查看每毫秒事件。"
    },
    {
      badge: "③ HIT",
      short: "③ 真實 3D 腔體投影軌道",
      title: "階段 3 · [HIT] 統一物理投影座標 (無 z=+95nm 截斷假影) 與四大探測器命中",
      formula: "u = x·cos34° − y·sin34° | F = −e(E_ext + v×B_imm) | 探測器方框 = volumes_meta 實測投影",
      narrative: "修正舊版僅投影 X 且截斷 z=+95nm 造成的水平假影：本階段將真實 3D 探測器 (In-Lens、4Q 環形 BSE、ETD +220V、±Y 低角 BSE) 與所有電子軌跡透過完全相同的 3D→2D 連續投影，精準重現彎曲 Lorentz 螺旋收集軌道與世界邊界逸出。"
    },
    {
      badge: "④ PMT",
      short: "④ ETD/InLens 光電倍增",
      title: "階段 4A · [DIGI] +10 kV 閃爍體發光、法拉第柵網與低雜訊 PMT 倍增",
      formula: "E_acc = E_ent + 10 keV − E_Al_dead(50nm) → μ_pe = E_eff·Y·η·QE → F_PMT = 1.00",
      narrative: "到達 ETD 或 In-Lens 閃爍體之電子經高壓加速穿透 50 nm Al 遮光層於 YAG:Ce 發光並由光陰極倍增，同時維持無過剩倍增雜訊設定以消除鹽椒單點亮斑。"
    },
    {
      badge: "⑤ PIN",
      short: "⑤ 4Q 矽二極體換能",
      title: "階段 4B · [DIGI] 四象限環形矽 PIN 二極體 (Q0..Q3) 與低角 BSE (Front/Rear)",
      formula: "E_dep > E_dead(30nm ≈ 1.27 keV) → μ_eh = E_eff / 3.6 eV (Fano = 0.115)",
      narrative: "表面 SiO₂ 死層自然屏蔽低能二次電子；僅高能 BSE 穿入空乏區產生電子電洞對，加總呈原子序 Z 對比 (揭示 7.5 kV 埋藏 DOI1 SAC 短路)，相減呈浮雕形貌。"
    },
    {
      badge: "⑥ ADC",
      short: "⑥ 脈衝放大與掃描波形",
      title: "階段 4C · [DIGI] 轉阻放大器 (TIA)、RC 低通濾波與 16-bit ADC 量化",
      formula: "y[n] = α·y[n−1] + (1−α)·V_raw  |  V_max = 500 V 防飽和截波  |  P0.6–P99.4 LUT",
      narrative: "即時顯示下方選定掃描列 iy 的實際累加訊號波形與 RC 低通濾波後曲線，展現雜訊抑制與 16-bit ADC 對比映射。"
    },
    {
      badge: "⑦ +1 IO",
      short: "⑦ 單電子 +1 累加與存檔",
      title: "階段 5 · [RECO & RAW IO] 逐顆電子 (+1 Count) 像素累加成像與 HDF5/Parquet 封裝",
      formula: "for hit in chronological_hits: counts[display_row, display_col] += 1  →  .h5 / .parquet",
      narrative: "右方監視器直接重演每一次探測命中將對應像素計數嚴格 +1 之真實累積過程 (由第 1 幀稀疏散點逐步累積至完整高解析影像)，並輸出含完整生命史、介面穿越與命中串流的 HDF5 與 Apache Parquet 原始檔。"
    }
  ];

  const SPECIES_COLORS = {
    PE: "#38bdf8",
    SE1: "#34d399",
    SE2: "#a3e635",
    SE3: "#f472b6",
    BSE: "#fbbf24",
    AUGER: "#c084fc",
    XRAY_CHAR: "#fb923c",
    XRAY_BREM: "#fb7185"
  };

  const FATE_COLORS = {
    det_inlens: "#38bdf8",
    det_etd: "#34d399",
    det_bse_annular: "#fbbf24",
    det_bse_low: "#c084fc",
    trapped: "#f472b6",
    absorbed_specimen: "#64748b",
    escaped_world: "#f87171"
  };

  const metadata = CASE05_RAW.metadata;
  const NX = metadata.nx;
  const NY = metadata.ny;
  const FOV = metadata.fov_nm;

  const state = {
    playing: true,
    speed: 1.0,
    timeSec: 0.0,
    stageIdx: 2, // Start at Stage 3 so trajectory fix is visible immediately
    condIdx: 0,
    viewKey: "InLens_Total",
    speciesFilter: "ALL",
    microZoom: false,
    countReplay: true,
    rawCountView: true,
    selectedTrackIdx: 0,
    selIx: Math.floor(NX * 0.5),
    selIy: Math.floor(NY * 0.35),
    lastTs: performance.now()
  };
  state.timeSec = state.stageIdx * 6.0 + 0.5;

  const liveCounts = new Uint32Array(NX * NY);

  function fmt(n) { return (n || 0).toLocaleString(); }

  function detectLight() { return document.documentElement.classList.contains("light"); }
  function pal() {
    if (detectLight()) {
      return {
        light: true, bg: "#f8fafc", card: "#ffffff", card2: "#e2e8f0", border: "#cbd5e1",
        fg: "#0f172a", muted: "#475569", cyan: "#0284c7", gold: "#b45309", green: "#059669",
        pink: "#db2777", purple: "#7c3aed", red: "#dc2626", scopeBg: "#0f172a",
        w: "#0369a1", rmg: "#6d28d9", sac: "#059669", ild: "#dbeafe", si: "#64748b", fin: "#16a34a"
      };
    }
    return {
      light: false, bg: "#08101c", card: "#0f1b2e", card2: "#16253f", border: "#2a3f62",
      fg: "#e8eef7", muted: "#98aec9", cyan: "#38bdf8", gold: "#f5b942", green: "#34d399",
      pink: "#f472b6", purple: "#a78bfa", red: "#f87171", scopeBg: "#060c17",
      w: "#4ea8de", rmg: "#8b5cf6", sac: "#10b981", ild: "#1a2c47", si: "#273649", fin: "#22c55e"
    };
  }

  function roundRect(ctx, x, y, w, h, r, fill, stroke, lw = 1.4) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.lineWidth = lw; ctx.strokeStyle = stroke; ctx.stroke(); }
  }

  // Unified continuous 3D -> 2D projection shared identically by 3D detector volumes & all trajectories!
  const AZIMUTH_RAD = (34.0 * Math.PI) / 180.0;
  const COS_A = Math.cos(AZIMUTH_RAD);
  const SIN_A = Math.sin(AZIMUTH_RAD);

  function rotateU(xNm, yNm) {
    return xNm * COS_A - yNm * SIN_A;
  }

  function makeProjector(x0, y0, w, h, microOnly) {
    if (microOnly) {
      // Pure linear 1:1 micrometer/nanometer cross-section view: x in [-285, +285], z in [-150, +45]
      const uMin = -310.0, uMax = 310.0;
      const zMin = -152.0, zMax = 45.0;
      return {
        toX: (xNm, yNm) => x0 + ((rotateU(xNm, yNm) - uMin) / (uMax - uMin)) * w,
        toY: (zNm) => y0 + h - ((zNm - zMin) / (zMax - zMin)) * h,
        uSpan: [uMin, uMax],
        zSpan: [zMin, zMax]
      };
    }
    // Full Chamber Unified View: continuous monotonic mapping from z = -150 to +380 nm
    const uMin = -1320.0, uMax = 1320.0;
    const zWarp = (zNm) => {
      if (zNm <= 15.0) {
        // Specimen band [-150..+15] occupies bottom ~22% with clean linear resolution
        return (zNm + 150.0) / 165.0 * 0.22;
      }
      // Smooth monotonic asinh upper chamber expansion up to +380 nm (Zero z=+95 ceiling kink!)
      const sMax = Math.asinh((380.0 - 15.0) / 85.0);
      return 0.22 + (Math.asinh((Math.min(395.0, zNm) - 15.0) / 85.0) / sMax) * 0.78;
    };
    return {
      toX: (xNm, yNm) => x0 + ((rotateU(xNm, yNm) - uMin) / (uMax - uMin)) * w,
      toY: (zNm) => y0 + h - zWarp(zNm) * h,
      uSpan: [uMin, uMax],
      zSpan: [-150.0, 380.0]
    };
  }

  function drawSpecimenCrossSectionUnified(ctx, p, proj, xLeft, xRight, cond) {
    // True Case 05 physical layer Z bands from SRAMMEOLSpecimen
    const layers = [
      { z0: -145, z1: -95.04, col: p.si, label: "L0 Si Sub (−145..−95)" },
      { z0: -95, z1: -68.04, col: p.fin, label: "L1 Si Fin/SiGe (−95..−68)" },
      { z0: -68, z1: -24.04, col: p.ild, label: "L2 RMG W/STI (−68..−24)" },
      { z0: -24, z1: -10.04, col: p.sac, label: "L3 Si₃N₄ SAC (−24..−10)" },
      { z0: -10, z1: 2.06, col: p.w, label: "L4/5 W MD/DOI3 (−10..+2)" }
    ];
    for (const lay of layers) {
      const yTop = proj.toY(lay.z1);
      const yBot = proj.toY(lay.z0);
      ctx.fillStyle = lay.col;
      ctx.globalAlpha = 0.75;
      ctx.fillRect(xLeft, yTop, xRight - xLeft, Math.max(2, yBot - yTop));
      ctx.globalAlpha = 1.0;
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 0.7;
      ctx.strokeRect(xLeft, yTop, xRight - xLeft, Math.max(2, yBot - yTop));
    }
    // Draw key structural blocks cleanly inside the cross-section in physical X coordinates
    if (xRight - xLeft > 150) {
      for (const gx of [-150, -50, 50, 150]) {
        const px0 = proj.toX(gx - 12, 0), px1 = proj.toX(gx + 12, 0);
        const py0 = proj.toY(-24), py1 = proj.toY(-68);
        ctx.fillStyle = p.rmg;
        ctx.fillRect(px0, py0, Math.max(4, px1 - px0), py1 - py0);
      }
      const sx0 = proj.toX(56, 0), sx1 = proj.toX(76, 0);
      ctx.fillStyle = cond.energy_eV >= 5000 ? p.gold : "#785c23";
      ctx.fillRect(sx0, proj.toY(-10), Math.max(4, sx1 - sx0), proj.toY(-24) - proj.toY(-10));
      const mx0 = proj.toX(-11, 0), mx1 = proj.toX(11, 0);
      ctx.fillStyle = p.cyan;
      ctx.fillRect(mx0, proj.toY(2.06), Math.max(4, mx1 - mx0), proj.toY(-24) - proj.toY(2.06));
      const fx0 = proj.toX(-211, -126), fx1 = proj.toX(-189, -126);
      ctx.fillStyle = cond.is_pvc ? p.pink : p.gold;
      ctx.fillRect(fx0, proj.toY(2.06), Math.max(4, fx1 - fx0), proj.toY(-10) - proj.toY(2.06));
    }
    return layers;
  }

  function drawChamberDetectorsFromMetadata(ctx, p, proj) {
    // Draw real active 3D detector volumes projected through the EXACT same rotateU / toY math!
    let bseLabeled = false;
    for (const v of CASE05_RAW.detector_volumes || []) {
      const nm = v.volume_name;
      if (nm.includes("Carrier") || nm.includes("Housing") || nm.includes("LightGuide") || nm.includes("BeamBooster")) {
        continue;
      }
      const b0 = v.bbox_min_nm, b1 = v.bbox_max_nm;
      // For tilted circular LowAngle disks, draw compact sensor core slab [zc-34, zc+34] cleanly below 4Q BSE
      let zLo = b0[2], zHi = b1[2];
      if (nm.includes("LowAngle")) {
        const zMid = 0.5 * (b0[2] + b1[2]);
        zLo = zMid - 34.0;
        zHi = zMid + 34.0;
      }
      const xs = [b0[0], b1[0]], ys = [b0[1], b1[1]], zs = [zLo, zHi];
      let pxMin = Infinity, pxMax = -Infinity, pyMin = Infinity, pyMax = -Infinity;
      for (const xi of xs) for (const yi of ys) for (const zi of zs) {
        const sx = proj.toX(xi, yi);
        const sy = proj.toY(zi);
        if (sx < pxMin) pxMin = sx;
        if (sx > pxMax) pxMax = sx;
        if (sy < pyMin) pyMin = sy;
        if (sy > pyMax) pyMax = sy;
      }
      let col = p.cyan;
      let lbl = "";
      let lx = pxMin, ly = pyMin - 5;
      if (nm.includes("InLens")) {
        col = p.cyan; lbl = "In-Lens Detector (z=304..346 nm)"; lx = pxMin + 12; ly = pyMin - 6;
      } else if (nm.includes("ETD_Scintillator")) {
        col = p.green; lbl = "ETD +220V (x~1020 nm)"; lx = pxMin - 30; ly = pyMin - 7;
      } else if (nm.includes("LowAngle_Front")) {
        col = p.purple; lbl = "Low-Angle BSE (Front)"; lx = pxMin - 8; ly = pyMin - 6;
      } else if (nm.includes("LowAngle_Rear")) {
        col = p.purple; lbl = "Low-Angle BSE (Rear)"; lx = pxMin - 8; ly = pyMin - 6;
      } else if (nm.includes("BSE_Seg") && !bseLabeled) {
        bseLabeled = true;
        col = p.gold; lbl = "4Q Annular BSE (z~240 nm)"; lx = pxMin; ly = pyMax + 14;
      } else if (nm.includes("BSE_Seg")) {
        col = p.gold;
      } else {
        col = p.green;
      }
      ctx.save();
      ctx.globalAlpha = 0.24;
      ctx.fillStyle = col;
      ctx.fillRect(pxMin, pyMin, Math.max(6, pxMax - pxMin), Math.max(6, pyMax - pyMin));
      ctx.globalAlpha = 0.92;
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.4;
      ctx.strokeRect(pxMin, pyMin, Math.max(6, pxMax - pxMin), Math.max(6, pyMax - pyMin));
      if (lbl) {
        ctx.font = "bold 11px sans-serif";
        ctx.fillStyle = col;
        ctx.fillText(lbl, lx, Math.max(20, ly));
      }
      ctx.restore();
    }
  }

  function renderMainStage() {
    const canvas = document.getElementById("stageCanvas");
    const W = 960, H = 580;
    const ctx = canvas.getContext("2d");
    const p = pal();
    const cond = CASE05_RAW.conditions[state.condIdx];
    const st = STAGES[state.stageIdx];
    const localT = Math.min(1.0, Math.max(0.0, (state.timeSec - state.stageIdx * 6.0) / 6.0));

    ctx.fillStyle = p.bg;
    ctx.fillRect(0, 0, W, H);

    // Header inside canvas
    roundRect(ctx, 10, 8, W - 20, 52, 8, p.card, p.border, 1.2);
    roundRect(ctx, 18, 16, 94, 34, 6, p.card2, p.cyan, 1.5);
    ctx.font = "bold 13px sans-serif"; ctx.fillStyle = p.cyan;
    ctx.fillText(st.badge, 32, 38);
    ctx.font = "bold 14px sans-serif"; ctx.fillStyle = p.fg;
    ctx.fillText(st.title, 124, 31);
    ctx.font = "11.5px monospace"; ctx.fillStyle = p.muted;
    ctx.fillText(`${cond.label} | Stages A: ${fmt(metadata.n_tracks)} tracks, ${fmt(metadata.n_interface_crossings)} interface crossings`, 124, 49);

    const tx = 10, ty = 68, tw = W - 20, th = 436;
    roundRect(ctx, tx, ty, tw, th, 8, p.card, p.border, 1.2);

    const spAllow = (sp) => state.speciesFilter === "ALL" || state.speciesFilter === sp;
    const selTrack = (CASE05_RAW.curated_tracks || [])[state.selectedTrackIdx] || null;

    if (state.stageIdx === 0) {
      // Stage 1: Electron Gun & Raster Scan
      const cx = tx + tw * 0.42;
      roundRect(ctx, cx - 115, ty + 18, 230, 50, 7, p.card2, p.cyan, 1.8);
      ctx.font = "bold 13px sans-serif"; ctx.fillStyle = p.cyan;
      ctx.fillText("ZrO/W 蕭特基場發射電子槍", cx - 88, ty + 40);
      ctx.font = "11.5px monospace"; ctx.fillStyle = p.muted;
      ctx.fillText(`Landing E₀ = ${cond.energy_eV} eV · Z_beam = +210 nm`, cx - 96, ty + 58);

      roundRect(ctx, cx - 165, ty + 90, 95, 44, 6, p.card2, p.purple, 1.5);
      roundRect(ctx, cx + 70, ty + 90, 95, 44, 6, p.card2, p.purple, 1.5);
      ctx.font = "bold 12px sans-serif"; ctx.fillStyle = p.purple;
      ctx.fillText("浸沒物鏡 B_z", cx - 155, ty + 114);
      ctx.fillText("萃取電場 E_ext", cx + 78, ty + 114);

      const proj = makeProjector(tx + 36, ty + 230, tw - 310, 185, true);
      const xL = proj.toX(-290, 0), xR = proj.toX(290, 0);
      drawSpecimenCrossSectionUnified(ctx, p, proj, xL, xR, cond);

      const surfY = proj.toY(2.06);
      const beamX = tx + 36 + (tw - 310) * (0.5 + 0.42 * Math.sin(localT * Math.PI * 2));
      ctx.beginPath();
      ctx.moveTo(cx - 8, ty + 68);
      ctx.lineTo(cx + 8, ty + 68);
      ctx.lineTo(beamX + 3, surfY);
      ctx.lineTo(beamX - 3, surfY);
      ctx.closePath();
      ctx.fillStyle = "rgba(56,189,248,0.22)";
      ctx.fill();
      ctx.strokeStyle = p.cyan; ctx.lineWidth = 1.4; ctx.stroke();

      ctx.beginPath(); ctx.arc(beamX, surfY, 9, 0, Math.PI * 2);
      ctx.strokeStyle = p.gold; ctx.lineWidth = 2.2; ctx.stroke();

      // Right info panel
      const rx = tx + tw - 246;
      roundRect(ctx, rx, ty + 18, 228, th - 36, 8, p.card2, p.border, 1.2);
      ctx.font = "bold 13px sans-serif"; ctx.fillStyle = p.gold;
      ctx.fillText("逐像素掃描 & 生命史記錄器", rx + 14, ty + 42);
      ctx.font = "12px monospace"; ctx.fillStyle = p.fg;
      const lines1 = [
        `FOV        = ${FOV} × ${FOV} nm`,
        `Grid       = ${NX} × ${NY} px`,
        `Pixel Step = ${(FOV / NX).toFixed(3)} nm/px`,
        `E_landing  = ${cond.energy_eV} eV`,
        `1 PE / px / frame 累加模式`,
        `總累積幀數 = ${cond.frames_completed}`,
        `總命中數   = ${fmt(cond.total_hits)}`
      ];
      lines1.forEach((ln, i) => ctx.fillText(ln, rx + 14, ty + 78 + i * 28));

    } else if (state.stageIdx === 1 || state.stageIdx === 2) {
      // Unified true physical projection for BOTH Stage 2 (1:1 Micro) and Stage 3 (Full 3D Chamber)!
      const isMicro = state.stageIdx === 1 || state.microZoom;
      const plotX = tx + 26, plotY = ty + 20, plotW = tw - 270, plotH = th - 48;
      const proj = makeProjector(plotX, plotY, plotW, plotH, isMicro);

      // Clip trajectories cleanly inside plot box only (no Z flattening!)
      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX - 2, plotY - 2, plotW + 4, plotH + 4);
      ctx.clip();

      // Draw chamber bounds if chamber view
      if (!isMicro) {
        ctx.strokeStyle = p.border;
        ctx.setLineDash([4, 4]);
        ctx.strokeRect(proj.toX(-1150, 0), proj.toY(370), proj.toX(1150, 0) - proj.toX(-1150, 0), proj.toY(-150) - proj.toY(370));
        ctx.setLineDash([]);
        drawChamberDetectorsFromMetadata(ctx, p, proj);
      }

      // Draw specimen slab at exact physical rotated extent
      const specLeft = proj.toX(-290, 0);
      const specRight = proj.toX(290, 0);
      const layers = drawSpecimenCrossSectionUnified(ctx, p, proj, specLeft, specRight, cond);

      // Draw real un-clamped Monte Carlo tracks + glowing interface crossings!
      const tracks = CASE05_RAW.curated_tracks || [];
      for (const tr of tracks) {
        if (!spAllow(tr.sp)) continue;
        if (state.stageIdx === 2 && !isMicro && tr.fg === "absorbed_specimen" && selTrack && tr.track_id !== selTrack.track_id) continue;
        const isSel = selTrack && tr.track_id === selTrack.track_id;
        const pts = tr.pts || [];
        if (pts.length < 2) continue;

        const baseCol = (state.stageIdx === 2 && tr.fg !== "absorbed_specimen" && tr.fg !== "trapped")
          ? (FATE_COLORS[tr.fg] || SPECIES_COLORS[tr.sp] || p.cyan)
          : (SPECIES_COLORS[tr.sp] || p.cyan);

        ctx.save();
        ctx.globalAlpha = isSel ? 1.0 : (selTrack ? 0.28 : 0.72);
        ctx.strokeStyle = isSel ? "#ffffff" : baseCol;
        ctx.lineWidth = isSel ? 3.2 : 1.35;
        if (tr.sp === "XRAY_CHAR" || tr.sp === "XRAY_BREM") ctx.setLineDash([5, 4]);

        const nVis = Math.max(2, Math.floor(pts.length * Math.max(0.08, localT)));
        ctx.beginPath();
        for (let i = 0; i < nVis; i++) {
          const sx = proj.toX(pts[i][0], pts[i][1]);
          const sy = proj.toY(pts[i][2]);
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.stroke();
        ctx.setLineDash([]);

        // Head marker
        const head = pts[nVis - 1];
        ctx.beginPath();
        ctx.arc(proj.toX(head[0], head[1]), proj.toY(head[2]), isSel ? 4.8 : 2.3, 0, Math.PI * 2);
        ctx.fillStyle = isSel ? p.gold : baseCol;
        ctx.fill();

        // Highlight exact interface crossing nodes on selected track (and first 30 tracks in micro view)
        if (isSel || (isMicro && (tr.interfaces || []).length > 0 && tr.track_id % 5 === 0)) {
          for (const ic of tr.interfaces || []) {
            const ix = proj.toX(ic[1], ic[2]);
            const iy = proj.toY(ic[3]);
            ctx.beginPath();
            ctx.arc(ix, iy, isSel ? 5.0 : 2.8, 0, Math.PI * 2);
            ctx.fillStyle = p.gold;
            ctx.fill();
            ctx.strokeStyle = "#08101c";
            ctx.lineWidth = 1.0;
            ctx.stroke();
          }
        }
        ctx.restore();
      }
      ctx.restore();

      // Axis scale bar & Z depth ticks on left of plot
      ctx.font = "10.5px monospace"; ctx.fillStyle = p.muted;
      const tickZs = isMicro ? [-145, -95, -68, -24, -10, 2, 35] : [-145, 0, 100, 200, 300];
      for (const tz of tickZs) {
        const tyPos = proj.toY(tz);
        if (tyPos >= plotY + 6 && tyPos <= plotY + plotH - 6) {
          ctx.fillText(`${tz >= 0 ? "+" : ""}${tz}nm`, plotX - 2, tyPos + 3);
        }
      }

      // Non-overlapping right-side legend + layer key
      const rx = tx + tw - 228;
      roundRect(ctx, rx, ty + 14, 214, th - 28, 8, p.card2, p.border, 1.2);
      ctx.font = "bold 12.5px sans-serif"; ctx.fillStyle = p.cyan;
      ctx.fillText(isMicro ? "1:1 試片層位 & 物理事件" : "真實 3D 探測器 & 粒子統計", rx + 12, ty + 36);

      if (isMicro) {
        layers.slice().reverse().forEach((lay, i) => {
          const ly = ty + 62 + i * 24;
          ctx.fillStyle = lay.col;
          ctx.fillRect(rx + 12, ly - 10, 12, 12);
          ctx.font = "11px sans-serif"; ctx.fillStyle = p.fg;
          ctx.fillText(lay.label.slice(0, 27), rx + 29, ly);
        });
      }
      const spEntries = Object.entries(metadata.species_counts || {});
      const baseSpY = isMicro ? ty + 198 : ty + 60;
      spEntries.forEach(([sp, cnt], idx) => {
        const yy = baseSpY + idx * 24;
        if (yy > ty + th - 45) return;
        ctx.fillStyle = SPECIES_COLORS[sp] || p.cyan;
        ctx.beginPath(); ctx.arc(rx + 18, yy - 4, 4.5, 0, Math.PI * 2); ctx.fill();
        ctx.font = "bold 11.5px monospace"; ctx.fillStyle = p.fg;
        ctx.fillText(`${sp.padEnd(9)} : ${fmt(cnt)}`, rx + 30, yy);
      });
      ctx.font = "bold 11.5px sans-serif"; ctx.fillStyle = p.gold;
      ctx.fillText(`● 金色點 = 介面穿越 (${fmt(metadata.n_interface_crossings)})`, rx + 12, ty + th - 26);

    } else if (state.stageIdx === 3 || state.stageIdx === 4) {
      // Stage 4A / 4B Detector Transduction
      const isPmt = state.stageIdx === 3;
      const steps = isPmt ? [
        { t: "1. +300V 法拉第柵網", sub: "收集真空 SE1/SE2\n加速至 +10 keV", col: p.green },
        { t: "2. 50nm Al 遮光層", sub: "死層能量損失\nE_dead ≈ 1.84 keV", col: p.muted },
        { t: "3. YAG:Ce 閃爍體", sub: "產生 550 nm 光子\nτ_decay = 70 ns", col: p.gold },
        { t: "4. 光電倍增管 PMT", sub: "G = 10⁵ · F_PMT = 1.00\n零鹽椒倍增雜訊", col: p.cyan }
      ] : [
        { t: "1. 環形 4Q 矽晶片", sub: "Q0..Q3 + LowAngle\n實際幾何投影對齊", col: p.gold },
        { t: "2. 30nm SiO₂ 死層", sub: "屏蔽 <1.27 keV 雜訊\n僅高能 BSE 穿入", col: p.muted },
        { t: "3. e⁻/h⁺ 電荷雲", sub: "W_Si = 3.6 eV/pair\nFano = 0.115", col: p.green },
        { t: "4. Z 與浮雕運算", sub: "A+B+C+D 顯示 SAC 短路\nA−C 呈現 3D 形貌", col: p.purple }
      ];
      steps.forEach((b, i) => {
        const bx = tx + 24 + i * 228;
        roundRect(ctx, bx, ty + 48, 204, 150, 8, p.card2, b.col, 2);
        ctx.font = "bold 13px sans-serif"; ctx.fillStyle = b.col;
        ctx.fillText(b.t, bx + 14, ty + 78);
        ctx.font = "12px sans-serif"; ctx.fillStyle = p.fg;
        b.sub.split("\n").forEach((ln, k) => ctx.fillText(ln, bx + 14, ty + 115 + k * 24));
        if (i < steps.length - 1) {
          ctx.strokeStyle = p.cyan; ctx.lineWidth = 2.5;
          ctx.beginPath(); ctx.moveTo(bx + 206, ty + 123); ctx.lineTo(bx + 226, ty + 123); ctx.stroke();
        }
      });
      roundRect(ctx, tx + 24, ty + 230, tw - 48, 170, 8, p.scopeBg, p.border, 1.2);
      ctx.font = "bold 13px sans-serif"; ctx.fillStyle = p.cyan;
      ctx.fillText(`Case 05 四大探測器真實命中分布 (${cond.label})`, tx + 42, ty + 258);
      const tot = cond.channel_totals || {};
      const detKeys = [["InLens_SE", "InLens SE"], ["InLens_BSE_50V", "InLens BSE"], ["ETD", "ETD Side"], ["BSE_Annular", "4Q BSE"], ["BSE_Low", "Low-Angle BSE"]];
      const maxD = Math.max(1, ...detKeys.map(([k]) => tot[k] || 0));
      detKeys.forEach(([k, lbl], idx) => {
        const val = tot[k] || 0;
        const bw = (val / maxD) * (tw - 340);
        const by = ty + 280 + idx * 23;
        ctx.font = "12px monospace"; ctx.fillStyle = p.fg;
        ctx.fillText(`${lbl.padEnd(14)}: ${fmt(val).padStart(9)}`, tx + 42, by + 13);
        ctx.fillStyle = p.cyan;
        ctx.fillRect(tx + 260, by + 2, Math.max(2, bw * Math.min(1, localT * 1.3)), 13);
      });

    } else if (state.stageIdx === 5) {
      // Stage 6: Live Scanline Signal & RC Filter & ADC
      const arr = getActiveFinalMatrix();
      const ox = tx + 24, oy = ty + 20, ow = tw - 48, oh = 240;
      roundRect(ctx, ox, oy, ow, oh, 8, p.scopeBg, p.border, 1.4);
      const row = state.selIy;
      let rMax = 1;
      for (let x = 0; x < NX; x++) rMax = Math.max(rMax, arr[row * NX + x]);
      const rawLine = new Float64Array(NX);
      const rcLine = new Float64Array(NX);
      for (let x = 0; x < NX; x++) rawLine[x] = arr[row * NX + x] / rMax;
      rcLine[0] = rawLine[0];
      for (let x = 1; x < NX; x++) rcLine[x] = 0.48 * rcLine[x - 1] + 0.52 * rawLine[x];

      ctx.font = "bold 12.5px monospace";
      ctx.fillStyle = p.gold;
      ctx.fillText(`掃描列 iy=${row} 原始電子計數脈衝 (Peak=${rMax} e⁻/px)`, ox + 16, oy + 24);
      ctx.fillStyle = p.cyan;
      ctx.fillText("── RC 低通濾波輸出", ox + ow - 190, oy + 24);

      const maxX = Math.max(2, Math.floor(localT * (NX - 1)));
      const sx = (k) => ox + 18 + (k / (NX - 1)) * (ow - 36);
      const sy = (v) => oy + oh - 16 - v * (oh - 54);
      ctx.beginPath();
      for (let x = 0; x <= maxX; x++) { if (x === 0) ctx.moveTo(sx(x), sy(rawLine[x])); else ctx.lineTo(sx(x), sy(rawLine[x])); }
      ctx.strokeStyle = p.gold; ctx.lineWidth = 1.8; ctx.stroke();
      ctx.beginPath();
      for (let x = 0; x <= maxX; x++) { if (x === 0) ctx.moveTo(sx(x), sy(rcLine[x])); else ctx.lineTo(sx(x), sy(rcLine[x])); }
      ctx.strokeStyle = p.cyan; ctx.lineWidth = 2.6; ctx.stroke();

      const adc16 = Math.round(rcLine[maxX] * 65535);
      const dn8 = Math.round(rcLine[maxX] * 255);
      roundRect(ctx, ox, oy + oh + 16, ow, 138, 8, p.card2, p.border, 1.2);
      ctx.font = "bold 13px monospace"; ctx.fillStyle = p.fg;
      ctx.fillText(`Pixel (${maxX}, ${row}) | Raw Count = ${arr[row * NX + maxX]} e⁻ | 16b ADC = ${adc16} (0x${adc16.toString(16).toUpperCase().padStart(4, "0")}) | 8b DN = ${dn8}`, ox + 18, oy + oh + 50);
      ctx.font = "12px sans-serif"; ctx.fillStyle = p.green;
      ctx.fillText("Stage-4 數位重投影可於 <0.2s 切換 Energy Filter / Retarding 偏壓，不須重跑蒙地卡羅。", ox + 18, oy + oh + 84);

    } else {
      // Stage 7: +1 Pixel Counting Explanation + File I/O Schematic
      const mx = tx + 24, my = ty + 20, mw = 400, mh = th - 40;
      roundRect(ctx, mx, my, mw, mh, 8, p.card2, p.border, 1.2);
      ctx.font = "bold 13px sans-serif"; ctx.fillStyle = p.cyan;
      ctx.fillText(`1. 真實 +1 計數累加矩陣 (${NX}×${NY} = ${fmt(NX * NY)} px)`, mx + 14, my + 26);

      computeDisplayedCounts(liveCounts);
      const cell = 48, gx0 = mx + 26, gy0 = my + 48;
      let localMax = 1;
      for (let r = 0; r < 6; r++) for (let c = 0; c < 6; c++) {
        const px = Math.max(0, Math.min(NX - 1, state.selIx - 2 + c));
        const py = Math.max(0, Math.min(NY - 1, state.selIy - 2 + r));
        localMax = Math.max(localMax, liveCounts[py * NX + px]);
      }
      for (let r = 0; r < 6; r++) {
        for (let c = 0; c < 6; c++) {
          const px = Math.max(0, Math.min(NX - 1, state.selIx - 2 + c));
          const py = Math.max(0, Math.min(NY - 1, state.selIy - 2 + r));
          const cnt = liveCounts[py * NX + px];
          const shade = Math.round((cnt / localMax) * 235);
          roundRect(ctx, gx0 + c * 56, gy0 + r * 54, 48, 46, 5, `rgb(${shade},${shade},${shade})`, (c === 2 && r === 2) ? p.gold : p.border, (c === 2 && r === 2) ? 2 : 1);
          ctx.font = "bold 13px monospace";
          ctx.fillStyle = shade > 138 ? "#0f172a" : "#f8fafc";
          ctx.fillText(`${cnt}`, gx0 + c * 56 + 12, gy0 + r * 54 + 28);
        }
      }
      ctx.font = "11.5px monospace"; ctx.fillStyle = p.muted;
      ctx.fillText(`中央選取 (${state.selIx}, ${state.selIy}) · 每命中 +1 e⁻`, mx + 26, my + mh - 14);

      const fx = mx + mw + 20, fw = tw - mw - 68;
      roundRect(ctx, fx, my, fw, mh, 8, p.card2, p.purple, 1.5);
      ctx.font = "bold 13px sans-serif"; ctx.fillStyle = p.purple;
      ctx.fillText("2. 輸出科學原始數據包 (.h5 / .parquet / .jsonl)", fx + 16, my + 28);
      const files = [
        ["case05_electron_lifehistory.h5", "HDF5 Gzip 主資料庫 (含全部 5 大群組)"],
        ["  /lifehistory/tracks", `${fmt(metadata.n_tracks)} 條電子出生與終點摘要`],
        ["  /lifehistory/life_events", `${fmt(metadata.n_life_events)} 個時空物理交互事件`],
        ["  /lifehistory/interface_crossings", `${fmt(metadata.n_interface_crossings)} 次跨介質介面穿越`],
        ["  /lifehistory/trajectory_points", `${fmt(metadata.n_trajectory_points)} 個未截斷 4D 空間點`],
        ["  /accumulation/*/detector_hit_stream", "逐顆命中電子 (+1 count) 原始串流"],
        ["case05_raw_parquet_bundle.tar.gz", "Zstd Parquet 欄位表 (Pandas/DuckDB 直讀)"],
        ["sample_electron_biographies.jsonl", "人類可讀 JSONL 單電子完整傳記"]
      ];
      files.forEach(([fn, desc], i) => {
        const fy = my + 62 + i * 41;
        ctx.font = "bold 12px monospace"; ctx.fillStyle = fn.startsWith("  ") ? p.cyan : p.gold;
        ctx.fillText(fn, fx + 16, fy);
        ctx.font = "11.5px sans-serif"; ctx.fillStyle = p.fg;
        ctx.fillText(desc, fx + 24, fy + 16);
      });
    }

    // Bottom 7-stage progress bar
    roundRect(ctx, 10, 512, W - 20, 60, 8, p.card, p.border, 1.2);
    const pills = ["① GEN", "② SIM 1:1", "③ HIT 3D", "④ PMT", "⑤ PIN", "⑥ ADC", "⑦ +1 IO"];
    const pw = (W - 44) / 7;
    pills.forEach((lbl, idx) => {
      const px = 22 + idx * pw;
      const cur = idx === state.stageIdx;
      const done = idx < state.stageIdx;
      roundRect(ctx, px + 3, 522, pw - 6, 26, 6, cur ? p.cyan : (done ? p.green : p.card2), cur ? p.fg : p.border, cur ? 2 : 1);
      ctx.font = "bold 11.5px sans-serif";
      ctx.fillStyle = cur || done ? "#061424" : p.muted;
      ctx.fillText(lbl, px + 14, 539);
    });
    ctx.font = "11.5px sans-serif"; ctx.fillStyle = p.fg;
    ctx.fillText(`階段 ${state.stageIdx + 1}/7：${st.short}  (${cond.label})`, 24, 563);
  }

  function getActiveFinalMatrix() {
    const cond = CASE05_RAW.conditions[state.condIdx];
    return cond.final_counts[state.viewKey] || cond.final_counts.All_Detected;
  }

  function computeDisplayedCounts(outUint32) {
    const cond = CASE05_RAW.conditions[state.condIdx];
    const finalArr = getActiveFinalMatrix();
    if (!state.countReplay || state.stageIdx < 6) {
      for (let i = 0; i < outUint32.length; i++) outUint32[i] = finalArr[i];
      return { framesShown: cond.frames_completed, activeHits: [] };
    }
    const u = Math.min(1.0, Math.max(0.0, (state.timeSec - state.stageIdx * 6.0) / 6.0)); // 0..1 across Stage 7 replay
    const snapKeys = Object.keys(cond.snapshots).map((k) => parseInt(k, 10)).sort((a, b) => a - b);
    const stream = cond.hit_stream_sample || [];
    outUint32.fill(0);

    // Phase 0..0.38: Pure single-electron +1 arrival from hit_stream_sample!
    if (u < 0.38 || snapKeys.length === 0) {
      const nSub = Math.max(1, Math.floor((u / 0.38) * Math.min(stream.length, 3200)));
      const activeHits = [];
      for (let i = 0; i < nSub; i++) {
        const h = stream[i]; // [hit_seq, frame_idx, row, col, det_id, seg_id, sp_id, energy_eV, t_ns]
        const did = h[4], sid = h[5], en = h[7];
        const seCutoff = 50.0 + Math.abs(cond.extractor_V_nm || 0.01) * 260.0;
        const pass =
          state.viewKey === "All_Detected" ||
          (state.viewKey === "InLens_Total" && did === 1) ||
          (state.viewKey === "InLens_SE" && did === 1 && en <= seCutoff) ||
          (state.viewKey === "InLens_BSE_50V" && did === 1 && en > seCutoff) ||
          (state.viewKey === "ETD" && did === 0) ||
          (state.viewKey === "BSE_Annular" && did === 2 && sid <= 3) ||
          (state.viewKey === "BSE_Low" && did === 2 && (sid === 4 || sid === 5));
        if (pass) {
          outUint32[h[2] * NX + h[3]] += 1;
          if (i >= nSub - 18) activeHits.push(h);
        }
      }
      return { framesShown: 1, activeHits };
    }

    // Phase 0.38..1.0: Progress cleanly through real frame snapshots to final count matrix + overlay latest hits!
    const snapProg = (u - 0.38) / 0.62;
    const sIdx = Math.min(snapKeys.length - 1, Math.floor(snapProg * snapKeys.length));
    const fNum = snapKeys[sIdx];
    const snapMat = (cond.snapshots[String(fNum)] && cond.snapshots[String(fNum)][state.viewKey]) || finalArr;
    for (let i = 0; i < outUint32.length; i++) outUint32[i] = snapMat[i];
    const hiPos = Math.min(stream.length - 1, Math.floor(snapProg * stream.length));
    const tail = stream.slice(Math.max(0, hiPos - 14), hiPos + 1);
    return { framesShown: fNum, activeHits: tail };
  }

  function renderMonitorPanel() {
    const p = pal();
    const cond = CASE05_RAW.conditions[state.condIdx];
    const { framesShown, activeHits } = computeDisplayedCounts(liveCounts);

    const mon = document.getElementById("semMonitorCanvas");
    const size = 448;
    const mctx = mon.getContext("2d");
    const off = document.createElement("canvas");
    off.width = NX; off.height = NY;
    const octx = off.getContext("2d");
    const idata = octx.createImageData(NX, NY);

    // Compute percentile or linear max scaling
    let maxVal = 1;
    for (let i = 0; i < liveCounts.length; i++) if (liveCounts[i] > maxVal) maxVal = liveCounts[i];

    let loScale = 0.0, hiScale = maxVal;
    if (!state.rawCountView && maxVal >= 4) {
      const sorted = Array.from(liveCounts).sort((a, b) => a - b);
      loScale = sorted[Math.floor(sorted.length * 0.01)];
      hiScale = Math.max(loScale + 1, sorted[Math.floor(sorted.length * 0.992)]);
    }

    for (let i = 0; i < liveCounts.length; i++) {
      const vNorm = Math.max(0.0, Math.min(1.0, (liveCounts[i] - loScale) / Math.max(1e-6, hiScale - loScale)));
      const g = Math.round(vNorm * 255);
      const k = i * 4;
      idata.data[k] = g;
      idata.data[k + 1] = state.rawCountView ? Math.min(255, Math.round(vNorm * 255)) : g;
      idata.data[k + 2] = g;
      idata.data[k + 3] = 255;
    }
    octx.putImageData(idata, 0, 0);
    mctx.imageSmoothingEnabled = false;
    mctx.drawImage(off, 0, 0, size, size);

    // Flash incoming single electrons hitting pixels (+1 flash!)
    const scalePx = size / NX;
    for (const h of activeHits) {
      const hx = (h[3] + 0.5) * scalePx;
      const hy = (h[2] + 0.5) * scalePx;
      mctx.beginPath();
      mctx.arc(hx, hy, 4.2, 0, Math.PI * 2);
      mctx.fillStyle = "rgba(245, 185, 66, 0.95)";
      mctx.fill();
    }

    // Selected pixel crosshair
    const cx = (state.selIx + 0.5) * scalePx;
    const cy = (state.selIy + 0.5) * scalePx;
    mctx.strokeStyle = "rgba(56,189,248,0.85)"; mctx.lineWidth = 1.4;
    mctx.beginPath(); mctx.moveTo(0, cy); mctx.lineTo(size, cy); mctx.stroke();
    mctx.strokeStyle = "#f5b942"; mctx.lineWidth = 2;
    mctx.strokeRect(cx - 12, cy - 12, 24, 24);

    // Telemetry boxes
    let totalShown = 0;
    for (let i = 0; i < liveCounts.length; i++) totalShown += liveCounts[i];
    const pixCnt = liveCounts[state.selIy * NX + state.selIx];
    const xNm = -0.5 * FOV + (state.selIx + 0.5) * (FOV / NX);
    const yNm = 0.5 * FOV - (state.selIy + 0.5) * (FOV / NY);

    document.getElementById("statFrames").textContent = `${framesShown} / ${cond.frames_completed}`;
    document.getElementById("statHits").textContent = `${fmt(totalShown)} e⁻`;
    document.getElementById("statPixCount").textContent = `${pixCnt} e⁻`;
    document.getElementById("statPixNm").textContent = `(${xNm.toFixed(1)}, ${yNm.toFixed(1)})`;

    // Hit ticker
    if (activeHits.length > 0) {
      const detNm = ["ETD", "InLens", "BSE"];
      document.getElementById("hitTickerBox").innerHTML = activeHits.slice(-5).reverse().map((h) =>
        `<div>Hit #${h[0]} · F${h[1] + 1} · <b>${detNm[h[4]] || "Det"}</b> · ${h[7].toFixed(1)} eV → Pixel(${h[3]}, ${h[2]}) <span style="color:var(--green);">count += 1</span></div>`
      ).join("");
    } else {
      document.getElementById("hitTickerBox").textContent = `顯示完整累積：共 ${fmt(totalShown)} 顆單電子逐一 +1 疊加成圖。`;
    }

    // 7x7 Zoom Grid
    const zg = document.getElementById("zoomGridCanvas");
    const zctx = zg.getContext("2d");
    const zw = 280, zh = 175, cw = zw / 7, ch = zh / 7;
    zctx.fillStyle = p.bg; zctx.fillRect(0, 0, zw, zh);
    for (let dy = -3; dy <= 3; dy++) {
      for (let dx = -3; dx <= 3; dx++) {
        const px = Math.max(0, Math.min(NX - 1, state.selIx + dx));
        const py = Math.max(0, Math.min(NY - 1, state.selIy + dy));
        const cVal = liveCounts[py * NX + px];
        const shade = Math.round((cVal / maxVal) * 235);
        const rx = (dx + 3) * cw, ry = (dy + 3) * ch;
        zctx.fillStyle = `rgb(${shade},${shade},${shade})`;
        zctx.fillRect(rx + 1, ry + 1, cw - 2, ch - 2);
        if (dx === 0 && dy === 0) {
          zctx.strokeStyle = "#f5b942"; zctx.lineWidth = 2;
          zctx.strokeRect(rx + 1, ry + 1, cw - 2, ch - 2);
        }
        zctx.font = "bold 11px monospace";
        zctx.fillStyle = shade > 138 ? "#0f172a" : "#f8fafc";
        zctx.fillText(String(cVal), rx + 7, ry + 17);
      }
    }

    // Scanline Count Profile
    const lp = document.getElementById("lineProfileCanvas");
    const lctx = lp.getContext("2d");
    const lw = 280, lh = 175;
    lctx.fillStyle = p.scopeBg; lctx.fillRect(0, 0, lw, lh);
    lctx.beginPath();
    for (let x = 0; x < NX; x++) {
      const px = (x / (NX - 1)) * lw;
      const py = lh - 10 - (liveCounts[state.selIy * NX + x] / maxVal) * (lh - 24);
      if (x === 0) lctx.moveTo(px, py); else lctx.lineTo(px, py);
    }
    lctx.strokeStyle = p.cyan; lctx.lineWidth = 2; lctx.stroke();
    const mk = (state.selIx / (NX - 1)) * lw;
    lctx.strokeStyle = p.gold; lctx.lineWidth = 1.4;
    lctx.beginPath(); lctx.moveTo(mk, 0); lctx.lineTo(mk, lh); lctx.stroke();
  }

  function renderBiographyTable() {
    const tr = (CASE05_RAW.curated_tracks || [])[state.selectedTrackIdx];
    if (!tr) return;
    document.getElementById("bioSummaryLine").textContent =
      `Track #${tr.track_id} (Parent #${tr.parent_track_id}, Gen ${tr.generation}) · ${tr.sp} · 初始 ${tr.e0} eV → 終止 ${tr.e1} eV · 路徑長 ${tr.len_nm} nm · 最終命運: ${tr.fate_label}`;
    document.getElementById("bioMediaLine").textContent =
      `經過介質鏈: ${tr.media}   |   介面穿越次數: ${tr.n_ic}`;

    const tbody = document.getElementById("bioTableBody");
    tbody.innerHTML = "";
    for (const ev of tr.events || []) {
      const trEl = document.createElement("tr");
      const kind = ev[5];
      if (kind.startsWith("INTERFACE")) trEl.className = "ic-row";
      else if (kind === "DETECTOR_HIT" || kind === "TRAPPED" || kind === "ESCAPED_WORLD" || kind === "ABSORBED") trEl.className = "term-row";
      trEl.innerHTML = `
        <td>${ev[0]}</td>
        <td>${ev[1].toFixed(5)}</td>
        <td>(${ev[2].toFixed(1)}, ${ev[3].toFixed(1)}, ${ev[4].toFixed(1)})</td>
        <td>${kind}</td>
        <td>${ev[6]}</td>
        <td>${ev[7].toFixed(1)} → ${ev[8].toFixed(1)} eV</td>
        <td>${ev[9]} → ${ev[10]}</td>
      `;
      tbody.appendChild(trEl);
    }
  }

  function syncChrome() {
    const st = STAGES[state.stageIdx];
    document.getElementById("narrativeBox").textContent = st.narrative;
    document.getElementById("formulaBox").textContent = st.formula;
    document.getElementById("metaSub").textContent =
      `FOV=${FOV}×${FOV} nm | Grid=${NX}×${NY} (${(FOV / NX).toFixed(2)} nm/px) | Backend=${metadata.backend} (${metadata.device_name}) | Stage-A Tracks=${fmt(metadata.n_tracks)} | Interfaces=${fmt(metadata.n_interface_crossings)}`;
    document.querySelectorAll(".stage-tab").forEach((b, i) => {
      b.className = "stage-tab" + (i === state.stageIdx ? " active" : "");
    });
    document.querySelectorAll(".sp-pill").forEach((b) => {
      b.className = "sp-pill" + (b.dataset.sp === state.speciesFilter ? " active" : "");
    });
    document.getElementById("timeSlider").value = state.timeSec.toFixed(2);
    document.getElementById("timeReadout").textContent = `${state.timeSec.toFixed(1).padStart(4, "0")}s / 42.0s`;
  }

  function initUI() {
    const condSel = document.getElementById("condSelect");
    CASE05_RAW.conditions.forEach((c, idx) => {
      const opt = document.createElement("option");
      opt.value = idx;
      opt.textContent = c.label;
      condSel.appendChild(opt);
    });
    condSel.addEventListener("change", () => {
      state.condIdx = parseInt(condSel.value, 10);
      renderMainStage();
      renderMonitorPanel();
    });

    document.getElementById("viewSelect").addEventListener("change", (ev) => {
      state.viewKey = ev.target.value;
      renderMainStage();
      renderMonitorPanel();
    });

    const tabs = document.getElementById("stageTabs");
    STAGES.forEach((s, idx) => {
      const b = document.createElement("button");
      b.className = "stage-tab";
      b.textContent = s.short;
      b.addEventListener("click", () => {
        state.stageIdx = idx;
        state.timeSec = idx * 6.0 + 0.5;
        state.lastTs = performance.now();
        syncChrome();
        renderMainStage();
        renderMonitorPanel();
      });
      tabs.appendChild(b);
    });

    const pills = document.getElementById("speciesPills");
    const spList = [["ALL", "全部"], ["PE", "PE"], ["SE1", "SE1"], ["SE2", "SE2"], ["SE3", "SE3"], ["BSE", "BSE"], ["AUGER", "Auger"]];
    spList.forEach(([k, lbl]) => {
      const b = document.createElement("button");
      b.dataset.sp = k;
      b.className = "sp-pill";
      b.textContent = lbl;
      b.addEventListener("click", () => {
        state.speciesFilter = k;
        if (state.stageIdx !== 1 && state.stageIdx !== 2) {
          state.stageIdx = 2;
          state.timeSec = 12.5;
        }
        syncChrome();
        renderMainStage();
      });
      pills.appendChild(b);
    });

    const trackSel = document.getElementById("trackSelect");
    (CASE05_RAW.curated_tracks || []).forEach((tr, idx) => {
      const opt = document.createElement("option");
      opt.value = idx;
      opt.textContent = `#${tr.track_id} [${tr.sp} -> ${tr.fate_label}] ${tr.e0}eV (${tr.n_ic} interfaces)`;
      trackSel.appendChild(opt);
    });
    trackSel.addEventListener("change", () => {
      state.selectedTrackIdx = parseInt(trackSel.value, 10);
      renderBiographyTable();
      renderMainStage();
    });
    document.getElementById("btnNextTrack").addEventListener("click", () => {
      const nT = (CASE05_RAW.curated_tracks || []).length;
      if (nT > 0) {
        state.selectedTrackIdx = (state.selectedTrackIdx + 1) % nT;
        trackSel.value = String(state.selectedTrackIdx);
        renderBiographyTable();
        renderMainStage();
      }
    });

    document.getElementById("btnPlayPause").addEventListener("click", (ev) => {
      state.playing = !state.playing;
      state.lastTs = performance.now();
      ev.target.textContent = state.playing ? "⏸ 暫停" : "▶ 播放";
      ev.target.className = state.playing ? "active" : "";
    });
    document.getElementById("btnRestart").addEventListener("click", () => {
      state.timeSec = 0.0;
      state.stageIdx = 0;
      state.lastTs = performance.now();
      syncChrome();
      renderMainStage();
      renderMonitorPanel();
    });
    document.querySelectorAll(".speed-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.speed = parseFloat(b.dataset.speed);
        document.querySelectorAll(".speed-btn").forEach((o) => {
          o.className = "speed-btn" + (parseFloat(o.dataset.speed) === state.speed ? " active" : "");
        });
      });
    });

    const slider = document.getElementById("timeSlider");
    const onScrub = () => {
      state.timeSec = parseFloat(slider.value);
      state.stageIdx = Math.min(6, Math.floor(state.timeSec / 6.0));
      state.lastTs = performance.now();
      syncChrome();
      renderMainStage();
      renderMonitorPanel();
    };
    slider.addEventListener("input", onScrub);
    slider.addEventListener("change", onScrub);

    document.getElementById("btnZoomToggle").addEventListener("click", (ev) => {
      state.microZoom = !state.microZoom;
      ev.target.textContent = state.microZoom ? "視角：1:1 微觀試片 (−145..+45nm)" : "視角：全腔體 (z=−145..+360 nm)";
      renderMainStage();
    });
    document.getElementById("btnCountReplay").addEventListener("click", (ev) => {
      state.countReplay = !state.countReplay;
      ev.target.className = state.countReplay ? "active" : "";
      renderMonitorPanel();
      renderMainStage();
    });
    document.getElementById("btnScaleMode").addEventListener("click", (ev) => {
      state.rawCountView = !state.rawCountView;
      ev.target.textContent = state.rawCountView ? "顯示：原始整數計數 (+N e⁻)" : "顯示：Auto-Normalized 8-bit 灰階";
      renderMonitorPanel();
    });
    document.getElementById("btnThemeToggle").addEventListener("click", () => {
      document.documentElement.classList.toggle("light");
      renderMainStage();
      renderMonitorPanel();
    });
    document.getElementById("semMonitorCanvas").addEventListener("click", (ev) => {
      const rect = ev.target.getBoundingClientRect();
      state.selIx = Math.max(0, Math.min(NX - 1, Math.floor(((ev.clientX - rect.left) / rect.width) * NX)));
      state.selIy = Math.max(0, Math.min(NY - 1, Math.floor(((ev.clientY - rect.top) / rect.height) * NY)));
      renderMonitorPanel();
      renderMainStage();
    });

    syncChrome();
    renderBiographyTable();
    renderMainStage();
    renderMonitorPanel();
  }

  function loop(now) {
    const dt = Math.max(0.0, Math.min(0.12, (now - state.lastTs) / 1000.0));
    state.lastTs = now;
    if (state.playing) {
      state.timeSec = (state.timeSec + dt * state.speed) % 42.0;
      const newSt = Math.min(6, Math.floor(state.timeSec / 6.0));
      if (newSt !== state.stageIdx) {
        state.stageIdx = newSt;
        syncChrome();
      } else {
        document.getElementById("timeSlider").value = state.timeSec.toFixed(2);
        document.getElementById("timeReadout").textContent = `${state.timeSec.toFixed(1).padStart(4, "0")}s / 42.0s`;
      }
      renderMainStage();
      renderMonitorPanel();
    }
    requestAnimationFrame(loop);
  }

  initUI();
  requestAnimationFrame(loop);
  })();
  </script>
</body>
</html>
"""


def render_case05_html(payload: dict[str, Any], out_html_path: Path) -> Path:
    """Inject gzip+base64 ``payload`` into the self-contained Case 05 interactive animation HTML."""
    out_html_path = Path(out_html_path)
    out_html_path.parent.mkdir(parents=True, exist_ok=True)
    compact_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    gz_b64 = base64.b64encode(gzip.compress(compact_bytes, compresslevel=6)).decode("ascii")
    html_text = HTML_TEMPLATE.replace("__CASE05_ANIMATION_GZ_B64__", gz_b64)
    out_html_path.write_text(html_text, encoding="utf-8")
    return out_html_path
