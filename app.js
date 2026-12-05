/* Polder-Canal Corridors - Interactive Web Application */

(() => {
  "use strict";

  const I18N = {
    en: {
      brand_title: "POLDER-CANAL CORRIDORS",
      nav_0: "00",
      nav_1: "01 · Corridors",
      nav_2: "02 · Anatomy",
      nav_3: "03 · 1985–2022",
      nav_4: "04 · Simulation",
      nav_5: "05 · Regimes",
      eyebrow: "PEARL RIVER DELTA",
      hero_h1: "Polder-Canal<br/>Corridors",
      hero_sub: "Urban-density linear settlements emerging along tidal embankments amid intact aquaculture polders.",
      st_1: "Corridors",
      st_2: "Footprints",
      st_3: "Clearance",
      st_4: "Zipping Scale",
      m_span: "span",
      m_bldgs: "buildings",
      m_gap: "spacing",
      a2_h2: "75 m Riparian Confinement",
      lbl_sat: "SATELLITE · Z18",
      lbl_vec: "FOOTPRINTS & POLDERS",
      a3_h2: "Longitudinal Consolidation",
      tl_bldg: "buildings",
      tl_cov: "WSF cover",
      btn_play: "▶",
      btn_pause: "❚❚",
      a4_h2: "Bistable Threshold Pinning",
      pde_conf: "dike-locked",
      w_a: "Pinned",
      w_b: "No Barrier",
      w_c: "Random",
      w_d: "Shock Δa↓",
      sl_gap: "Gap Λ",
      sl_barrier: "Barrier Θ",
      br_seed: "Seed",
      br_canal: "Canal",
      btn_reset: "Reset",
      a5_h2: "447 Corridors in Phase Space",
      rf_all: "All (447)",
      rf_1: "I · Beads",
      rf_2: "II · Pinned",
      rf_3: "III · Engulfed",
      st_lbl_gap: "gap",
      st_lbl_pol: "polder",
      st_lbl_blt: "built",
      btn_fly: "Fly to 3D ↗",
      pde_hint: "Drag on canvas to seed settlements or carve new canals",
    },
    zh: {
      brand_title: "沙田—河涌廊道",
      nav_0: "00",
      nav_1: "01 · 廊道巡礼",
      nav_2: "02 · 形态解剖",
      nav_3: "03 · 1985–2022",
      nav_4: "04 · 物理模拟",
      nav_5: "05 · 演化相图",
      eyebrow: "珠江三角洲",
      hero_h1: "沙田—河涌<br/>高密聚落廊道",
      hero_sub: "无需方向性交通偏好，沿潮汐河堤生长并受外围桑基鱼塘约束的线性高密聚落。",
      st_1: "河涌廊道",
      st_2: "建筑轮廓",
      st_3: "邻栋净距",
      st_4: "弥合尺度",
      m_span: "轴长",
      m_bldgs: "栋建筑",
      m_gap: "净距",
      a2_h2: "75 米滨涌高密锁定",
      lbl_sat: "亚米级卫片 · Z18",
      lbl_vec: "建筑与基塘肌理",
      a3_h2: "沿涌纵向固结演化",
      tl_bldg: "栋建筑",
      tl_cov: "WSF 建成率",
      btn_play: "▶",
      btn_pause: "❚❚",
      a4_h2: "双稳态势垒钉扎模拟",
      pde_conf: "堤内锁定",
      w_a: "基塘钉扎",
      w_b: "无势垒",
      w_c: "随机种子",
      w_d: "征地冲击 Δa↓",
      sl_gap: "缺口 Λ",
      sl_barrier: "势垒 Θ",
      br_seed: "播撒聚落",
      br_canal: "开挖河涌",
      btn_reset: "重置",
      a5_h2: "447 条廊道演化相空间",
      rf_all: "全部 (447)",
      rf_1: "I · 初生珠点",
      rf_2: "II · 钉扎廊道",
      rf_3: "III · 吞并街区",
      st_lbl_gap: "沿涌缺口",
      st_lbl_pol: "基塘完整",
      st_lbl_blt: "建成密度",
      btn_fly: "飞往三维实景 ↗",
      pde_hint: "在画布上按住拖拽：播撒聚落 或 开挖新河涌",
    },
  };

  let lang = "en";
  let bundle = null;
  let corridorsGeo = null;
  let buildingsGeo = null;
  let satOverlays = [];
  let map = null;
  let mapReady = false;

  let activeAct = 0;
  let activeExIdx = 0;
  let manualExUntil = 0;

  let curtainCases = [];
  let activeCurtainIdx = 0;
  let curtainPct = 50;
  let manualCurtainUntil = 0;

  let tlYear = 1985.0;
  let tlTargetYear = 1985.0;
  let tlPlaying = true;
  let manualTlUntil = 0;

  let activeWorld = "A";
  let manualPdeUntil = 0;

  let phaseFilter = "ALL";
  let selectedStar = null;
  let manualPhaseUntil = 0;
  let tick = 0;

  /* Language Toggle */
  function applyLang() {
    const dict = I18N[lang];
    document.documentElement.lang = lang === "zh" ? "zh-Hans" : "en";
    document.getElementById("btn-lang").textContent = lang === "en" ? "中文" : "EN";

    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const k = el.getAttribute("data-i18n");
      if (!dict[k]) return;
      if (k === "hero_h1") el.innerHTML = dict[k];
      else el.textContent = dict[k];
    });

    document.getElementById("btn-tl-play").textContent = tlPlaying ? dict.btn_pause : dict.btn_play;
    if (bundle) {
      renderAtlasInfo();
      updateFilmstripLabels();
      updateCurtainLabels();
      updatePdeReadout();
      if (selectedStar) renderStarCard(selectedStar);
      drawPhaseCanvas();
    }
  }

  document.getElementById("btn-lang").addEventListener("click", () => {
    lang = lang === "en" ? "zh" : "en";
    applyLang();
  });

  /* 3D Map and Building Layer */
  function attachCorridorLayers(m, procCv, hideLabels) {
    mapReady = true;
    procCv.style.opacity = "0";

    if (hideLabels) {
      m.getStyle().layers.forEach((lyr) => {
        if (lyr.type === "symbol" || lyr.id.includes("road") || lyr.id.includes("transit")) {
          try { m.setLayoutProperty(lyr.id, "visibility", "none"); } catch (_) {}
        }
      });
    }

    if (m.setFog) {
      m.setFog({
        color: "rgb(6, 10, 18)",
        "high-color": "rgb(12, 22, 36)",
        "horizon-blend": 0.08,
      });
    }

    m.addSource("pcc-501", { type: "geojson", data: corridorsGeo });
    m.addLayer({
      id: "pcc-fill",
      type: "fill",
      source: "pcc-501",
      paint: {
        "fill-color": ["match", ["get", "regime"], "II", "#E86A66", "I", "#4DA6DC", "#80BA88"],
        "fill-opacity": 0.50,
      },
    });
    m.addLayer({
      id: "pcc-outline",
      type: "line",
      source: "pcc-501",
      paint: { "line-color": "#FFE3DF", "line-width": 1.3, "line-opacity": 0.90 },
    });

    m.addSource("pcc-bldgs", { type: "geojson", data: buildingsGeo });
    m.addLayer({
      id: "pcc-3d",
      type: "fill-extrusion",
      source: "pcc-bldgs",
      minzoom: 12.5,
      paint: {
        "fill-extrusion-color": ["match", ["get", "fn"], "Res", "#EA716D", "#54A8DE"],
        "fill-extrusion-height": ["get", "h"],
        "fill-extrusion-base": 0,
        "fill-extrusion-opacity": 0.86,
      },
    });
  }

  function preloadImage(url) {
    return new Promise((resolve) => {
      const im = new Image();
      im.onload = () => {
        if (im.decode) im.decode().then(() => resolve(true)).catch(() => resolve(true));
        else resolve(true);
      };
      im.onerror = () => resolve(false);
      im.src = url;
    });
  }

  async function preloadSelfHostedOverlays() {
    const details = (satOverlays || []).filter((o) => o.tier === "detail");
    for (let i = 0; i < details.length; i += 3) {
      const batch = details.slice(i, i + 3);
      await Promise.all(batch.map(async (item) => {
        const ok = await preloadImage(item.url);
        if (!ok || !map || !mapReady) return;
        try {
          if (!map.getSource(item.id)) {
            map.addSource(item.id, {
              type: "image",
              url: item.url,
              coordinates: item.coordinates,
            });
          }
          if (!map.getLayer("lyr-" + item.id)) {
            map.addLayer({
              id: "lyr-" + item.id,
              type: "raster",
              source: item.id,
              paint: { "raster-fade-duration": 220 },
            }, "pcc-fill");
          }
        } catch (_) {}
      }));
    }

    // Also warm browser cache for optical split-curtains
    if (bundle && bundle.corridors) {
      for (const ex of bundle.corridors) {
        if (ex.curtain_sat) preloadImage(ex.curtain_sat);
        if (ex.curtain_anat) preloadImage(ex.curtain_anat);
      }
    }
  }

  function initMap() {
    const procCv = document.getElementById("procedural-stage");
    if (!window.maplibregl) {
      procCv.style.opacity = "1";
      return;
    }

    try {
      const baseOverlays = (satOverlays || []).filter((o) => o.tier === "base");
      const sources = {};
      const layers = [
        { id: "ocean-bg", type: "background", paint: { "background-color": "#060C16" } },
      ];
      baseOverlays.forEach((item) => {
        sources[item.id] = {
          type: "image",
          url: item.url,
          coordinates: item.coordinates,
        };
        layers.push({
          id: "lyr-" + item.id,
          type: "raster",
          source: item.id,
          paint: { "raster-fade-duration": 0 },
        });
      });

      map = new maplibregl.Map({
        container: "mapbox-stage",
        style: { version: 8, sources, layers },
        center: [113.40, 22.70],
        zoom: 8.8,
        pitch: 26,
        bearing: -10,
        antialias: true,
        attributionControl: false,
      });

      map.on("load", () => {
        attachCorridorLayers(map, procCv, false);
        preloadSelfHostedOverlays();
      });
      map.on("error", () => { procCv.style.opacity = "1"; });
      return;
    } catch (_) {
      map = null;
    }
    procCv.style.opacity = "1";
  }

  function drawProceduralDelta() {
    const cv = document.getElementById("procedural-stage");
    if (!cv || parseFloat(cv.style.opacity || "1") <= 0.02) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(window.innerWidth * dpr);
    const h = Math.floor(window.innerHeight * dpr);
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }

    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    if (!mapReady) {
      ctx.fillStyle = "#05080D";
      ctx.fillRect(0, 0, w, h);
    }
    if (!bundle || !bundle.corridors_phase) return;

    const pts = bundle.corridors_phase;
    const zScale = activeAct === 1 ? 2.1 : 1.15;
    ctx.save();
    ctx.translate(w * 0.56, h * 0.50);
    ctx.scale(zScale, zScale);

    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const cx = (p.lon - 113.38) * w * 1.1;
      const cy = -(p.lat - 22.72) * h * 1.3;
      const ang = ((90 - p.bearing) * Math.PI) / 180;
      const len = Math.min(p.len_m * 0.011, 24) * (1 + 0.07 * Math.sin(tick * 0.03 + i * 0.5));
      const dx = Math.cos(ang) * len, dy = -Math.sin(ang) * len;

      ctx.strokeStyle = p.regime === "II" ? "rgba(232,106,102,0.88)" : "rgba(77,166,220,0.78)";
      ctx.lineWidth = (p.regime === "II" ? 2.4 : 1.6) / Math.sqrt(zScale);
      ctx.beginPath();
      ctx.moveTo(cx - dx, cy - dy);
      ctx.lineTo(cx + dx, cy + dy);
      ctx.stroke();
    }
    ctx.restore();
  }

  /* 01 Corridor Selection */
  function initAtlas() {
    const strip = document.getElementById("corridor-filmstrip");
    strip.innerHTML = "";
    bundle.corridors.forEach((ex, idx) => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "corridor-card" + (idx === 0 ? " active" : "");
      card.innerHTML = `<img src="${ex.thumb}" alt="" loading="lazy" /><span class="ex-card-label"></span>`;
      card.addEventListener("click", () => {
        manualExUntil = Date.now() + 7000;
        selectCorridor(idx, true);
      });
      strip.appendChild(card);
    });
    updateFilmstripLabels();
    selectCorridor(0, false);
  }

  function updateFilmstripLabels() {
    document.querySelectorAll(".corridor-card .ex-card-label").forEach((el, idx) => {
      const ex = bundle.corridors[idx];
      if (!ex) return;
      const num = String(idx + 1).padStart(2, "0");
      const place = (lang === "en" ? ex.city_en : ex.city_zh).split("·").pop().trim();
      el.textContent = `${num} · ${place}`;
    });
  }

  function selectCorridor(idx, forceFly) {
    if (!bundle || !bundle.corridors[idx]) return;
    const changed = activeExIdx !== idx;
    activeExIdx = idx;

    document.querySelectorAll(".corridor-card").forEach((c, i) => c.classList.toggle("active", i === idx));
    renderAtlasInfo();

    if ((changed || forceFly) && map && mapReady) {
      const ex = bundle.corridors[idx];
      map.flyTo({
        center: [ex.lon, ex.lat],
        zoom: ex.zoom || 16.0,
        pitch: 60,
        bearing: ex.bearing || -24,
        duration: 1500,
        essential: true,
      });
    }
  }

  function renderAtlasInfo() {
    const ex = bundle.corridors[activeExIdx];
    if (!ex) return;
    const num = String(activeExIdx + 1).padStart(2, "0");
    document.getElementById("ex-counter").textContent = `${num} / 12`;
    document.getElementById("ex-city").textContent = lang === "en" ? ex.city_en : ex.city_zh;
    document.getElementById("ex-title").textContent = lang === "en" ? ex.title_en : ex.title_zh;
    document.getElementById("ex-len").textContent = `${ex.len_m.toLocaleString()} m`;
    document.getElementById("ex-elong").textContent = `${ex.elong.toFixed(1)}×`;
    document.getElementById("ex-bldgs").textContent = `${ex.bldgs}`;
    document.getElementById("ex-nn").textContent = `${ex.nn_m.toFixed(1)} m`;
  }

  /* 02 Split View and Transverse Profile */
  function initAnatomy() {
    curtainCases = bundle.corridors.filter((e) => e.curtain_sat && e.curtain_anat);
    const bar = document.getElementById("curtain-selector-bar");
    bar.innerHTML = "";
    curtainCases.forEach((_, idx) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "pill-btn" + (idx === 0 ? " active" : "");
      b.addEventListener("click", () => {
        manualCurtainUntil = Date.now() + 8000;
        setCurtainCase(idx);
      });
      bar.appendChild(b);
    });
    updateCurtainLabels();
    setCurtainCase(0);
    setCurtainSplit(50);

    const vp = document.getElementById("optical-curtain");
    let dragging = false;
    const moveSplit = (x) => {
      const r = vp.getBoundingClientRect();
      setCurtainSplit(((x - r.left) / r.width) * 100);
    };
    vp.addEventListener("pointerdown", (e) => {
      dragging = true;
      manualCurtainUntil = Date.now() + 9000;
      moveSplit(e.clientX);
    });
    window.addEventListener("pointermove", (e) => { if (dragging) moveSplit(e.clientX); });
    window.addEventListener("pointerup", () => { dragging = false; });
  }

  function updateCurtainLabels() {
    document.querySelectorAll("#curtain-selector-bar .pill-btn").forEach((btn, idx) => {
      const ex = curtainCases[idx];
      if (!ex) return;
      const place = (lang === "en" ? ex.city_en : ex.city_zh).split("·").pop().trim();
      btn.textContent = `${String(idx + 1).padStart(2, "0")} · ${place}`;
    });
  }

  function setCurtainCase(idx) {
    if (!curtainCases[idx]) return;
    activeCurtainIdx = idx;
    document.getElementById("curtain-sat").src = curtainCases[idx].curtain_sat;
    document.getElementById("curtain-anat").src = curtainCases[idx].curtain_anat;
    document.querySelectorAll("#curtain-selector-bar .pill-btn").forEach((b, i) => b.classList.toggle("active", i === idx));
  }

  function setCurtainSplit(pct) {
    curtainPct = Math.max(5, Math.min(95, pct));
    document.getElementById("curtain-sat").style.clipPath = `inset(0 ${100 - curtainPct}% 0 0)`;
    document.getElementById("curtain-handle").style.left = `${curtainPct}%`;
  }

  function drawLaserSection() {
    const cv = document.getElementById("canyon-canvas");
    const ctx = cv.getContext("2d");
    const w = cv.width, h = cv.height;
    ctx.clearRect(0, 0, w, h);

    const mid = w * 0.5, base = h - 28;
    const scale = (w - 140) / 440;

    // Polder water flanks
    ctx.fillStyle = "rgba(77, 166, 220, 0.16)";
    ctx.fillRect(70, base + 2, mid - 78 * scale - 70, 10);
    ctx.fillRect(mid + 78 * scale, base + 2, w - 70 - (mid + 78 * scale), 10);

    // Central canal
    ctx.fillStyle = "#297AB8";
    ctx.fillRect(mid - 16 * scale, base, 32 * scale, 14);

    // Tightly packed embankment buildings (-70..+70 m)
    [-66, -53, -40, -27, 19, 32, 45, 58].forEach((m, i) => {
      const bx = mid + m * scale, bw = 10.8 * scale, bh = 50 + ((i * 23) % 36);
      ctx.fillStyle = i % 3 === 0 ? "rgba(77, 166, 220, 0.80)" : "rgba(232, 106, 102, 0.86)";
      ctx.fillRect(bx, base - bh, bw, bh);
    });

    // Smooth density envelope wave
    ctx.strokeStyle = "#FF9E99";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    for (let xm = -210; xm <= 210; xm += 3) {
      const sx = mid + xm * scale;
      const ad = Math.abs(xm);
      const env = ad < 15 ? 8 : (ad <= 76 ? 82 * Math.exp(-Math.pow((ad - 42) / 34, 2)) + 12 : 4);
      const sy = base - env - 2.5 * Math.sin(tick * 0.05 + xm * 0.04);
      if (xm === -210) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.stroke();

    ctx.strokeStyle = "rgba(255,255,255,0.20)";
    ctx.beginPath(); ctx.moveTo(60, base); ctx.lineTo(w - 60, base); ctx.stroke();

    ctx.fillStyle = "rgba(245,247,250,0.55)";
    ctx.font = "13px JetBrains Mono";
    [-200, -75, 0, 75, 200].forEach((m) => {
      ctx.fillText(m === 0 ? "0 m" : `${m} m`, mid + m * scale - 18, h - 6);
    });
  }

  /* 03 Multi-Decadal Consolidation */
  function initEvolution() {
    const sl = document.getElementById("tl-slider");
    const btn = document.getElementById("btn-tl-play");

    sl.addEventListener("input", () => {
      tlPlaying = false;
      manualTlUntil = Date.now() + 8000;
      tlTargetYear = parseFloat(sl.value);
      tlYear = tlTargetYear;
      applyLang();
    });

    btn.addEventListener("click", () => {
      tlPlaying = !tlPlaying;
      manualTlUntil = Date.now() + 16000;
      if (tlPlaying && tlYear >= 2021.8) { tlYear = 1985.0; tlTargetYear = 1985.0; }
      applyLang();
    });
  }

  function renderEvolution() {
    if (!bundle || !bundle.timelapse_3d) return;
    const scene = bundle.timelapse_3d;

    if (tlPlaying) {
      tlTargetYear += 0.06;
      if (tlTargetYear > 2022.5) { tlYear = 1985.0; tlTargetYear = 1985.0; }
    }
    tlYear += (tlTargetYear - tlYear) * 0.18;

    document.getElementById("tl-year-big").textContent = String(Math.round(tlYear));
    document.getElementById("tl-slider").value = tlYear.toFixed(1);

    const cv = document.getElementById("timelapse-canvas");
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);

    const shear = 0.28, yScale = 0.62;
    const scale = (W * 0.86) / scene.span_x;
    const proj = (x, y, z) => [
      W * 0.50 + (x + shear * y) * scale,
      H * 0.56 - (yScale * y + z * 1.45) * scale,
    ];

    // Subtle pond matrix lines
    ctx.strokeStyle = "rgba(77, 166, 220, 0.12)";
    ctx.lineWidth = 1.1;
    for (let gx = -520; gx <= 520; gx += 75) {
      const [x1, y1] = proj(gx, -155, 0), [x2, y2] = proj(gx, 155, 0);
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    }
    for (const gy of [-145, -88, 88, 145]) {
      const [x1, y1] = proj(-550, gy, 0), [x2, y2] = proj(550, gy, 0);
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    }

    // Tidal canal spine
    const cPts = [[-560, -16], [560, -16], [560, 16], [-560, 16]].map(([x, y]) => proj(x, y, 0));
    ctx.fillStyle = "rgba(42, 128, 190, 0.58)";
    ctx.beginPath();
    cPts.forEach(([px, py], i) => (i ? ctx.lineTo(px, py) : ctx.moveTo(px, py)));
    ctx.closePath();
    ctx.fill();

    // Dashed corridor envelope
    if (scene.envelope && scene.envelope.length > 2) {
      ctx.save();
      ctx.setLineDash([8, 6]);
      ctx.strokeStyle = "rgba(255,255,255,0.42)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      scene.envelope.forEach(([ex, ey], i) => {
        const [px, py] = proj(ex, ey, 0);
        if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    }

    // Real polygon 3D extrusion with smooth emergence
    const active = [];
    for (let i = 0; i < scene.buildings.length; i++) {
      const b = scene.buildings[i];
      const age = tlYear - (b.yr - 0.3);
      if (age >= 0) {
        const t = Math.min(1, age / 2.2);
        const ease = t * t * (3 - 2 * t);
        active.push({ b, h: Math.max(1.5, b.h * ease) });
      }
    }
    active.sort((a, b) => b.b.cy - a.b.cy);
    document.getElementById("tl-bldg-count").textContent = String(active.length);

    active.forEach(({ b, h }) => {
      let roof = "#E86A66", wall = "#912F2E";
      if (b.yr <= 1985) { roof = "#4DA6DC"; wall = "#20597E"; }
      else if (b.yr <= 2000) { roof = "#F5A36C"; wall = "#9E5B32"; }

      const g2d = b.pts.map(([px, py]) => proj(px, py, 0));
      const r2d = b.pts.map(([px, py]) => proj(px, py, h));

      ctx.fillStyle = wall;
      ctx.strokeStyle = "rgba(6,10,17,0.55)";
      ctx.lineWidth = 0.7;
      for (let k = 0; k < g2d.length; k++) {
        const nk = (k + 1) % g2d.length;
        ctx.beginPath();
        ctx.moveTo(g2d[k][0], g2d[k][1]);
        ctx.lineTo(g2d[nk][0], g2d[nk][1]);
        ctx.lineTo(r2d[nk][0], r2d[nk][1]);
        ctx.lineTo(r2d[k][0], r2d[k][1]);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }

      ctx.fillStyle = roof;
      ctx.strokeStyle = "rgba(255,255,255,0.45)";
      ctx.beginPath();
      r2d.forEach(([rx, ry], k) => (k ? ctx.lineTo(rx, ry) : ctx.moveTo(rx, ry)));
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    });

    // Luminous zipping arcs
    if (tlYear >= 1992 && scene.zip_arcs) {
      const aAlpha = Math.min(1, (tlYear - 1992) / 5);
      scene.zip_arcs.forEach((arc, idx) => {
        ctx.strokeStyle = `rgba(255, 132, 126, ${0.78 * aAlpha})`;
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        for (let s = 0; s <= 32; s++) {
          const t = s / 32;
          const [px, py] = proj(arc.x1 + (arc.x2 - arc.x1) * t, arc.y1 + (arc.y2 - arc.y1) * t, 20 + 36 * 4 * t * (1 - t));
          if (s) ctx.lineTo(px, py); else ctx.moveTo(px, py);
        }
        ctx.stroke();

        const tp = (tick * 0.016 + idx * 0.31) % 1;
        const [qx, qy] = proj(arc.x1 + (arc.x2 - arc.x1) * tp, arc.y1 + (arc.y2 - arc.y1) * tp, 20 + 36 * 4 * tp * (1 - tp));
        ctx.fillStyle = "#fff";
        ctx.beginPath(); ctx.arc(qx, qy, 4.2, 0, Math.PI * 2); ctx.fill();
      });
    }

    drawMiniSensorCurve();
  }

  function drawMiniSensorCurve() {
    if (!bundle || !bundle.trajectories) return;
    const cv = document.getElementById("tl-sensor-canvas");
    const ctx = cv.getContext("2d");
    const w = cv.width, h = cv.height;
    ctx.clearRect(0, 0, w, h);

    const pad = 22, pw = w - pad * 1.5, ph = h - pad * 1.5;
    let wsfVal = 13;

    [["WSF Evolution", "#E86A66"], ["GLC", "#4DA6DC"], ["CLCD", "#80BA88"]].forEach(([k, col]) => {
      const rows = bundle.trajectories[k] || [];
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = col;
      ctx.globalAlpha = 0.5;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      let s = false;
      rows.forEach((r) => {
        if (r.year <= tlYear + 0.5) {
          const x = pad + ((r.year - 1985) / 37) * pw, y = pad * 0.5 + ph - (r.ring_mean / 90) * ph;
          if (!s) { ctx.moveTo(x, y); s = true; } else ctx.lineTo(x, y);
        }
      });
      ctx.stroke();
      ctx.restore();

      ctx.strokeStyle = col;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      s = false;
      rows.forEach((r) => {
        if (r.year <= tlYear + 0.5) {
          if (k === "WSF Evolution") wsfVal = Math.round(r.core_mean);
          const x = pad + ((r.year - 1985) / 37) * pw, y = pad * 0.5 + ph - (r.core_mean / 90) * ph;
          if (!s) { ctx.moveTo(x, y); s = true; } else ctx.lineTo(x, y);
        }
      });
      ctx.stroke();
    });
    document.getElementById("tl-wsf-pct").textContent = `${wsfVal}%`;
  }

  /* ==========================================================================
     04 · ULTRA-CRISP 1440×672 WEBGL GPU BISTABLE PDE SIMULATOR
     Float32 physics grid (360×168 = 4× finer) + 1440×672 GLSL Optical Shader
     ========================================================================== */
  const pde = {
    nx: 360,
    ny: 168,
    u: null,
    uTmp: null,
    aField: null,
    canal: null,
    seedsTrue: null,
    seedsRand: null,
    obs2022: null,
    texBytes: null,
    gapLam: 1.8,
    theta: 0.24,
    brush: "seed",
    pointerUV: [-1, -1],
    gl: null,
    prog: null,
    uTex: null,
    satTex: null,
    maskTex: null,
    readyTextures: 0,
  };

  function initHighResPde() {
    const N = pde.nx * pde.ny;
    pde.u = new Float32Array(N);
    pde.uTmp = new Float32Array(N);
    pde.aField = new Float32Array(N);
    pde.canal = new Uint8Array(N);
    pde.seedsTrue = new Uint8Array(N);
    pde.seedsRand = new Uint8Array(N);
    pde.obs2022 = new Uint8Array(N);
    pde.texBytes = new Uint8Array(N * 4);

    // Upsample 180×84 real terrain cleanly onto 360×168 fine grid
    const rt = bundle.real_terrain_10m;
    const rnx = rt.nx, rny = rt.ny;
    const sample10m = (arr, x, y) => {
      const sx = Math.min(rnx - 1, Math.floor((x / pde.nx) * rnx));
      const sy = Math.min(rny - 1, Math.floor((y / pde.ny) * rny));
      return arr[sy * rnx + sx] || 0;
    };

    for (let y = 0; y < pde.ny; y++) {
      for (let x = 0; x < pde.nx; x++) {
        const i = y * pde.nx + x;
        pde.canal[i] = sample10m(rt.canal, x, y) ? 1 : 0;
        pde.seedsTrue[i] = sample10m(rt.seeds, x, y) ? 1 : 0;
        pde.seedsRand[i] = sample10m(rt.seeds_rand || rt.seeds, x, y) ? 1 : 0;
        pde.obs2022[i] = sample10m(rt.obs2022, x, y) ? 1 : 0;
      }
    }

    initWebGLRenderer();
    setPdeWorld("A", false);
    bindPdeUI();
  }

  function setPdeWorld(wCode, manual) {
    if (manual) manualPdeUntil = Date.now() + 25000;
    activeWorld = wCode;
    document.querySelectorAll("[data-world]").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-world") === wCode);
    });

    if (wCode === "A") { pde.theta = 0.24; pde.gapLam = 1.8; }
    else if (wCode === "B") { pde.theta = -0.34; pde.gapLam = 1.8; }
    else if (wCode === "C") { pde.theta = 0.24; pde.gapLam = 3.2; }
    else if (wCode === "D") { pde.theta = -0.30; pde.gapLam = 1.8; }

    document.getElementById("sl-gap").value = pde.gapLam.toFixed(1);
    document.getElementById("val-gap").textContent = pde.gapLam.toFixed(1);
    document.getElementById("sl-barrier").value = pde.theta.toFixed(2);
    document.getElementById("val-barrier").textContent = (pde.theta >= 0 ? "+" : "") + pde.theta.toFixed(2);

    const aMat = 0.5 * (pde.theta + 1.0);
    const midY = pde.ny * 0.5;

    if (wCode !== "IDEAL") {
      const rt = bundle.real_terrain_10m;
      const rnx = rt.nx, rny = rt.ny;
      for (let y = 0; y < pde.ny; y++) {
        const inDike = Math.abs(y - midY) <= 15.0;
        for (let x = 0; x < pde.nx; x++) {
          const i = y * pde.nx + x;
          const sx = Math.min(rnx - 1, Math.floor((x / pde.nx) * rnx));
          const sy = Math.min(rny - 1, Math.floor((y / pde.ny) * rny));
          pde.canal[i] = rt.canal[sy * rnx + sx] ? 1 : 0;
          pde.aField[i] = inDike && !pde.canal[i] ? 0.26 : aMat;
          const s = wCode === "C" ? pde.seedsRand[i] : pde.seedsTrue[i];
          pde.u[i] = s && !pde.canal[i] ? 0.96 : 0.0;
        }
      }
      // If switching directly into Shock (D), pre-evolve pinned corridor first so shock release is dramatic!
      if (wCode === "D") {
        for (let y = 0; y < pde.ny; y++) {
          const inDike = Math.abs(y - midY) <= 15.0;
          for (let x = 0; x < pde.nx; x++) {
            const i = y * pde.nx + x;
            if (!pde.canal[i]) pde.aField[i] = inDike ? 0.26 : 0.62;
          }
        }
        for (let pre = 0; pre < 55; pre++) stepHighResPde();
        updatePdeBarrierOnly();
      }
    } else {
      const spacing = Math.max(16, Math.round(pde.gapLam * 22));
      for (let y = 0; y < pde.ny; y++) {
        const dy = Math.abs(y - midY);
        const isC = dy <= 3.5;
        for (let x = 0; x < pde.nx; x++) {
          const i = y * pde.nx + x;
          pde.canal[i] = isC ? 1 : 0;
          pde.aField[i] = dy <= 15.0 && !isC ? 0.26 : aMat;
          pde.u[i] = 0.0;
        }
      }
      for (let sx = 42; sx < pde.nx - 36; sx += spacing) {
        for (const bank of [-9, 9]) {
          for (let yy = -4; yy <= 4; yy++) {
            for (let xx = -5; xx <= 5; xx++) {
              if (xx * xx + yy * yy <= 26) {
                const id = Math.round(midY + bank + yy) * pde.nx + (sx + xx);
                if (pde.u[id] !== undefined && !pde.canal[id]) pde.u[id] = 0.96;
              }
            }
          }
        }
      }
    }
    updatePdeReadout();
  }

  function updatePdeBarrierOnly() {
    const aMat = 0.5 * (pde.theta + 1.0);
    const midY = pde.ny * 0.5;
    for (let y = 0; y < pde.ny; y++) {
      const inDike = Math.abs(y - midY) <= 15.0;
      for (let x = 0; x < pde.nx; x++) {
        const i = y * pde.nx + x;
        if (!pde.canal[i]) pde.aField[i] = inDike ? 0.26 : aMat;
      }
    }
    updatePdeReadout();
  }

  function stepHighResPde() {
    const { nx, ny, u, uTmp, aField, canal } = pde;
    const D = 1.15, r = 0.46, dt = 0.16;

    for (let iter = 0; iter < 4; iter++) {
      for (let y = 0; y < ny; y++) {
        const yU = y > 0 ? y - 1 : 0;
        const yD = y < ny - 1 ? y + 1 : ny - 1;
        const row = y * nx;
        for (let x = 0; x < nx; x++) {
          const i = row + x;
          if (canal[i]) { uTmp[i] = 0.0; continue; }
          const xL = x > 0 ? x - 1 : 0;
          const xR = x < nx - 1 ? x + 1 : nx - 1;
          const uc = u[i];
          let lap = 0.0;
          const n0 = row + xL, n1 = row + xR, n2 = yU * nx + x, n3 = yD * nx + x;
          if (!canal[n0]) lap += u[n0] - uc;
          if (!canal[n1]) lap += u[n1] - uc;
          if (!canal[n2]) lap += u[n2] - uc;
          if (!canal[n3]) lap += u[n3] - uc;

          const react = r * uc * (1.0 - uc) * (uc - aField[i]);
          uTmp[i] = Math.max(0.0, Math.min(1.0, uc + dt * (D * lap + react)));
        }
      }
      u.set(uTmp);
    }

    if (tick % 10 === 0) updatePdeReadout();
  }

  function updatePdeReadout() {
    if (!pde.u) return;
    const midY = pde.ny * 0.5;
    let activeTotal = 0, inDikeCount = 0;
    for (let y = 0; y < pde.ny; y++) {
      const inD = Math.abs(y - midY) <= 17.0;
      const row = y * pde.nx;
      for (let x = 0; x < pde.nx; x += 2) {
        if (pde.u[row + x] >= 0.48) {
          activeTotal++;
          if (inD) inDikeCount++;
        }
      }
    }
    const confPct = activeTotal > 0 ? Math.round((inDikeCount / activeTotal) * 100) : 98;
    document.getElementById("pde-confine-val").textContent = `${confPct}%`;

    const tag = document.getElementById("live-regime");
    if (pde.theta < 0) {
      tag.textContent = lang === "en" ? "UNPINNED SPRAWL" : "波前解钉扎蔓延";
    } else if (pde.gapLam > 3.8 || activeWorld === "C") {
      tag.textContent = lang === "en" ? "ISOLATED BEADS" : "离散孤立珠点";
    } else {
      tag.textContent = lang === "en" ? "PINNED CORRIDOR" : "钉扎高密廊道";
    }
  }

  /* WebGL PDE Field Renderer */
  function initWebGLRenderer() {
    const cv = document.getElementById("pde-canvas");
    const gl = cv.getContext("webgl2", { antialias: true }) || cv.getContext("webgl", { antialias: true });
    if (!gl) return;
    pde.gl = gl;

    const vsSrc = `
      attribute vec2 a_pos;
      varying vec2 v_uv;
      void main() {
        v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
        gl_Position = vec4(a_pos, 0.0, 1.0);
      }
    `;

    const fsSrc = `
      precision highp float;
      varying vec2 v_uv;
      uniform sampler2D u_field;
      uniform sampler2D u_sat;
      uniform sampler2D u_mask;
      uniform float u_time;
      uniform float u_ideal;
      uniform float u_brushMode;
      uniform vec2 u_ptr;

      void main() {
        vec3 sat = texture2D(u_sat, v_uv).rgb;
        vec4 msk = texture2D(u_mask, v_uv);

        // Sample smooth RGBA PDE state: R = u(x,t), G = dynamic canal water, B = low-barrier dike zone
        vec2 texel = vec2(1.0 / 360.0, 1.0 / 168.0);
        vec4 field = texture2D(u_field, v_uv);
        float u  = field.r;
        float dynCanal = smoothstep(0.25, 0.65, field.g);
        float dikeZone = field.b;
        float ux = texture2D(u_field, v_uv + vec2(texel.x, 0.0)).r - texture2D(u_field, v_uv - vec2(texel.x, 0.0)).r;
        float uy = texture2D(u_field, v_uv + vec2(0.0, texel.y)).r - texture2D(u_field, v_uv - vec2(0.0, texel.y)).r;
        float grad = length(vec2(ux, uy));

        // Base terrain: real sub-meter polder aerial imagery (or crisp polder grid in synthetic mode)
        vec3 col = sat;
        if (u_ideal > 0.5) {
          float gx = step(0.92, fract(v_uv.x * 26.0));
          float gy = step(0.90, fract(v_uv.y * 14.0));
          col = mix(vec3(0.03, 0.06, 0.10), vec3(0.07, 0.13, 0.19), max(gx, gy));
        }

        // Canal water shimmer (combines static mask + live carved dynamic canals)
        float baseCanal = u_ideal > 0.5 ? 0.0 : smoothstep(0.32, 0.58, msk.r);
        float isCanal = max(baseCanal, dynCanal);
        float shimmer = 0.5 + 0.5 * sin(v_uv.x * 95.0 - u_time * 2.2 + v_uv.y * 40.0);
        vec3 waterCol = mix(vec3(0.09, 0.30, 0.48), vec3(0.20, 0.52, 0.76), shimmer * 0.45);
        col = mix(col, waterCol, isCanal * 0.88);

        // Luminous thermal-ruby reaction-diffusion field u(x,t)
        float halo = smoothstep(0.06, 0.48, u);
        float core = smoothstep(0.46, 0.92, u);
        vec3 amberGlow = vec3(0.98, 0.62, 0.42);
        vec3 rubyCore  = vec3(0.90, 0.26, 0.27);
        vec3 deepCore  = vec3(0.68, 0.12, 0.16);

        vec3 fieldCol = mix(amberGlow, rubyCore, smoothstep(0.22, 0.62, u));
        fieldCol = mix(fieldCol, deepCore, smoothstep(0.70, 0.98, u));

        // Subtle directional relief highlight & isoline rings inside the active field
        float light = clamp(0.5 + 2.6 * (-ux * 0.6 - uy * 0.8), 0.2, 1.35);
        float isoRings = smoothstep(0.86, 0.98, abs(sin(u * 25.13)));
        fieldCol *= (0.85 + 0.28 * light);
        fieldCol += vec3(0.18, 0.10, 0.08) * isoRings * halo * (1.0 - isCanal);

        col = mix(col, fieldCol, halo * 0.82 * (1.0 - isCanal));
        col += vec3(0.03, 0.04, 0.05) * dikeZone * (1.0 - isCanal) * (1.0 - halo);

        // Razor-sharp glowing critical bistable wavefront at u = 0.50!
        float front = (1.0 - smoothstep(0.0, 0.042, abs(u - 0.50))) * step(0.015, grad) * (1.0 - isCanal);
        col = mix(col, vec3(1.0, 0.96, 0.92), front * 0.92);

        // Subtle 1985 ancestral nuclei cyan-ice rim & 2022 observed envelope trace (in real terrain mode)
        if (u_ideal < 0.5) {
          float seedEdge = smoothstep(0.32, 0.52, msk.b) * (1.0 - smoothstep(0.52, 0.78, msk.b));
          col = mix(col, vec3(0.45, 0.82, 1.0), seedEdge * 0.75);

          float obsEdge = smoothstep(0.38, 0.48, msk.a) * (1.0 - smoothstep(0.48, 0.58, msk.a));
          float dash = step(0.45, fract((v_uv.x * 90.0 + v_uv.y * 42.0)));
          col = mix(col, vec3(0.86, 0.94, 1.0), obsEdge * dash * 0.65);
        }

        // Interactive cursor brush ring (coral = seed, ice-blue = carve canal)
        if (u_ptr.x >= 0.0) {
          vec2 d = (v_uv - u_ptr) * vec2(2.14, 1.0);
          float ring = 1.0 - smoothstep(0.002, 0.005, abs(length(d) - 0.028));
          vec3 ptrCol = mix(vec3(1.0, 0.75, 0.65), vec3(0.35, 0.86, 1.0), u_brushMode);
          col += ptrCol * ring * 0.78;
        }

        gl_FragColor = vec4(col, 1.0);
      }
    `;

    const compile = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      return s;
    };
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(prog);
    gl.useProgram(prog);
    pde.prog = prog;

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, "a_pos");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    // Create smooth bilinear PDE field texture (LUMINANCE compatible across WebGL1 & WebGL2)
    pde.uTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, pde.uTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const loadImgTex = (url, unitIdx) => {
      const tex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + unitIdx);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([10, 18, 28, 255]));
      const im = new Image();
      im.onload = () => {
        gl.activeTexture(gl.TEXTURE0 + unitIdx);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, im);
        pde.readyTextures++;
      };
      im.src = url;
      return tex;
    };

    pde.satTex = loadImgTex("assets/pde_terrain_m0263.jpg", 1);
    pde.maskTex = loadImgTex("assets/pde_masks_m0263.png", 2);

    gl.uniform1i(gl.getUniformLocation(prog, "u_field"), 0);
    gl.uniform1i(gl.getUniformLocation(prog, "u_sat"), 1);
    gl.uniform1i(gl.getUniformLocation(prog, "u_mask"), 2);
  }

  function renderHighResPde() {
    const gl = pde.gl;
    if (!gl || !pde.prog) return;

    const N = pde.nx * pde.ny;
    for (let i = 0; i < N; i++) {
      const isC = pde.canal[i] ? 1 : 0;
      const o = i * 4;
      pde.texBytes[o]     = isC ? 0 : Math.min(255, Math.max(0, Math.round(pde.u[i] * 255)));
      pde.texBytes[o + 1] = isC ? 255 : 0;
      pde.texBytes[o + 2] = (!isC && pde.aField[i] < 0.35) ? 255 : 0;
      pde.texBytes[o + 3] = 255;
    }

    gl.viewport(0, 0, gl.canvas.width, gl.canvas.height);
    gl.useProgram(pde.prog);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, pde.uTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, pde.nx, pde.ny, 0, gl.RGBA, gl.UNSIGNED_BYTE, pde.texBytes);

    gl.uniform1f(gl.getUniformLocation(pde.prog, "u_time"), tick * 0.016);
    gl.uniform1f(gl.getUniformLocation(pde.prog, "u_ideal"), activeWorld === "IDEAL" ? 1.0 : 0.0);
    gl.uniform1f(gl.getUniformLocation(pde.prog, "u_brushMode"), pde.brush === "canal" ? 1.0 : 0.0);
    gl.uniform2f(gl.getUniformLocation(pde.prog, "u_ptr"), pde.pointerUV[0], pde.pointerUV[1]);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  function bindPdeUI() {
    document.querySelectorAll("[data-world]").forEach((btn) => {
      btn.addEventListener("click", () => setPdeWorld(btn.getAttribute("data-world") || "A", true));
    });

    const slGap = document.getElementById("sl-gap");
    const slBar = document.getElementById("sl-barrier");

    slGap.addEventListener("input", () => {
      manualPdeUntil = Date.now() + 25000;
      pde.gapLam = parseFloat(slGap.value);
      document.getElementById("val-gap").textContent = pde.gapLam.toFixed(1);
      setPdeWorld("IDEAL", true);
    });

    slBar.addEventListener("input", () => {
      manualPdeUntil = Date.now() + 25000;
      pde.theta = parseFloat(slBar.value);
      document.getElementById("val-barrier").textContent = (pde.theta >= 0 ? "+" : "") + pde.theta.toFixed(2);
      updatePdeBarrierOnly();
    });

    const bSeed = document.getElementById("btn-brush-seed");
    const bCanal = document.getElementById("btn-brush-canal");
    bSeed.addEventListener("click", () => {
      manualPdeUntil = Date.now() + 25000;
      pde.brush = "seed";
      bSeed.classList.add("active");
      bCanal.classList.remove("active");
    });
    bCanal.addEventListener("click", () => {
      manualPdeUntil = Date.now() + 25000;
      pde.brush = "canal";
      bCanal.classList.add("active");
      bSeed.classList.remove("active");
    });
    document.getElementById("btn-reset").addEventListener("click", () => setPdeWorld("A", true));

    const cv = document.getElementById("pde-canvas");
    let down = false;
    let lastGx = null;
    let lastGy = null;

    const stampBrush = (gx, gy) => {
      if (pde.brush === "canal") {
        // Dig canal channel (radius 4) and raise low-barrier embankments along both banks (radius 4..14)
        for (let dy = -14; dy <= 14; dy++) {
          for (let dx = -14; dx <= 14; dx++) {
            const d2 = dx * dx + dy * dy;
            if (d2 > 196) continue;
            const x = gx + dx, y = gy + dy;
            if (x < 0 || x >= pde.nx || y < 0 || y >= pde.ny) continue;
            const id = y * pde.nx + x;
            if (d2 <= 16) {
              pde.canal[id] = 1;
              pde.u[id] = 0.0;
            } else if (!pde.canal[id]) {
              pde.aField[id] = 0.26;
            }
          }
        }
      } else {
        for (let dy = -5; dy <= 5; dy++) {
          for (let dx = -5; dx <= 5; dx++) {
            if (dx * dx + dy * dy > 30) continue;
            const x = gx + dx, y = gy + dy;
            if (x < 0 || x >= pde.nx || y < 0 || y >= pde.ny) continue;
            const id = y * pde.nx + x;
            if (!pde.canal[id]) pde.u[id] = 0.98;
          }
        }
      }
    };

    const paint = (e) => {
      const r = cv.getBoundingClientRect();
      const u = (e.clientX - r.left) / r.width;
      const v = (e.clientY - r.top) / r.height;
      pde.pointerUV = [u, v];
      if (!down) return;
      manualPdeUntil = Date.now() + 25000;
      const gx = Math.floor(u * pde.nx);
      const gy = Math.floor(v * pde.ny);
      if (lastGx === null || lastGy === null) {
        stampBrush(gx, gy);
      } else {
        const steps = Math.max(1, Math.ceil(Math.hypot(gx - lastGx, gy - lastGy)));
        for (let s = 0; s <= steps; s++) {
          const ix = Math.round(lastGx + ((gx - lastGx) * s) / steps);
          const iy = Math.round(lastGy + ((gy - lastGy) * s) / steps);
          stampBrush(ix, iy);
        }
      }
      lastGx = gx;
      lastGy = gy;
    };

    cv.addEventListener("pointerdown", (e) => {
      down = true;
      lastGx = null;
      lastGy = null;
      paint(e);
    });
    cv.addEventListener("pointermove", paint);
    cv.addEventListener("pointerleave", () => {
      pde.pointerUV = [-1, -1];
      lastGx = null;
      lastGy = null;
    });
    window.addEventListener("pointerup", () => {
      down = false;
      lastGx = null;
      lastGy = null;
    });
  }

  /* 05 Corridor Phase Space */
  let starPts = [];

  function initPhase() {
    selectedStar = bundle.corridors_phase.find((p) => p.code === "M0051") || bundle.corridors_phase[0];
    renderStarCard(selectedStar);

    document.querySelectorAll("#regime-filters .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        manualPhaseUntil = Date.now() + 9000;
        phaseFilter = btn.getAttribute("data-reg") || "ALL";
        document.querySelectorAll("#regime-filters .pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
        drawPhaseCanvas();
      });
    });

    const cv = document.getElementById("phase-canvas");
    const pick = (e) => {
      const r = cv.getBoundingClientRect();
      const mx = ((e.clientX - r.left) / r.width) * cv.width;
      const my = ((e.clientY - r.top) / r.height) * cv.height;
      let best = null, bestD = 26;
      for (let i = 0; i < starPts.length; i++) {
        const s = starPts[i];
        if (phaseFilter !== "ALL" && s.pt.regime !== phaseFilter) continue;
        const d = Math.hypot(s.x - mx, s.y - my);
        if (d < bestD) { bestD = d; best = s.pt; }
      }
      if (best && best !== selectedStar) {
        selectedStar = best;
        renderStarCard(best);
        drawPhaseCanvas();
      }
    };
    cv.addEventListener("pointermove", pick);
    cv.addEventListener("click", pick);

    document.getElementById("btn-fly-star").addEventListener("click", () => {
      if (!selectedStar) return;
      document.getElementById("act-atlas").scrollIntoView({ behavior: "smooth" });
      manualExUntil = Date.now() + 10000;
      if (map && mapReady) {
        map.flyTo({
          center: [selectedStar.lon, selectedStar.lat],
          zoom: 16.0,
          pitch: 60,
          bearing: selectedStar.bearing || -20,
          duration: 1800,
        });
      }
    });
  }

  function renderStarCard(pt) {
    const rMap = lang === "en"
      ? { I: "I · Beads", II: "II · Pinned", III: "III · Engulfed" }
      : { I: "I · 珠点", II: "II · 钉扎", III: "III · 吞并" };
    const subZh = {
      "Doumen-Zhuhai": "珠海 · 斗门",
      "Panyu-Nansha": "广州 · 番禺—南沙",
      "Pearl River Delta": "珠江三角洲",
      "Shunde-Foshan": "佛山 · 顺德",
      "Zhongshan Plain": "中山水乡平原",
    };
    document.getElementById("st-code").textContent = pt.code;
    document.getElementById("st-regime").textContent = rMap[pt.regime] || "II";
    document.getElementById("st-sub").textContent = lang === "en" ? pt.subregion : (subZh[pt.subregion] || pt.subregion);
    document.getElementById("st-gap").textContent = `${pt.gap_m} m`;
    document.getElementById("st-pol").textContent = `${Math.round(pt.polder_pct)}%`;
    document.getElementById("st-blt").textContent = `${Math.round(pt.built_pct)}%`;
    document.getElementById("st-preview").src =
      pt.regime === "I" ? "assets/thumb_PCC-11.jpg" : (pt.regime === "III" ? "assets/thumb_PCC-12.jpg" : "assets/thumb_PCC-02.jpg");
  }

  function drawPhaseCanvas() {
    if (!bundle || !bundle.corridors_phase) return;
    const cv = document.getElementById("phase-canvas");
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);

    const padL = 78, padR = 300, padT = 36, padB = 60;
    const pw = W - padL - padR, ph = H - padT - padB;
    const xOf = (g) => padL + (Math.min(600, Math.max(0, g)) / 600) * pw;
    const yOf = (p) => padT + ph - ((Math.min(100, Math.max(20, p)) - 20) / 80) * ph;

    const x288 = xOf(288), y62 = yOf(62);

    ctx.fillStyle = "rgba(232, 106, 102, 0.06)";
    ctx.fillRect(padL, padT, x288 - padL, y62 - padT);
    ctx.fillStyle = "rgba(128, 186, 136, 0.05)";
    ctx.fillRect(padL, y62, pw, padT + ph - y62);

    ctx.strokeStyle = "rgba(232, 106, 102, 0.75)";
    ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.moveTo(x288, padT); ctx.lineTo(x288, y62); ctx.stroke();

    ctx.save();
    ctx.setLineDash([7, 6]);
    ctx.strokeStyle = "rgba(255,255,255,0.42)";
    ctx.beginPath(); ctx.moveTo(padL, y62); ctx.lineTo(padL + pw, y62); ctx.stroke();
    ctx.restore();

    starPts = [];
    bundle.corridors_phase.forEach((pt, idx) => {
      const jx = Math.sin(idx * 12.989) * 12;
      const sx = xOf(pt.gap_m + jx), sy = yOf(pt.polder_pct);
      starPts.push({ x: sx, y: sy, pt });

      const on = phaseFilter === "ALL" || phaseFilter === pt.regime;
      const col = pt.regime === "II" ? "#E86A66" : (pt.regime === "I" ? "#4DA6DC" : "#80BA88");
      const isSel = selectedStar && selectedStar.code === pt.code;

      ctx.globalAlpha = on ? 0.88 : 0.12;
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(sx, sy, isSel ? 9.0 : 5.2, 0, Math.PI * 2);
      ctx.fill();

      if (isSel) {
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 2.4;
        ctx.stroke();
      }
    });
    ctx.globalAlpha = 1.0;

    ctx.fillStyle = "rgba(245,247,250,0.68)";
    ctx.font = "15px JetBrains Mono";
    ctx.fillText("ℓc = 288 m", x288 + 10, padT + 22);
    ctx.fillText("62%", padL - 44, y62 + 5);
    ctx.fillText(lang === "en" ? "Initial Axial Gap L_gap (0 – 600 m)" : "初始沿涌缺口 L_gap (0 – 600 m)", padL + pw * 0.32, H - 18);

    ctx.save();
    ctx.translate(26, padT + ph * 0.68);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(lang === "en" ? "Surrounding Polder Integrity (%)" : "外围基塘完整度 (%)", 0, 0);
    ctx.restore();
  }

  /* Scroll Handler */
  function onScroll() {
    const sy = window.scrollY;
    const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    document.getElementById("scroll-progress-bar").style.width = `${Math.min(100, (sy / maxS) * 100)}%`;

    const vh = window.innerHeight;
    let cur = activeAct;

    document.querySelectorAll(".act-track").forEach((tr) => {
      const r = tr.getBoundingClientRect();
      const id = Number(tr.getAttribute("data-act") || 0);
      if (r.top <= vh * 0.42 && r.bottom >= vh * 0.35) cur = id;

      const p = Math.max(0, Math.min(1, -r.top / Math.max(1, r.height - vh)));

      if (id === 0 && r.bottom > 0 && map && mapReady && activeAct === 0) {
        const p0 = Math.max(0, Math.min(1, -r.top / (vh * 0.65)));
        map.jumpTo({
          center: [113.40 + p0 * 0.04, 22.70 + p0 * 0.05],
          zoom: 8.8 + p0 * 2.2,
          pitch: 26 + p0 * 26,
          bearing: -10 + p0 * 16,
        });
      }

      if (id === 1 && r.top <= 60 && r.bottom >= vh * 0.5 && Date.now() > manualExUntil) {
        selectCorridor(Math.min(11, Math.floor(p * 12)), false);
      }

      if (id === 2 && r.top <= 60 && r.bottom >= vh * 0.5 && Date.now() > manualCurtainUntil && curtainCases.length) {
        const sc = p * Math.min(4, curtainCases.length);
        const ci = Math.min(curtainCases.length - 1, Math.floor(sc));
        if (ci !== activeCurtainIdx) setCurtainCase(ci);
        setCurtainSplit(10 + (sc - ci) * 80);
      }

      if (id === 3 && r.top <= 60 && r.bottom >= vh * 0.5 && !tlPlaying && Date.now() > manualTlUntil) {
        tlTargetYear = 1985.0 + p * 37.0;
      }

      if (id === 4 && r.top <= 60 && r.bottom >= vh * 0.5 && Date.now() > manualPdeUntil) {
        const wOrder = ["A", "B", "C", "D"];
        const wNext = wOrder[Math.min(3, Math.floor(p * 4))];
        if (wNext !== activeWorld) setPdeWorld(wNext, false);
      }
    });

    if (cur !== activeAct) {
      const enter1 = cur === 1 && activeAct !== 1;
      activeAct = cur;
      document.querySelectorAll("#hud-nav .nav-link").forEach((n) => {
        n.classList.toggle("active", Number(n.getAttribute("data-nav")) === activeAct);
      });
      if (enter1 && map && mapReady) selectCorridor(activeExIdx, true);
    }
  }

  /* Initialization */
  async function boot() {
    const [bRes, cRes, bldgRes, satRes] = await Promise.all([
      fetch("data/observatory_bundle.json"),
      fetch("data/pcc_corridors_501.geojson"),
      fetch("data/showcase_buildings.geojson"),
      fetch("data/sat_overlays.json"),
    ]);
    bundle = await bRes.json();
    corridorsGeo = await cRes.json();
    buildingsGeo = await bldgRes.json();
    satOverlays = await satRes.json();

    initMap();
    initAtlas();
    initAnatomy();
    initEvolution();
    initHighResPde();
    initPhase();
    applyLang();

    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    // Warm-up PDE so initial frame shows luminous active wavefronts immediately
    for (let w = 0; w < 28; w++) stepHighResPde();
    renderHighResPde();
    drawLaserSection();
    renderEvolution();
    drawPhaseCanvas();

    function frame() {
      tick++;
      if (activeAct <= 1 && !mapReady) drawProceduralDelta();
      if (activeAct === 2) drawLaserSection();
      if (activeAct === 3) renderEvolution();
      if (activeAct === 4) {
        stepHighResPde();
        renderHighResPde();
      }
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  boot();
})();
