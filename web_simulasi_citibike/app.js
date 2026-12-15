// Mengelola visualisasi peta vektor 3D GeoJSON, grafik 24 jam, dan kontrol interaktif purwarupa web.
import { STATIONS, VERIFIED_SUMMARY, runCoupledDES } from "./sim_engine.js";

const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// 1. MOTION STACK: LENIS (SOLE SMOOTH SCROLL) + GSAP SCROLLTRIGGER
let lenisInstance = null;

// Menginisialisasi animasi antarmuka GSAP dan gulir halus Lenis secara aman.
function initMotion() {
  if (prefersReducedMotion || typeof window.gsap === "undefined") return;
  const { gsap, ScrollTrigger, Lenis } = window;
  if (ScrollTrigger) gsap.registerPlugin(ScrollTrigger);

  if (typeof Lenis !== "undefined") {
    lenisInstance = new Lenis({
      duration: 1.05,
      easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
      smoothWheel: true,
    });
    if (ScrollTrigger) {
      lenisInstance.on("scroll", ScrollTrigger.update);
    }
    gsap.ticker.add((time) => {
      lenisInstance && lenisInstance.raf(time * 1000);
    });
    gsap.ticker.lagSmoothing(0);
  }

  // Accessible word-by-word heading choreography
  document.querySelectorAll("[data-reveal-words]").forEach((el) => {
    const rawText = el.textContent.trim();
    el.setAttribute("aria-label", rawText);
    const words = Array.from(el.childNodes);
    const frag = document.createDocumentFragment();

    words.forEach((node) => {
      if (node.nodeType === Node.TEXT_NODE) {
        node.textContent.split(/(\s+)/).forEach((tok) => {
          if (!tok.trim()) {
            frag.appendChild(document.createTextNode(tok));
          } else {
            const span = document.createElement("span");
            span.className = "reveal-word";
            span.setAttribute("aria-hidden", "true");
            span.textContent = tok;
            frag.appendChild(span);
          }
        });
      } else if (node.nodeType === Node.ELEMENT_NODE) {
        const clone = node.cloneNode(true);
        clone.classList.add("reveal-word");
        clone.setAttribute("aria-hidden", "true");
        frag.appendChild(clone);
      }
    });
    el.textContent = "";
    el.appendChild(frag);

    const targets = el.querySelectorAll(".reveal-word");
    const isHero = el.closest(".hero") !== null;
    if (isHero) {
      gsap.from(targets, {
        y: 18,
        opacity: 0,
        duration: 0.65,
        stagger: 0.04,
        ease: "power3.out",
        clearProps: "transform,opacity",
      });
    } else if (ScrollTrigger) {
      gsap.from(targets, {
        y: 16,
        opacity: 0,
        duration: 0.55,
        stagger: 0.035,
        ease: "power2.out",
        clearProps: "transform,opacity",
        scrollTrigger: { trigger: el, start: "top 86%", once: true },
      });
    }
  });

  if (document.fonts && ScrollTrigger) {
    document.fonts.ready.then(() => ScrollTrigger.refresh());
  }

  window.addEventListener("beforeunload", () => {
    if (lenisInstance) {
      lenisInstance.destroy();
      lenisInstance = null;
    }
    if (ScrollTrigger) ScrollTrigger.getAll().forEach((st) => st.kill());
  });
}

// 2. STATIC VERIFIED TABLES & 500-REPLICATION CHART
// Mengisi tabel metrik verifikasi dan skenario Monte Carlo dari hasil simulasi.
function populateVerifiedTables() {
  const gbfsTbody = document.getElementById("gbfsTableBody");
  if (gbfsTbody) {
    const rows = STATIONS.map((s) => {
      const add = s.capExp - s.capGbfs;
      const expStr = add > 0 ? `${s.capExp} (+${add})` : `${s.capExp}`;
      return `<tr>
        <td>${s.name}</td>
        <td>${s.role === "transit" ? "Transit Hub" : "Permukiman"}</td>
        <td class="num">${s.capGbfs} dok</td>
        <td class="num ${add > 0 ? "delta-pos" : ""}">${expStr}</td>
      </tr>`;
    }).join("");
    gbfsTbody.innerHTML =
      rows +
      `<tr style="font-weight:700;">
        <td>Total Klaster 8 Stasiun</td>
        <td>—</td>
        <td class="num">216 dok</td>
        <td class="num delta-pos">264 dok (+48)</td>
      </tr>`;
  }

  const costTbody = document.getElementById("costTableBody");
  if (costTbody) {
    const costRows = [
      { label: "1. Existing (0 Truk)", capex: "$0", opex: "$0", fail: "16,34%" },
      { label: "2. Usulan 1: 1 Truk Reaktif", capex: "~$0 (sewa)", opex: "$135rb–$180rb", fail: "10,71%" },
      { label: "3. Usulan 2: Hibrid + Bike Angels 20%", capex: "~$0", opex: "$140rb–$195rb", fail: "8,70%" },
      { label: "4. Usulan 3: Ekspansi +48 Dok + Truk", capex: "$96rb–$168rb", opex: "$130rb–$175rb", fail: "6,93%" },
    ];
    costTbody.innerHTML = costRows
      .map(
        (r) => `<tr>
        <td>${r.label}</td>
        <td class="num">${r.capex}</td>
        <td class="num">${r.opex}</td>
        <td class="num"><strong>${r.fail}</strong></td>
      </tr>`
      )
      .join("");
  }

  const mcTbody = document.getElementById("mcTableBody");
  if (mcTbody) {
    mcTbody.innerHTML = VERIFIED_SUMMARY.mc500
      .map(
        (r) => `<tr>
        <td>${r.label}</td>
        <td class="num"><strong>${r.mean.toFixed(2).replace(".", ",")}%</strong></td>
        <td class="num">[${r.ciLow.toFixed(1).replace(".", ",")}–${r.ciHigh.toFixed(1).replace(".", ",")}%]</td>
        <td class="num ${r.diff < 0 ? "delta-pos" : ""}">${r.diff === 0 ? "Ref" : r.diff.toFixed(2).replace(".", ",") + "%"}</td>
      </tr>`
      )
      .join("");
  }

  const mcCanvas = document.getElementById("mc500Chart");
  if (mcCanvas && typeof window.Chart !== "undefined") {
    new window.Chart(mcCanvas, {
      type: "bar",
      data: {
        labels: VERIFIED_SUMMARY.mc500.map((d) => d.short),
        datasets: [
          {
            label: "Rata-rata Kegagalan (%)",
            data: VERIFIED_SUMMARY.mc500.map((d) => d.mean),
            backgroundColor: ["#C94C2B", "#1F2430", "#1E5BF0", "#137B5B"],
            borderRadius: 4,
            barPercentage: 0.62,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: prefersReducedMotion ? false : { duration: 600 },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const item = VERIFIED_SUMMARY.mc500[ctx.dataIndex];
                return `${item.mean.toFixed(2)}% (CI 95%: ${item.ciLow.toFixed(2)}% – ${item.ciHigh.toFixed(2)}%)`;
              },
            },
          },
        },
        scales: {
          y: {
            beginAtZero: true,
            max: 20,
            ticks: { callback: (v) => v + "%" },
            grid: { color: "rgba(20,23,31,0.08)" },
          },
          x: { grid: { display: false } },
        },
      },
    });
  }
}

// 3. INTERACTIVE COUPLED DES SIMULATOR + LIVE HUDSON MAP CANVAS
const PRESETS = {
  existing: { nTrucks: 0, truckSpeedKmh: 18, truckCap: 20, angelProb: 0.0, hybridMode: false, expandBottlenecks: false },
  reactive1: { nTrucks: 1, truckSpeedKmh: 18, truckCap: 20, angelProb: 0.0, hybridMode: false, expandBottlenecks: false },
  hybridAngels: { nTrucks: 1, truckSpeedKmh: 18, truckCap: 20, angelProb: 0.2, hybridMode: true, expandBottlenecks: false },
  dockExpand: { nTrucks: 1, truckSpeedKmh: 18, truckCap: 20, angelProb: 0.0, hybridMode: true, expandBottlenecks: true },
};

let snapshots = [];
let frameIdx = 0;
let playing = !prefersReducedMotion;
let rafId = null;
let lastTick = 0;
let liveChart = null;
let mlMap = null;
let mlReady = false;
let is3D = true;

// Membentuk fitur GeoJSON kondisi stasiun beserta tingkat keterisian dok terkini.
function buildStationsGeoJSON(snap) {
  return {
    type: "FeatureCollection",
    features: STATIONS.map((s, i) => {
      const stock = snap ? snap.stock[i] : Math.round(s.capGbfs * s.overnightRatio);
      const cap = snap ? snap.caps[i] : s.capGbfs;
      const fill = cap > 0 ? stock / cap : 0;
      const pct = Math.round(fill * 100);
      const critical = fill < 0.15 || fill > 0.9;
      return {
        type: "Feature",
        properties: {
          id: s.id,
          short: s.short,
          name: s.name,
          role: s.role === "transit" ? "Transit Hub" : "Permukiman",
          stock,
          cap,
          pct,
          label: `${s.short} ${stock}/${cap}`,
          color: critical ? "#C94C2B" : "#137B5B",
          radius: 6 + Math.sqrt(cap) * 1.15,
          haloRadius: 12 + Math.sqrt(cap) * 1.75,
        },
        geometry: { type: "Point", coordinates: [s.lng, s.lat] },
      };
    }),
  };
}

// Membentuk fitur GeoJSON posisi truk rebalancing secara waktu nyata.
function buildTrucksGeoJSON(snap) {
  const features = [];
  if (snap && snap.trucks) {
    snap.trucks.forEach((tr) => {
      const sFrom = STATIONS[tr.from];
      const sTo = STATIONS[tr.to];
      const lat = sFrom.lat + (sTo.lat - sFrom.lat) * tr.progress;
      const lng = sFrom.lng + (sTo.lng - sFrom.lng) * tr.progress;
      if (tr.from !== tr.to) {
        features.push({
          type: "Feature",
          properties: { kind: "route", id: tr.id },
          geometry: {
            type: "LineString",
            coordinates: [
              [sFrom.lng, sFrom.lat],
              [sTo.lng, sTo.lat],
            ],
          },
        });
      }
      features.push({
        type: "Feature",
        properties: { kind: "truck", id: tr.id, load: tr.load, label: `Truk #${tr.id + 1} (${tr.load})` },
        geometry: { type: "Point", coordinates: [lng, lat] },
      });
    });
  }
  return { type: "FeatureCollection", features };
}

// Memuat peta vektor 3D MapLibre dan menautkan layer GeoJSON koridor Sungai Hudson.
async function initGeoJSONMap() {
  const container = document.getElementById("geoMap");
  if (!container || typeof window.maplibregl === "undefined") return;
  const maplibregl = window.maplibregl;

  mlMap = new maplibregl.Map({
    container,
    style: "https://tiles.openfreemap.org/styles/positron",
    center: [-74.0355, 40.7318],
    zoom: 12.6,
    pitch: prefersReducedMotion ? 0 : 42,
    bearing: prefersReducedMotion ? 0 : -12,
    antialias: true,
    cooperativeGestures: true,
  });

  mlMap.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "top-right");

  mlMap.on("load", async () => {
    try {
      // Optional 3D building extrusions if OpenFreeMap vector source is present
      const style = mlMap.getStyle();
      const buildingSrc = style.sources && style.sources.openmaptiles ? "openmaptiles" : null;
      if (buildingSrc) {
        mlMap.addLayer({
          id: "hudson-3d-buildings",
          source: buildingSrc,
          "source-layer": "building",
          type: "fill-extrusion",
          minzoom: 12,
          paint: {
            "fill-extrusion-color": "#D7DDE6",
            "fill-extrusion-height": ["coalesce", ["get", "render_height"], 14],
            "fill-extrusion-base": ["coalesce", ["get", "render_min_height"], 0],
            "fill-extrusion-opacity": 0.55,
          },
        });
      }

      // Load real Hudson Corridor GeoJSON file
      const resp = await fetch("./hudson_corridor.geojson");
      const corridorGeo = await resp.json();

      mlMap.addSource("hudson-corridor", { type: "geojson", data: corridorGeo });
      mlMap.addLayer({
        id: "corridor-fill",
        type: "fill",
        source: "hudson-corridor",
        filter: ["==", ["get", "featureType"], "corridor_boundary"],
        paint: { "fill-color": "#1E5BF0", "fill-opacity": 0.04 },
      });
      mlMap.addLayer({
        id: "corridor-outline",
        type: "line",
        source: "hudson-corridor",
        filter: ["==", ["get", "featureType"], "corridor_boundary"],
        paint: { "line-color": "#14171F", "line-width": 1.2, "line-dasharray": [3, 3], "line-opacity": 0.45 },
      });
      mlMap.addLayer({
        id: "path-rail-line",
        type: "line",
        source: "hudson-corridor",
        filter: ["==", ["get", "featureType"], "path_rail"],
        paint: { "line-color": "#1E5BF0", "line-width": 3, "line-dasharray": [2, 1.5], "line-opacity": 0.72 },
      });

      // Live dynamic GeoJSON stations source
      const initSnap = snapshots.length ? snapshots[frameIdx] : null;
      mlMap.addSource("live-stations", { type: "geojson", data: buildStationsGeoJSON(initSnap) });
      mlMap.addLayer({
        id: "stations-halo",
        type: "circle",
        source: "live-stations",
        paint: {
          "circle-radius": ["get", "haloRadius"],
          "circle-color": ["get", "color"],
          "circle-opacity": 0.22,
        },
      });
      mlMap.addLayer({
        id: "stations-dot",
        type: "circle",
        source: "live-stations",
        paint: {
          "circle-radius": ["get", "radius"],
          "circle-color": ["get", "color"],
          "circle-stroke-color": "#FFFFFF",
          "circle-stroke-width": 2.2,
        },
      });
      mlMap.addLayer({
        id: "stations-label",
        type: "symbol",
        source: "live-stations",
        layout: {
          "text-field": ["get", "label"],
          "text-size": 11,
          "text-font": ["Noto Sans Regular"],
          "text-offset": [0, 1.45],
          "text-anchor": "top",
          "text-allow-overlap": false,
        },
        paint: {
          "text-color": "#14171F",
          "text-halo-color": "#FFFFFF",
          "text-halo-width": 1.6,
        },
      });

      // Live dynamic trucks source
      mlMap.addSource("live-trucks", { type: "geojson", data: buildTrucksGeoJSON(initSnap) });
      mlMap.addLayer({
        id: "trucks-route",
        type: "line",
        source: "live-trucks",
        filter: ["==", ["get", "kind"], "route"],
        paint: { "line-color": "#1E5BF0", "line-width": 3, "line-dasharray": [2, 2] },
      });
      mlMap.addLayer({
        id: "trucks-dot",
        type: "circle",
        source: "live-trucks",
        filter: ["==", ["get", "kind"], "truck"],
        paint: {
          "circle-radius": 8,
          "circle-color": "#1E5BF0",
          "circle-stroke-color": "#FFFFFF",
          "circle-stroke-width": 2.5,
        },
      });

      // Interactive click popup on stations
      mlMap.on("click", "stations-dot", (e) => {
        const f = e.features && e.features[0];
        if (!f) return;
        const p = f.properties;
        new maplibregl.Popup({ offset: 12 })
          .setLngLat(f.geometry.coordinates)
          .setHTML(`<strong>${p.name}</strong><br/>Peran: ${p.role}<br/>Stok: <strong>${p.stock} / ${p.cap}</strong> (${p.pct}%)`)
          .addTo(mlMap);
      });
      mlMap.on("mouseenter", "stations-dot", () => (mlMap.getCanvas().style.cursor = "pointer"));
      mlMap.on("mouseleave", "stations-dot", () => (mlMap.getCanvas().style.cursor = ""));

      // Fit all 8 stations proportionally with generous margin so nothing is clipped
      mlMap.fitBounds(
        [
          [-74.0475, 40.7138],
          [-74.0255, 40.7505],
        ],
        {
          padding: { top: 36, bottom: 44, left: 42, right: 42 },
          pitch: prefersReducedMotion ? 0 : 40,
          bearing: prefersReducedMotion ? 0 : -12,
          duration: 0,
        }
      );

      mlReady = true;
      if (snapshots.length) drawNetworkMap(snapshots[frameIdx]);
    } catch (err) {
      console.warn("Gagal memuat layer MapLibre GeoJSON:", err);
    }
  });

  const btnPitch = document.getElementById("btnPitchToggle");
  if (btnPitch) {
    btnPitch.addEventListener("click", () => {
      if (!mlMap) return;
      is3D = !is3D;
      btnPitch.textContent = is3D ? "3D" : "2D";
      mlMap.easeTo({ pitch: is3D ? 48 : 0, bearing: is3D ? -16 : 0, duration: prefersReducedMotion ? 0 : 500 });
    });
  }
}

// Membaca konfigurasi skenario dan parameter kontrol dari panel pengguna.
function readParams() {
  return {
    nTrucks: Number(document.getElementById("inpTrucks").value),
    truckSpeedKmh: Number(document.getElementById("inpSpeed").value),
    truckCap: Number(document.getElementById("inpCap").value),
    angelProb: Number(document.getElementById("inpAngels").value) / 100,
    seed: Number(document.getElementById("inpSeed").value),
    hybridMode: document.getElementById("chkHybrid").checked,
    expandBottlenecks: document.getElementById("chkExpand").checked,
  };
}

// Memperbarui label numerik kontrol parameter secara langsung.
function syncControlLabels() {
  const p = readParams();
  document.getElementById("valTrucks").textContent = `${p.nTrucks} truk`;
  document.getElementById("valSpeed").textContent = `${p.truckSpeedKmh} km/jam`;
  document.getElementById("valCap").textContent = `${p.truckCap} sepeda`;
  document.getElementById("valAngels").textContent = `${Math.round(p.angelProb * 100)}%`;
  document.getElementById("valSeed").textContent = String(p.seed);
  document.getElementById("capBadge").textContent = p.expandBottlenecks ? "264 dok (+48)" : "216 dok GBFS";
}

// Memformat menit simulasi menjadi tampilan jam digital HH:MM.
function formatClock(minutes) {
  const hh = String(Math.floor(minutes / 60)).padStart(2, "0");
  const mm = String(minutes % 60).padStart(2, "0");
  return `${hh}:${mm}`;
}

// Merender kartu ringkasan inventori untuk delapan stasiun klaster.
function buildStationCards() {
  const grid = document.getElementById("stationGrid");
  if (!grid) return;
  grid.innerHTML = STATIONS.map(
    (s) => `<div class="st-card" data-sid="${s.id}">
      <div class="st-head">
        <span>${s.short}</span>
        <span class="mono" id="stVal-${s.id}">0/0</span>
      </div>
      <div class="st-track"><div class="st-fill" id="stBar-${s.id}" style="width:0%"></div></div>
      <div class="st-meta">
        <span>${s.role === "transit" ? "Transit Hub" : "Permukiman"}</span>
        <span id="stPct-${s.id}">0%</span>
      </div>
    </div>`
  ).join("");
}

// Memperbarui tampilan layer stasiun dan truk pada peta vektor 3D.
function drawNetworkMap(snap) {
  if (!mlMap || !mlReady) return;
  const stSrc = mlMap.getSource("live-stations");
  if (stSrc) stSrc.setData(buildStationsGeoJSON(snap));
  const trSrc = mlMap.getSource("live-trucks");
  if (trSrc) trSrc.setData(buildTrucksGeoJSON(snap));
}

// Menampilkan kondisi simulasi, indikator KPI, dan titik grafik pada menit terpilih.
function renderFrame(idx) {
  if (!snapshots.length) return;
  const snap = snapshots[Math.min(idx, snapshots.length - 1)];

  document.getElementById("kpiClock").textContent = formatClock(snap.t);
  document.getElementById("kpiFail").textContent = `${snap.failPct.toFixed(2).replace(".", ",")}%`;
  document.getElementById("kpiSplit").textContent = `${snap.stockouts} / ${snap.dockFulls}`;
  document.getElementById("kpiTruck").textContent = `${snap.bikesMoved} / ${snap.truckKm.toFixed(1).replace(".", ",")}`;
  document.getElementById("kpiCons").textContent = String(snap.consErr);

  STATIONS.forEach((s, i) => {
    const pct = Math.round((snap.stock[i] / snap.caps[i]) * 100);
    const bar = document.getElementById(`stBar-${s.id}`);
    const val = document.getElementById(`stVal-${s.id}`);
    const pEl = document.getElementById(`stPct-${s.id}`);
    if (bar && val && pEl) {
      val.textContent = `${snap.stock[i]}/${snap.caps[i]}`;
      pEl.textContent = `${pct}%`;
      bar.style.width = `${pct}%`;
      bar.style.backgroundColor = pct < 15 || pct > 90 ? "var(--vermilion)" : "var(--emerald)";
    }
  });

  drawNetworkMap(snap);

  if (liveChart) {
    liveChart.data.labels = snapshots.slice(0, idx + 1).map((x) => formatClock(x.t));
    liveChart.data.datasets[0].data = snapshots.slice(0, idx + 1).map((x) => Number(x.failPct.toFixed(2)));
    liveChart.update("none");
  }
}

// Menghitung ulang simulasi saat parameter berubah dan merender ulang tampilan.
function recomputeSimulation(jumpToEnd = false) {
  syncControlLabels();
  snapshots = runCoupledDES(readParams());
  frameIdx = jumpToEnd || prefersReducedMotion ? snapshots.length - 1 : 0;
  renderFrame(frameIdx);
}

// Menginisialisasi grafik garis lintasan kegagalan layanan 24 jam memakai Chart.js.
function initLiveChart() {
  const ctx = document.getElementById("liveChart");
  if (!ctx || typeof window.Chart === "undefined") return;
  liveChart = new window.Chart(ctx, {
    type: "line",
    data: {
      labels: [],
      datasets: [
        {
          label: "Tingkat Gagal Kumulatif (%)",
          data: [],
          borderColor: "#C94C2B",
          backgroundColor: "rgba(201, 76, 43, 0.10)",
          borderWidth: 2,
          fill: true,
          pointRadius: 0,
          tension: 0.25,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: { legend: { display: false } },
      scales: {
        y: {
          beginAtZero: true,
          suggestedMax: 22,
          ticks: { callback: (v) => v + "%" },
          grid: { color: "rgba(20,23,31,0.08)" },
        },
        x: {
          ticks: { maxTicksLimit: 8 },
          grid: { display: false },
        },
      },
    },
  });
}

// Menjalankan siklus animasi pemutaran simulasi berbasis requestAnimationFrame.
function loop(ts) {
  if (playing && !document.hidden && ts - lastTick >= 95) {
    lastTick = ts;
    if (frameIdx < snapshots.length - 1) {
      frameIdx++;
      renderFrame(frameIdx);
    } else {
      frameIdx = 0;
    }
  }
  rafId = requestAnimationFrame(loop);
}

// Menghubungkan seluruh tombol preset, slider, dan kontrol pemutar dengan mesin simulasi.
function bindSimulatorUI() {
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      const badge = document.getElementById("activeScenarioBadge");
      if (badge) badge.textContent = btn.textContent.trim();
      const cfg = PRESETS[btn.dataset.preset];
      document.getElementById("inpTrucks").value = cfg.nTrucks;
      document.getElementById("inpSpeed").value = cfg.truckSpeedKmh;
      document.getElementById("inpCap").value = cfg.truckCap;
      document.getElementById("inpAngels").value = Math.round(cfg.angelProb * 100);
      document.getElementById("chkHybrid").checked = cfg.hybridMode;
      document.getElementById("chkExpand").checked = cfg.expandBottlenecks;
      recomputeSimulation(false);
    });
  });

  window.__setSimFrame = (idx) => {
    playing = false;
    frameIdx = Math.max(0, Math.min(idx, snapshots.length - 1));
    renderFrame(frameIdx);
  };

  ["inpTrucks", "inpSpeed", "inpCap", "inpAngels", "inpSeed", "chkHybrid", "chkExpand"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => {
      document.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("is-active"));
      recomputeSimulation(false);
    });
  });

  const btnPP = document.getElementById("btnPlayPause");
  const updatePlayBtn = () => {
    btnPP.innerHTML = playing
      ? '<iconify-icon icon="solar:pause-bold" width="15" aria-hidden="true"></iconify-icon> Jeda'
      : '<iconify-icon icon="solar:play-bold" width="15" aria-hidden="true"></iconify-icon> Putar';
  };
  updatePlayBtn();

  btnPP.addEventListener("click", () => {
    playing = !playing;
    updatePlayBtn();
  });

  document.getElementById("btnReset").addEventListener("click", () => {
    frameIdx = 0;
    renderFrame(0);
  });

  window.addEventListener("resize", () => {
    if (mlMap) mlMap.resize();
    renderFrame(frameIdx);
  });
  window.addEventListener("beforeunload", () => {
    if (rafId) cancelAnimationFrame(rafId);
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  initMotion();
  populateVerifiedTables();
  buildStationCards();
  initLiveChart();
  await initGeoJSONMap();
  bindSimulatorUI();
  recomputeSimulation(prefersReducedMotion);
  rafId = requestAnimationFrame(loop);
});
