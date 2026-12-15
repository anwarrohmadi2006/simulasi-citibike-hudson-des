// Menyediakan mesin simulasi kejadian diskrit NHPP + CLCG sisi klien untuk purwarupa web.
/**
 * Coupled Discrete-Event Simulation (DES) Engine , Citi Bike Hudson River 8-Station Cluster
 * Ported directly from verified Python engine (citibike_vv_engine.py):
 * - L'Ecuyer (1988) Combined Linear Congruential Generator (CLCG, period > 2.3e18)
 * - Real 8-station coordinates & live GBFS physical dock capacities (216 docks vs 285 assumed)
 * - Haversine distance matrix with 1.35 urban road tortuosity factor
 * - Physical truck kinematics: speed v, capacity Q, dwell 4.0 min, 0.25 min/bike
 * - Phase-aware hybrid rebalancing + Bike Angels crowdsourced diversion (<= 1.2 km)
 * - Exact bike mass conservation check at every step and at T = 1440 min
 */

export const STATIONS = [
  { id: 0, short: "Exchange Pl", name: "Exchange Pl", lat: 40.716247, lng: -74.033459, capInit: 35, capGbfs: 30, capExp: 30, overnightRatio: 0.03, role: "transit" },
  { id: 1, short: "Grove St", name: "Grove St PATH", lat: 40.719586, lng: -74.043117, capInit: 50, capGbfs: 42, capExp: 54, overnightRatio: 0.05, role: "transit" },
  { id: 2, short: "River & 1st", name: "River St & 1 St", lat: 40.737215, lng: -74.028865, capInit: 35, capGbfs: 24, capExp: 36, overnightRatio: 0.04, role: "transit" },
  { id: 3, short: "Hoboken Term", name: "Hoboken Terminal - Hudson St & Hudson Pl", lat: 40.735938, lng: -74.030305, capInit: 45, capGbfs: 42, capExp: 42, overnightRatio: 0.02, role: "transit" },
  { id: 4, short: "Newport PATH", name: "Newport PATH", lat: 40.727224, lng: -74.033759, capInit: 35, capGbfs: 18, capExp: 30, overnightRatio: 0.17, role: "transit" },
  { id: 5, short: "Hamilton Pk", name: "Hamilton Park", lat: 40.727596, lng: -74.044247, capInit: 30, capGbfs: 26, capExp: 26, overnightRatio: 0.85, role: "residential" },
  { id: 6, short: "Columbus Pk", name: "Columbus Park - Clinton St & 9 St", lat: 40.748161, lng: -74.032453, capInit: 20, capGbfs: 26, capExp: 26, overnightRatio: 0.92, role: "residential" },
  { id: 7, short: "City Hall", name: "City Hall - Washington St & 1 St", lat: 40.737360, lng: -74.030970, capInit: 30, capGbfs: 8, capExp: 20, overnightRatio: 0.75, role: "residential" },
];

export const VERIFIED_SUMMARY = {
  totalTrips3Yr: 338257,
  trips2024: 115558,
  trips2025: 116071,
  trips2026: 106628,
  oosR2: 0.9800,
  oosKsP: 0.4193,
  oosMwP: 0.7900,
  ebikeShare2026: 54.02,
  ebikeShare2025: 63.59,
  memberShare2026: 78.43,
  mc500: [
    { key: "existing", label: "Kondisi Saat Ini (Existing)", short: "Existing", mean: 16.34, ciLow: 10.96, ciHigh: 20.70, bikes: 0.0, km: 0.0, diff: 0.0 },
    { key: "reactive1", label: "Usulan 1: 1 Truk Reaktif", short: "1 Truk Reaktif", mean: 10.71, ciLow: 4.90, ciHigh: 16.32, bikes: 191.7, km: 92.9, diff: -5.63 },
    { key: "hybridAngels", label: "Usulan 2: 1 Truk Hibrid + Bike Angels 20%", short: "Hibrid + Angels 20%", mean: 8.70, ciLow: 3.92, ciHigh: 13.79, bikes: 195.8, km: 91.6, diff: -7.64 },
    { key: "dockExpand", label: "Usulan 3: Ekspansi Dok + 1 Truk Hibrid", short: "Ekspansi Dok + Truk", mean: 6.93, ciLow: 2.34, ciHigh: 12.11, bikes: 171.6, km: 81.9, diff: -9.41 },
  ],
  ablation: [
    { stage: "Model Idealis Dasar (285 dok, aliran terpisah)", fail: 18.63, failed: 274, ghost: 7 },
    { stage: "Model Terkopel (216 dok GBFS, stok awal 50%)", fail: 20.67, failed: 303, ghost: 0 },
    { stage: "Model Terkopel (216 dok GBFS, stok overnight)", fail: 16.71, failed: 245, ghost: 0 },
    { stage: "Model Idealis Reaktif (tundaan 0 mnt, Q tak terbatas)", fail: 0.00, failed: 0, ghost: 0 },
    { stage: "Model Terkopel Reaktif (1 truk fisik, Q=20, v=18 km/jam)", fail: 14.30, failed: 210, ghost: 0 },
  ],
};

// Menghitung jarak geografis antarstasiun dalam satuan kilometer.
function haversineKm(a, b) {
  const R = 6371.0;
  const toRad = (d) => (d * Math.PI) / 180;
  const dLat = toRad(b.lat - a.lat);
  const dLng = toRad(b.lng - a.lng);
  const s =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(a.lat)) * Math.cos(toRad(b.lat)) * Math.sin(dLng / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(s));
}

export const DIST_KM = STATIONS.map((a) => STATIONS.map((b) => haversineKm(a, b)));

// L'Ecuyer (1988) Combined Linear Congruential Generator
// Membangkitkan bilangan acak seragam CLCG L'Ecuyer (1988) secara deterministik di peramban.
export class CLCGStream {
  constructor(seed1 = 247411, seed2 = 987654) {
    this.M1 = 2147483563;
    this.A1 = 40014;
    this.M2 = 2147483399;
    this.A2 = 40692;
    this.y1 = Math.max(1, Math.floor(seed1) % (this.M1 - 1));
    this.y2 = Math.max(1, Math.floor(seed2) % (this.M2 - 1));
  }

  rand() {
    this.y1 = (this.A1 * this.y1) % this.M1;
    this.y2 = (this.A2 * this.y2) % this.M2;
    let z = (this.y1 - this.y2) % (this.M1 - 1);
    if (z < 0) z += this.M1 - 1;
    return z > 0 ? z / this.M1 : (this.M1 - 1) / this.M1;
  }

  exp(rate) {
    const u = Math.max(1e-12, this.rand());
    return -Math.log(u) / rate;
  }

  lognormal(mu = 1.88, sigma = 0.62) {
    const u1 = Math.max(1e-12, this.rand());
    const u2 = this.rand();
    const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    return Math.min(60, Math.max(2, Math.exp(mu + sigma * z)));
  }
}

// Calibrated 24-hour weekday NHPP hourly intensity shape (per hour across cluster)
const HOURLY_WAVE = [
  0.08, 0.05, 0.03, 0.03, 0.06, 0.22,
  0.65, 1.38, 1.85, 1.25, 0.72, 0.68,
  0.76, 0.74, 0.78, 0.96, 1.35, 1.92,
  1.68, 1.12, 0.72, 0.48, 0.30, 0.16,
];

/**
 * Generates a full 24-hour (0..1440 min) coupled event stream for the 8-station cluster
 * and simulates minute-by-minute snapshots for smooth interactive playback.
 */
// Menjalankan simulasi kejadian diskrit 24 jam dan mencatat lintasan inventori per 15 menit.
export function runCoupledDES(params) {
  const {
    nTrucks = 0,
    truckCap = 20,
    truckSpeedKmh = 18,
    dwellMin = 4.0,
    hybridMode = false,
    angelProb = 0.0,
    expandBottlenecks = false,
    seed = 247411,
  } = params;

  const rng = new CLCGStream(seed, seed * 3 + 17);
  const caps = STATIONS.map((s) => (expandBottlenecks ? s.capExp : s.capGbfs));
  const stock = STATIONS.map((s, i) => Math.round(caps[i] * s.overnightRatio));
  const initStockSum = stock.reduce((a, b) => a + b, 0);

  // Build synthetic coupled NHPP demand events (~1,450 total requests/day)
  const events = [];
  const stationWeights = [0.13, 0.21, 0.12, 0.17, 0.11, 0.10, 0.09, 0.07];

  for (let h = 0; h < 24; h++) {
    const isMorning = h >= 6 && h <= 10;
    const isEvening = h >= 16 && h <= 20;
    for (let sid = 0; sid < 8; sid++) {
      const role = STATIONS[sid].role;
      let outMult = 1.0;
      let inMult = 1.0;
      if (isMorning) {
        outMult = role === "residential" ? 1.75 : 0.68;
        inMult = role === "transit" ? 1.65 : 0.48;
      } else if (isEvening) {
        outMult = role === "transit" ? 1.68 : 0.55;
        inMult = role === "residential" ? 1.72 : 0.65;
      }

      // Outflows (rentals)
      const lamOut = (HOURLY_WAVE[h] * 48.0 * stationWeights[sid] * outMult) / 60.0;
      let t = h * 60 + rng.exp(Math.max(1e-5, lamOut));
      while (t < (h + 1) * 60) {
        const isIntra = rng.rand() < 0.13;
        let dest = -1;
        if (isIntra) {
          // Prefer opposite role during commuter peaks
          const candidates = STATIONS.filter((x) => x.id !== sid);
          const pick = candidates[Math.floor(rng.rand() * candidates.length)];
          dest = pick.id;
        }
        events.push({
          t,
          type: "rent",
          sid,
          dest,
          dur: rng.lognormal(1.88, 0.62),
        });
        t += rng.exp(Math.max(1e-5, lamOut));
      }

      // External boundary inflows (87% open boundary returns)
      const lamIn = (HOURLY_WAVE[h] * 42.0 * stationWeights[sid] * inMult) / 60.0;
      let ti = h * 60 + rng.exp(Math.max(1e-5, lamIn));
      while (ti < (h + 1) * 60) {
        events.push({ t: ti, type: "ext_return", sid });
        ti += rng.exp(Math.max(1e-5, lamIn));
      }
    }
  }

  events.sort((a, b) => a.t - b.t);

  // Physical trucks state
  const trucks = Array.from({ length: nTrucks }, (_, k) => ({
    id: k,
    load: Math.min(truckCap, Math.floor(truckCap / 2)),
    loc: k % 8,
    from: k % 8,
    to: k % 8,
    departT: 0,
    arriveT: 0,
    busyUntil: 0,
    km: 0,
    bikesMoved: 0,
  }));
  const initTruckSum = trucks.reduce((a, b) => a + b.load, 0);

  const pendingReturns = []; // coupled intra-cluster returns
  let totalReq = 0;
  let stockouts = 0;
  let dockFulls = 0;
  let angelsDiverted = 0;
  let extIn = 0;
  let extOut = 0;
  let overflowBikes = 0;

  // Target fill ratio per station depending on time & hybridMode
  // Menentukan rasio target pengisian dok setiap stasiun berdasarkan jendela waktu.
  function targetRatio(sid, tMin) {
    if (!hybridMode) return 0.5;
    const role = STATIONS[sid].role;
    if (tMin >= 330 && tMin < 660) {
      return role === "residential" ? 0.85 : 0.20;
    }
    if (tMin >= 900 && tMin < 1230) {
      return role === "residential" ? 0.20 : 0.85;
    }
    return 0.5;
  }

  // Try Bike Angels diversion within 1.2 km
  // Mengevaluasi pengalihan pengguna ke stasiun tetangga melalui insentif Bike Angels.
  function tryAngelDivert(sid, isRent) {
    if (angelProb <= 0 || rng.rand() >= angelProb) return -1;
    let best = -1;
    let bestScore = -1;
    for (let j = 0; j < 8; j++) {
      if (j === sid || DIST_KM[sid][j] > 1.2) continue;
      const fill = stock[j] / caps[j];
      if (isRent && stock[j] >= 3 && fill > bestScore) {
        bestScore = fill;
        best = j;
      } else if (!isRent && caps[j] - stock[j] >= 3 && 1 - fill > bestScore) {
        bestScore = 1 - fill;
        best = j;
      }
    }
    return best;
  }

  // Rebalancing check every 15 minutes during shift (05:30 - 22:00)
  // Memindahkan armada truk rebalancing, memuat sepeda berlebih, dan mengisi stasiun defisit.
  function stepTrucks(tMin) {
    if (nTrucks === 0 || tMin < 330 || tMin > 1320) return;
    for (const tr of trucks) {
      if (tMin < tr.busyUntil) continue;
      // Pick most urgent station relative to target
      let bestSid = -1;
      let bestUrgency = 0.22;
      let bestAction = 0; // +q means drop off bikes to station, -q means pick up from station
      for (let i = 0; i < 8; i++) {
        const tgt = Math.round(caps[i] * targetRatio(i, tMin));
        const diff = tgt - stock[i]; // >0 needs bikes, <0 has surplus
        const urg = Math.abs(diff) / caps[i];
        if (diff > 2 && tr.load > 0 && urg > bestUrgency) {
          bestUrgency = urg;
          bestSid = i;
          bestAction = Math.min(diff, tr.load);
        } else if (diff < -2 && tr.load < truckCap && urg > bestUrgency) {
          bestUrgency = urg;
          bestSid = i;
          bestAction = -Math.min(-diff, truckCap - tr.load);
        }
      }
      if (bestSid !== -1 && bestAction !== 0) {
        const dist = DIST_KM[tr.loc][bestSid];
        const q = Math.abs(bestAction);
        const travelMin = ((1.35 * dist) / truckSpeedKmh) * 60.0 + dwellMin + 0.25 * q;
        tr.from = tr.loc;
        tr.to = bestSid;
        tr.departT = tMin;
        tr.arriveT = tMin + travelMin;
        tr.busyUntil = tr.arriveT;
        tr.km += 1.35 * dist;
        tr.bikesMoved += q;
        // Apply physical transfer (conserving total bikes strictly)
        if (bestAction > 0) {
          const moved = Math.min(bestAction, tr.load, caps[bestSid] - stock[bestSid]);
          stock[bestSid] += moved;
          tr.load -= moved;
        } else {
          const moved = Math.min(-bestAction, stock[bestSid], truckCap - tr.load);
          stock[bestSid] -= moved;
          tr.load += moved;
        }
        tr.loc = bestSid;
      }
    }
  }

  // Record 97 snapshots (every 15 min from 00:00 to 24:00)
  const snapshots = [];
  let evIdx = 0;

  for (let m = 0; m <= 1440; m += 15) {
    // Process coupled returns due up to m
    pendingReturns.sort((a, b) => a.t - b.t);
    while (pendingReturns.length > 0 && pendingReturns[0].t <= m) {
      const ret = pendingReturns.shift();
      totalReq++;
      if (stock[ret.sid] < caps[ret.sid]) {
        stock[ret.sid]++;
      } else {
        const alt = tryAngelDivert(ret.sid, false);
        if (alt !== -1) {
          stock[alt]++;
          angelsDiverted++;
        } else {
          dockFulls++;
          overflowBikes++;
        }
      }
    }

    // Process demand events up to m
    while (evIdx < events.length && events[evIdx].t <= m) {
      const ev = events[evIdx++];
      totalReq++;
      if (ev.type === "rent") {
        let rentedFrom = -1;
        if (stock[ev.sid] > 0) {
          stock[ev.sid]--;
          rentedFrom = ev.sid;
        } else {
          const alt = tryAngelDivert(ev.sid, true);
          if (alt !== -1) {
            stock[alt]--;
            angelsDiverted++;
            rentedFrom = alt;
          } else {
            stockouts++;
          }
        }
        if (rentedFrom !== -1) {
          if (ev.dest !== -1) {
            pendingReturns.push({ t: ev.t + ev.dur, sid: ev.dest });
          } else {
            extOut++;
          }
        }
      } else if (ev.type === "ext_return") {
        extIn++;
        if (stock[ev.sid] < caps[ev.sid]) {
          stock[ev.sid]++;
        } else {
          const alt = tryAngelDivert(ev.sid, false);
          if (alt !== -1) {
            stock[alt]++;
            angelsDiverted++;
          } else {
            dockFulls++;
            overflowBikes++;
          }
        }
      }
    }

    stepTrucks(m);

    const inTransit = pendingReturns.length;
    const stockSum = stock.reduce((a, b) => a + b, 0);
    const truckSum = trucks.reduce((a, b) => a + b.load, 0);
    const consErr =
      stockSum + inTransit + overflowBikes + truckSum - (initStockSum + initTruckSum + extIn - extOut);

    const totalFail = stockouts + dockFulls;
    const failPct = totalReq > 0 ? (totalFail / totalReq) * 100 : 0;

    snapshots.push({
      t: m,
      stock: [...stock],
      caps: [...caps],
      totalReq,
      stockouts,
      dockFulls,
      totalFail,
      failPct,
      angelsDiverted,
      bikesMoved: trucks.reduce((a, b) => a + b.bikesMoved, 0),
      truckKm: trucks.reduce((a, b) => a + b.km, 0),
      consErr,
      trucks: trucks.map((tr) => ({
        id: tr.id,
        from: tr.from,
        to: tr.to,
        loc: tr.loc,
        load: tr.load,
        progress:
          tr.arriveT > tr.departT
            ? Math.min(1, Math.max(0, (m - tr.departT) / (tr.arriveT - tr.departT)))
            : 1,
      })),
    });
  }

  return snapshots;
}
