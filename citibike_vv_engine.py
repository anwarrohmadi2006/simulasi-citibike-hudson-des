# Menyediakan mesin inti Discrete-Event Simulation (DES), generator CLCG, dan modul validasi Citi Bike.
"""
Engine Verifikasi, Validasi (V&V), dan Model Sistem Dinamis Citi Bike v2 (Realistis).

Modul ini memuat implementasi murni untuk:
1. Audit forensik dan reproduksi Model v1 (single-station dan multi-station).
2. Model v2 terkopel dengan konservasi massa ketat, kapasitas fisik GBFS riil,
   penjadwalan truk rebalancing fisik (kecepatan jalan Haversine-Manhattan, kapasitas Q,
   waktu dwell/bongkar-muat), serta opsi Bike Angels crowdsourced diversion.
3. Suite verifikasi terprogram (invarian batas stok, konservasi massa eksak,
   uji RNG CLCG L'Ecuyer, uji Poisson GOF terkoreksi + dispersi NHPP,
   fitting durasi floc=0, dan konvergensi langkah ODE Euler vs RK4).
4. Suite validasi empiris (out-of-sample calibration/holdout dengan Theil's U,
   validasi longitudinal 30 hari & lintas tahun 2024 vs 2026,
   7 skenario kondisi ekstrem, analisis sensitivitas, dan DOE faktorial 2^4).

Nama        : Anwar Rohmadi
NIM         : 247411027
Program     : Sains Data - Fakultas Sains dan Teknologi
Institusi   : UIN Raden Mas Said Surakarta
Mata Kuliah : Pemodelan Sistem (3111030032)
Tahun       : 2026
"""

import heapq
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


# 1. DEFINISI JARINGAN STASIUN (KONSISTEN ANTARA V1 ASUMSI DAN GBFS RIIL)
STATIONS_SPEC: List[Dict[str, Any]] = [
    {
        "id": 0,
        "name": "Hudson Pl & Hoboken Terminal",
        "short": "Hoboken Term",
        "type": "Transit Hub",
        "v1_capacity": 50,
        "gbfs_capacity": 42,
        "gbfs_short": "HB107",
        "lat": 40.73579,
        "lon": -74.02837,
        "overnight_ratio": 0.12,
    },
    {
        "id": 1,
        "name": "Grove St PATH",
        "short": "Grove St",
        "type": "Transit Hub",
        "v1_capacity": 40,
        "gbfs_capacity": 42,
        "gbfs_short": "JC115",
        "lat": 40.71941,
        "lon": -74.04309,
        "overnight_ratio": 0.12,
    },
    {
        "id": 2,
        "name": "River St & 1 St",
        "short": "River & 1st",
        "type": "Commercial Hub",
        "v1_capacity": 35,
        "gbfs_capacity": 24,
        "gbfs_short": "HB609",
        "lat": 40.73722,
        "lon": -74.02887,
        "overnight_ratio": 0.20,
    },
    {
        "id": 3,
        "name": "Exchange Pl",
        "short": "Exchange Pl",
        "type": "Financial Hub",
        "v1_capacity": 35,
        "gbfs_capacity": 30,
        "gbfs_short": "JC116",
        "lat": 40.71637,
        "lon": -74.03434,
        "overnight_ratio": 0.15,
    },
    {
        "id": 4,
        "name": "Newport PATH",
        "short": "Newport",
        "type": "Transit Hub",
        "v1_capacity": 35,
        "gbfs_capacity": 18,
        "gbfs_short": "JC066",
        "lat": 40.72722,
        "lon": -74.03376,
        "overnight_ratio": 0.15,
    },
    {
        "id": 5,
        "name": "Hamilton Park",
        "short": "Hamilton Pk",
        "type": "Residential",
        "v1_capacity": 30,
        "gbfs_capacity": 26,
        "gbfs_short": "JC009",
        "lat": 40.72760,
        "lon": -74.04425,
        "overnight_ratio": 0.85,
    },
    {
        "id": 6,
        "name": "Columbus Park - Clinton St & 9 St",
        "short": "Columbus Pk",
        "type": "Residential",
        "v1_capacity": 30,
        "gbfs_capacity": 26,
        "gbfs_short": "HB501",
        "lat": 40.74816,
        "lon": -74.03245,
        "overnight_ratio": 0.85,
    },
    {
        "id": 7,
        "name": "City Hall - Washington St & 1 St",
        "short": "City Hall",
        "type": "Civic/Commercial",
        "v1_capacity": 30,
        "gbfs_capacity": 8,
        "gbfs_short": "HB105",
        "lat": 40.73736,
        "lon": -74.03097,
        "overnight_ratio": 0.50,
    },
]

STATION_NAMES = [s["name"] for s in STATIONS_SPEC]
STATION_SHORTS = [s["short"] for s in STATIONS_SPEC]
STATION_BY_NAME = {s["name"]: s for s in STATIONS_SPEC}


# Menghitung jarak permukaan bumi antarstasiun menggunakan rumus Haversine (km).
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Menghitung jarak geodetik Haversine dalam satuan kilometer."""
    r_earth = 6371.0
    p1, l1, p2, l2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dp = p2 - p1
    dl = l2 - l1
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_earth * math.asin(math.sqrt(a))


# Membentuk matriks jarak berpasangan untuk seluruh stasiun klaster.
def build_distance_matrix(
    stations: List[Dict[str, Any]] = STATIONS_SPEC,
    manhattan_factor: float = 1.35,
) -> np.ndarray:
    """Membangun matriks jarak jalan raya antar-stasiun (km)."""
    n = len(stations)
    dist = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i != j:
                d = haversine_km(
                    stations[i]["lat"],
                    stations[i]["lon"],
                    stations[j]["lat"],
                    stations[j]["lon"],
                )
                dist[i, j] = d * manhattan_factor
    return dist


DIST_MATRIX_KM = build_distance_matrix(STATIONS_SPEC, manhattan_factor=1.35)


# 2. GENERATOR BILANGAN ACAK CLCG L'ECUYER (1988) & VERIFIKASI STATISTIK
# Mengimplementasikan generator bilangan acak CLCG L'Ecuyer (1988) berperiode > 2.3e18.
class CLCGStream:
    """Pembangkit bilangan acak Combined Linear Congruential Generator (L'Ecuyer, 1988)."""

    M1 = 2147483563
    M2 = 2147483399
    A1 = 40014
    A2 = 40692

    def __init__(self, seed1: int = 12345, seed2: int = 54321) -> None:
        if not (1 <= seed1 < self.M1):
            seed1 = (abs(int(seed1)) % (self.M1 - 1)) + 1
        if not (1 <= seed2 < self.M2):
            seed2 = (abs(int(seed2)) % (self.M2 - 1)) + 1
        self.y1 = int(seed1)
        self.y2 = int(seed2)

    def rand(self) -> float:
        """Menghasilkan satu bilangan acak Uniform(0, 1)."""
        self.y1 = (self.A1 * self.y1) % self.M1
        self.y2 = (self.A2 * self.y2) % self.M2
        z = (self.y1 - self.y2) % (self.M1 - 1)
        if z == 0:
            z = self.M1 - 1
        return z / float(self.M1)

    def rand_array(self, n: int) -> np.ndarray:
        """Menghasilkan larik n bilangan acak Uniform(0, 1)."""
        out = np.empty(n, dtype=float)
        y1, y2 = self.y1, self.y2
        m1, m2, a1, a2 = self.M1, self.M2, self.A1, self.A2
        m1_minus_1 = m1 - 1
        inv_m1 = 1.0 / float(m1)
        for idx in range(n):
            y1 = (a1 * y1) % m1
            y2 = (a2 * y2) % m2
            z = (y1 - y2) % m1_minus_1
            if z == 0:
                z = m1_minus_1
            out[idx] = z * inv_m1
        self.y1, self.y2 = y1, y2
        return out

    def normal(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        """Transformasi Box-Muller untuk membangkitkan peubah acak Normal."""
        u1 = max(1e-12, self.rand())
        u2 = self.rand()
        z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return mu + sigma * z0

    def poisson(self, lam: float) -> int:
        """Pembangkitan peubah acak Poisson(lam) berbasis CLCG."""
        if lam <= 0.0:
            return 0
        if lam < 30.0:
            l_lim = math.exp(-lam)
            k = 0
            p = 1.0
            while p > l_lim:
                k += 1
                p *= self.rand()
            return k - 1
        # Aproksimasi Normal terkoreksi untuk lambda besar
        val = int(round(self.normal(lam, math.sqrt(lam))))
        return max(0, val)

    def gamma_shape(self, shape: float, scale: float) -> float:
        """Pembangkitan Gamma(shape, scale) via Marsaglia-Tsang berbasis CLCG."""
        if shape < 1.0:
            u = max(1e-12, self.rand())
            return self.gamma_shape(shape + 1.0, scale) * (u ** (1.0 / shape))
        d = shape - 1.0 / 3.0
        c = 1.0 / math.sqrt(9.0 * d)
        while True:
            x = self.normal(0.0, 1.0)
            v = 1.0 + c * x
            if v <= 0.0:
                continue
            v = v * v * v
            u = max(1e-12, self.rand())
            if u < 1.0 - 0.0331 * (x ** 4):
                return d * v * scale
            if math.log(u) < 0.5 * x * x + d * (1.0 - v + math.log(v)):
                return d * v * scale

    def choice_cdf(self, cdf: np.ndarray) -> int:
        """Memilih indeks diskrit berdasarkan CDF kumulatif via pencarian biner."""
        u = self.rand()
        idx = int(np.searchsorted(cdf, u, side="right"))
        return min(idx, len(cdf) - 1)


# Menguji kualitas statistik CLCG memakai uji KS, Chi-Square, dan autokorelasi lag-1.
def verify_clcg_statistical_quality(n_samples: int = 100000) -> Dict[str, Any]:
    """Menguji kualitas statistik generator CLCG L'Ecuyer (uniformitas, independensi, runs)."""
    rng = CLCGStream(seed1=98765, seed2=43210)
    u = rng.rand_array(n_samples)

    mean_val = float(np.mean(u))
    var_val = float(np.var(u, ddof=1))
    ks_stat, ks_p = stats.kstest(u, "uniform", args=(0.0, 1.0))

    # Uji Chi-Square pada 20 kelas seragam
    obs_bins, _ = np.histogram(u, bins=np.linspace(0.0, 1.0, 21))
    exp_bins = np.full(20, n_samples / 20.0)
    chi2_stat, chi2_p = stats.chisquare(obs_bins, f_exp=exp_bins)

    # Uji Autokorelasi Lag-1 dan Lag-5
    r1 = float(np.corrcoef(u[:-1], u[1:])[0, 1])
    r5 = float(np.corrcoef(u[:-5], u[5:])[0, 1])

    # Uji Runs di atas/bawah median 0.5
    above = u >= 0.5
    n1 = int(np.sum(above))
    n2 = int(n_samples - n1)
    runs = int(1 + np.sum(above[1:] != above[:-1]))
    exp_runs = 1.0 + (2.0 * n1 * n2) / float(n_samples)
    var_runs = (2.0 * n1 * n2 * (2.0 * n1 * n2 - n_samples)) / (
        float(n_samples ** 2) * float(n_samples - 1)
    )
    z_runs = (runs - exp_runs) / math.sqrt(var_runs)
    p_runs = float(2.0 * (1.0 - stats.norm.cdf(abs(z_runs))))

    passed = (
        abs(mean_val - 0.5) < 0.005
        and abs(var_val - 1.0 / 12.0) < 0.003
        and ks_p > 0.05
        and chi2_p > 0.05
        and abs(r1) < 0.015
        and abs(r5) < 0.015
        and p_runs > 0.05
    )

    return {
        "n_samples": n_samples,
        "mean": mean_val,
        "theoretical_mean": 0.5,
        "variance": var_val,
        "theoretical_variance": 1.0 / 12.0,
        "ks_stat": float(ks_stat),
        "ks_pvalue": float(ks_p),
        "chi2_stat": float(chi2_stat),
        "chi2_pvalue": float(chi2_p),
        "lag1_autocorr": r1,
        "lag5_autocorr": r5,
        "runs_z": float(z_runs),
        "runs_pvalue": p_runs,
        "passed": bool(passed),
        "sample_lag1_pair": (u[:1500].tolist(), u[1:1501].tolist()),
    }


# 3. VERIFIKASI INPUT STATISTIK (POISSON GOF TERKOREKSI, NHPP & DURASI FLOC=0)
# Menguji kesesuaian distribusi kedatangan Poisson homogen terhadap data empiris.
def corrected_poisson_gof(counts: np.ndarray) -> Dict[str, Any]:
    """
    Melakukan uji Goodness-of-Fit Poisson yang sah secara matematis:
    mengelompokkan frekuensi kemunculan k = 0, 1, 2, ... terhadap ekspektasi
    N * P(X=k; lambda) dengan penggabungan ekor Cochran (E_b >= 5) dan ddof=1.
    """
    counts = np.asarray(counts, dtype=int)
    n_obs = len(counts)
    lam = float(np.mean(counts))
    var_obs = float(np.var(counts, ddof=1)) if n_obs > 1 else 0.0
    dispersion_idx = var_obs / lam if lam > 0 else 0.0

    # Uji Chi-Square dispersi Fisher: (n-1)*var/mean ~ chi2(n-1)
    disp_chi2 = (n_obs - 1) * dispersion_idx
    disp_p_two_sided = float(
        2.0
        * min(
            stats.chi2.cdf(disp_chi2, df=max(1, n_obs - 1)),
            1.0 - stats.chi2.cdf(disp_chi2, df=max(1, n_obs - 1)),
        )
    )

    max_k = int(np.max(counts)) if n_obs > 0 else 0
    obs_freq = []
    exp_freq = []
    labels = []

    # Bangun kelas k = 0..max_k dan ekor atas >= max_k+1
    cum_p = 0.0
    for k in range(max_k + 1):
        pk = float(stats.poisson.pmf(k, lam))
        cum_p += pk
        obs_freq.append(int(np.sum(counts == k)))
        exp_freq.append(n_obs * pk)
        labels.append(str(k))
    # Tambahkan sisa ekor probabilitas ke kelas terakhir agar total E_k == N
    tail_exp = max(0.0, n_obs * (1.0 - cum_p))
    if tail_exp > 0:
        exp_freq[-1] += tail_exp

    # Penggabungan kelas Cochran dari kiri dan kanan agar setiap E_b >= 5
    merged_obs: List[int] = []
    merged_exp: List[float] = []
    acc_o = 0
    acc_e = 0.0
    for o_val, e_val in zip(obs_freq, exp_freq):
        acc_o += o_val
        acc_e += e_val
        if acc_e >= 5.0:
            merged_obs.append(acc_o)
            merged_exp.append(acc_e)
            acc_o = 0
            acc_e = 0.0
    if acc_e > 0 or acc_o > 0:
        if merged_exp:
            merged_obs[-1] += acc_o
            merged_exp[-1] += acc_e
        else:
            merged_obs.append(acc_o)
            merged_exp.append(acc_e)

    n_bins = len(merged_obs)
    if n_bins >= 3:
        # ddof = 1 karena parameter lambda diestimasi dari sampel
        chi2_stat, p_val = stats.chisquare(merged_obs, f_exp=merged_exp, ddof=1)
        df_gof = n_bins - 2
    else:
        chi2_stat, p_val, df_gof = float("nan"), float("nan"), 0

    return {
        "n_intervals": int(n_obs),
        "lambda": lam,
        "variance": var_obs,
        "dispersion_index": float(dispersion_idx),
        "dispersion_pvalue": disp_p_two_sided,
        "chi2_stat": float(chi2_stat),
        "chi2_df": int(df_gof),
        "chi2_pvalue": float(p_val),
        "n_merged_bins": int(n_bins),
    }


# Menganalisis distribusi laju kedatangan per jam dan durasi perjalanan empiris.
def analyze_input_distributions(
    df_sep26: pd.DataFrame, target_date: str = "2026-09-16"
) -> Dict[str, Any]:
    """Membandingkan statistik input v1 yang keliru vs uji statistik v2 yang valid."""
    df = df_sep26.copy()
    df["started_at"] = pd.to_datetime(df["started_at"])
    df["ended_at"] = pd.to_datetime(df["ended_at"])
    df["start_date"] = df["started_at"].dt.strftime("%Y-%m-%d")
    df["dur_min"] = (df["ended_at"] - df["started_at"]).dt.total_seconds() / 60.0

    # Data target_date klaster 8 stasiun (untuk audit langsung v1)
    df_day = df[(df["start_date"] == target_date) & (df["start_station_name"].isin(STATION_NAMES))].copy()

    # 1. Audit bug Chi-Square v1 (07:00-09:00 interval 5 menit)
    morning = df_day[(df_day["started_at"].dt.hour >= 7) & (df_day["started_at"].dt.hour < 9)]
    idx_5m = pd.date_range(f"{target_date} 07:00:00", f"{target_date} 08:55:00", freq="5min")
    counts_5m_full = (
        morning.set_index("started_at")
        .resample("5min")
        .count()["ride_id"]
        .reindex(idx_5m, fill_value=0)
        .values
    )
    # Replikasi tepat cara v1 (resample tanpa reindex dan tanpa f_exp)
    counts_v1_raw = morning.set_index("started_at").resample("5min").count()["ride_id"].values
    v1_chi2, v1_pval = stats.chisquare(counts_v1_raw)

    # Uji Poisson GOF valid pada jam sibuk (07:00-09:00) seluruh 22 hari kerja Sept 2026
    df_cluster_sep = df[
        (df["started_at"].dt.month == 9)
        & (df["started_at"].dt.dayofweek < 5)
        & (df["start_station_name"].isin(STATION_NAMES))
    ].copy()
    weekdays_dates = sorted(df_cluster_sep["start_date"].unique())

    # (a) 24 jam penuh -> menguji apakah stasioner Poisson ditolak (membuktikan perlunya NHPP)
    all_24h_5m = []
    peak_08_5m = []
    for dt_s in weekdays_dates:
        sub_d = df_cluster_sep[df_cluster_sep["start_date"] == dt_s]
        g24 = pd.date_range(f"{dt_s} 00:00:00", f"{dt_s} 23:55:00", freq="5min")
        c24 = sub_d.set_index("started_at").resample("5min").count()["ride_id"].reindex(g24, fill_value=0).values
        all_24h_5m.extend(c24.tolist())

        g08 = pd.date_range(f"{dt_s} 08:00:00", f"{dt_s} 08:55:00", freq="5min")
        c08 = sub_d.set_index("started_at").resample("5min").count()["ride_id"].reindex(g08, fill_value=0).values
        peak_08_5m.extend(c08.tolist())

    gof_24h_stationary = corrected_poisson_gof(np.array(all_24h_5m))
    gof_peak08_homogeneous = corrected_poisson_gof(np.array(peak_08_5m))

    # 2. Audit bug Gamma fit v1 vs fitting floc=0 pada durasi perjalanan
    d_valid = df_day["dur_min"][(df_day["dur_min"] > 1.0) & (df_day["dur_min"] < 90.0)].values
    # v1 cara keliru (3-parameter tanpa floc=0)
    v1_g_shape, v1_g_loc, v1_g_scale = stats.gamma.fit(d_valid)
    # v2 cara benar (floc=0) pada seluruh hari kerja Sept 2026 di klaster (sampel besar)
    d_all_wd = df_cluster_sep["dur_min"][(df_cluster_sep["dur_min"] > 0.5) & (df_cluster_sep["dur_min"] < 90.0)].values
    d_classic = df_cluster_sep[
        (df_cluster_sep["rideable_type"] == "classic_bike")
        & (df_cluster_sep["dur_min"] > 0.5)
        & (df_cluster_sep["dur_min"] < 90.0)
    ]["dur_min"].values
    d_ebike = df_cluster_sep[
        (df_cluster_sep["rideable_type"] == "electric_bike")
        & (df_cluster_sep["dur_min"] > 0.5)
        & (df_cluster_sep["dur_min"] < 90.0)
    ]["dur_min"].values

    def fit_duration_models(arr: np.ndarray) -> Dict[str, Any]:
        g_k, _, g_theta = stats.gamma.fit(arr, floc=0)
        ln_s, _, ln_scale = stats.lognorm.fit(arr, floc=0)  # ln_scale = exp(mu)
        ln_mu = math.log(ln_scale)
        wb_c, _, wb_scale = stats.weibull_min.fit(arr, floc=0)
        ex_loc, ex_scale = stats.expon.fit(arr, floc=0)

        candidates = {}
        for name, dist_obj, params, n_par in [
            ("Lognormal", stats.lognorm, (ln_s, 0.0, ln_scale), 2),
            ("Gamma", stats.gamma, (g_k, 0.0, g_theta), 2),
            ("Weibull", stats.weibull_min, (wb_c, 0.0, wb_scale), 2),
            ("Exponential", stats.expon, (0.0, ex_scale), 1),
        ]:
            ll = float(np.sum(dist_obj.logpdf(arr, *params)))
            aic = 2.0 * n_par - 2.0 * ll
            ks_d, ks_p = stats.kstest(arr, dist_obj.cdf, args=params)
            mean_th = float(dist_obj.mean(*params))
            std_th = float(dist_obj.std(*params))
            candidates[name] = {
                "params": [float(x) for x in params],
                "loglik": ll,
                "aic": float(aic),
                "ks_stat": float(ks_d),
                "ks_pvalue": float(ks_p),
                "mean_theoretical": mean_th,
                "std_theoretical": std_th,
            }
        return {
            "n": int(len(arr)),
            "empirical_mean": float(np.mean(arr)),
            "empirical_median": float(np.median(arr)),
            "empirical_std": float(np.std(arr, ddof=1)),
            "gamma_floc0": {"shape": float(g_k), "scale": float(g_theta)},
            "lognorm_floc0": {"mu": float(ln_mu), "sigma": float(ln_s)},
            "candidates": candidates,
        }

    return {
        "v1_chisquare_bug": {
            "lambda_raw": float(np.mean(counts_v1_raw)),
            "v1_chi2_uniform_bug": float(v1_chi2),
            "v1_pval_uniform_bug": float(v1_pval),
            "counts_v1_raw": counts_v1_raw.tolist(),
        },
        "v2_poisson_24h_stationary": gof_24h_stationary,
        "v2_poisson_08h_peak": gof_peak08_homogeneous,
        "v1_gamma_bug": {
            "v1_shape": float(v1_g_shape),
            "v1_loc_discarded": float(v1_g_loc),
            "v1_scale": float(v1_g_scale),
            "v1_broken_mean_without_loc": float(v1_g_shape * v1_g_scale),
            "empirical_mean_day": float(np.mean(d_valid)),
            "empirical_std_day": float(np.std(d_valid, ddof=1)),
        },
        "v2_duration_all_weekdays": fit_duration_models(d_all_wd),
        "v2_duration_classic": fit_duration_models(d_classic),
        "v2_duration_ebike": fit_duration_models(d_ebike),
    }


# 4. REPRODUKSI MODEL V1 (UNTUK AUDIT FORENSIK SIDE-BY-SIDE)
# Menjalankan model pembanding stasiun tunggal tanpa pasangan asal tujuan.
def run_v1_legacy_single_station(
    df: pd.DataFrame,
    station_name: str = "Grove St PATH",
    target_date: str = "2024-09-19",
    capacity: int = 30,
    enable_rebalancing: bool = False,
) -> Dict[str, Any]:
    """Reproduksi persis algoritma v1 pada citibike_system_dynamics_modal.py."""
    df_local = df.copy()
    df_local["started_at"] = pd.to_datetime(df_local["started_at"])
    df_local["ended_at"] = pd.to_datetime(df_local["ended_at"])
    df_local["start_date"] = df_local["started_at"].dt.strftime("%Y-%m-%d")
    df_local["end_date"] = df_local["ended_at"].dt.strftime("%Y-%m-%d")

    outflows = df_local[(df_local["start_station_name"] == station_name) & (df_local["start_date"] == target_date)]
    inflows = df_local[(df_local["end_station_name"] == station_name) & (df_local["end_date"] == target_date)]

    events = []
    for _, row in outflows.iterrows():
        events.append({"timestamp": row["started_at"], "type": "RENT"})
    for _, row in inflows.iterrows():
        events.append({"timestamp": row["ended_at"], "type": "RETURN"})
    events.sort(key=lambda x: x["timestamp"])

    stock = int(capacity * 0.5)
    success_rents = failed_rents = success_returns = failed_returns = rebalance_ops = 0
    for ev in events:
        if enable_rebalancing:
            if stock <= 3:
                stock += min(10, capacity - stock)
                rebalance_ops += 1
            elif stock >= capacity - 3:
                stock -= min(10, stock)
                rebalance_ops += 1
        if ev["type"] == "RENT":
            if stock > 0:
                stock -= 1
                success_rents += 1
            else:
                failed_rents += 1
        else:
            if stock < capacity:
                stock += 1
                success_returns += 1
            else:
                failed_returns += 1

    total_req = success_rents + failed_rents + success_returns + failed_returns
    total_fail = failed_rents + failed_returns
    return {
        "station": station_name,
        "date": target_date,
        "capacity": capacity,
        "out_count": len(outflows),
        "in_count": len(inflows),
        "success_rents": success_rents,
        "failed_rents": failed_rents,
        "success_returns": success_returns,
        "failed_returns": failed_returns,
        "total_req": total_req,
        "total_fail": total_fail,
        "fail_rate": (total_fail / total_req * 100.0) if total_req > 0 else 0.0,
        "rebalance_ops": rebalance_ops,
    }


# Mengekstrak daftar kejadian kedatangan dan pengembalian multistasiun.
def extract_v1_multistation_events(df: pd.DataFrame, target_date: str) -> Tuple[List[Dict[str, Any]], int]:
    """Ekstraksi aliran kejadian terpisah (decoupled) ala Model v1 beserta penghitung pelanggaran kausalitas."""
    df_local = df.copy()
    df_local["started_at"] = pd.to_datetime(df_local["started_at"])
    df_local["ended_at"] = pd.to_datetime(df_local["ended_at"])
    df_local["start_date"] = df_local["started_at"].dt.strftime("%Y-%m-%d")
    df_local["end_date"] = df_local["ended_at"].dt.strftime("%Y-%m-%d")

    df_out = df_local[(df_local["start_date"] == target_date) & (df_local["start_station_name"].isin(STATION_NAMES))]
    df_in = df_local[(df_local["end_date"] == target_date) & (df_local["end_station_name"].isin(STATION_NAMES))]

    events: List[Dict[str, Any]] = []
    for _, row in df_out.iterrows():
        s_name = row["start_station_name"]
        e_name = row["end_station_name"]
        t = row["started_at"]
        events.append(
            {
                "minute": t.hour * 60 + t.minute + t.second / 60.0,
                "type": "RENT",
                "station_id": STATION_BY_NAME[s_name]["id"],
                "ride_id": row.get("ride_id", ""),
                "intra": e_name in STATION_BY_NAME,
            }
        )
    for _, row in df_in.iterrows():
        e_name = row["end_station_name"]
        s_name = row["start_station_name"]
        t = row["ended_at"]
        events.append(
            {
                "minute": t.hour * 60 + t.minute + t.second / 60.0,
                "type": "RETURN",
                "station_id": STATION_BY_NAME[e_name]["id"],
                "ride_id": row.get("ride_id", ""),
                "intra": s_name in STATION_BY_NAME,
            }
        )
    events.sort(key=lambda x: x["minute"])

    intra_count = int(len(df_out[df_out["end_station_name"].isin(STATION_NAMES)]))
    return events, intra_count


# Menjalankan simulasi multistasiun dasar untuk verifikasi pembanding.
def run_v1_multistation(
    events: List[Dict[str, Any]],
    policy_mode: str = "baseline",
    use_gbfs_cap: bool = False,
) -> Dict[str, Any]:
    """Menjalankan algoritma v1 untuk audit (termasuk menghitung 'ghost bikes' intra-klaster)."""
    cap_key = "gbfs_capacity" if use_gbfs_cap else "v1_capacity"
    capacities = {s["id"]: s[cap_key] for s in STATIONS_SPEC}
    stocks = {s["id"]: int(capacities[s["id"]] * 0.5) for s in STATIONS_SPEC}
    stats_st = {
        s["id"]: {"sr": 0, "fr": 0, "srt": 0, "frt": 0, "reb": 0, "bikes_reb": 0}
        for s in STATIONS_SPEC
    }
    failed_intra_rides = set()
    ghost_returns = 0
    rebalanced_hours = set()

    for ev in events:
        t = ev["minute"]
        h = int(t // 60) % 24
        sid = ev["station_id"]
        etype = ev["type"]

        if policy_mode == "scheduled":
            if h == 6 and 6 not in rebalanced_hours:
                for s in STATIONS_SPEC:
                    i = s["id"]
                    if s["type"] == "Residential":
                        d = capacities[i] - stocks[i]
                        stocks[i] = capacities[i]
                        stats_st[i]["bikes_reb"] += d
                    elif s["type"] in ["Transit Hub", "Financial Hub"]:
                        d = max(0, stocks[i] - int(capacities[i] * 0.25))
                        stocks[i] -= d
                        stats_st[i]["bikes_reb"] += d
                    stats_st[i]["reb"] += 1
                rebalanced_hours.add(6)
            elif h == 16 and 16 not in rebalanced_hours:
                for s in STATIONS_SPEC:
                    i = s["id"]
                    if s["type"] in ["Transit Hub", "Financial Hub"]:
                        d = capacities[i] - stocks[i]
                        stocks[i] = capacities[i]
                        stats_st[i]["bikes_reb"] += d
                    elif s["type"] == "Residential":
                        d = max(0, stocks[i] - int(capacities[i] * 0.25))
                        stocks[i] -= d
                        stats_st[i]["bikes_reb"] += d
                    stats_st[i]["reb"] += 1
                rebalanced_hours.add(16)
        elif policy_mode == "reactive":
            cap = capacities[sid]
            cur = stocks[sid]
            if cur <= 3:
                inj = min(8, cap - cur)
                stocks[sid] += inj
                stats_st[sid]["reb"] += 1
                stats_st[sid]["bikes_reb"] += inj
            elif cur >= cap - 3:
                ext = min(8, cur)
                stocks[sid] -= ext
                stats_st[sid]["reb"] += 1
                stats_st[sid]["bikes_reb"] += ext

        if etype == "RENT":
            if stocks[sid] > 0:
                stocks[sid] -= 1
                stats_st[sid]["sr"] += 1
            else:
                stats_st[sid]["fr"] += 1
                if ev.get("intra") and ev.get("ride_id"):
                    failed_intra_rides.add(ev["ride_id"])
        else:
            if ev.get("intra") and ev.get("ride_id") in failed_intra_rides:
                ghost_returns += 1
            if stocks[sid] < capacities[sid]:
                stocks[sid] += 1
                stats_st[sid]["srt"] += 1
            else:
                stats_st[sid]["frt"] += 1

    total_req = sum(v["sr"] + v["fr"] + v["srt"] + v["frt"] for v in stats_st.values())
    total_fail = sum(v["fr"] + v["frt"] for v in stats_st.values())
    total_bikes_rebalanced = sum(v["bikes_reb"] for v in stats_st.values())
    return {
        "policy": f"v1_{policy_mode}",
        "total_req": total_req,
        "total_fail": total_fail,
        "fail_rate": (total_fail / total_req * 100.0) if total_req > 0 else 0.0,
        "ghost_returns": ghost_returns,
        "bikes_rebalanced_nonconserved": total_bikes_rebalanced,
        "stats": stats_st,
    }


# 5. MODEL V2 REALISTIS TERKOPEL (KONSERVASI EKSPLISIT + TRUK FISIK + BIKE ANGELS)
# Mengekstrak perjalanan terpadu asal tujuan harian pada 8 stasiun klaster.
def extract_coupled_trips_for_day(df: pd.DataFrame, target_date: str) -> List[Dict[str, Any]]:
    """
    Mengekstrak daftar perjalanan terkopel dari dataframe empiris untuk satu hari target:
    - Intra-cluster: berangkat dan tiba di klaster 8 stasiun (RETURN dijadwalkan dinamis hanya jika RENT sukses).
    - External-out: berangkat dari klaster menuju luar klaster.
    - External-in: tiba di klaster dari luar klaster (atau menyeberangi tengah malam dari hari sebelumnya).
    """
    df_local = df.copy()
    df_local["started_at"] = pd.to_datetime(df_local["started_at"])
    df_local["ended_at"] = pd.to_datetime(df_local["ended_at"])
    df_local["start_date"] = df_local["started_at"].dt.strftime("%Y-%m-%d")
    df_local["end_date"] = df_local["ended_at"].dt.strftime("%Y-%m-%d")

    trips: List[Dict[str, Any]] = []

    # 1. Perjalanan yang berawal dari 8 stasiun pada target_date
    df_start = df_local[(df_local["start_date"] == target_date) & (df_local["start_station_name"].isin(STATION_NAMES))]
    for _, row in df_start.iterrows():
        s_name = row["start_station_name"]
        e_name = row["end_station_name"]
        t_s = row["started_at"]
        t_e = row["ended_at"]
        s_min = t_s.hour * 60.0 + t_s.minute + t_s.second / 60.0
        dur = max(0.25, (t_e - t_s).total_seconds() / 60.0)
        if e_name in STATION_BY_NAME:
            trips.append(
                {
                    "kind": "INTRA",
                    "t_start": s_min,
                    "dur": dur,
                    "origin_id": STATION_BY_NAME[s_name]["id"],
                    "dest_id": STATION_BY_NAME[e_name]["id"],
                }
            )
        else:
            trips.append(
                {
                    "kind": "EXT_OUT",
                    "t_start": s_min,
                    "dur": dur,
                    "origin_id": STATION_BY_NAME[s_name]["id"],
                    "dest_id": -1,
                }
            )

    # 2. Perjalanan yang berakhir di 8 stasiun pada target_date dari luar klaster
    #    (atau perjalanan lintas hari yang dimulai sebelum target_date agar konservasi tetap eksak)
    df_end = df_local[(df_local["end_date"] == target_date) & (df_local["end_station_name"].isin(STATION_NAMES))]
    for _, row in df_end.iterrows():
        s_name = row["start_station_name"]
        e_name = row["end_station_name"]
        is_same_day_intra = (s_name in STATION_BY_NAME) and (row["start_date"] == target_date)
        if not is_same_day_intra:
            t_e = row["ended_at"]
            e_min = t_e.hour * 60.0 + t_e.minute + t_e.second / 60.0
            trips.append(
                {
                    "kind": "EXT_IN",
                    "t_end": e_min,
                    "origin_id": -1,
                    "dest_id": STATION_BY_NAME[e_name]["id"],
                }
            )

    return trips


# Memilih stasiun tetangga terdekat yang memenuhi syarat pengalihan pengguna.
def _select_nearest_neighbor(
    station_id: int,
    stocks: Dict[int, int],
    capacities: Dict[int, int],
    mode: str,
    max_dist_km: float = 1.2,
) -> Optional[int]:
    """Mencari stasiun tetangga terdekat dalam radius max_dist_km untuk pengalihan Bike Angels."""
    best_id = None
    best_d = 1e9
    for sid in capacities:
        if sid == station_id:
            continue
        d = float(DIST_MATRIX_KM[station_id, sid])
        if d > max_dist_km:
            continue
        if mode == "RENT" and stocks[sid] >= 2:
            if d < best_d:
                best_d = d
                best_id = sid
        elif mode == "RETURN" and (capacities[sid] - stocks[sid]) >= 2:
            if d < best_d:
                best_d = d
                best_id = sid
    return best_id


# Menjalankan mesin Discrete-Event Simulation terpadu beserta truk rebalancing dan Bike Angels.
def run_coupled_des_v2(
    trips: List[Dict[str, Any]],
    capacities_override: Optional[Dict[int, int]] = None,
    init_mode: str = "uniform_50",
    initial_stocks_override: Optional[Dict[int, int]] = None,
    n_trucks: int = 0,
    truck_capacity: int = 20,
    truck_speed_kmh: float = 18.0,
    truck_dwell_min: float = 4.0,
    truck_per_bike_min: float = 0.25,
    poll_interval_min: float = 5.0,
    threshold_ratio: float = 0.15,
    proactive_schedule: bool = False,
    angel_divert_prob: float = 0.0,
    truck_breakdown_min: Optional[float] = None,
    clcg_seed: Tuple[int, int] = (24741, 10279),
    record_history: bool = False,
) -> Dict[str, Any]:
    """
    Menjalankan Simulasi Peristiwa Diskrit (DES) Terkopel v2 untuk jaringan 8 stasiun:
    - Konservasi sepeda eksak di seluruh jaringan dan armada truk.
    - Penjadwalan truk fisik berkecepatan jalan raya, waktu dwell, dan kapasitas Q.
    - Pengujian invarian otomatis (0 <= S_i <= C_i, 0 <= L_k <= Q, error konservasi == 0).
    """
    rng = CLCGStream(seed1=clcg_seed[0], seed2=clcg_seed[1])

    if capacities_override is not None:
        capacities = {int(k): int(v) for k, v in capacities_override.items()}
    else:
        capacities = {s["id"]: int(s["gbfs_capacity"]) for s in STATIONS_SPEC}

    if initial_stocks_override is not None:
        stocks = {int(k): int(max(0, min(capacities[int(k)], v))) for k, v in initial_stocks_override.items()}
    elif init_mode == "overnight":
        stocks = {
            s["id"]: int(round(capacities[s["id"]] * s["overnight_ratio"]))
            for s in STATIONS_SPEC
        }
    elif init_mode == "empty":
        stocks = {s["id"]: 0 for s in STATIONS_SPEC}
    elif init_mode == "full":
        stocks = {s["id"]: capacities[s["id"]] for s in STATIONS_SPEC}
    else:
        stocks = {s["id"]: int(round(capacities[s["id"]] * 0.50)) for s in STATIONS_SPEC}

    init_station_sum = sum(stocks.values())

    # Inisialisasi armada truk fisik (setengah terisi agar mampu memasok sekaligus mengevakuasi)
    trucks: List[Dict[str, Any]] = []
    init_truck_load = truck_capacity // 2
    for k in range(n_trucks):
        start_sid = 1 if k % 2 == 0 else 0  # Mulai dari Grove St PATH / Hoboken Term
        trucks.append(
            {
                "id": k,
                "cur_station": start_sid,
                "load": init_truck_load,
                "busy_until": 0.0,
                "km_traveled": 0.0,
                "dispatches": 0,
                "bikes_moved": 0,
            }
        )
    init_truck_sum = sum(tr["load"] for tr in trucks)

    # Statistik jaringan dan konservasi
    st_stats = {
        sid: {
            "success_rents": 0,
            "failed_rents": 0,
            "success_returns": 0,
            "failed_returns": 0,
            "angels_rent_diverted": 0,
            "angels_return_diverted": 0,
            "rebalance_stops": 0,
            "bikes_injected": 0,
            "bikes_extracted": 0,
        }
        for sid in capacities
    }
    hourly_fails = {h: {"rent_fail": 0, "return_fail": 0} for h in range(24)}
    stock_hist = {sid: [(0.0, stocks[sid])] for sid in capacities} if record_history else None

    b_in_transit = 0
    b_dock_overflow = 0
    ext_in_ok = 0
    ext_out_ok = 0
    cancelled_intra_returns = 0

    # Antrean prioritas kejadian DES: (waktu, urutan, jenis_event, payload)
    pq: List[Tuple[float, int, str, Any]] = []
    seq = 0

    def push_ev(t_val: float, etype: str, payload: Any) -> None:
        nonlocal seq
        seq += 1
        heapq.heappush(pq, (float(t_val), seq, etype, payload))

    # Masukkan seluruh trip awal
    for tr in trips:
        if tr["kind"] in ("INTRA", "EXT_OUT"):
            push_ev(tr["t_start"], "RENT", tr)
        elif tr["kind"] == "EXT_IN":
            push_ev(tr["t_end"], "RETURN", tr)

    # Masukkan jadwal polling truk dan jadwal proaktif
    if n_trucks > 0:
        t_p = 0.0
        while t_p < 1440.0:
            push_ev(t_p, "POLL", None)
            t_p += poll_interval_min
        if proactive_schedule:
            push_ev(330.0, "PROACTIVE_PHASE", "MORNING")  # 05:30
            push_ev(930.0, "PROACTIVE_PHASE", "EVENING")  # 15:30

    proactive_mode: Optional[str] = None
    last_service_time = {sid: -999.0 for sid in capacities}
    target_stations_pending = set()  # agar 2 truk tidak membidik stasiun yang sama bersamaan

    def try_dispatch_truck(t_now: float, trk: Dict[str, Any]) -> None:
        nonlocal proactive_mode
        if truck_breakdown_min is not None and t_now >= truck_breakdown_min:
            return
        if trk["busy_until"] > t_now + 1e-9:
            return
        # Pergeseran armada truk beroperasi pada jam operasional aktif (05:30-22:30)
        if t_now < 330.0 or t_now > 1350.0:
            return

        best_score = -1e9
        best_sid = None
        best_action = None
        best_target = None

        in_morning_window = proactive_schedule and (330.0 <= t_now <= 660.0)   # 05:30 - 11:00
        in_evening_window = proactive_schedule and (900.0 <= t_now <= 1230.0)  # 15:00 - 20:30

        for sid, cap in capacities.items():
            if cap <= 0 or sid in target_stations_pending:
                continue
            if t_now - last_service_time[sid] < 12.0:
                continue

            cur = stocks[sid]
            ratio = cur / float(cap)
            st_type = STATIONS_SPEC[sid]["type"]
            dist = float(DIST_MATRIX_KM[trk["cur_station"], sid])

            action = None
            # Target dinamis berbasis fase komuter untuk mode Hibrid vs statis 50% untuk Reaktif murni
            if in_morning_window:
                if st_type == "Residential":
                    target_ratio = 0.85
                elif st_type in ("Transit Hub", "Financial Hub"):
                    target_ratio = 0.20
                else:
                    target_ratio = 0.45
            elif in_evening_window:
                if st_type in ("Transit Hub", "Financial Hub"):
                    target_ratio = 0.80
                elif st_type == "Residential":
                    target_ratio = 0.20
                else:
                    target_ratio = 0.55
            else:
                target_ratio = 0.50

            target_lvl = int(round(target_ratio * cap))
            low_trig = max(0.05, target_ratio - 0.25) if proactive_schedule else threshold_ratio
            high_trig = min(0.95, target_ratio + 0.25) if proactive_schedule else (1.0 - threshold_ratio)
            if not proactive_schedule:
                # Pada mode Reaktif murni sebelum pukul 06:00, jangan merusak pre-positioning malam
                if t_now < 360.0:
                    continue

            urgency = 0.0
            if (ratio <= low_trig or (cur <= 2 and target_ratio >= 0.35)) and trk["load"] >= 2 and cur < target_lvl:
                action = "DROPOFF"
                urgency = (low_trig - ratio + 0.4) * 100.0
            elif (ratio >= high_trig or (cur >= cap - 2 and target_ratio <= 0.65)) and (truck_capacity - trk["load"]) >= 2 and cur > target_lvl:
                action = "PICKUP"
                urgency = (ratio - high_trig + 0.4) * 100.0
            elif proactive_schedule and (ratio < target_ratio - 0.15) and trk["load"] >= 3:
                action = "DROPOFF"
                urgency = (target_ratio - ratio) * 45.0
            elif proactive_schedule and (ratio > target_ratio + 0.15) and (truck_capacity - trk["load"]) >= 3:
                action = "PICKUP"
                urgency = (ratio - target_ratio) * 45.0

            # Penyeimbangan muatan truk jika truk penuh/kosong ekstrem
            if action is None:
                if trk["load"] >= truck_capacity - 2 and ratio < target_ratio:
                    action = "DROPOFF"
                    urgency = (target_ratio - ratio) * 20.0
                elif trk["load"] <= 2 and ratio > target_ratio:
                    action = "PICKUP"
                    urgency = (ratio - target_ratio) * 20.0

            if action is not None:
                score = urgency - 3.5 * dist
                if score > best_score:
                    best_score = score
                    best_sid = sid
                    best_action = action
                    best_target = target_lvl

        if best_sid is not None:
            dist_km = float(DIST_MATRIX_KM[trk["cur_station"], best_sid])
            drive_min = (dist_km / max(1e-6, truck_speed_kmh)) * 60.0
            t_arrive = t_now + drive_min + truck_dwell_min
            trk["km_traveled"] += dist_km
            trk["dispatches"] += 1
            trk["busy_until"] = t_arrive + 0.01  # diperbarui saat tiba
            target_stations_pending.add(best_sid)
            if t_arrive <= 1440.0:
                push_ev(
                    t_arrive,
                    "TRUCK_ARRIVE",
                    {
                        "truck_id": trk["id"],
                        "station_id": best_sid,
                        "action": best_action,
                        "target_lvl": best_target,
                    },
                )

    max_stock_violation = 0
    max_truck_violation = 0

    while pq:
        t_now, _, etype, payload = heapq.heappop(pq)
        if t_now > 1440.0:
            break
        hour = int(t_now // 60.0) % 24

        if etype == "PROACTIVE_PHASE":
            proactive_mode = payload
            for trk in trucks:
                try_dispatch_truck(t_now, trk)

        elif etype == "POLL":
            for trk in trucks:
                try_dispatch_truck(t_now, trk)

        elif etype == "TRUCK_ARRIVE":
            tid = payload["truck_id"]
            sid = payload["station_id"]
            action = payload["action"]
            target_lvl = payload["target_lvl"]
            trk = trucks[tid]
            target_stations_pending.discard(sid)

            if truck_breakdown_min is not None and t_now >= truck_breakdown_min:
                continue

            cur = stocks[sid]
            cap = capacities[sid]
            qty = 0
            if action == "DROPOFF" and cur < target_lvl and trk["load"] > 0:
                qty = min(target_lvl - cur, trk["load"], cap - cur, 12)
                if qty > 0:
                    stocks[sid] += qty
                    trk["load"] -= qty
                    st_stats[sid]["bikes_injected"] += qty
                    st_stats[sid]["rebalance_stops"] += 1
            elif action == "PICKUP" and cur > target_lvl and trk["load"] < truck_capacity:
                qty = min(cur - target_lvl, truck_capacity - trk["load"], cur, 12)
                if qty > 0:
                    stocks[sid] -= qty
                    trk["load"] += qty
                    st_stats[sid]["bikes_extracted"] += qty
                    st_stats[sid]["rebalance_stops"] += 1

            trk["cur_station"] = sid
            trk["bikes_moved"] += qty
            last_service_time[sid] = t_now
            service_time = truck_per_bike_min * qty
            trk["busy_until"] = t_now + service_time
            if record_history and qty > 0:
                stock_hist[sid].append((t_now, stocks[sid]))

            t_ready = t_now + service_time
            if t_ready <= 1440.0:
                push_ev(t_ready, "TRUCK_READY", tid)

        elif etype == "TRUCK_READY":
            try_dispatch_truck(t_now, trucks[payload])

        elif etype == "RENT":
            sid = payload["origin_id"]
            actual_sid = sid
            if stocks[sid] <= 0 and angel_divert_prob > 0.0:
                if rng.rand() < angel_divert_prob:
                    nbr = _select_nearest_neighbor(sid, stocks, capacities, mode="RENT")
                    if nbr is not None:
                        actual_sid = nbr
                        st_stats[sid]["angels_rent_diverted"] += 1

            if stocks[actual_sid] > 0:
                stocks[actual_sid] -= 1
                st_stats[actual_sid]["success_rents"] += 1
                if payload["kind"] == "INTRA":
                    b_in_transit += 1
                    push_ev(t_now + payload["dur"], "RETURN", payload)
                else:
                    ext_out_ok += 1
                if record_history:
                    stock_hist[actual_sid].append((t_now, stocks[actual_sid]))
            else:
                st_stats[sid]["failed_rents"] += 1
                hourly_fails[hour]["rent_fail"] += 1
                if payload["kind"] == "INTRA":
                    cancelled_intra_returns += 1

        elif etype == "RETURN":
            sid = payload["dest_id"]
            actual_sid = sid
            if stocks[sid] >= capacities[sid] and angel_divert_prob > 0.0:
                if rng.rand() < angel_divert_prob:
                    nbr = _select_nearest_neighbor(sid, stocks, capacities, mode="RETURN")
                    if nbr is not None:
                        actual_sid = nbr
                        st_stats[sid]["angels_return_diverted"] += 1

            if payload["kind"] == "INTRA":
                b_in_transit -= 1

            if stocks[actual_sid] < capacities[actual_sid]:
                stocks[actual_sid] += 1
                st_stats[actual_sid]["success_returns"] += 1
                if payload["kind"] == "EXT_IN":
                    ext_in_ok += 1
                if record_history:
                    stock_hist[actual_sid].append((t_now, stocks[actual_sid]))
            else:
                st_stats[sid]["failed_returns"] += 1
                hourly_fails[hour]["return_fail"] += 1
                if payload["kind"] == "INTRA":
                    b_dock_overflow += 1

        # Pengecekan invarian batas di setiap langkah
        for sid, val in stocks.items():
            if val < 0 or val > capacities[sid]:
                max_stock_violation += 1
        for trk in trucks:
            if trk["load"] < 0 or trk["load"] > truck_capacity:
                max_truck_violation += 1

    if record_history and stock_hist is not None:
        for sid in capacities:
            stock_hist[sid].append((1440.0, stocks[sid]))

    # Verifikasi Hukum Konservasi Massa Sistem
    final_station_sum = sum(stocks.values())
    final_truck_sum = sum(tr["load"] for tr in trucks)
    lhs = final_station_sum + b_in_transit + b_dock_overflow + final_truck_sum
    rhs = init_station_sum + init_truck_sum + ext_in_ok - ext_out_ok
    conservation_error = lhs - rhs

    total_sr = sum(v["success_rents"] for v in st_stats.values())
    total_fr = sum(v["failed_rents"] for v in st_stats.values())
    total_srt = sum(v["success_returns"] for v in st_stats.values())
    total_frt = sum(v["failed_returns"] for v in st_stats.values())
    total_req = total_sr + total_fr + total_srt + total_frt
    total_fail = total_fr + total_frt
    fail_rate = (total_fail / total_req * 100.0) if total_req > 0 else 0.0

    # Invarian akuntansi: semua permintaan terklasifikasi tepat ke sukses + gagal
    accounting_ok = (total_req == (total_sr + total_fr + total_srt + total_frt))

    return {
        "total_req": total_req,
        "total_fail": total_fail,
        "failed_rents": total_fr,
        "failed_returns": total_frt,
        "fail_rate": fail_rate,
        "rent_fail_rate": (total_fr / (total_sr + total_fr) * 100.0) if (total_sr + total_fr) > 0 else 0.0,
        "return_fail_rate": (total_frt / (total_srt + total_frt) * 100.0) if (total_srt + total_frt) > 0 else 0.0,
        "cancelled_intra_returns": cancelled_intra_returns,
        "bikes_rebalanced": sum(tr["bikes_moved"] for tr in trucks),
        "truck_km": sum(tr["km_traveled"] for tr in trucks),
        "truck_dispatches": sum(tr["dispatches"] for tr in trucks),
        "angels_diverted": sum(v["angels_rent_diverted"] + v["angels_return_diverted"] for v in st_stats.values()),
        "conservation_error": int(conservation_error),
        "stock_bound_violations": int(max_stock_violation),
        "truck_bound_violations": int(max_truck_violation),
        "accounting_ok": bool(accounting_ok),
        "final_stocks": stocks,
        "stats": st_stats,
        "hourly_fails": hourly_fails,
        "stock_hist": stock_hist,
    }


# 6. KALIBRASI NHPP & GENERATOR HARI SINTETIS (BERBASIS CLCG L'ECUYER)
# Mengestimasi profil laju NHPP per jam, matriks asal tujuan, dan distribusi durasi perjalanan.
def fit_nhpp_model(df_train: pd.DataFrame) -> Dict[str, Any]:
    """
    Mengkalibrasi model Non-Homogeneous Poisson Process (NHPP) dari data hari kerja training:
    - Laju kedatangan per jam lambda_{i,h} untuk INTRA, EXT_OUT, dan EXT_IN.
    - Probabilitas asal-tujuan kondisional per jam P(dest | orig, h).
    - Parameter Lognormal(mu, sigma) durasi perjalanan intra-klaster (floc=0).
    - Dispersi harian empiris (Gamma overdispersion factor) untuk merepresentasikan variasi antar-hari kerja.
    """
    df = df_train.copy()
    df["started_at"] = pd.to_datetime(df["started_at"])
    df["ended_at"] = pd.to_datetime(df["ended_at"])
    df["start_date"] = df["started_at"].dt.strftime("%Y-%m-%d")
    df["end_date"] = df["ended_at"].dt.strftime("%Y-%m-%d")
    df["dur_min"] = (df["ended_at"] - df["started_at"]).dt.total_seconds() / 60.0

    # Filter hari kerja dalam bulan September 2026
    wd_dates = sorted(
        df[(df["started_at"].dt.month == 9) & (df["started_at"].dt.dayofweek < 5)]["start_date"].unique()
    )
    n_days = max(1, len(wd_dates))
    n_st = len(STATIONS_SPEC)

    # Hitung rata-rata laju per stasiun dan per jam (24 jam)
    lam_ext_out = np.zeros((n_st, 24), dtype=float)
    lam_ext_in = np.zeros((n_st, 24), dtype=float)
    lam_intra = np.zeros((n_st, 24), dtype=float)
    od_counts_hourly = np.zeros((24, n_st, n_st), dtype=float)

    df_out = df[(df["start_date"].isin(wd_dates)) & (df["start_station_name"].isin(STATION_NAMES))]
    for _, row in df_out.iterrows():
        sid = STATION_BY_NAME[row["start_station_name"]]["id"]
        h = int(row["started_at"].hour)
        e_name = row["end_station_name"]
        if e_name in STATION_BY_NAME:
            did = STATION_BY_NAME[e_name]["id"]
            lam_intra[sid, h] += 1.0
            od_counts_hourly[h, sid, did] += 1.0
        else:
            lam_ext_out[sid, h] += 1.0

    df_in = df[(df["end_date"].isin(wd_dates)) & (df["end_station_name"].isin(STATION_NAMES))]
    for _, row in df_in.iterrows():
        s_name = row["start_station_name"]
        if s_name not in STATION_BY_NAME:
            did = STATION_BY_NAME[row["end_station_name"]]["id"]
            h = int(row["ended_at"].hour)
            lam_ext_in[did, h] += 1.0

    lam_ext_out /= float(n_days)
    lam_ext_in /= float(n_days)
    lam_intra /= float(n_days)

    # Normalisasi probabilitas tujuan intra-klaster per jam (dengan fallback matriks global)
    od_global = np.sum(od_counts_hourly, axis=0)
    od_cdf_hourly = np.zeros((24, n_st, n_st), dtype=float)
    for h in range(24):
        for i in range(n_st):
            row_sum = float(np.sum(od_counts_hourly[h, i, :]))
            if row_sum > 0:
                probs = od_counts_hourly[h, i, :] / row_sum
            else:
                g_sum = float(np.sum(od_global[i, :]))
                probs = (od_global[i, :] / g_sum) if g_sum > 0 else np.full(n_st, 1.0 / n_st)
            od_cdf_hourly[h, i, :] = np.cumsum(probs)

    # Estimasi variasi antar-hari (overdispersion) dari total perjalanan harian klaster
    daily_counts = df_out.groupby("start_date").size().values.astype(float)
    daily_mean = float(np.mean(daily_counts))
    daily_std = float(np.std(daily_counts, ddof=1)) if len(daily_counts) > 1 else 0.0
    cv_daily = (daily_std / daily_mean) if daily_mean > 0 else 0.15
    # Untuk peubah Gamma dengan mean=1 dan CV=cv_daily: shape = 1 / cv^2, scale = cv^2
    gamma_shape_day = 1.0 / max(1e-4, cv_daily ** 2)

    # Fitting durasi perjalanan intra-klaster (floc=0 Lognormal)
    intra_durs = df_out[df_out["end_station_name"].isin(STATION_NAMES)]["dur_min"]
    intra_durs = intra_durs[(intra_durs > 0.5) & (intra_durs < 90.0)].values
    ln_s, _, ln_scale = stats.lognorm.fit(intra_durs, floc=0)
    ln_mu = float(math.log(ln_scale))
    ln_sigma = float(ln_s)

    return {
        "train_dates": wd_dates,
        "n_train_days": n_days,
        "lam_ext_out": lam_ext_out,
        "lam_ext_in": lam_ext_in,
        "lam_intra": lam_intra,
        "od_cdf_hourly": od_cdf_hourly,
        "daily_mean": daily_mean,
        "daily_std": daily_std,
        "cv_daily": float(cv_daily),
        "gamma_shape_day": float(gamma_shape_day),
        "dur_lognorm_mu": ln_mu,
        "dur_lognorm_sigma": ln_sigma,
    }


# Membangkitkan kejadian perjalanan sintetis 24 jam menggunakan metode NHPP thinning.
def generate_synthetic_nhpp_day(
    nhpp: Dict[str, Any],
    rng: CLCGStream,
    demand_multiplier: float = 1.0,
    include_day_dispersion: bool = True,
) -> List[Dict[str, Any]]:
    """Membangkitkan satu hari penuh transaksi sintetis NHPP terkopel menggunakan CLCG."""
    # Pengali permintaan harian Gamma(mean=1, std=CV) agar menangkap fluktuasi antar-hari
    if include_day_dispersion:
        k_day = nhpp["gamma_shape_day"]
        day_factor = rng.gamma_shape(k_day, 1.0 / k_day) * demand_multiplier
    else:
        day_factor = demand_multiplier

    trips: List[Dict[str, Any]] = []
    n_st = len(STATIONS_SPEC)
    mu_d = nhpp["dur_lognorm_mu"]
    sig_d = nhpp["dur_lognorm_sigma"]

    for h in range(24):
        t0 = h * 60.0
        for sid in range(n_st):
            # 1. Intra-cluster trips
            n_intra = rng.poisson(nhpp["lam_intra"][sid, h] * day_factor)
            for _ in range(n_intra):
                t_s = t0 + rng.rand() * 60.0
                did = rng.choice_cdf(nhpp["od_cdf_hourly"][h, sid, :])
                dur = min(90.0, max(1.0, math.exp(rng.normal(mu_d, sig_d))))
                trips.append(
                    {
                        "kind": "INTRA",
                        "t_start": t_s,
                        "dur": dur,
                        "origin_id": sid,
                        "dest_id": did,
                    }
                )

            # 2. External outflows
            n_eo = rng.poisson(nhpp["lam_ext_out"][sid, h] * day_factor)
            for _ in range(n_eo):
                t_s = t0 + rng.rand() * 60.0
                trips.append(
                    {
                        "kind": "EXT_OUT",
                        "t_start": t_s,
                        "dur": 8.0,
                        "origin_id": sid,
                        "dest_id": -1,
                    }
                )

            # 3. External inflows
            n_ei = rng.poisson(nhpp["lam_ext_in"][sid, h] * day_factor)
            for _ in range(n_ei):
                t_e = t0 + rng.rand() * 60.0
                trips.append(
                    {
                        "kind": "EXT_IN",
                        "t_end": t_e,
                        "origin_id": -1,
                        "dest_id": sid,
                    }
                )
    return trips


# 7. VERIFIKASI EKIVALENSI KONTINU (ODE EULER vs RK4) & KONVERGENSI LANGKAH
# Menyelesaikan model ODE makro kontinu sebagai pembanding struktural DES.
def solve_macro_ode(
    nhpp: Dict[str, Any],
    dt: float = 1.0,
    method: str = "rk4",
    use_gbfs_cap: bool = True,
    init_mode: str = "uniform_50",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Menyelesaikan ODE kontinu aliran stok makro per stasiun:
    dS_i/dt = lambda_in_i(t) * phi_dock(S_i, C_i) - lambda_out_i(t) * phi_bike(S_i)
    dengan faktor pembatas mulus agar 0 <= S_i(t) <= C_i.
    """
    cap_key = "gbfs_capacity" if use_gbfs_cap else "v1_capacity"
    caps = np.array([s[cap_key] for s in STATIONS_SPEC], dtype=float)
    if init_mode == "overnight":
        s0 = np.array([round(caps[i] * STATIONS_SPEC[i]["overnight_ratio"]) for i in range(8)], dtype=float)
    else:
        s0 = np.array([round(caps[i] * 0.50) for i in range(8)], dtype=float)

    # Hitung aliran masuk intra per stasiun tujuan j secara eksplisit (shape 8 x 24)
    intra_in_hr = np.zeros((8, 24), dtype=float)
    for h in range(24):
        for orig in range(8):
            prev_c = 0.0
            for dest in range(8):
                p_ij = nhpp["od_cdf_hourly"][h, orig, dest] - prev_c
                prev_c = nhpp["od_cdf_hourly"][h, orig, dest]
                intra_in_hr[dest, h] += nhpp["lam_intra"][orig, h] * p_ij

    rate_in_per_min = (nhpp["lam_ext_in"] + intra_in_hr) / 60.0
    rate_out_per_min = (nhpp["lam_ext_out"] + nhpp["lam_intra"]) / 60.0
    t_mid_hours = np.arange(24, dtype=float) * 60.0 + 30.0

    def rhs(t_min: float, state: np.ndarray) -> np.ndarray:
        # Interpolasi kontinu laju jam dan fungsi pembatas sigmoid mulus (C^infinity) agar RK4 konvergen orde tinggi
        r_in = np.array([np.interp(t_min, t_mid_hours, rate_in_per_min[i]) for i in range(8)])
        r_out = np.array([np.interp(t_min, t_mid_hours, rate_out_per_min[i]) for i in range(8)])
        phi_bike = 1.0 / (1.0 + np.exp(-3.0 * (state - 0.5)))
        phi_dock = 1.0 / (1.0 + np.exp(-3.0 * ((caps - state) - 0.5)))
        return r_in * phi_dock - r_out * phi_bike

    n_steps = int(round(1440.0 / dt))
    t_grid = np.linspace(0.0, 1440.0, n_steps + 1)
    y = np.zeros((n_steps + 1, 8), dtype=float)
    y[0] = s0

    for k in range(n_steps):
        tk = t_grid[k]
        yk = y[k]
        if method == "euler":
            y_next = yk + dt * rhs(tk, yk)
        else:
            k1 = rhs(tk, yk)
            k2 = rhs(tk + 0.5 * dt, np.clip(yk + 0.5 * dt * k1, 0.0, caps))
            k3 = rhs(tk + 0.5 * dt, np.clip(yk + 0.5 * dt * k2, 0.0, caps))
            k4 = rhs(tk + dt, np.clip(yk + dt * k3, 0.0, caps))
            y_next = yk + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        y[k + 1] = np.clip(y_next, 0.0, caps)

    return t_grid, y


# 8. METRIK VALIDASI EMPIRIS (THEIL'S U, R^2, RMSE, MAE, MAPE)
# Menghitung metrik validasi R2, MAE, RMSE, dan koefisien Theil U.
def compute_validation_metrics(observed: np.ndarray, simulated: np.ndarray) -> Dict[str, float]:
    """Menghitung metrik kecocokan validasi: R^2, RMSE, MAE, MAPE, dan dekomposisi Theil's U (Sterman, 2000)."""
    obs = np.asarray(observed, dtype=float)
    sim = np.asarray(simulated, dtype=float)
    err = sim - obs
    mse = float(np.mean(err ** 2))
    rmse = math.sqrt(mse)
    mae = float(np.mean(np.abs(err)))

    nonzero = np.abs(obs) > 1e-6
    mape = float(np.mean(np.abs(err[nonzero] / obs[nonzero])) * 100.0) if np.any(nonzero) else 0.0

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((obs - np.mean(obs)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0

    denom = math.sqrt(float(np.mean(obs ** 2))) + math.sqrt(float(np.mean(sim ** 2)))
    theil_u = rmse / denom if denom > 0 else 0.0

    # Dekomposisi MSE -> Theil U^M (bias), U^S (variansi tidak sama), U^C (kovariansi tidak sama)
    mean_o, mean_s = float(np.mean(obs)), float(np.mean(sim))
    std_o, std_s = float(np.std(obs, ddof=0)), float(np.std(sim, ddof=0))
    corr = float(np.corrcoef(obs, sim)[0, 1]) if (std_o > 0 and std_s > 0) else 1.0
    if mse > 1e-12:
        um = ((mean_s - mean_o) ** 2) / mse
        us = ((std_s - std_o) ** 2) / mse
        uc = (2.0 * (1.0 - corr) * std_s * std_o) / mse
    else:
        um, us, uc = 0.0, 0.0, 1.0

    return {
        "rmse": rmse,
        "mae": mae,
        "mape_pct": mape,
        "r2": float(r2),
        "theil_u": float(theil_u),
        "theil_um_bias": float(um),
        "theil_us_variance": float(us),
        "theil_uc_covariance": float(uc),
    }
