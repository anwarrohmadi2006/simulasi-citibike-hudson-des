# Menjalankan pengujian unit otomatis guna memverifikasi konservasi massa, batas kapasitas dok, dan konsistensi seed.
"""
Unit Verification Suite (unittest) untuk citibike_vv_engine.py.
Memverifikasi kebenaran matematis, hukum konservasi massa, invarian batas stok/truk,
kualitas statistik CLCG, uji Poisson GOF terkoreksi, dan metrik Theil's U.
"""

import math
import unittest

import numpy as np

from citibike_vv_engine import (
    CLCGStream,
    DIST_MATRIX_KM,
    STATIONS_SPEC,
    compute_validation_metrics,
    corrected_poisson_gof,
    run_coupled_des_v2,
    verify_clcg_statistical_quality,
)


# Menjalankan rangkaian uji unit otomatis untuk memverifikasi akurasi mesin simulasi.
class TestCitiBikeVVEngine(unittest.TestCase):
    # Memverifikasi perilaku deterministik, batas dok, dan konservasi massa mesin simulasi.
    def test_clcg_statistical_quality(self):
        res = verify_clcg_statistical_quality(50000)
        self.assertTrue(res["passed"], f"CLCG failed statistical checks: {res}")
        self.assertGreater(res["ks_pvalue"], 0.05)
        self.assertGreater(res["chi2_pvalue"], 0.05)
        self.assertLess(abs(res["lag1_autocorr"]), 0.015)

    # Memverifikasi perilaku deterministik, batas dok, dan konservasi massa mesin simulasi.
    def test_corrected_poisson_gof_valid_vs_overdispersed(self):
        rng = np.random.default_rng(42)
        true_pois = rng.poisson(lam=4.0, size=500)
        res_ok = corrected_poisson_gof(true_pois)
        self.assertGreater(res_ok["chi2_pvalue"], 0.05)
        self.assertAlmostEqual(res_ok["dispersion_index"], 1.0, delta=0.25)

        # Campuran hari sepi (lam=0.5) dan sibuk (lam=12) harus terdeteksi overdispersi
        mixed = np.concatenate([rng.poisson(0.5, 250), rng.poisson(12.0, 250)])
        res_bad = corrected_poisson_gof(mixed)
        self.assertLess(res_bad["chi2_pvalue"], 0.001)
        self.assertGreater(res_bad["dispersion_index"], 2.0)

    # Memverifikasi perilaku deterministik, batas dok, dan konservasi massa mesin simulasi.
    def test_conservation_and_bounds_coupled_des(self):
        # Buat aliran trip campuran (INTRA, EXT_OUT, EXT_IN) termasuk kasus gagal sewa
        trips = [
            {"kind": "INTRA", "t_start": 60.0, "dur": 10.0, "origin_id": 5, "dest_id": 1},
            {"kind": "EXT_OUT", "t_start": 65.0, "dur": 15.0, "origin_id": 5, "dest_id": -1},
            {"kind": "EXT_IN", "t_end": 75.0, "origin_id": -1, "dest_id": 1},
            {"kind": "INTRA", "t_start": 1435.0, "dur": 20.0, "origin_id": 0, "dest_id": 2},
        ]
        # Tambahkan 40 trip keluar dari stasiun 5 (kapasitas 26) agar memicu stockout
        for idx in range(40):
            trips.append({"kind": "INTRA", "t_start": 420.0 + idx, "dur": 12.0, "origin_id": 5, "dest_id": 1})
            trips.append({"kind": "EXT_IN", "t_end": 430.0 + idx, "origin_id": -1, "dest_id": 1})

        for n_trk in (0, 1, 2):
            res = run_coupled_des_v2(
                trips,
                n_trucks=n_trk,
                proactive_schedule=(n_trk > 0),
                angel_divert_prob=0.2,
                record_history=True,
            )
            self.assertEqual(res["conservation_error"], 0)
            self.assertEqual(res["stock_bound_violations"], 0)
            self.assertEqual(res["truck_bound_violations"], 0)
            self.assertTrue(res["accounting_ok"])
            self.assertGreater(res["cancelled_intra_returns"], 0)

    # Memverifikasi perilaku deterministik, batas dok, dan konservasi massa mesin simulasi.
    def test_extreme_zero_demand_and_empty_full_bounds(self):
        # E1: Zero demand
        r_zero = run_coupled_des_v2([], n_trucks=1, init_mode="uniform_50")
        self.assertEqual(r_zero["total_req"], 0)
        self.assertEqual(r_zero["total_fail"], 0)
        self.assertEqual(r_zero["conservation_error"], 0)

        # E2: Empty start -> semua rent awal harus gagal, stok tak pernah negatif
        trips_rent = [{"kind": "EXT_OUT", "t_start": 100.0 + i, "dur": 5.0, "origin_id": 1, "dest_id": -1} for i in range(10)]
        r_empty = run_coupled_des_v2(trips_rent, n_trucks=0, init_mode="empty")
        self.assertEqual(r_empty["failed_rents"], 10)
        self.assertEqual(r_empty["stock_bound_violations"], 0)
        self.assertEqual(r_empty["conservation_error"], 0)

        # E3: Full start -> semua return awal harus gagal, stok tak melebihi kapasitas
        trips_ret = [{"kind": "EXT_IN", "t_end": 100.0 + i, "origin_id": -1, "dest_id": 1} for i in range(10)]
        r_full = run_coupled_des_v2(trips_ret, n_trucks=0, init_mode="full")
        self.assertEqual(r_full["failed_returns"], 10)
        self.assertEqual(r_full["stock_bound_violations"], 0)
        self.assertEqual(r_full["conservation_error"], 0)

    # Memverifikasi perilaku deterministik, batas dok, dan konservasi massa mesin simulasi.
    def test_theil_decomposition_identity(self):
        obs = np.array([10.0, 20.0, 45.0, 80.0, 60.0, 30.0])
        sim = np.array([12.0, 18.0, 48.0, 75.0, 64.0, 28.0])
        m = compute_validation_metrics(obs, sim)
        um_us_uc = m["theil_um_bias"] + m["theil_us_variance"] + m["theil_uc_covariance"]
        self.assertTrue(math.isclose(um_us_uc, 1.0, rel_tol=1e-6))
        self.assertGreater(m["r2"], 0.95)
        self.assertLess(m["theil_u"], 0.1)

    # Memverifikasi perilaku deterministik, batas dok, dan konservasi massa mesin simulasi.
    def test_distance_matrix_symmetry(self):
        self.assertTrue(np.allclose(DIST_MATRIX_KM, DIST_MATRIX_KM.T))
        self.assertTrue(np.allclose(np.diag(DIST_MATRIX_KM), 0.0))
        self.assertEqual(len(STATIONS_SPEC), 8)


if __name__ == "__main__":
    _res = unittest.main(argv=["test_citibike_vv.py"], verbosity=2, exit=False)
    if not _res.result.wasSuccessful():
        raise AssertionError("Unit verification failed.")
