"""Channel / polarization QC on map-projected airborne lines, discrete-band imagers and night scenes."""
import numpy as np

from sit_fuse.qc import run_channel_qc, run_polarization_qc


def _scene(C=8, H=200, W=200, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :W]
    base = 50 + 10 * np.sin(xx / 15.0) + 8 * np.cos(yy / 11.0)
    return np.stack([base * (1 + 0.1 * c) + rng.normal(0, 0.5, (H, W)) for c in range(C)]), yy, xx


def test_rotated_footprint_fill_is_not_invalid():
    cube, yy, xx = _scene()
    outside = np.abs((yy - 100) - (xx - 100)) > 30        # diagonal swath: ~70 % of the raster is fill
    cube[:, outside] = np.nan
    ch = [dict(name=f"b{i}", wavelength_nm=450 + 60 * i, kind="reflective") for i in range(8)]
    r = run_channel_qc(cube, ch, dict(max_invalid_frac=0.5))
    assert r["scene"]["footprint_frac"] < 0.4
    assert r["scene"]["status"] != "rejected", r["channels"][["name", "reason"]]
    assert (r["channels"].frac_invalid < 0.05).all()


def test_discrete_bands_skip_spectral_spike_and_cross_kind_registration():
    cube, _, _ = _scene(C=10)
    cube[7:] = 290 + cube[7:] * 0.1                          # thermal bands in other units
    wl = [470, 550, 650, 860, 1610, 2130, 3900, 8600, 11000, 12000]
    ch = [dict(name=f"b{i}", wavelength_nm=w, kind="emissive" if w > 3000 else "reflective") for i, w in enumerate(wl)]
    r = run_channel_qc(cube, ch, {})
    assert (r["channels"].spectral_spike_z == 0).all()
    assert r["scene"]["status"] == "accepted", r["channels"][["name", "reason"]]


def test_night_reflective_is_low_information():
    cube, _, _ = _scene(C=6)
    cube[:3] = np.random.default_rng(1).normal(0, 1, cube[:3].shape)   # dark reflective bands
    ch = [dict(name=f"b{i}", wavelength_nm=500 + 100 * i, kind="reflective") for i in range(3)] + \
         [dict(name=f"t{i}", wavelength_nm=9000 + 1000 * i, kind="emissive") for i in range(3)]
    r = run_channel_qc(cube, ch, {}, sza=np.full(cube.shape[1:], 120.0))
    assert r["scene"]["night"] and r["scene"]["status"] != "rejected"
    assert set(r["scene"]["low_information_channels"]) >= {"b0", "b1", "b2"}


def test_polarization_mask_fraction_over_footprint():
    H = W = 100
    rng = np.random.default_rng(2)
    I = 1 + rng.random((H, W))
    Q, U = 0.1 * I, 0.05 * I
    out = np.zeros((H, W), bool)
    out[:, 60:] = True
    for a in (I, Q, U):
        a[out] = np.nan
    r = run_polarization_qc({"660": dict(I=I, Q=Q, U=U)}, {})
    assert r["bands"].mask_frac.iloc[0] < 0.01


def test_striping_needs_amplitude_against_noise():
    cube, _, _ = _scene(C=3)
    H = cube.shape[1]
    weak = np.tile((np.arange(H) % 2 * 0.01)[:, None], (1, cube.shape[2]))   # ratio high, amplitude ~0.02 sigma
    strong = np.tile((np.arange(H) % 2 * 3.0)[:, None], (1, cube.shape[2]))  # 6 sigma stripes
    cube[0] += weak
    cube[1] += strong
    r = run_channel_qc(cube, [dict(name=f"b{i}") for i in range(3)], {})
    st = dict(zip(r["channels"].name, r["channels"].status))
    assert st["b0"] != "bad" and st["b1"] == "bad", r["channels"][["name", "striping_ratio", "striping_amplitude"]]


def test_ipol_is_polarized_radiance_not_intensity():
    rng = np.random.default_rng(3)
    I = 1 + rng.random((64, 64))
    Q, U = 0.08 * I, 0.06 * I
    r = run_polarization_qc({"660": dict(I=I, Q=Q, U=U, IPOL=np.hypot(Q, U), DOLP=np.hypot(Q, U) / I)}, {})
    assert r["bands"].ipol_rel_diff.iloc[0] < 1e-6 and r["scene"]["status"] == "accepted", r["bands"].T
