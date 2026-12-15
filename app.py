import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# =====================================================
# CABLEGUARD - Underground Cable Fault Detection (PS-05)
# =====================================================

# ---------------- CONSTANTS ----------------
F = 50
W = 2 * np.pi * F
VPH = 11000 / np.sqrt(3)          # phase voltage (RMS)
I_RATED = 150.0                   # rated load current (A)
Z_KM_NOM = 0.32 + 1j * 0.12       # nominal cable impedance (ohm/km) ASSUMED by algorithm
Z_SRC = 0.2 + 1j * 1.0            # source impedance (ohm)
Z0 = 30.0                         # cable surge impedance (ohm)
ALPHA = 5e-5                      # TW attenuation (1/m)
FS_TW = 50e6                      # travelling-wave sampling rate (Hz)
SIGMA = 0.12e-6                   # TW pulse width
T_INC = 2e-6                      # incident pulse time
G_JOINT = 0.15                    # joint reflection coefficient
ANG = np.array([0, -2 * np.pi / 3, 2 * np.pi / 3])
TYPES = ["LG", "LL", "LLG", "3PH", "OPEN"]


# ---------------- CORE SIMULATION ----------------
def phasor(x, tw):
    """Amplitude phasor of sin-wave over an integer number of cycles."""
    return 1j * 2 * np.mean(x * np.exp(-1j * W * tw))


def simulate(p):
    L, d, ft = p["L"], p["d"], p["ftype"]
    rf, snr = p["rf"], p["snr"]
    rng = np.random.default_rng(p.get("seed", 42))
    Lkm, dkm = L / 1000, d / 1000

    # ---------- TRUE system (hidden from algorithm) ----------
    z_t = Z_KM_NOM * (1 + p["z_err"] / 100)
    z_load = VPH / (I_RATED * p["load"]) * (0.9 + 0.4359j)
    Vs = VPH * np.exp(1j * ANG)

    zin = z_t * Lkm + z_load
    Ipre = Vs / (Z_SRC + zin)
    Vpre = Ipre * zin
    Ipost, Vpost = Ipre.copy(), Vpre.copy()

    r_up, r_dn = 1.0, 1.0
    rest = z_t * (Lkm - dkm) + z_load
    if ft in ("LG", "LLG", "3PH"):
        za = z_t * dkm + rf * rest / (rf + rest)
        ph = {"LG": [0], "LLG": [0, 1], "3PH": [0, 1, 2]}[ft]
        for k in ph:
            ia = Vs[k] / (Z_SRC + za)
            Ipost[k], Vpost[k] = ia, ia * za
        VF = Vpost[0] - z_t * dkm * Ipost[0]
        r_up = abs(Ipost[0]) / abs(Ipre[0])
        r_dn = abs(VF / rest) / abs(Ipre[0])
    elif ft == "LL":
        ia = (Vs[0] - Vs[1]) / (2 * Z_SRC + 2 * z_t * dkm + rf)
        Ipost[0], Ipost[1] = ia, -ia
        Vpost[0] = Vs[0] - Z_SRC * ia
        Vpost[1] = Vs[1] + Z_SRC * ia
        r_up = abs(ia) / abs(Ipre[0])
        r_dn = abs(ia * rf / (2 * rest)) / abs(Ipre[0])
    elif ft == "OPEN":
        Ipost[0] = 0.03 * Ipre[0]
        Vpost[0] = Vs[0]
        r_up, r_dn = 0.03, 0.0

    # ---------- Waveforms (50 Hz) ----------
    fs = 10000
    t = np.arange(0, 0.2, 1 / fs)
    pre_mask = t < 0.06

    def wave(Xa, Xb):
        out = np.zeros((3, len(t)))
        for k in range(3):
            a = np.sqrt(2) * np.abs(Xa[k]) * np.sin(W * t + np.angle(Xa[k]))
            b = np.sqrt(2) * np.abs(Xb[k]) * np.sin(W * t + np.angle(Xb[k]))
            out[k] = np.where(pre_mask, a, b)
        return out

    def noisy(x):
        s = np.sqrt(np.mean(x ** 2, axis=1, keepdims=True)) / 10 ** (snr / 20)
        return x + rng.normal(0, 1, x.shape) * s

    V = noisy(wave(Vpre, Vpost))
    I = noisy(wave(Ipre, Ipost))

    # ---------- Measured phasors (noisy) ----------
    pre_w = (t >= 0.02) & (t < 0.06)
    post_w = (t >= 0.10) & (t < 0.20)
    Vm_pre = np.array([phasor(V[k, pre_w], t[pre_w]) for k in range(3)])
    Vm_post = np.array([phasor(V[k, post_w], t[post_w]) for k in range(3)])
    Im_pre = np.array([phasor(I[k, pre_w], t[pre_w]) for k in range(3)])
    Im_post = np.array([phasor(I[k, post_w], t[post_w]) for k in range(3)])

    vr = np.abs(Vm_post) / np.abs(Vm_pre)
    ir = np.abs(Im_post) / np.abs(Im_pre)

    # ---------- Classification ----------
    inv = (ir > 1.3) | (vr < 0.85)
    idx = np.where(inv)[0]
    n = len(idx)
    res_ratio = 0.0
    if n == 0 and ir.min() < 0.2:
        detected = "OPEN"
    elif n == 3:
        detected = "3PH"
    elif n == 2:
        res_ratio = abs(Im_post[idx].sum()) / np.mean(np.abs(Im_post[idx]))
        detected = "LLG" if res_ratio > 0.5 else "LL"
    elif n == 1:
        detected = "LG"
    else:
        detected = "NORMAL"

    out = dict(t=t, V=V, I=I, vr=vr, ir=ir, detected=detected,
               res_ratio=res_ratio, rf_est=np.nan,
               d_imp=np.nan, d_tw=np.nan, d_comb=np.nan,
               u_imp=np.nan, u_tw=np.nan, u_comb=np.nan,
               conf="N/A", diff=np.nan, tt=None, measured=None,
               t_det=None, t_fault=None, Lj=p["Lj"],
               ratio_up=r_up, ratio_dn=r_dn)
    if detected == "NORMAL":
        return out

    # ---------- Impedance method (algorithm uses NOMINAL parameters) ----------
    # LL  : reactance method on loop impedance
    # others: load-compensated Takagi-type method (pre-fault load removed)
    if detected != "OPEN":
        Np_post, Np_pre = int(post_w.sum()), int(pre_w.sum())

        def est(Vp, Ip, Vq, Iq):
            if detected == "LL":
                zm = (Vp[idx[0]] - Vp[idx[1]]) / (Ip[idx[0]] - Ip[idx[1]])
                return np.imag(zm) / np.imag(Z_KM_NOM), np.nan
            k0 = idx[0]
            If = Ip[k0] - Vp[k0] / (Vq[k0] / Iq[k0])
            dk = np.imag(Vp[k0] * np.conj(If)) / np.imag(Z_KM_NOM * Ip[k0] * np.conj(If))
            rf_e = np.real((Vp[k0] - Z_KM_NOM * dk * Ip[k0]) / If)
            return dk, rf_e

        dk, rf_e = est(Vm_post, Im_post, Vm_pre, Im_pre)
        d_imp = float(np.clip(dk * 1000, 0, L)) if np.isfinite(dk) else L / 2
        out["d_imp"], out["rf_est"] = d_imp, rf_e

        # uncertainty: propagate measurement noise (Monte-Carlo) + 5 % model tolerance
        sv = (np.abs(Vm_post) / np.sqrt(2)) / 10 ** (snr / 20)
        si = (np.abs(Im_post) / np.sqrt(2)) / 10 ** (snr / 20)
        samples = []
        for _ in range(40):
            def cn(sig, n):
                return sig * np.sqrt(2 / n) * (rng.normal(size=3) + 1j * rng.normal(size=3))
            dk2, _ = est(Vm_post + cn(sv, Np_post), Im_post + cn(si, Np_post),
                         Vm_pre + cn(sv, Np_pre), Im_pre + cn(si, Np_pre))
            samples.append(np.clip(dk2 * 1000, 0, L) if np.isfinite(dk2) else L / 2)
        out["u_imp"] = float(np.sqrt(np.std(samples) ** 2 + (0.05 * d_imp) ** 2 + (0.005 * L) ** 2))

    # ---------- Travelling wave (two-section cable with joint) ----------
    v1, v2, Lj = p["v1"] * 1e6, p["v2"] * 1e6, p["Lj"]
    dt = 1 / FS_TW
    tt = np.arange(0, 2 * L / min(v1, v2) + 10e-6, dt)

    def tof(x):
        return 2 * x / v1 if x <= Lj else 2 * Lj / v1 + 2 * (x - Lj) / v2

    def pulse(t0):
        return np.exp(-((tt - t0) ** 2) / (2 * SIGMA ** 2))

    g_f = 0.8 if ft == "OPEN" else -Z0 / (Z0 + 2 * rf)
    att = np.exp(-ALPHA * 2 * d)
    clean = pulse(T_INC)
    if d > Lj:
        clean = clean + G_JOINT * pulse(T_INC + tof(Lj))
        amp_f = g_f * att * (1 - G_JOINT ** 2)
    else:
        amp_f = g_f * att
    t_fault = T_INC + tof(d)
    clean = clean + amp_f * pulse(t_fault)
    measured = clean + rng.normal(0, 10 ** (-snr / 20), len(tt))

    half = int(round(4 * SIGMA / dt))
    off = np.arange(-half, half + 1) * dt
    sign = 1.0 if detected == "OPEN" else -1.0
    tmpl = sign * np.exp(-(off ** 2) / (2 * SIGMA ** 2))
    tmpl -= tmpl.mean()
    start = np.searchsorted(tt, T_INC + 0.3e-6)
    corr = np.correlate(measured[start:], tmpl, mode="valid")
    t_det = tt[start + int(np.argmax(corr)) + half]

    # algorithm uses ASSUMED velocities (with mismatch) but knows joint position
    v1a, v2a = v1 * (1 + p["v_err"] / 100), v2 * (1 + p["v_err"] / 100)
    tr = t_det - T_INC
    tj = 2 * Lj / v1a
    d_tw = v1a * tr / 2 if tr <= tj else Lj + v2a * (tr - tj) / 2
    d_tw = float(np.clip(d_tw, 0, L))
    out["d_tw"] = d_tw
    out["u_tw"] = np.sqrt((max(v1a, v2a) * dt / 2) ** 2 + (0.03 * d_tw) ** 2)
    out.update(tt=tt, measured=measured, t_det=t_det, t_fault=t_fault)

    # ---------- Fusion (inverse-variance weighting) ----------
    if np.isnan(out["d_imp"]):
        out["d_comb"], out["u_comb"], out["conf"] = d_tw, out["u_tw"], "Medium (TW only)"
    else:
        w1, w2 = 1 / out["u_imp"] ** 2, 1 / out["u_tw"] ** 2
        out["d_comb"] = (w1 * out["d_imp"] + w2 * d_tw) / (w1 + w2)
        out["u_comb"] = np.sqrt(1 / (w1 + w2))
        out["diff"] = abs(out["d_imp"] - d_tw)
        agree = out["diff"] <= 2 * np.sqrt(out["u_imp"] ** 2 + out["u_tw"] ** 2)
        out["conf"] = "High (methods agree)" if agree else "Low (methods disagree)"
    return out


def err_pct(est, actual, L):
    return abs(est - actual) / L * 100


def batch_runs(cfg, types, seeds=(1, 2, 3)):
    L = cfg["L"]
    locs = sorted({min(max(int(round(L * f / 50) * 50), 50), L - 50)
                   for f in (0.1, 0.3, 0.5, 0.7, 0.9)})
    rows = []
    for ft in types:
        for dl in locs:
            for s in seeds:
                r = simulate({**cfg, "ftype": ft, "d": dl, "seed": s})
                rows.append({
                    "Type": ft, "Detected": r["detected"], "Actual (m)": dl,
                    "Imp err %": err_pct(r["d_imp"], dl, L),
                    "TW err %": err_pct(r["d_tw"], dl, L),
                    "Final err %": err_pct(r["d_comb"], dl, L),
                })
    return pd.DataFrame(rows)


def sweep(cfg, key, values):
    L = cfg["L"]
    locs = sorted({min(max(int(round(L * f / 50) * 50), 50), L - 50)
                   for f in (0.1, 0.3, 0.5, 0.7, 0.9)})
    rows = []
    for v in values:
        e = {"imp": [], "tw": [], "comb": []}
        for dl in locs:
            for s in (1, 2, 3):
                r = simulate({**cfg, key: v, "d": dl, "seed": s})
                e["imp"].append(err_pct(r["d_imp"], dl, L))
                e["tw"].append(err_pct(r["d_tw"], dl, L))
                e["comb"].append(err_pct(r["d_comb"], dl, L))
        rows.append({"x": v, "Impedance": np.nanmean(e["imp"]),
                     "Travelling Wave": np.nanmean(e["tw"]),
                     "Final (fused)": np.nanmean(e["comb"])})
    return pd.DataFrame(rows).set_index("x")




# =====================================================
# NETWORK LAYER: fixed sensing nodes, section detection,
# double-ended TW, fusion, map coordinates
# =====================================================
ROUTE_SHAPE = np.array([[0, 0], [0.35, 0.10], [0.55, 0.02], [0.80, 0.18], [1.0, 0.12]])


def test_locs(L):
    return sorted({min(max(int(round(L * f / 50) * 50), 50), L - 50)
                   for f in (0.1, 0.3, 0.5, 0.7, 0.9)})


def travel(a, b, v1, v2, Lj):
    """One-way wave travel time from a to b (a <= b) over a 2-section cable."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    len1 = np.clip(np.minimum(b, Lj) - np.minimum(a, Lj), 0, None)
    return len1 / v1 + ((b - a) - len1) / v2


def route_geometry(L, lat0, lon0):
    """Cable route polyline: distance-along-route (m), latitude, longitude."""
    seg = np.diff(ROUTE_SHAPE, axis=0)
    cum_u = np.r_[0, np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))]
    scale = L / cum_u[-1]
    pts = ROUTE_SHAPE * scale
    lat = lat0 + pts[:, 1] / 111320.0
    lon = lon0 + pts[:, 0] / (111320.0 * np.cos(np.radians(lat0)))
    return cum_u * scale, lat, lon


def simulate_network(p):
    r = simulate(p)
    L, d, N = p["L"], p["d"], int(p["N"])
    rng = np.random.default_rng(int(p.get("seed", 42)) + 1000)
    xs = np.linspace(0, L, N)
    online = np.ones(N, bool)
    for k in p.get("offline", []):
        if 0 < k < N - 1:
            online[k] = False
    cum, rlat, rlon = route_geometry(L, p["lat0"], p["lon0"])
    node_lat, node_lon = np.interp(xs, cum, rlat), np.interp(xs, cum, rlon)
    base = dict(r=r, detected=r["detected"], xs=xs, online=online, node_lat=node_lat,
                node_lon=node_lon, route_lat=rlat, route_lon=rlon, d_net=np.nan,
                u_net=np.nan, conf="N/A", sec=None, sec_conf="N/A", section_ok=False,
                d_imp=np.nan, d_tw=np.nan, d_de=np.nan, est_table=None, nodes_df=None,
                fault_lat=np.nan, fault_lon=np.nan, t_arr=None, ratio=None, flagged=None)
    if r["detected"] == "NORMAL":
        return base

    v1, v2, Lj = p["v1"] * 1e6, p["v2"] * 1e6, p["Lj"]
    fv = 1 + p["v_err"] / 100
    v1a, v2a = v1 * fv, v2 * fv
    dt = 1 / FS_TW
    snr, sync_s = p["snr"], p["sync_us"] * 1e-6

    # ---- what every node measures ----
    up = xs <= d
    ratio_true = np.where(up, r["ratio_up"], r["ratio_dn"])
    ratio = ratio_true * (1 + rng.normal(0, 0.05 * 10 ** (-snr / 20), N))
    a0 = 0.8 if p["ftype"] == "OPEN" else Z0 / (Z0 + 2 * p["rf"])
    amp = a0 * np.exp(-ALPHA * np.abs(xs - d))
    T = np.where(up, travel(xs, d, v1, v2, Lj), travel(d, xs, v1, v2, Lj))
    sig_pick = SIGMA * 10 ** (-snr / 20) / np.maximum(amp, 1e-3)
    sig_q = dt / np.sqrt(12)
    t_arr = (T + rng.normal(0, 1, N) * sig_pick + rng.normal(0, sig_q, N)
             + rng.normal(0, sync_s, N))
    sig_t = np.sqrt(sig_pick ** 2 + sig_q ** 2 + sync_s ** 2)

    # ---- LEVEL 1: section detection ----
    on_idx = np.where(online)[0]
    sec_cur = None
    flagged = ratio > 1.3
    if r["detected"] != "OPEN":
        fl = [i for i in on_idx if flagged[i]]
        if fl:
            later = [i for i in on_idx if i > max(fl)]
            if later:
                sec_cur = (max(fl), later[0])
    j = int(np.argmin(t_arr[on_idx]))
    cand = []
    if j > 0:
        cand.append(on_idx[j - 1])
    if j < len(on_idx) - 1:
        cand.append(on_idx[j + 1])
    n2 = min(cand, key=lambda i: t_arr[i])
    sec_tw = tuple(sorted((int(on_idx[j]), int(n2))))
    if sec_cur is not None:
        sec = (int(sec_cur[0]), int(sec_cur[1]))
        sec_conf = "High (current + TW agree)" if sec == sec_tw else "Medium (current-based, TW differs)"
    else:
        sec, sec_conf = sec_tw, "Medium (TW arrival only)"
    A, B = sec
    xA, xB = xs[A], xs[B]
    Ls = xB - xA

    # ---- LEVEL 2: double-ended travelling wave ----
    grid = np.linspace(xA, xB, 2001)
    f = travel(xA, grid, v1a, v2a, Lj) - travel(grid, xB, v1a, v2a, Lj)
    d_de = float(np.interp(t_arr[A] - t_arr[B], f, grid))
    vavg = (v1a + v2a) / 2
    sd = np.sqrt(sig_t[A] ** 2 + sig_t[B] ** 2)
    u_de = float(np.sqrt((vavg * sd / 2) ** 2 + (0.03 * abs(d_de - (xA + xB) / 2)) ** 2 + 2.0 ** 2))

    # ---- fusion of 3 estimates, restricted to the detected section ----
    rows = []
    for name, dv, uv in (("Impedance", r["d_imp"], r["u_imp"]),
                         ("Single-end TW", r["d_tw"], r["u_tw"]),
                         ("Double-ended TW", d_de, u_de)):
        if np.isnan(dv):
            rows.append(dict(Method=name, Raw_m=np.nan, Used_m=np.nan, U_m=np.nan,
                             Used=False, Note="not applicable"))
            continue
        ok = (xA - 2 * uv) <= dv <= (xB + 2 * uv)
        rows.append(dict(Method=name, Raw_m=dv, Used_m=float(np.clip(dv, xA, xB)),
                         U_m=min(uv, Ls / 2), Used=bool(ok),
                         Note="ok" if ok else "rejected (outside section)"))
    est = pd.DataFrame(rows)
    use = est[est["Used"]]
    w = 1 / use["U_m"].values ** 2
    d_net = float(np.sum(w * use["Used_m"].values) / w.sum())
    u_net = float(np.sqrt(1 / w.sum()))
    agree = all(abs(a - b) <= 2 * np.sqrt(ua ** 2 + ub ** 2)
                for i, (a, ua) in enumerate(zip(use["Used_m"], use["U_m"]))
                for (b, ub) in list(zip(use["Used_m"], use["U_m"]))[i + 1:])
    score = int(agree) + int(sec_conf.startswith("High"))
    conf = ["Low", "Medium", "High"][score]

    fl_lat, fl_lon = float(np.interp(d_net, cum, rlat)), float(np.interp(d_net, cum, rlon))
    t_rel = np.where(online, (t_arr - t_arr[on_idx].min()) * 1e6, np.nan)
    nodes_df = pd.DataFrame({
        "Node": np.arange(N), "Position (m)": xs.round(0),
        "Latitude": node_lat.round(6), "Longitude": node_lon.round(6),
        "Status": np.where(online, "ONLINE", "OFFLINE"),
        "Current ratio": np.where(online, ratio, np.nan).round(2),
        "Sees fault current": np.where(online, np.where(flagged, "YES", "no"), "-"),
        "TW arrival (µs, rel.)": np.round(t_rel, 3)})
    base.update(sec=sec, sec_conf=sec_conf, section_ok=bool(xA <= d <= xB), d_imp=r["d_imp"],
                d_tw=r["d_tw"], d_de=d_de, u_de=u_de, d_net=d_net, u_net=u_net, conf=conf,
                est_table=est, nodes_df=nodes_df, fault_lat=fl_lat, fault_lon=fl_lon,
                t_arr=t_rel, ratio=ratio, flagged=flagged, agree=agree)
    return base


def net_batch(cfg, types, seeds=(1, 2, 3)):
    L = cfg["L"]
    rows = []
    for ft in types:
        for dl in test_locs(L):
            for s in seeds:
                n = simulate_network({**cfg, "ftype": ft, "d": dl, "seed": s})
                rows.append({"Type": ft, "Detected": n["detected"], "Actual (m)": dl,
                             "Section OK": n["section_ok"],
                             "Imp err %": err_pct(n["d_imp"], dl, L),
                             "TW err %": err_pct(n["d_tw"], dl, L),
                             "DE-TW err %": err_pct(n["d_de"], dl, L),
                             "Network err %": err_pct(n["d_net"], dl, L)})
    return pd.DataFrame(rows)


def net_sweep(cfg, key, values):
    L = cfg["L"]
    rows = []
    for v in values:
        e = {"imp": [], "tw": [], "de": [], "net": [], "sec": []}
        for dl in test_locs(L):
            for s in (1, 2, 3):
                n = simulate_network({**cfg, key: v, "d": dl, "seed": s, "offline": []})
                e["imp"].append(err_pct(n["d_imp"], dl, L))
                e["tw"].append(err_pct(n["d_tw"], dl, L))
                e["de"].append(err_pct(n["d_de"], dl, L))
                e["net"].append(err_pct(n["d_net"], dl, L))
                e["sec"].append(100.0 if n["section_ok"] else 0.0)
        rows.append({"x": v, "Impedance": np.nanmean(e["imp"]),
                     "Single-end TW": np.nanmean(e["tw"]),
                     "Double-ended TW": np.nanmean(e["de"]),
                     "Network (fused)": np.nanmean(e["net"]),
                     "Section accuracy %": np.mean(e["sec"])})
    return pd.DataFrame(rows).set_index("x")


def alert_text(n, stamp):
    A, B = n["sec"]
    return (f"CABLEGUARD ALERT\nTime: {stamp}\nFault type: {n['detected']}\n"
            f"Section: Node {A} - Node {B} ({n['xs'][A]:.0f}-{n['xs'][B]:.0f} m)\n"
            f"Location: {n['d_net']:.0f} +/- {n['u_net']:.0f} m from Node 0\n"
            f"GPS: {n['fault_lat']:.6f}, {n['fault_lon']:.6f}\n"
            f"Confidence: {n['conf']}\n"
            f"Map: https://maps.google.com/?q={n['fault_lat']:.6f},{n['fault_lon']:.6f}")


def send_telegram(token, chat_id, text):
    import urllib.request
    import urllib.parse
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10) as resp:
        return resp.status == 200


# ===== UI =====
st.set_page_config(page_title="CABLEGUARD", page_icon="⚡", layout="wide")
st.title("⚡ CABLEGUARD")
st.subheader("Distributed Underground Cable Fault Detection & Localisation")
st.caption("Fixed sensing nodes | Section detection | Impedance + Single-end TW + Double-ended TW | Map + Alert")

# ---------------- SIDEBAR ----------------
sb = st.sidebar
sb.header("Cable & Fault")
cable_length = sb.slider("Cable Length (m)", 500, 5000, 2000, 100)
fault_distance = sb.slider("Actual Fault Location (m)", 50, cable_length - 50,
                           min(1200, cable_length - 50), 50)
joint_pos = sb.slider("Joint / Section Change at (m)", 100, cable_length - 100,
                      min(800, cable_length - 100), 50)
v1 = sb.slider("Wave velocity, section 1 (m/µs)", 150, 170, 165)
v2 = sb.slider("Wave velocity, section 2 (m/µs)", 150, 170, 155)
fault_type = sb.selectbox("Fault Type", TYPES)
fault_resistance = sb.slider("Fault Resistance (Ω)", 1, 50, 10)
snr = sb.select_slider("Noise Level (SNR dB)", options=[5, 10, 15, 20, 30, 40], value=30)
load_pct = sb.slider("Pre-fault Load (% of rated)", 50, 100, 80, 5)
sb.markdown("**Parameter mismatch (true vs assumed)**")
z_err = sb.slider("Cable impedance error (%)", -10, 10, 5)
v_err = sb.slider("Velocity error (%)", -10, 10, 3)
seed = sb.number_input("Noise seed", 0, 9999, 42)

sb.header("Sensing Network")
n_nodes = sb.slider("Number of nodes", 3, 9, 5)
st.sidebar.caption(f"Node spacing = {cable_length / (n_nodes - 1):.0f} m")
sync_us = sb.slider("GPS time-sync error (µs, 1σ)", 0.0, 2.0, 0.1, 0.05)
offline = sb.multiselect("Nodes OFFLINE (robustness test)", list(range(1, n_nodes - 1)))
with sb.expander("🗺 Route start (fixed lat/long of Node 0)"):
    lat0 = st.number_input("Latitude", value=18.5204, format="%.6f")
    lon0 = st.number_input("Longitude", value=73.8567, format="%.6f")
with sb.expander("📲 Telegram alert (optional)"):
    tg_token = st.text_input("Bot token", type="password")
    tg_chat = st.text_input("Chat ID")

run = sb.button("🚀 RUN SIMULATION", type="primary", use_container_width=True)

cfg = dict(L=cable_length, d=fault_distance, Lj=joint_pos, v1=v1, v2=v2,
           ftype=fault_type, rf=fault_resistance, snr=snr, load=load_pct / 100,
           z_err=z_err, v_err=v_err, seed=int(seed))
cfg_net = {**cfg, "N": n_nodes, "sync_us": sync_us, "offline": offline,
           "lat0": lat0, "lon0": lon0}

if run:
    st.session_state["res"] = simulate(cfg)
    st.session_state["cfg"] = cfg
    nres = simulate_network(cfg_net)
    st.session_state["net"] = nres
    st.session_state["netcfg"] = cfg_net
    st.session_state["stamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if nres["detected"] != "NORMAL":
        A, B = nres["sec"]
        st.session_state.setdefault("events", []).append({
            "Time": st.session_state["stamp"], "Type": nres["detected"],
            "Section": f"Node {A}-{B}", "Distance (m)": round(nres["d_net"], 1),
            "± (m)": round(nres["u_net"], 1), "Confidence": nres["conf"],
            "Lat": round(nres["fault_lat"], 6), "Lon": round(nres["fault_lon"], 6)})

tab1, tabN, tab2, tab3, tab4 = st.tabs(
    ["📡 Single Cable", "🗺 Network & Map", "📊 Error Statistics", "🎚 Sensitivity", "🔧 Hardware & Cost"])

# ---------------- TAB 1 : single cable ----------------
with tab1:
    if "res" not in st.session_state:
        st.info("Set the parameters in the sidebar and click RUN SIMULATION.")
    else:
        r, c = st.session_state["res"], st.session_state["cfg"]
        L, d = c["L"], c["d"]
        if r["detected"] == "NORMAL":
            st.error("No fault detected (fault resistance too high / signal too weak).")
        st.success("Simulation executed")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Detected Fault", r["detected"],
                  "Correct" if r["detected"] == c["ftype"] else "Incorrect")
        m2.metric("Impedance", "N/A" if np.isnan(r["d_imp"]) else f"{r['d_imp']:.1f} m")
        m3.metric("Travelling Wave", "N/A" if np.isnan(r["d_tw"]) else f"{r['d_tw']:.1f} m")
        if not np.isnan(r["d_comb"]):
            m4.metric("FINAL ESTIMATE", f"{r['d_comb']:.1f} ± {r['u_comb']:.1f} m",
                      f"error {err_pct(r['d_comb'], d, L):.2f}% of length")

        st.divider()
        st.header("📋 Fault Report (sending-end unit)")
        stamp = st.session_state.get("stamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        a, b = st.columns(2)
        with a:
            st.write("**Input**")
            st.write(f"Timestamp: {stamp}")
            st.write(f"Cable: {L} m, joint at {c['Lj']} m "
                     f"({'before' if d > c['Lj'] else 'after'} fault)")
            st.write(f"Actual: {c['ftype']} at {d} m, Rf = {c['rf']} Ω, SNR = {c['snr']} dB")
            st.write(f"Mismatch: Z {c['z_err']}%, velocity {c['v_err']}%")
        with b:
            st.write("**Result**")
            st.write(f"Detected type: {r['detected']}")
            if not np.isnan(r["d_comb"]):
                st.write(f"Fault distance: **{r['d_comb']:.1f} ± {r['u_comb']:.1f} m**")
                st.write(f"Confidence: **{r['conf']}**")
                if not np.isnan(r["rf_est"]):
                    st.write(f"Estimated Rf: {r['rf_est']:.1f} Ω")

        t = r["t"]
        st.header("⚡ Voltage Waveforms (sending end)")
        fig, ax = plt.subplots(figsize=(12, 3.5))
        for k, nm in enumerate(["A", "B", "C"]):
            ax.plot(t, r["V"][k], label=f"Phase {nm}", lw=0.8)
        ax.axvline(0.06, color="k", ls="--", label="Fault")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Voltage (V)"); ax.grid(True); ax.legend(ncol=4)
        st.pyplot(fig); plt.close(fig)

        st.header("🔌 Current Waveforms")
        fig, ax = plt.subplots(figsize=(12, 3.5))
        for k, nm in enumerate(["A", "B", "C"]):
            ax.plot(t, r["I"][k], label=f"Phase {nm}", lw=0.8)
        ax.axvline(0.06, color="k", ls="--")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Current (A)"); ax.grid(True); ax.legend(ncol=3)
        st.pyplot(fig); plt.close(fig)

        if r["tt"] is not None:
            st.header("📡 Travelling Wave Reflection")
            fig, ax = plt.subplots(figsize=(12, 3.5))
            ax.plot(r["tt"] * 1e6, r["measured"], lw=0.7, label="Measured")
            ax.axvline(T_INC * 1e6, color="g", ls="--", label="Incident")
            ax.axvline(r["t_fault"] * 1e6, color="orange", ls=":", label="True fault echo")
            ax.axvline(r["t_det"] * 1e6, color="r", ls="--", label="Detected echo")
            ax.set_xlabel("Time (µs)"); ax.set_ylabel("Amplitude"); ax.grid(True); ax.legend(ncol=4)
            st.pyplot(fig); plt.close(fig)

        st.header("Measured Features")
        st.dataframe(pd.DataFrame({"Phase": ["A", "B", "C"],
                                   "Voltage ratio": r["vr"],
                                   "Current ratio": r["ir"]}).round(3))

        report = pd.DataFrame([{
            "Timestamp": stamp, "Actual Type": c["ftype"], "Detected Type": r["detected"],
            "Actual Distance (m)": d, "Impedance (m)": r["d_imp"], "TW (m)": r["d_tw"],
            "Final (m)": r["d_comb"], "Uncertainty (± m)": r["u_comb"],
            "Confidence": r["conf"], "Rf (ohm)": c["rf"], "SNR (dB)": c["snr"],
            "Z error %": c["z_err"], "Velocity error %": c["v_err"]}])
        wf = pd.DataFrame({"t_s": t, "Va": r["V"][0], "Vb": r["V"][1], "Vc": r["V"][2],
                           "Ia": r["I"][0], "Ib": r["I"][1], "Ic": r["I"][2]})
        d1, d2 = st.columns(2)
        d1.download_button("📥 Fault Report (CSV)", report.to_csv(index=False),
                           "CABLEGUARD_Report.csv", "text/csv")
        d2.download_button("📥 Event Waveforms (CSV)", wf.to_csv(index=False),
                           "CABLEGUARD_Waveforms.csv", "text/csv")

# ---------------- TAB N : network & map ----------------
with tabN:
    if "net" not in st.session_state:
        st.info("Set the parameters in the sidebar and click RUN SIMULATION.")
    else:
        net, c = st.session_state["net"], st.session_state["netcfg"]
        stamp = st.session_state["stamp"]
        L, d, N = c["L"], c["d"], c["N"]
        if net["detected"] == "NORMAL":
            st.error("No fault detected by the nodes (fault resistance too high / signal too weak).")
        else:
            A, B = net["sec"]
            xs = net["xs"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Fault type", net["detected"],
                      "Correct" if net["detected"] == c["ftype"] else "Incorrect")
            k2.metric("Section", f"Node {A} – Node {B}", f"{xs[A]:.0f}–{xs[B]:.0f} m")
            k3.metric("FINAL LOCATION", f"{net['d_net']:.0f} ± {net['u_net']:.0f} m",
                      f"error {abs(net['d_net'] - d):.1f} m ({err_pct(net['d_net'], d, L):.2f}% of L)")
            k4.metric("Confidence", net["conf"], net["sec_conf"], delta_color="off")

            # ---- alert ----
            msg = alert_text(net, stamp)
            st.error("🚨 CONTROL ROOM ALERT: cable fault detected")
            st.code(msg, language=None)
            if st.button("📲 Send Telegram alert"):
                if tg_token and tg_chat:
                    try:
                        ok = send_telegram(tg_token, tg_chat, msg)
                        st.success("Alert sent." if ok else "Telegram returned an error.")
                    except Exception as e:
                        st.warning(f"Could not send: {e}")
                else:
                    st.warning("Enter the Telegram bot token and chat ID in the sidebar.")

            # ---- map ----
            st.header("🗺 Fault location on map")
            fault_df = pd.DataFrame({"lat": [net["fault_lat"]], "lon": [net["fault_lon"]],
                                     "name": ["FAULT (estimated)"]})
            cum_r, lat_r, lon_r = route_geometry(L, c["lat0"], c["lon0"])
            true_lat = float(np.interp(d, cum_r, lat_r))
            true_lon = float(np.interp(d, cum_r, lon_r))
            true_df = pd.DataFrame({"lat": [true_lat], "lon": [true_lon], "name": ["Actual (simulation)"]})
            nodes_map = pd.DataFrame({
                "lat": net["node_lat"], "lon": net["node_lon"],
                "name": [f"Node {i}" for i in range(N)],
                "color": [[0, 120, 255] if o else [140, 140, 140] for o in net["online"]]})
            try:
                import pydeck as pdk
                path = [[float(lo), float(la)] for la, lo in zip(net["route_lat"], net["route_lon"])]
                layers = [
                    pdk.Layer("PathLayer", data=[{"path": path}], get_path="path",
                              get_color=[255, 160, 0], width_min_pixels=4),
                    pdk.Layer("ScatterplotLayer", data=nodes_map, get_position="[lon, lat]",
                              get_fill_color="color", get_radius=25, radius_min_pixels=7, pickable=True),
                    pdk.Layer("ScatterplotLayer", data=true_df, get_position="[lon, lat]",
                              get_fill_color=[0, 200, 0], get_radius=20, radius_min_pixels=6, pickable=True),
                    pdk.Layer("ScatterplotLayer", data=fault_df, get_position="[lon, lat]",
                              get_fill_color=[255, 0, 0], get_radius=35, radius_min_pixels=11, pickable=True),
                    pdk.Layer("TextLayer", data=nodes_map, get_position="[lon, lat]", get_text="name",
                              get_size=14, get_color=[0, 0, 0], get_pixel_offset=[0, -18]),
                ]
                zoom = float(np.clip(16 - np.log2(L / 2000), 12, 18))
                view = pdk.ViewState(latitude=float(np.mean(net["route_lat"])),
                                     longitude=float(np.mean(net["route_lon"])), zoom=zoom)
                st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view,
                                         tooltip={"text": "{name}"}))
            except Exception:
                st.map(pd.concat([nodes_map[["lat", "lon"]], fault_df[["lat", "lon"]]]))
            st.caption("Blue = online node | Grey = offline | Red = estimated fault | "
                       "Green = actual fault (simulation only) | Orange = cable route")

            # ---- node table ----
            st.header("📟 Node measurements")
            st.dataframe(net["nodes_df"])

            fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
            colors = ["tab:red" if (o and f) else ("tab:gray" if not o else "tab:blue")
                      for o, f in zip(net["online"], net["flagged"])]
            axs[0].bar(range(N), np.where(net["online"], net["ratio"], 0), color=colors)
            axs[0].axhline(1.3, color="k", ls="--", label="Fault-current threshold")
            axs[0].set_xlabel("Node"); axs[0].set_ylabel("I post / I pre")
            axs[0].set_title("Level 1: which nodes see the fault current"); axs[0].legend()
            axs[0].grid(True, axis="y")
            ok = net["online"]
            axs[1].plot(xs[ok], net["t_arr"][ok], "o-")
            axs[1].axvline(d, color="g", ls=":", label="Actual fault")
            axs[1].axvline(net["d_net"], color="r", ls="--", label="Estimated")
            axs[1].set_xlabel("Node position (m)"); axs[1].set_ylabel("TW arrival (µs, rel.)")
            axs[1].set_title("Fault-generated wave arrival (V-shape)"); axs[1].legend()
            axs[1].grid(True)
            st.pyplot(fig); plt.close(fig)

            # ---- estimates ----
            st.header("🎯 Level 2: exact distance (3 methods fused)")
            st.dataframe(net["est_table"].round(1))
            st.caption("Estimates outside the detected section (± 2σ) are rejected. "
                       "Fusion = inverse-variance weighting.")
            fig, ax = plt.subplots(figsize=(9, 3.6))
            tbl = net["est_table"].dropna(subset=["Used_m"])
            labels = list(tbl["Method"]) + ["FINAL"]
            vals = list(tbl["Used_m"]) + [net["d_net"]]
            errs = list(tbl["U_m"]) + [net["u_net"]]
            ax.barh(labels, vals, xerr=errs, color=["tab:blue", "tab:red", "tab:purple", "tab:green"][:len(labels) - 1] + ["tab:green"])
            ax.axvline(d, color="k", ls=":", label="Actual")
            ax.axvspan(xs[A], xs[B], color="orange", alpha=0.15, label="Detected section")
            ax.set_xlabel("Distance from Node 0 (m)"); ax.legend(); ax.grid(True, axis="x")
            st.pyplot(fig); plt.close(fig)

        # ---- event log ----
        st.header("🧾 Event log")
        ev = st.session_state.get("events", [])
        if ev:
            evdf = pd.DataFrame(ev)
            st.dataframe(evdf)
            st.download_button("📥 Event log (CSV)", evdf.to_csv(index=False),
                               "CABLEGUARD_EventLog.csv", "text/csv")
            if net["detected"] != "NORMAL":
                st.download_button("📥 Node report (CSV)", net["nodes_df"].to_csv(index=False),
                                   "CABLEGUARD_NodeReport.csv", "text/csv")

# ---------------- TAB 2 : error stats ----------------
with tab2:
    st.subheader("Single-cable statistics")
    st.write("5 fault types × 5 locations × 3 noise seeds (sidebar settings).")
    if st.button("Run Batch Test"):
        with st.spinner("Running 75 simulations..."):
            st.session_state["batch"] = batch_runs(cfg, TYPES)
    if "batch" in st.session_state:
        df = st.session_state["batch"]
        acc = (df["Type"] == df["Detected"]).mean() * 100
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Classification accuracy", f"{acc:.1f}%")
        q2.metric("Mean error (final)", f"{df['Final err %'].mean():.2f}% of L")
        q3.metric("Max error (final)", f"{df['Final err %'].max():.2f}% of L")
        q4.metric("Mean error (TW only)", f"{df['TW err %'].mean():.2f}% of L")
        st.dataframe(df.groupby("Type")[["Imp err %", "TW err %", "Final err %"]]
                     .agg(["mean", "max"]).round(2))
        st.bar_chart(df.groupby("Type")[["Imp err %", "TW err %", "Final err %"]].mean())
        with st.expander("All runs"):
            st.dataframe(df.round(2))
        st.download_button("📥 Download table (CSV)", df.to_csv(index=False),
                           "CABLEGUARD_ErrorStats.csv", "text/csv")

    st.divider()
    st.subheader("Network statistics (section detection + fused distance)")
    if st.button("Run Network Batch Test"):
        with st.spinner("Running 75 network simulations..."):
            st.session_state["nbatch"] = net_batch({**cfg_net, "offline": []}, TYPES)
    if "nbatch" in st.session_state:
        nd = st.session_state["nbatch"]
        z1, z2, z3, z4 = st.columns(4)
        z1.metric("Classification accuracy", f"{(nd['Type'] == nd['Detected']).mean() * 100:.1f}%")
        z2.metric("Section accuracy", f"{nd['Section OK'].mean() * 100:.1f}%")
        z3.metric("Mean error (network)", f"{nd['Network err %'].mean():.2f}% of L")
        z4.metric("Max error (network)", f"{nd['Network err %'].max():.2f}% of L")
        st.dataframe(nd.groupby("Type")[["Imp err %", "TW err %", "DE-TW err %", "Network err %"]]
                     .agg(["mean", "max"]).round(2))
        st.bar_chart(nd.groupby("Type")[["Imp err %", "TW err %", "DE-TW err %", "Network err %"]].mean())
        with st.expander("All runs"):
            st.dataframe(nd.round(2))
        st.download_button("📥 Network table (CSV)", nd.to_csv(index=False),
                           "CABLEGUARD_NetworkStats.csv", "text/csv")

# ---------------- TAB 3 : sensitivity ----------------
with tab3:
    st.subheader("Single-cable sensitivity")
    st.write("Each point = average over 5 locations × 3 seeds.")
    if st.button("Run Sensitivity Analysis"):
        with st.spinner("Running sweeps..."):
            st.session_state["sens"] = {
                "Fault resistance (Ω)": sweep(cfg, "rf", [1, 5, 10, 20, 30, 50]),
                "Noise level (SNR dB)": sweep(cfg, "snr", [5, 10, 15, 20, 30, 40]),
                "Cable impedance error (%)": sweep(cfg, "z_err", [-10, -5, 0, 5, 10]),
                "Velocity error (%)": sweep(cfg, "v_err", [-10, -5, 0, 5, 10]),
            }
    if "sens" in st.session_state:
        for title, sdf in st.session_state["sens"].items():
            st.write(f"**Error vs {title}**")
            fig, ax = plt.subplots(figsize=(9, 3.2))
            for col in sdf.columns:
                ax.plot(sdf.index, sdf[col], marker="o", label=col)
            ax.set_xlabel(title); ax.set_ylabel("Mean error (% of length)")
            ax.grid(True); ax.legend()
            st.pyplot(fig); plt.close(fig)

    st.divider()
    st.subheader("Network sensitivity (GPS sync, node count, Rf, SNR)")
    if st.button("Run Network Sensitivity"):
        with st.spinner("Running network sweeps..."):
            base_cfg = {**cfg_net, "offline": []}
            st.session_state["nsens"] = {
                "GPS sync error (µs)": net_sweep(base_cfg, "sync_us", [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]),
                "Number of nodes": net_sweep(base_cfg, "N", [3, 4, 5, 7, 9]),
                "Fault resistance (Ω)": net_sweep(base_cfg, "rf", [1, 10, 30, 50]),
                "Noise level (SNR dB)": net_sweep(base_cfg, "snr", [5, 10, 20, 30, 40]),
            }
    if "nsens" in st.session_state:
        for title, sdf in st.session_state["nsens"].items():
            st.write(f"**Error vs {title}**")
            fig, ax = plt.subplots(figsize=(9, 3.4))
            for col in ["Impedance", "Single-end TW", "Double-ended TW", "Network (fused)"]:
                ax.plot(sdf.index, sdf[col], marker="o", label=col,
                        lw=3 if col == "Network (fused)" else 1.2)
            ax.set_xlabel(title); ax.set_ylabel("Mean error (% of length)")
            ax.grid(True)
            ax2 = ax.twinx()
            ax2.plot(sdf.index, sdf["Section accuracy %"], "k--", label="Section accuracy %")
            ax2.set_ylim(0, 105); ax2.set_ylabel("Section accuracy (%)")
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=8)
            st.pyplot(fig); plt.close(fig)

# ---------------- TAB 4 : hardware ----------------
with tab4:
    st.header("System Architecture")
    st.graphviz_chart("""
    digraph G {
      rankdir=LR; node [shape=box, style=rounded, fontsize=10];
      "Existing CT/PT (rated)" -> "Isolation + conditioning" -> "16-bit ADC (50 Hz V/I)" -> "MCU (ESP32 / STM32)";
      "HFCT / Rogowski (optional)" -> "Fast ADC 50 MSPS" -> "FPGA (wave arrival time)" -> "MCU (ESP32 / STM32)";
      "GPS PPS (time sync)" -> "MCU (ESP32 / STM32)";
      "MCU (ESP32 / STM32)" -> "SD card (event waveforms)";
      "MCU (ESP32 / STM32)" -> "LoRa / GSM / Fibre";
      "LoRa / GSM / Fibre" -> "Control room server";
      "Control room server" -> "Section detection + fusion";
      "Section detection + fusion" -> "Map + Telegram/SMS alert";
    }
    """)
    st.markdown("""
**Node (every 1–2 km, at RMU / substation / manhole):** CT/PT interface only, no direct HV contact.
Each node stores its **fixed lat/long** in firmware; GPS is used only for **time synchronisation**.

**Control room:** Level 1 finds the section (which nodes see the fault current; wave arrival order).
Level 2 gives exact distance inside the section using impedance, single-end TW and double-ended TW
(`x = x_A + (L_s + v·(t_A − t_B)) / 2`), fused with uncertainty. Location is interpolated along the cable
route and shown on the map with an alert.
""")

    bom = pd.DataFrame([
        ["ESP32 board", 600],
        ["Voltage sensors ZMPT101B x3", 450],
        ["Current sensors SCT-013 x3", 900],
        ["ADS1115 16-bit ADC", 350],
        ["GPS module (NEO-6M, time sync)", 500],
        ["LoRa module (SX1278)", 450],
        ["SD card + RTC", 250],
        ["Enclosure, PSU, wiring", 500],
    ], columns=["Item", "Approx. cost (₹)"])
    tw_module = 13000   # HFCT 6000 + fast ADC 3000 + FPGA 4000
    basic = int(bom["Approx. cost (₹)"].sum())
    st.subheader("Cost per node")
    st.dataframe(bom)
    st.caption(f"Optional travelling-wave module: HFCT ₹6,000 + fast ADC ₹3,000 + FPGA ₹4,000 = ₹{tw_module:,}")

    cost_per_km = basic / (cable_length / (n_nodes - 1) / 1000)
    st.subheader("Cost summary (current sidebar settings)")
    h1, h2, h3 = st.columns(3)
    h1.metric("Cost per node", f"₹ {basic:,}")
    h2.metric("Cost per km of cable", f"₹ {cost_per_km:,.0f}",
              f"node spacing {cable_length / (n_nodes - 1):.0f} m", delta_color="off")
    h3.metric("Optional TW upgrade (per node)", f"₹ {tw_module:,}")
    st.metric("Commercial portable fault locator (one set)", "≈ ₹5–25 lakh")
    st.caption("Costs are rough estimates for planning; verify with current vendor quotes. "
               "A portable set must be brought to site and operated by a crew, while the node network "
               "monitors 24×7 and alerts automatically.")

    st.subheader("Limitations")
    st.markdown("""
- Simulation uses a simplified per-phase / loop model, not a full EMTP (PSCAD) model.
- Node timing is modelled statistically (pick jitter, sampling, GPS sync), not waveform-by-waveform.
- Single supply end assumed; branches / multiple joints are not modelled.
- Very high fault resistance (> ~50 Ω) with light load may go undetected.
- Double-ended TW accuracy depends on GPS sync (1 µs ≈ 80–160 m) and velocity knowledge.
- Hardware demo is a scaled-down low-voltage bench model, not tested at 11 kV.
""")
