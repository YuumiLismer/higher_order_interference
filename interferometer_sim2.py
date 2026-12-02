"""
interferometer_sim2.py
----------------------
Model of the NEW three-path PBS interferometer (Dec 2026 layout) with a 633 nm
reference laser and a slit + photodiode on a translation stage.

Layout (all four cubes are PBSs: transmit H, reflect V):

    790 nm laser --> PBS1 <-- 633 nm laser (enters from below)
                     |  \\
          arm A (up) |   \\--> HWP_BC --> PBS2 --> HWP_C --> M2 (arm C, up)
          slide A    |                    | arm B (up), slide B
                     M1 --> HWP_A --> PBS3 --> HWP_AB --> PBS4 --> HWP_out --> LPF --> PI-MAX 4
                                       | (up port)          ^ arm C from below
                                       slit --> photodiode on a translation stage

    path A: PBS1 reflected (790) / transmitted (633), slide A, M1, HWP_A -> PBS3 from the left
    path B: PBS1 -> HWP_BC -> PBS2 reflected, slide B -> PBS3 from below
    path C: PBS1 -> HWP_BC -> PBS2 transmitted -> HWP_C -> M2 -> PBS4 from below

PBS3 has two outputs: A(H) + B(V) go right toward the camera, A(V) + B(H) go up to
the slit and photodiode. PBS4 sends (A+B)(H) + C(V) to the camera and (A+B)(V) + C(H)
out of its unused top port ("spare").

Things the drawing does not have, as switches (None = not there, as drawn):
    hwp_B_deg            a half-wave plate in arm B (between PBS2 and PBS3)
    pd_polarizer_deg     a polarizer in front of the slit
    cam_analyzer_deg     a polarizer (analyzer) in front of the camera
    spare_polarizer_deg  a polarizer on PBS4's unused port
Without them: arm B reaches PBS3 as pure V and all of it goes to the camera side, so
the photodiode never sees B (no fringes), and at the camera C is orthogonal to A + B
(no A-C or B-C fringes).

Both lasers are tracked separately (Jones calculus per wavelength). The LPF before the
camera passes 790 and blocks 633 (optical density `lpf_od_633`). The photodiode has no
filter in the drawing, so it sees whatever 790 reaches it too.

Units: wavelengths nm, lengths mm, powers mW, intensities mW/mm^2, angles deg (slides,
waveplates, polarizers) or mrad (optic tilts).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from interferometer_sim import (slide_phase, slide_walk, slide_slope, XPSAxis, wrap,  # noqa: F401
                                plt_circle)

PATHS = ("A", "B", "C")
LAUNCH_OPTIC = {"A": "M1", "B": "PBS2", "C": "M2"}
WAVES = ("sig", "ref")                         # 790 nm signal, 633 nm reference
PORTS = ("cam", "pd", "spare")

HWP_NAMES = ("HWP_A", "HWP_BC", "HWP_C", "HWP_AB", "HWP_out")
HWP_WHERE = {"HWP_A": "arm A, M1 → PBS3", "HWP_BC": "PBS1 → PBS2", "HWP_C": "arm C, PBS2 → M2",
             "HWP_AB": "PBS3 → PBS4", "HWP_out": "PBS4 → camera"}


def default_hwp_deg() -> dict:
    """Same job as the old setup's plates: HWP_A / HWP_C rotate A and C by 90 deg so
    PBS3 / PBS4 pass them to the camera, HWP_BC splits B : C equally, HWP_AB mixes A and
    B equally, HWP_out weights (A+B) : C as 2 : 1 for an analyzer at 0 deg."""
    return {"HWP_A": 45.0, "HWP_BC": 22.5, "HWP_C": 45.0, "HWP_AB": 22.5,
            "HWP_out": float(np.degrees(np.arccos(np.sqrt(2 / 3))) / 2)}


# ----------------------------------------------------------------- Jones optics
def waveplate(theta_deg: float, delta: float = np.pi) -> np.ndarray:
    """Retarder with fast axis at theta from H and retardance delta (pi = half-wave)."""
    t = np.deg2rad(theta_deg)
    c, s = np.cos(t), np.sin(t)
    Rm = np.array([[c, -s], [s, c]])
    return Rm @ np.diag([1.0, np.exp(1j * delta)]) @ Rm.T * np.exp(-1j * (delta - np.pi) / 2)


def polarizer(angle_deg):
    if angle_deg is None:
        return np.eye(2)
    a = np.deg2rad(angle_deg)
    v = np.array([np.cos(a), np.sin(a)])
    return np.outer(v, v)


def _pbs(leak: float):
    """(transmitted, reflected) Jones matrices; leak = fraction of the wrong polarization."""
    return np.diag([1.0, np.sqrt(leak)]), np.diag([np.sqrt(leak), 1.0])


# ----------------------------------------------------------------- beams
@dataclass
class Launch:
    """Adjustments on the optic that launches one path (M1, PBS2 or M2)."""
    stage_mm: float = 0.0     # translation along the incoming beam
    tilt_x_mrad: float = 0.0
    tilt_y_mrad: float = 0.0
    blocked: bool = False
    drift_nm: float = 0.0     # extra path length (simulated drift), same for both lasers


def _default_launch() -> dict:
    # A and C tilts unequal so the AB and BC fringes have different periods
    return {"A": Launch(tilt_x_mrad=0.6), "B": Launch(), "C": Launch(tilt_x_mrad=-1.0)}


@dataclass
class Setup2:
    # lasers. There is no input HWP in the drawing, so the laser polarization itself
    # sets how PBS1 splits each one (790 from the left: V -> arm A; 633 from below: H -> arm A)
    lam_sig_nm: float = 790.0
    lam_ref_nm: float = 633.0
    P_sig_mW: float = 1.0
    P_ref_mW: float = 1.0
    pol_sig_deg: float = float(np.degrees(np.arcsin(1 / np.sqrt(3))))   # 1/3 of 790 into arm A
    pol_ref_deg: float = 45.0
    # waveplates / cubes
    hwp_deg: dict = field(default_factory=default_hwp_deg)
    hwp_achromatic: bool = True       # False: zero-order plates designed for hwp_design_nm
    hwp_design_nm: float = 790.0
    pbs_leak: float = 0.0
    # optional parts that are not in the drawing (None = absent)
    hwp_B_deg: float | None = None
    pd_polarizer_deg: float | None = None
    cam_analyzer_deg: float | None = None
    spare_polarizer_deg: float | None = None
    lpf_od_633: float = 5.0           # long-pass filter before the camera
    pd_sees_790: bool = True          # no filter in front of the photodiode in the drawing
    # phase shifters (tilted slides in arms A and B)
    slide_t_mm: float = 1.0
    theta_A_deg: float = 10.0
    theta_B_deg: float = 12.0
    # beam geometry at the camera (the photodiode plane is assumed to see A and B the same way)
    waist_mm: float = 1.0
    base_x_mm: dict = field(default_factory=lambda: {"A": -1.75, "B": -0.07, "C": 1.6})
    lever_mm: dict = field(default_factory=lambda: {"A": 600.0, "B": 450.0, "C": 300.0})
    stage_changes_phase: bool = True
    launch: dict = field(default_factory=_default_launch)
    # photodiode slit on its translation stage
    pd_x_mm: float = 0.0
    slit_um: float = 50.0
    slit_h_mm: float = 3.0
    # camera: PI-MAX 4 1024 x 1024
    npix: int = 1024
    pixel_um: float = 12.8

    # -------------------------------------------------------------- polarization
    def lam(self, w: str) -> float:
        return self.lam_sig_nm if w == "sig" else self.lam_ref_nm

    def _ret(self, lam_nm: float) -> float:
        return np.pi if self.hwp_achromatic else np.pi * self.hwp_design_nm / lam_nm

    def route(self, w: str) -> dict:
        """Jones vectors (sqrt(mW)) of each path at each output port for laser w, plus
        the power in every beam segment (before the optional polarizers)."""
        lam = self.lam(w)
        d = self._ret(lam)
        H = lambda n: waveplate(self.hwp_deg[n], d)
        T, R = _pbs(self.pbs_leak)
        P, pol = (self.P_sig_mW, self.pol_sig_deg) if w == "sig" else (self.P_ref_mW, self.pol_ref_deg)
        r = np.deg2rad(pol)
        E = np.sqrt(P) * np.array([np.cos(r), np.sin(r)], dtype=complex)
        if w == "sig":     # from the left: reflected -> up (arm A), transmitted -> right
            A0, rt = R @ E, T @ E
        else:              # from below: transmitted -> up (arm A), reflected -> right
            A0, rt = T @ E, R @ E
        A1 = H("HWP_A") @ A0
        rt1 = H("HWP_BC") @ rt
        B0, C0 = R @ rt1, T @ rt1                                   # PBS2
        B1 = B0 if self.hwp_B_deg is None else waveplate(self.hwp_B_deg, d) @ B0
        C1 = H("HWP_C") @ C0
        camA, pdA = T @ A1, R @ A1                                  # PBS3, A from the left
        camB, pdB = R @ B1, T @ B1                                  # PBS3, B from below
        mA, mB = H("HWP_AB") @ camA, H("HWP_AB") @ camB
        outA, spA = T @ mA, R @ mA                                  # PBS4, A+B from the left
        outB, spB = T @ mB, R @ mB
        outC, spC = R @ C1, T @ C1                                  # PBS4, C from below
        lpf = 1.0 if w == "sig" else 10 ** (-self.lpf_od_633 / 2)  # amplitude
        Pc, Pp, Ps = polarizer(self.cam_analyzer_deg), polarizer(self.pd_polarizer_deg), \
            polarizer(self.spare_polarizer_deg)
        Wout = H("HWP_out")
        z = np.zeros(2, dtype=complex)
        pd_on = 1.0 if (w == "ref" or self.pd_sees_790) else 0.0
        n2 = lambda v: float(np.sum(np.abs(v) ** 2))
        return dict(
            cam={p: lpf * (Pc @ (Wout @ v)) for p, v in (("A", outA), ("B", outB), ("C", outC))},
            pd={"A": pd_on * (Pp @ pdA), "B": pd_on * (Pp @ pdB), "C": z},
            spare={p: Ps @ v for p, v in (("A", spA), ("B", spB), ("C", spC))},
            seg={"laser": P, "PBS1→A": n2(A0), "PBS1→PBS2": n2(rt), "PBS2→B": n2(B0),
                 "PBS2→C": n2(C0), "PBS3→PD": n2(pdA) + n2(pdB), "PBS3→PBS4": n2(camA) + n2(camB),
                 "PBS4→cam": n2(outA) + n2(outB) + n2(outC), "PBS4→spare": n2(spA) + n2(spB) + n2(spC),
                 "pdA": n2(pdA), "pdB": n2(pdB)},
        )

    def port_powers(self, w: str, port: str) -> dict:
        """Power (mW) each path delivers to a port (after polarizers / LPF)."""
        J = self.route(w)[port]
        return {p: float(np.sum(np.abs(J[p]) ** 2)) for p in PATHS}

    def visibility(self, w: str, port: str) -> dict:
        """Best-case fringe visibility of each pair at a port (perfect overlap):
        2 |<J_p, J_q>| / (|J_p|^2 + |J_q|^2). 0 means no fringes (orthogonal or missing)."""
        J = self.route(w)[port]
        out = {}
        for i, p in enumerate(PATHS):
            for q in PATHS[i + 1:]:
                den = np.sum(np.abs(J[p]) ** 2) + np.sum(np.abs(J[q]) ** 2)
                out[p + q] = float(2 * abs(np.vdot(J[p], J[q])) / den) if den > 1e-15 else 0.0
        return out

    # -------------------------------------------------------------- per-beam geometry
    def beam(self, p: str, w: str = "sig") -> dict:
        L = self.launch[p]
        lam = self.lam(w)
        ang_x, ang_y = 2e-3 * L.tilt_x_mrad, 2e-3 * L.tilt_y_mrad
        x0 = self.base_x_mm[p] + L.stage_mm + ang_x * self.lever_mm[p]
        y0 = ang_y * self.lever_mm[p]
        phase = 2 * np.pi * L.drift_nm / lam
        if p in ("A", "B"):
            th = self.theta_A_deg if p == "A" else self.theta_B_deg
            x0 += slide_walk(th, lam, self.slide_t_mm)
            phase += slide_phase(th, lam, self.slide_t_mm)
        if self.stage_changes_phase:
            phase += 2 * np.pi * L.stage_mm * 1e6 / lam
        k = 2 * np.pi / (lam * 1e-6)
        return dict(x0=x0, y0=y0, kx=k * ang_x, ky=k * ang_y, phase=phase, blocked=L.blocked,
                    angle_x_mrad=1e3 * ang_x)

    def phases(self, w: str = "sig") -> dict:
        return {p: float(np.mod(self.beam(p, w)["phase"], 2 * np.pi)) for p in PATHS}

    def _gauss(self, X, Y, b):
        """Field envelope normalised so |E|^2 integrates to 1 (mW per mW of beam)."""
        return np.sqrt(2 / (np.pi * self.waist_mm ** 2)) * np.exp(
            -((X - b["x0"]) ** 2 + (Y - b["y0"]) ** 2) / self.waist_mm ** 2)

    def field(self, X, Y, w: str, port: str):
        J = self.route(w)[port]
        E = np.zeros((2,) + np.broadcast(X, Y).shape, dtype=complex)
        for p in PATHS:
            b = self.beam(p, w)
            if b["blocked"] or np.sum(np.abs(J[p]) ** 2) < 1e-15:
                continue
            sc = self._gauss(X, Y, b) * np.exp(1j * (b["kx"] * X + b["ky"] * Y + b["phase"]))
            E += J[p].reshape(2, *([1] * sc.ndim)) * sc
        return E

    def intensity(self, X, Y, port: str = "cam", waves=WAVES):
        """Intensity (mW/mm^2) at a port, summed incoherently over the two lasers."""
        return sum(np.sum(np.abs(self.field(X, Y, w, port)) ** 2, axis=0) for w in waves)

    def ideal_peak(self, X, Y) -> float:
        """Camera peak for the ideal case (each path 1/9 of the 790 power, all in phase)."""
        env = sum(np.sqrt(self.P_sig_mW / 9) * self._gauss(X, Y, self.beam(p)) for p in PATHS)
        return float(np.max(env ** 2))

    # -------------------------------------------------------------- photodiode
    def slit_power(self, x_mm, port: str = "pd", slit_um: float | None = None, waves=WAVES) -> np.ndarray:
        """Power (µW) through a vertical slit of width slit_um and height slit_h_mm
        centred at x_mm (y = 0) at the given port."""
        w_mm = 1e-3 * (self.slit_um if slit_um is None else slit_um)
        x_mm = np.atleast_1d(np.asarray(x_mm, dtype=float))
        ox = np.linspace(-0.5, 0.5, 5) * w_mm
        oy = np.linspace(-0.5, 0.5, 61) * self.slit_h_mm
        X = x_mm[:, None, None] + ox[None, :, None]
        Y = np.broadcast_to(oy[None, None, :], X.shape[:2] + (len(oy),))
        X = np.broadcast_to(X, Y.shape)
        I = self.intensity(X, Y, port, waves)
        return 1e3 * I.mean(axis=(1, 2)) * w_mm * self.slit_h_mm

    def pd_reading(self) -> float:
        return float(self.slit_power(self.pd_x_mm)[0])

    # -------------------------------------------------------------- camera
    def px_to_mm(self, v_px):
        return (np.asarray(v_px) - (self.npix - 1) / 2) * self.pixel_um * 1e-3

    def pixel_window(self, n_view: int | None = None) -> np.ndarray:
        n = self.npix if n_view is None else min(int(n_view), self.npix)
        i0 = (self.npix - n) // 2
        return np.arange(i0, i0 + n)

    def fringe_periods(self) -> dict:
        out = {}
        for i, p in enumerate(PATHS):
            for q in PATHS[i + 1:]:
                bp, bq = self.beam(p), self.beam(q)
                dk = np.hypot(bp["kx"] - bq["kx"], bp["ky"] - bq["ky"])
                out[p + q] = np.inf if dk == 0 else 2 * np.pi / dk
        return out

    # -------------------------------------------------------------- report
    def diagnose(self) -> str:
        """Plain-text summary: where each laser goes and which fringes exist."""
        lines = []
        pc = self.port_powers("sig", "cam")
        tot = sum(pc.values())
        lines.append("790 nm at the camera (fraction of laser): " + "  ".join(
            f"{p} {100 * pc[p] / self.P_sig_mW:.2f}%" for p in PATHS) + f"   total {100 * tot / self.P_sig_mW:.1f}%")
        v = self.visibility("sig", "cam")
        lines.append("   fringe visibility at the camera: " + "  ".join(f"{k} {v[k]:.2f}" for k in v))
        pp = self.port_powers("ref", "pd")
        lines.append("633 nm at the photodiode port (fraction of laser): " + "  ".join(
            f"{p} {100 * pp[p] / self.P_ref_mW:.2f}%" for p in "AB"))
        vp = self.visibility("ref", "pd")["AB"]
        lines.append(f"   A-B fringe visibility at the photodiode (633): {vp:.2f}")
        if self.pd_sees_790:
            p7 = self.port_powers("sig", "pd")
            lines.append("790 nm leaking to the photodiode (no filter): " + "  ".join(
                f"{p} {100 * p7[p] / self.P_sig_mW:.2f}%" for p in "AB"))
        warn = []
        if pp["B"] < 1e-6 * self.P_ref_mW:
            warn.append("No arm-B light reaches the photodiode: B leaves PBS2 as pure V and PBS3 reflects all of it "
                        "toward the camera. Fix: a HWP in arm B (hwp_B_deg), or a non-polarizing PBS3.")
        elif vp < 0.05:
            warn.append("A and B reach the photodiode with orthogonal polarizations, so they cannot interfere. "
                        "Fix: a polarizer at ~45° in front of the slit (pd_polarizer_deg).")
        if v["AC"] < 0.05 and v["BC"] < 0.05 and pc["C"] > 0:
            warn.append("C arrives at the camera orthogonal to A + B, so there are no A-C / B-C fringes. "
                        "Fix: an analyzer before the camera (cam_analyzer_deg).")
        out = lines + [""] + ["! " + w for w in warn]
        out.append("(note) The single slit sees arms A and B only, so the lock corrects phi_A - phi_B; "
                   "arm C is not monitored.")
        return "\n".join(out)


def apply_fix(s: Setup2, b_to_pd: float = 0.05) -> Setup2:
    """Copy of s with the minimal additions that make the photodiode and camera work:
    a HWP in arm B sending a fraction b_to_pd of arm B (both lasers) toward the photodiode,
    a polarizer at 45 deg before the slit, an analyzer at 0 deg before the camera, and the
    633 polarization chosen so A and B are equally bright at the photodiode."""
    f = copy.deepcopy(s)
    f.hwp_B_deg = float(np.degrees(np.arcsin(np.sqrt(b_to_pd))) / 2)
    f.pd_polarizer_deg = 45.0
    f.cam_analyzer_deg = 0.0
    # 633 at the PD: A gets cos^2(pol) (via HWP_A at 45 deg all of it goes up at PBS3),
    # B gets sin^2(pol) * (B share at PBS2) * b_to_pd. Balance them.
    f.pol_ref_deg = 90.0
    PB = f.route("ref")["seg"]["pdB"]       # all 633 into the right arm
    f.pol_ref_deg = 0.0
    PA = f.route("ref")["seg"]["pdA"]       # all 633 into arm A
    if PA > 0 and PB > 0:
        f.pol_ref_deg = float(np.degrees(np.arctan(np.sqrt(PA / PB))))
    return f


# ----------------------------------------------------------------- phase lock
def slide_jacobian(s: Setup2, x_mm, port: str = "pd", h_deg: float = 2e-4) -> np.ndarray:
    """d(slit power)/d(theta) (µW per degree) for slides A and B at each slit position."""
    J = np.zeros((len(np.atleast_1d(x_mm)), 2))
    for j, attr in enumerate(("theta_A_deg", "theta_B_deg")):
        up, dn = copy.deepcopy(s), copy.deepcopy(s)
        setattr(up, attr, getattr(s, attr) + h_deg)
        setattr(dn, attr, getattr(s, attr) - h_deg)
        J[:, j] = (up.slit_power(x_mm, port) - dn.slit_power(x_mm, port)) / (2 * h_deg)
    return J


def choose_slits(s: Setup2, n: int = 1, port: str = "pd", half_range_mm: float = 2.5,
                 n_grid: int = 161) -> np.ndarray:
    """Slit positions: bright (>30 % of peak), on steep fringe slopes. n = 2 picks the pair
    with the most independent sensitivities to the two slides (largest |det J|)."""
    x = np.linspace(-half_range_mm, half_range_mm, n_grid)
    I = s.slit_power(x, port)
    J = slide_jacobian(s, x, port) / max(I.max(), 1e-30)
    ok = np.where(I > 0.3 * I.max())[0]
    if n == 1:
        return x[[ok[np.argmax(np.linalg.norm(J[ok], axis=1))]]]
    best, pair = -1.0, (ok[0], ok[-1])
    for a_ in ok:
        for b_ in ok[ok > a_]:
            dd = abs(J[a_, 0] * J[b_, 1] - J[a_, 1] * J[b_, 0])
            if dd > best:
                best, pair = dd, (a_, b_)
    return x[list(pair)]


class LockSim2:
    """Intensity lock with n_pd slits + photodiodes at `port` ("pd" = PBS3's top port as
    drawn, "spare" = PBS4's unused port). Every 1/loop_hz the PC reads the photodiodes and
    turns the slides listed in `actuate` (default: slide B only) by
    gain * pinv(J) @ (setpoint - reading) through the XPS. With the one slit at PBS3 this
    holds phi_A - phi_B.
    Drift: each arm's path length random-walks (walk_nm per sqrt(s)) plus a steady rate,
    plus optional kicks [(t_s, arm, nm), ...]; a path change dL shifts the phase by
    2 pi dL / lambda at both wavelengths."""

    def __init__(self, main: Setup2, n_pd: int = 1, port: str = "pd", x_slits=None, actuate=("B",),
                 dt_s: float = 0.01, loop_hz: float = 10.0, latency_s: float = 0.05,
                 vel_deg_s: float = 2.0, step_deg: float = 0.001, gain: float = 0.5,
                 walk_nm: float = 3.0, rate_nm_s: dict | None = None, pd_noise: float = 0.002,
                 kicks_nm=(), seed: int = 1):
        self.rng = np.random.default_rng(seed)
        self.rate = {"A": 2.0, "B": -1.0, "C": 0.5} if rate_nm_s is None else rate_nm_s
        self.walk, self.pd_noise, self.gain, self.port = walk_nm, pd_noise, gain, port
        self.dt, self.kicks = dt_s, sorted(kicks_nm)
        self.locked, self.free = copy.deepcopy(main), copy.deepcopy(main)
        for s_ in (self.locked, self.free):
            for L in s_.launch.values():
                L.drift_nm, L.blocked = 0.0, False
        self.x = choose_slits(self.locked, n_pd, port) if x_slits is None else np.atleast_1d(x_slits)
        self.J = slide_jacobian(self.locked, self.x, port)
        self.use = np.array([1.0 if "A" in actuate else 0.0, 1.0 if "B" in actuate else 0.0])
        self.Jinv = np.linalg.pinv(self.J * self.use) * self.use[:, None]
        self.I_set = self.locked.slit_power(self.x, port)
        self.axes = [XPSAxis(self.locked.theta_A_deg, latency_s, vel_deg_s, step_deg),
                     XPSAxis(self.locked.theta_B_deg, latency_s, vel_deg_s, step_deg)]
        self.target = self.rel(self.locked)
        self.dL = {p: 0.0 for p in PATHS}
        self.every_loop = max(1, int(round(1 / (loop_hz * dt_s))))
        self.i, self.t, self.events = 0, 0.0, []

    @staticmethod
    def rel(s_):
        """790 nm relative phases [A-C, B-C, A-B]."""
        ph = {p: s_.beam(p, "sig")["phase"] for p in PATHS}
        return np.array([ph["A"] - ph["C"], ph["B"] - ph["C"], ph["A"] - ph["B"]])

    def step(self):
        self.i += 1
        self.t = self.i * self.dt
        for p in PATHS:
            self.dL[p] += self.rate[p] * self.dt + self.walk * np.sqrt(self.dt) * self.rng.standard_normal()
        while self.kicks and self.kicks[0][0] <= self.t:
            _, arm, nm = self.kicks.pop(0)
            self.dL[arm] += nm
            self.events.append((self.t, f"arm {arm} path jumps {nm:+.0f} nm"))
        for ax_ in self.axes:
            ax_.advance(self.t, self.dt)
        for s_ in (self.locked, self.free):
            for p in PATHS:
                s_.launch[p].drift_nm = self.dL[p]
        self.locked.theta_A_deg, self.locked.theta_B_deg = self.axes[0].pos, self.axes[1].pos
        if self.i % self.every_loop == 0:
            I = self.locked.slit_power(self.x, self.port) * (1 + self.pd_noise * self.rng.standard_normal(len(self.x)))
            d = self.gain * self.Jinv @ (self.I_set - I)
            for ax_, dd in zip(self.axes, d):
                ax_.command(self.t, ax_.cmd + dd)

    def snapshot(self) -> dict:
        return dict(t=self.t, err_free=wrap(self.rel(self.free) - self.target),
                    err_lock=wrap(self.rel(self.locked) - self.target),
                    pd=self.locked.slit_power(self.x, self.port) / self.I_set,
                    theta=[a.pos for a in self.axes], dL=dict(self.dL))


def simulate_lock2(main: Setup2, duration_s: float = 300.0, record_every_s: float = 0.1, **kw) -> dict:
    """Run LockSim2 for duration_s; returns arrays t, err_free, err_lock ([A-C, B-C, A-B]
    at 790 nm), pd, theta_A, theta_B, and the sim object."""
    sim = LockSim2(main, **kw)
    n = int(round(duration_s / sim.dt))
    every = max(1, int(round(record_every_s / sim.dt)))
    out = {k: [] for k in ("t", "err_free", "err_lock", "pd", "theta_A", "theta_B")}
    for i in range(1, n + 1):
        sim.step()
        if i % every == 0:
            sn = sim.snapshot()
            for k in ("t", "err_free", "err_lock", "pd"):
                out[k].append(sn[k])
            out["theta_A"].append(sn["theta"][0]); out["theta_B"].append(sn["theta"][1])
    out = {k: np.array(v) for k, v in out.items()}
    out["err_free"] = np.unwrap(out["err_free"], axis=0)
    out["err_lock"] = np.unwrap(out["err_lock"], axis=0)
    out["sim"] = sim
    return out


# ----------------------------------------------------------------- drawing
def draw_setup2(ax, s: Setup2) -> None:
    """Draw the new layout (coordinates follow the hand drawing). Beam opacity shows how
    much of each laser is in each segment, so you can see where 790 and 633 actually go.
    Optional parts that are not in the drawing are drawn dashed when switched on."""
    from matplotlib.patches import Rectangle, FancyArrowPatch

    ax.clear()
    ax.set_xlim(120, 1330)
    ax.set_ylim(960, 70)
    ax.set_aspect("equal")
    ax.axis("off")
    C790, C633, NEW = "#b71c1c", "#ff8f00", "#0d8774"
    seg = {w: s.route(w)["seg"] for w in WAVES}
    blk = {p: s.launch[p].blocked for p in PATHS}

    def frac(w, key):
        return seg[w][key] / max(seg[w]["laser"], 1e-30)

    def beam(xs, ys, key, on=True, off=(0, 0)):
        for w, c, lw, o in (("sig", C790, 3.2, -3), ("ref", C633, 1.6, 3)):
            f = frac(w, key) if on else 0.0
            if f < 1e-4:
                continue
            a = 0.25 + 0.75 * min(1.0, np.sqrt(f / 0.5))
            dx, dy = (o, 0) if xs[0] == xs[-1] else (0, o)
            ax.plot(np.add(xs, dx + off[0]), np.add(ys, dy + off[1]), color=c, lw=lw, alpha=a,
                    solid_capstyle="butt", zorder=1)

    # beams
    beam([290, 460], [640, 640], "laser")
    ax.plot([460 + 3, 460 + 3], [775, 640], color=C633, lw=1.6, zorder=1)
    beam([460, 460], [640, 380], "PBS1→A", not blk["A"])
    beam([460, 672], [380, 380], "PBS1→A", not blk["A"])
    beam([460, 672], [640, 640], "PBS1→PBS2")
    beam([672, 672], [640, 380], "PBS2→B", not blk["B"])
    beam([672, 880], [640, 640], "PBS2→C", not blk["C"])
    beam([880, 880], [640, 380], "PBS2→C", not blk["C"])
    beam([672, 672], [380, 215], "PBS3→PD")
    beam([672, 880], [380, 380], "PBS3→PBS4")
    beam([880, 1090], [380, 380], "PBS4→cam")
    beam([880, 880], [380, 300], "PBS4→spare")

    def cube(cx, cy, label, dx=0, dy=34):
        ax.add_patch(Rectangle((cx - 22, cy - 22), 44, 44, fc="#e9eef5", ec="#7d8899", lw=1.2, zorder=3))
        ax.plot([cx - 22, cx + 22], [cy + 22, cy - 22], color="#7d8899", lw=1.2, zorder=4)
        ax.text(cx + dx, cy + dy + 12, label, ha="center", fontsize=8.5, zorder=5)

    def hwp(cx, cy, name, vertical_beam=False, deg=None, dashed=False, where="above"):
        ls = (0, (2, 1.5)) if dashed else "solid"
        if vertical_beam:
            ax.add_patch(Rectangle((cx - 22, cy - 4), 44, 8, fc="#1d3b73", ec=NEW if dashed else "none",
                                   lw=1.5, ls=ls, zorder=3))
            ax.text(cx + 28, cy, f"{name}\n{deg:.2f}°", ha="left", va="center", fontsize=7.5, color="#1d3b73")
        else:
            ax.add_patch(Rectangle((cx - 4, cy - 26), 8, 52, fc="#1d3b73", ec="none", zorder=3))
            yy = cy - 32 if where == "above" else cy + 36
            ax.text(cx, yy, f"{name}\n{deg:.2f}°", ha="center", va="bottom" if where == "above" else "top",
                    fontsize=7.5, color="#1d3b73", linespacing=1.1)

    def mirror(cx, cy, d=1):
        ax.plot([cx - 22, cx + 22], [cy + 22 * d, cy - 22 * d], color="#222", lw=5, solid_capstyle="round", zorder=4)

    def slide(cx, cy, th, name):
        r = np.deg2rad(th + 35)
        dx, dy = 24 * np.cos(r), 24 * np.sin(r)
        ax.plot([cx - dx, cx + dx], [cy + dy, cy - dy], color="#e8d21c", lw=7, solid_capstyle="butt", zorder=4)
        ax.plot([cx - dx, cx + dx], [cy + dy, cy - dy], color="#a89400", lw=0.8, zorder=5)
        ax.text(cx - 34, cy + 4, f"{name}\n{th:.3f}°", ha="right", va="center", fontsize=8)

    def polar(cx, cy, deg, label, vertical_beam=False):
        if vertical_beam:
            ax.add_patch(Rectangle((cx - 18, cy - 3), 36, 6, fc="#c8e6c9", ec=NEW, lw=1.3, ls=(0, (2, 1.5)), zorder=4))
            ax.text(cx - 26, cy, f"{label} {deg:.0f}°", ha="right", va="center", fontsize=7.5, color=NEW)
        else:
            ax.add_patch(Rectangle((cx - 3, cy - 20), 6, 40, fc="#c8e6c9", ec=NEW, lw=1.3, ls=(0, (2, 1.5)), zorder=4))
            ax.text(cx, cy - 28, f"{label} {deg:.0f}°", ha="center", va="bottom", fontsize=7.5, color=NEW)

    # lasers
    ax.add_patch(Rectangle((170, 600), 120, 80, fc="#222", ec="none", zorder=3))
    ax.add_patch(Rectangle((282, 630), 8, 20, fc=C790, zorder=4))
    ax.text(230, 588, f"{s.lam_sig_nm:.0f} nm laser\npol {s.pol_sig_deg:.1f}°", ha="center", fontsize=8.5)
    ax.add_patch(Rectangle((418, 775), 90, 110, fc="#222", ec="none", zorder=3))
    ax.add_patch(Rectangle((453, 775), 20, 8, fc=C633, zorder=4))
    ax.text(463, 905, f"{s.lam_ref_nm:.0f} nm laser, pol {s.pol_ref_deg:.1f}°", ha="center", fontsize=8.5)

    cube(460, 640, "PBS1", dx=-48, dy=20)
    cube(672, 640, "PBS2")
    cube(672, 380, "PBS3", dx=-50, dy=-12)
    cube(880, 380, "PBS4", dx=46, dy=-12)
    mirror(460, 380); ax.text(430, 360, "M1", ha="right", fontsize=8.5)
    mirror(880, 640); ax.text(910, 668, "M2", fontsize=8.5)
    hd = s.hwp_deg
    hwp(565, 380, "HWP_A", deg=hd["HWP_A"])
    hwp(572, 640, "HWP_BC", deg=hd["HWP_BC"], where="below")
    hwp(785, 640, "HWP_C", deg=hd["HWP_C"], where="below")
    hwp(777, 380, "HWP_AB", deg=hd["HWP_AB"])
    hwp(980, 380, "HWP_out", deg=hd["HWP_out"], where="below")
    slide(460, 515, s.theta_A_deg, "slide A")
    slide(672, 515, s.theta_B_deg, "slide B")
    if s.hwp_B_deg is not None:
        hwp(672, 450, "HWP_B (added)", vertical_beam=True, deg=s.hwp_B_deg, dashed=True)
    if s.cam_analyzer_deg is not None:
        polar(1022, 380, s.cam_analyzer_deg, "analyzer (added)")
    if s.pd_polarizer_deg is not None:
        polar(672, 290, s.pd_polarizer_deg, "polarizer (added)", vertical_beam=True)
    if s.spare_polarizer_deg is not None:
        polar(880, 315, s.spare_polarizer_deg, "pol (added)", vertical_beam=True)

    # LPF + camera
    ax.add_patch(Rectangle((1052, 354), 7, 52, fc="#7ed957", ec="#3a8a1a", zorder=4))
    ax.text(1056, 446, f"LPF\nOD{s.lpf_od_633:.0f} @633", ha="center", va="top", fontsize=7.5)
    ax.add_patch(Rectangle((1090, 335), 95, 95, fc="#222", ec="none", zorder=3))
    ax.add_patch(plt_circle((1092, 380), 14))
    ax.text(1137, 322, "PI-MAX 4", ha="center", fontsize=9)

    # slit + photodiode on a stage
    for x0, x1 in ((640, 666), (678, 704)):
        ax.plot([x0, x1], [248, 248], color="#29b6f6", lw=4, solid_capstyle="butt", zorder=4)
    ax.text(712, 252, f"slit {s.slit_um:.0f} µm", fontsize=7.5, va="center")
    ax.add_patch(Rectangle((630, 150), 84, 62, fc="#222", ec="none", zorder=3))
    ax.text(672, 135, f"photodiode, stage x = {s.pd_x_mm * 1e3:+.0f} µm", ha="center", fontsize=8.5)
    ax.add_patch(FancyArrowPatch((600, 180), (744, 180), arrowstyle="<|-|>", mutation_scale=10,
                                 color=NEW, lw=1.3, zorder=2))
    ax.text(880, 290, "spare port", ha="center", va="bottom", fontsize=7, color="#888")

    for x, y, p in [(425, 455, "A"), (640, 590, "B"), (905, 520, "C")]:
        ax.text(x, y, p, fontsize=16, fontweight="bold", color="#aaa", ha="center", va="center")
    for p, (x, y) in {"A": (460, 470), "B": (672, 470), "C": (880, 520)}.items():
        if blk[p]:
            ax.add_patch(Rectangle((x - 16, y - 5), 32, 10, fc="#222", zorder=5))
    ax.text(1000, 560, "red: 790 nm   orange: 633 nm\nfaint = little power in that segment\n"
            "dashed green = added, not in drawing", fontsize=7.5, color="#444", va="top")


if __name__ == "__main__":
    s = Setup2()
    print("AS DRAWN\n" + s.diagnose())
    f = apply_fix(s)
    print("\nWITH FIX (HWP_B %.2f°, PD polarizer 45°, analyzer 0°, 633 pol %.1f°)\n" % (f.hwp_B_deg, f.pol_ref_deg)
          + f.diagnose())
