"""
interferometer_sim.py
---------------------
Optical & active-phase-lock simulator for a three-path PBS interferometer
(paths A, B, C; tilted glass-slide phase shifters in A and B) designed for
higher-order interference (Born-rule / Sorkin parameter kappa) measurements on
a PI-MAX 4 emICCD camera.

Beam geometry
~~~~~~~~~~~~~
The three beams arrive at the camera side by side along x and slightly tilted
toward each other, forming straight (or weakly curved, with diffraction enabled)
interference fringes where they overlap. Each beam is steered by its launch
optic:

    path A  <-  PBS1   (reflected arm)
    path B  <-  PBS3   (reflected arm)
    path C  <-  M2     (right-hand mirror)

For each launch optic you can set:
    * stage translation along the incoming beam (moves the beam sideways at the
      camera by stage_mm and lengthens that optical path by stage_mm),
    * horizontal / vertical tilt delta (steers the beam by 2*delta and shifts
      the spot by 2*delta*L over the lever arm L to the camera).

Polarization (Jones calculus)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Every waveplate has a fast-axis angle from H (table plane) and an optional
retardance (180 deg = ideal achromatic HWP). Every PBS transmits H and reflects
V with energy-conserving, optionally asymmetric leakage (`pbs_leak_t` for V
leaking into T, `pbs_leak_r` for H leaking into R). `equal_intensity_angles()`
gives the HWP angles delivering 1/9 of the laser power from each path (the
maximum possible equal split for ideal PBSs).

    HWP0  input, before PBS1            HWP3  arm C, between PBS3 and M2
    HWP1  between PBS1 and PBS3          HWP4  between PBS2 and PBS4
    HWP2  arm A, between M1 and PBS2     HWP5  between PBS4 and the analyzer PBS

Active 630 nm phase compensation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
A co-propagating 630 nm reference laser passes all three arms (short-pass beam
blocks stop 810 nm while transmitting 630 nm) and lands on pinhole photodiodes
after dichroic DM2. `IntensityLockSim` models:
    * circular-aperture pinhole integration & A-optimal pinhole placement
      (minimum noise-amplification ||J^-1||_F with physical separation constraint),
    * Newport XPS rotation stages (command latency, velocity limit, minimum
      step quantization, optional backlash and travel limits),
    * optional dead-time (Smith-predictor) compensation for high XPS latency,
    * optional glass-dispersion feed-forward to hold the 810 nm (not 630 nm)
      phase constant across long thermal drifts,
    * optional 630 nm laser power drift & 3rd monitor photodiode normalization.

Higher-order interference (Sorkin parameter kappa)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
`simulate_sorkin_measurement()` and `sorkin_error_budget()` simulate the full
8-shutter PI-MAX 4 acquisition (P_ABC, P_AB, P_AC, P_BC, P_A, P_B, P_C, P_0)
under phase drift, active locking, photon shot noise, camera read noise,
detector nonlinearity, laser power drift, and shutter vibration kicks.

Units: wavelengths in nm, lengths in mm, angles in mrad (optics) or deg
(slides, waveplates).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
import numpy as np

PATHS = ("A", "B", "C")
LAUNCH_OPTIC = {"A": "PBS1", "B": "PBS3", "C": "M2"}
SHUTTER_CONFIGS = ("ABC", "AB", "AC", "BC", "A", "B", "C", "")

# ----------------------------------------------------------------- glass & slides
# Schott N-BK7 & Malitson fused-silica Sellmeier constants (wavelength in um).
_SELLMEIER = {
    "NBK7": (
        (1.03961212, 0.231792344, 1.01046945),
        (0.00600069867, 0.0200179144, 103.560653),
    ),
    "fused_silica": (
        (0.6961663, 0.4079426, 0.8974794),
        (0.0684043**2, 0.1162414**2, 9.896161**2),
    ),
}
_CAUCHY = {
    "soda_lime": (1.5130, 0.00470),
    "cauchy": (1.5046, 0.00420),
}
GLASS_MODELS = ("NBK7", "soda_lime", "fused_silica", "cauchy")


def n_glass(lam_nm: float, A: float | None = None, B: float | None = None,
            glass: str = "NBK7") -> float:
    """Refractive index of the phase-shifter slide at `lam_nm`.

    Supports Sellmeier ("NBK7", "fused_silica") and Cauchy ("soda_lime",
    "cauchy") models. If explicit Cauchy coefficients `A` and `B` are passed,
    they override `glass`.
    """
    l_um = lam_nm * 1e-3
    l2 = l_um * l_um
    if A is not None or B is not None:
        a = 1.5046 if A is None else A
        b = 0.00420 if B is None else B
        return float(a + b / l2)
    if glass in _SELLMEIER:
        Bs, Cs = _SELLMEIER[glass]
        n2 = 1.0 + sum(b * l2 / (l2 - c) for b, c in zip(Bs, Cs))
        return float(np.sqrt(n2))
    if glass in _CAUCHY:
        a, b = _CAUCHY[glass]
        return float(a + b / l2)
    raise ValueError(f"Unknown glass model {glass!r}; choose from {GLASS_MODELS}.")


def slide_phase(theta_deg: float, lam_nm: float, t_mm: float,
                glass: str = "NBK7") -> float:
    """Phase (rad) added by a tilted plane-parallel plate of thickness `t_mm`
    relative to air."""
    th = np.deg2rad(theta_deg)
    n = n_glass(lam_nm, glass=glass)
    s = np.sin(th)
    return float(2 * np.pi * (t_mm * 1e6 / lam_nm) * (np.sqrt(n * n - s * s) - np.cos(th)))


def slide_walk(theta_deg: float, lam_nm: float, t_mm: float,
               glass: str = "NBK7") -> float:
    """Sideways beam displacement (mm) from a tilted plane-parallel plate."""
    th = np.deg2rad(theta_deg)
    n = n_glass(lam_nm, glass=glass)
    s = np.sin(th)
    return float(t_mm * s * (1.0 - np.cos(th) / np.sqrt(n * n - s * s)))


def slide_slope(theta_deg: float, lam_nm: float, t_mm: float,
                glass: str = "NBK7") -> float:
    """Exact analytical d(phase)/d(theta) in rad per degree.

    Uses the identity d(OPD)/d(theta_rad) = slide_walk(theta).
    """
    walk_mm = slide_walk(theta_deg, lam_nm, t_mm, glass=glass)
    return float(np.deg2rad(1.0) * (2 * np.pi / (lam_nm * 1e-6)) * walk_mm)


def slide_fresnel_transmission(theta_deg: float, lam_nm: float,
                               glass: str = "NBK7") -> tuple[float, float]:
    """Two-surface uncoated Fresnel amplitude transmission `(t_H, t_V)` for a
    slide tilted in the table plane (H = p-pol, V = s-pol).

    Power transmission through both faces (neglecting internal etalon fringes)
    is `(t_H**2, t_V**2) = ((1 - R_p)**2, (1 - R_s)**2)`.
    """
    th = np.deg2rad(theta_deg)
    n = n_glass(lam_nm, glass=glass)
    cos_i = np.cos(th)
    sin_i = np.sin(th)
    cos_t = np.sqrt(1.0 - (sin_i / n) ** 2)
    rs = (cos_i - n * cos_t) / (cos_i + n * cos_t)
    rp = (n * cos_i - cos_t) / (n * cos_i + cos_t)
    return float(1.0 - rp * rp), float(1.0 - rs * rs)


# ----------------------------------------------------------------- polarization
HWP_NAMES = ("HWP0", "HWP1", "HWP2", "HWP3", "HWP4", "HWP5")
HWP_WHERE = {
    "HWP0": "input",
    "HWP1": "PBS1 → PBS3",
    "HWP2": "arm A (top)",
    "HWP3": "arm C (bottom)",
    "HWP4": "before PBS4",
    "HWP5": "before analyzer",
}


def waveplate_matrix(theta_deg: float, retardance_deg: float = 180.0) -> np.ndarray:
    """Jones matrix of a linear retarder with fast axis at `theta_deg` from H
    and phase retardance `retardance_deg` (180 deg = ideal HWP)."""
    if retardance_deg == 180.0:
        t = np.deg2rad(2 * theta_deg)
        c, s = np.cos(t), np.sin(t)
        return np.array([[c, s], [s, -c]], dtype=float)
    th = np.deg2rad(theta_deg)
    c, s = np.cos(th), np.sin(th)
    e = np.exp(1j * np.deg2rad(retardance_deg))
    return np.array([
        [c * c + e * s * s, (1.0 - e) * c * s],
        [(1.0 - e) * c * s, s * s + e * c * c],
    ], dtype=complex)


def hwp_matrix(theta_deg: float, retardance_deg: float = 180.0) -> np.ndarray:
    """Jones matrix of a half-wave plate with fast axis at `theta_deg` from H."""
    return waveplate_matrix(theta_deg, retardance_deg)


def _pbs_t(leak_t: float, leak_r: float | None = None) -> np.ndarray:
    """Energy-conserving PBS transmitted-port Jones matrix: H passes (sqrt(1-leak_r)),
    V leaks (sqrt(leak_t))."""
    lr = leak_t if leak_r is None else leak_r
    return np.diag([np.sqrt(max(0.0, 1.0 - lr)), np.sqrt(max(0.0, leak_t))])


def _pbs_r(leak_t: float, leak_r: float | None = None) -> np.ndarray:
    """Energy-conserving PBS reflected-port Jones matrix: V reflects (sqrt(1-leak_t)),
    H leaks (sqrt(leak_r))."""
    lr = leak_t if leak_r is None else leak_r
    return np.diag([np.sqrt(max(0.0, lr)), np.sqrt(max(0.0, 1.0 - leak_t))])


def jones_paths(hwp_deg: dict, input_pol_deg: float = 0.0, leak: float = 0.0,
                leak_r: float | None = None,
                hwp_retardance_deg: float = 180.0) -> dict:
    """Jones vector (E_H, E_V) that each path delivers to the camera, for unit
    laser amplitude linearly polarized at `input_pol_deg` from H.

    Parameters
    ----------
    leak : float
        Transmitted-port V-leakage intensity fraction (e.g. 1e-3 for 1000:1).
    leak_r : float | None
        Reflected-port H-leakage intensity fraction (e.g. 0.03 for ~33:1,
        typical of real PBS cubes). Defaults to `leak` for symmetric cubes.
    hwp_retardance_deg : float
        Retardance of the waveplates (180 deg = ideal HWP; deviate to model
        chromaticity at 630 nm).
    """
    W = lambda n: waveplate_matrix(hwp_deg[n], hwp_retardance_deg)
    T = _pbs_t(leak, leak_r)
    R = _pbs_r(leak, leak_r)
    r = np.deg2rad(input_pol_deg)
    E = W("HWP0") @ np.array([np.cos(r), np.sin(r)])
    A, bottom = R @ E, T @ E                      # PBS1: reflected -> A, transmitted -> B/C
    A = T @ (W("HWP2") @ A)                       # arm A enters PBS2 from the left: transmitted
    bottom = W("HWP1") @ bottom
    B, C = R @ bottom, T @ bottom                 # PBS3: reflected -> B, transmitted -> C
    B = R @ B                                     # arm B enters PBS2 from below: reflected
    A, B = (T @ (W("HWP4") @ v) for v in (A, B))  # A+B enter PBS4 from the left: transmitted
    C = R @ (W("HWP3") @ C)                       # arm C enters PBS4 from below: reflected
    W5 = W("HWP5")
    return {p: T @ (W5 @ v) for p, v in (("A", A), ("B", B), ("C", C))}  # analyzer


def equal_intensity_angles(input_pol_deg: float = 0.0) -> dict:
    """HWP angles (deg) giving equal power from A, B, C at the camera with the
    largest possible throughput (1/9 of the laser each), for ideal PBSs.

    HWP0 puts 1/3 into A, HWP1 splits the rest equally into B and C, HWP2 / HWP3
    rotate A and C by 90 deg so PBS2 / PBS4 pass them, HWP4 mixes A and B equally,
    and HWP5 weights (A+B) : C as 2 : 1 at the analyzer."""
    alpha = np.degrees(np.arcsin(1 / np.sqrt(3)))          # 35.26 deg
    return {
        "HWP0": float((alpha + input_pol_deg) / 2),
        "HWP1": 22.5,
        "HWP2": 45.0,
        "HWP3": 45.0,
        "HWP4": 22.5,
        "HWP5": float(np.degrees(np.arccos(np.sqrt(2 / 3))) / 2),
    }


# ----------------------------------------------------------------- beams
@dataclass
class Launch:
    """Adjustments on the optic that launches one path."""
    stage_mm: float = 0.0     # translation of PBS1 / PBS3 / M2
    tilt_x_mrad: float = 0.0  # horizontal tilt of that optic
    tilt_y_mrad: float = 0.0  # vertical tilt of that optic
    blocked: bool = False
    drift_rad: float = 0.0    # extra phase (simulated drift)


def _default_launch() -> dict:
    # A and C tilts are deliberately unequal so the AB, AC, BC fringes have distinct frequencies
    return {"A": Launch(tilt_x_mrad=0.6), "B": Launch(), "C": Launch(tilt_x_mrad=-1.0)}


@dataclass
class Setup:
    lam_nm: float = 810.0
    slide_t_mm: float = 1.0
    slide_glass: str = "NBK7"
    slide_fresnel: bool = False      # include uncoated Fresnel reflection loss at tilted slides
    slide_C_deg: float | None = None # optional fixed compensating slide angle in arm C
    theta_A_deg: float = 10.0
    theta_B_deg: float = 12.0
    waist_mm: float = 1.0
    include_diffraction: bool = False  # Gaussian waist growth, wavefront curvature & Gouy phase
    # where each beam lands with stage = 0 and tilt = 0 (mm on the camera)
    base_x_mm: dict = field(default_factory=lambda: {"A": -1.75, "B": -0.07, "C": 1.6})
    # distance from launching optic to camera (mm) - sets tilt walk & diffraction propagation
    lever_mm: dict = field(default_factory=lambda: {"A": 600.0, "B": 450.0, "C": 300.0})
    amp: dict = field(default_factory=lambda: {"A": 1.0, "B": 1.0, "C": 1.0})   # extra loss factors
    hwp_deg: dict = field(default_factory=equal_intensity_angles)
    hwp_retardance_deg: float = 180.0
    input_pol_deg: float = 0.0       # laser polarization angle from H
    pbs_leak: float = 0.0            # transmitted-port V leakage (e.g. 1e-3 for 1000:1 PBS)
    pbs_leak_r: float | None = None  # reflected-port H leakage (e.g. 0.03); None = same as pbs_leak
    stage_changes_phase: bool = True
    launch: dict = field(default_factory=_default_launch)
    # camera: PI-MAX 4 1024 x 1024 (12.8 um pixel pitch)
    npix: int = 1024
    pixel_um: float = 12.8

    # -------------------------------------------------------------- per-beam
    def k_per_mm(self) -> float:
        return 2 * np.pi / (self.lam_nm * 1e-6)

    def _jones_all(self) -> dict:
        return jones_paths(
            self.hwp_deg,
            self.input_pol_deg,
            self.pbs_leak,
            leak_r=self.pbs_leak_r,
            hwp_retardance_deg=self.hwp_retardance_deg,
        )

    def _slide_angle(self, p: str) -> float | None:
        if p == "A":
            return self.theta_A_deg
        if p == "B":
            return self.theta_B_deg
        if p == "C":
            return self.slide_C_deg
        return None

    def _beam_from_jones(self, p: str, jones_p: np.ndarray) -> dict:
        L = self.launch[p]
        ang_x = 2 * L.tilt_x_mrad * 1e-3          # beam angle (rad)
        ang_y = 2 * L.tilt_y_mrad * 1e-3
        z_mm = self.lever_mm[p]
        x0 = self.base_x_mm[p] + L.stage_mm + ang_x * z_mm
        y0 = ang_y * z_mm
        phase = L.drift_rad
        fresnel_scale = 1.0
        th_slide = self._slide_angle(p)
        if th_slide is not None:
            x0 += slide_walk(th_slide, self.lam_nm, self.slide_t_mm, glass=self.slide_glass)
            phase += slide_phase(th_slide, self.lam_nm, self.slide_t_mm, glass=self.slide_glass)
            if self.slide_fresnel:
                # In arms A and B the beam is V-polarized (s-pol) at the slide.
                _, t_s = slide_fresnel_transmission(th_slide, self.lam_nm, glass=self.slide_glass)
                fresnel_scale = t_s
        if self.stage_changes_phase:
            phase += 2 * np.pi * (L.stage_mm * 1e6) / self.lam_nm
        k = self.k_per_mm()
        jones = (self.amp[p] * fresnel_scale) * jones_p
        return dict(
            x0=x0, y0=y0, z_mm=z_mm, kx=k * ang_x, ky=k * ang_y,
            angle_x_mrad=ang_x * 1e3, angle_y_mrad=ang_y * 1e3,
            phase=phase, jones=jones, amp=float(np.linalg.norm(jones)),
            fresnel_T=fresnel_scale ** 2,
            blocked=L.blocked,
        )

    def beam(self, p: str) -> dict:
        """Centre, wave-vector, phase and amplitude of path `p` at the camera."""
        return self._beam_from_jones(p, self._jones_all()[p])

    def beams(self) -> dict:
        """Compute all three path dictionaries with a single Jones evaluation."""
        J = self._jones_all()
        return {p: self._beam_from_jones(p, J[p]) for p in PATHS}

    def camera_powers(self) -> dict:
        """Fraction of the laser power each path delivers to the camera."""
        B = self.beams()
        return {p: float(B[p]["amp"] ** 2) for p in PATHS}

    def phases(self) -> dict:
        """Phase of each path, mod 2*pi."""
        B = self.beams()
        return {p: float(np.mod(B[p]["phase"], 2 * np.pi)) for p in PATHS}

    # -------------------------------------------------------------- fields
    def _gauss(self, X, Y, b):
        r2 = (X - b["x0"]) ** 2 + (Y - b["y0"]) ** 2
        if not self.include_diffraction:
            return np.exp(-r2 / (self.waist_mm ** 2))
        lam_mm = self.lam_nm * 1e-6
        z_R = np.pi * (self.waist_mm ** 2) / lam_mm
        z = b["z_mm"]
        wz = self.waist_mm * np.sqrt(1.0 + (z / z_R) ** 2)
        inv_R = z / (z * z + z_R * z_R)
        gouy = np.arctan2(z, z_R)
        k = 2.0 * np.pi / lam_mm
        return (self.waist_mm / wz) * np.exp(-r2 / (wz * wz)) * np.exp(1j * (0.5 * k * r2 * inv_R - gouy))

    def beam_envelope_intensity(self, X, Y, b):
        """Single-path intensity envelope |E_p(X, Y)|^2."""
        return (b["amp"] ** 2) * (np.abs(self._gauss(X, Y, b)) ** 2)

    def field(self, X, Y, _beams: dict | None = None):
        """Jones field at the camera, shape (2, *X.shape): (E_H, E_V)."""
        B = self.beams() if _beams is None else _beams
        E = np.zeros((2,) + np.broadcast(X, Y).shape, dtype=complex)
        for p in PATHS:
            b = B[p]
            if b["blocked"]:
                continue
            scalar = self._gauss(X, Y, b) * np.exp(1j * (b["kx"] * X + b["ky"] * Y + b["phase"]))
            E += b["jones"].reshape(2, *([1] * scalar.ndim)) * scalar
        return E

    def intensity(self, X, Y, _beams: dict | None = None):
        E = self.field(X, Y, _beams=_beams)
        return (E.real ** 2 + E.imag ** 2).sum(axis=0)

    def max_intensity(self, X, Y, _beams: dict | None = None) -> float:
        """Brightest value on this grid for the ideal equal split (each path
        delivering 1/9 of the laser power) with all paths in phase. Used to
        normalise plots, so a badly set waveplate shows up as a dimmer image."""
        B = self.beams() if _beams is None else _beams
        env = sum(np.abs(self._gauss(X, Y, B[p])) / 3.0 for p in PATHS)
        return float(np.max(env * env))

    # -------------------------------------------------------------- camera
    def mm_to_px(self, v_mm):
        """Camera position in mm (0 = sensor centre) -> pixel index."""
        return np.asarray(v_mm) / (self.pixel_um * 1e-3) + (self.npix - 1) / 2

    def px_to_mm(self, v_px):
        return (np.asarray(v_px) - (self.npix - 1) / 2) * self.pixel_um * 1e-3

    def pixel_window(self, n_view: int | None = None) -> np.ndarray:
        """Pixel indices of a centred n_view-wide window (whole sensor if None)."""
        n = self.npix if n_view is None else min(int(n_view), self.npix)
        i0 = (self.npix - n) // 2
        return np.arange(i0, i0 + n)

    def camera(self, n_view: int | None = None):
        """Intensity on every pixel of a centred n_view x n_view window.
        Returns (pixel indices, intensity[row, col])."""
        px = self.pixel_window(n_view)
        c = self.px_to_mm(px)
        X, Y = np.meshgrid(c, c)
        return px, self.intensity(X, Y)

    def fringe_periods(self) -> dict:
        """Fringe period (mm) for each open pair, from the angle between beams."""
        out = {}
        B = self.beams()
        open_paths = [p for p in PATHS if not B[p]["blocked"]]
        for i, p in enumerate(open_paths):
            for q in open_paths[i + 1:]:
                bp, bq = B[p], B[q]
                dk = np.hypot(bp["kx"] - bq["kx"], bp["ky"] - bq["ky"])
                out[p + q] = np.inf if dk == 0 else float(2 * np.pi / dk)
        return out

    def fringe_periods_px(self) -> dict:
        """Fringe period in camera pixels for each open pair."""
        return {k: float(v / (self.pixel_um * 1e-3)) for k, v in self.fringe_periods().items()}

    def fringe_frequencies_px(self) -> dict:
        """Horizontal spatial frequency (cycles per pixel) for each open pair."""
        out = {}
        B = self.beams()
        dx_mm = self.pixel_um * 1e-3
        open_paths = [p for p in PATHS if not B[p]["blocked"]]
        for i, p in enumerate(open_paths):
            for q in open_paths[i + 1:]:
                df = abs(B[p]["kx"] - B[q]["kx"]) * dx_mm / (2 * np.pi)
                out[p + q] = float(df)
        return out


def fringe_fft_1d(profile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One-sided normalized FFT magnitude spectrum of a 1D pixel cross-section.
    Returns `(freq_cyc_per_px, amp_norm)` with a Hann window applied to suppress
    edge leakage."""
    y = np.asarray(profile, dtype=float)
    w = np.hanning(len(y))
    spec = np.abs(np.fft.rfft(y * w))
    freqs = np.fft.rfftfreq(len(y), d=1.0)
    peak = spec[0] if spec[0] > 0 else max(spec.max(), 1e-12)
    return freqs, spec / peak


# ----------------------------------------------------------------- drawing
def draw_setup(ax, s: "Setup", lock: bool = False, power_monitor: bool = False) -> None:
    """Draw the optical layout on `ax`, reflecting the current state of `s`
    (slide tilts, blocks, stage and tilt values on PBS1 / PBS3 / M2).
    `lock=True` adds the 630 nm phase-compensation hardware; `power_monitor=True`
    adds a tap beamsplitter and 3rd monitor photodiode (`PD_mon`) for reference
    laser power normalization."""
    from matplotlib.patches import Rectangle, FancyArrowPatch

    ax.clear()
    ax.set_xlim(10, 1215)
    ax.set_ylim(690, 30)          # SVG-style coordinates: y grows downward
    ax.set_aspect("equal")
    ax.axis("off")

    BEAM, OFF = "#d62728", 0.12
    blk = {p: s.launch[p].blocked for p in PATHS}

    def beam(xs, ys, on=True, lw=3.0):
        ax.plot(xs, ys, color=BEAM, lw=lw, alpha=1.0 if on else OFF,
                solid_capstyle="butt", zorder=1)

    # ---- beams
    beam([140, 820], [580, 580])
    beam([370, 370], [580, 451]); beam([370, 370], [451, 113], not blk["A"])
    beam([370, 1020, 1110], [113, 113, 118], not blk["A"], lw=2)
    beam([580, 580], [580, 451]); beam([580, 580], [451, 120], not blk["B"])
    beam([580, 1110], [120, 120], not blk["B"], lw=2)
    beam([820, 820], [580, 451]); beam([820, 820], [451, 127], not blk["C"])
    beam([820, 1020, 1110], [127, 127, 122], not blk["C"], lw=2)

    # ---- optics helpers
    def cube(cx, cy, label, where="below"):
        ax.add_patch(Rectangle((cx - 20, cy - 20), 40, 40, fc="#e9eef5", ec="#7d8899", lw=1.2, zorder=3))
        ax.plot([cx - 20, cx + 20], [cy + 20, cy - 20], color="#7d8899", lw=1.2, zorder=4)
        if where == "below":
            ax.text(cx, cy + 38, label, ha="center", fontsize=9, zorder=5)
        elif where == "above":
            ax.text(cx, cy - 30, label, ha="center", fontsize=9, zorder=5)
        else:  # upper left, clear of the vertical beam
            ax.text(cx - 26, cy - 26, label, ha="right", fontsize=9, zorder=5)

    def hwp(cx, cy, vertical_beam=False, label=None):
        if vertical_beam:
            ax.add_patch(Rectangle((cx - 19, cy - 4), 38, 8, fc="#1d6b73", ec="none", zorder=3))
        else:
            ax.add_patch(Rectangle((cx - 4, cy - 21), 8, 42, fc="#1d6b73", ec="none", zorder=3))
        if label:
            ax.text(cx, cy - 25, label, ha="center", va="bottom", fontsize=7.5, color="#1d6b73",
                    linespacing=1.1, zorder=5)

    def mirror(cx, cy):
        ax.plot([cx - 16, cx + 16], [cy + 16, cy - 16], color="#222", lw=5, solid_capstyle="round", zorder=4)

    def slide(cx, cy, theta_deg, name):
        th = np.deg2rad(theta_deg)
        dx, dy = 26 * np.cos(th), 26 * np.sin(th)
        ax.plot([cx - dx, cx + dx], [cy + dy, cy - dy], color="#e8c21c", lw=7, solid_capstyle="butt", zorder=4)
        ax.plot([cx - dx, cx + dx], [cy + dy, cy - dy], color="#a88400", lw=0.8, zorder=5)
        ax.text(cx - 40, cy + 4, f"{name}\n{theta_deg:.3f}°", ha="right", va="center", fontsize=8.5)

    def block(cx, p):
        if not blk[p]:
            return
        if lock:   # short-pass filter: stops 810, passes 630
            ax.add_patch(Rectangle((cx - 18, 446), 36, 10, fc="#7b4fd6", ec="#4b2a99", alpha=0.75, zorder=4))
            ax.text(cx + 26, 455, "blocked (SP filter)", fontsize=8, color="#4b2a99", va="center")
        else:
            ax.add_patch(Rectangle((cx - 18, 446), 36, 10, fc="#222", ec="none", zorder=4))
            ax.text(cx + 26, 455, "blocked", fontsize=8, color="#222", va="center")

    def adjust_label(cx, cy, p, dx=0, dy=0, ha="center"):
        L = s.launch[p]
        txt = (f"stage {L.stage_mm*1e3:+.1f} µm\n"
               f"tilt x {L.tilt_x_mrad:+.2f}, y {L.tilt_y_mrad:+.2f} mrad")
        ax.text(cx + dx, cy + dy, txt, ha=ha, va="top", fontsize=7.0, color="#0d8774",
                bbox=dict(fc="white", ec="#0d8774", lw=0.8, boxstyle="round,pad=0.28"), zorder=6)

    def stage_arrow(cx, cy):
        ax.add_patch(FancyArrowPatch((cx - 26, cy), (cx + 26, cy), arrowstyle="<|-|>",
                                     mutation_scale=9, color="#0d8774", lw=1.4, zorder=6))

    # ---- source
    ax.add_patch(Rectangle((30, 562), 110, 36, fc="#222", ec="none", zorder=3))
    ax.add_patch(Rectangle((132, 570), 8, 20, fc=BEAM, ec="none", zorder=4))
    ax.text(30, 552, f"Laser {s.lam_nm:.0f} nm", fontsize=9)
    hl = {n: f"{n}\n{s.hwp_deg[n]:.2f}°" for n in HWP_NAMES}
    hwp(250, 580, label=hl["HWP0"])

    # ---- optics
    cube(370, 580, "PBS1", "left"); stage_arrow(370, 612); adjust_label(370, 626, "A", dx=-42, ha="center")
    cube(580, 580, "PBS3", "left"); stage_arrow(580, 612); adjust_label(580, 626, "B", dx=0, ha="center")
    mirror(820, 580); ax.text(850, 590, "M2", fontsize=9)
    stage_arrow(820, 612); adjust_label(820, 626, "C", dx=45, ha="center")
    hwp(468, 580, label=hl["HWP1"]); hwp(700, 580, label=hl["HWP3"])

    slide(370, 340, s.theta_A_deg, "slide A")
    slide(580, 340, s.theta_B_deg, "slide B")
    if s.slide_C_deg is not None:
        slide(820, 340, s.slide_C_deg, "slide C")
    block(370, "A"); block(580, "B"); block(820, "C")

    mirror(370, 113); ax.text(345, 98, "M1", fontsize=9, ha="right")
    hwp(470, 113, label=hl["HWP2"])
    cube(580, 120, "PBS2", "above")
    hwp(700, 120, label=hl["HWP4"])
    cube(820, 120, "PBS4", "above")
    hwp(900, 120, label=hl["HWP5"])
    cube(1040, 120, "analyzer PBS", "below")
    ax.add_patch(Rectangle((1110, 92), 66, 56, fc="#222", ec="none", zorder=3))
    ax.add_patch(plt_circle((1112, 120), 14))
    ax.text(1143, 80, "PI-MAX 4", ha="center", fontsize=9)

    # ---- path labels
    for x, p in [(330, "A"), (540, "B"), (780, "C")]:
        ax.text(x, 250, p, fontsize=18, fontweight="bold", color="#999", ha="center")
    ax.text(870, 215, "A, B, C side by side,\nslightly converging", fontsize=8, color="#555")

    if not lock:
        return
    # ---- phase-compensation hardware
    REF, CTL, NEW = "#ff8c00", "#0d8774", "#0d8774"

    def ref(xs, ys, lw=1.3):
        ax.plot(xs, ys, color=REF, lw=lw, zorder=2, solid_capstyle="butt")

    # reference laser and DM1 (dichroic: passes 810, reflects 630 into the beam line)
    ax.add_patch(Rectangle((183, 640), 24, 44, fc="#222", ec="none", zorder=3))
    ax.add_patch(Rectangle((188, 634), 14, 6, fc=REF, ec="none", zorder=4))
    ax.text(175, 668, "Ref laser\n630 nm", ha="right", va="center", fontsize=8, color=REF)
    ref([195, 195], [634, 580])
    ax.plot([181, 209], [594, 566], color=NEW, lw=4, solid_capstyle="round", zorder=4)
    ax.text(195, 548, "DM1", ha="center", fontsize=8, color=NEW)
    # optional 3rd monitor photodiode tapping off 630 nm reference power
    if power_monitor:
        ax.plot([187, 203], [619, 603], color=NEW, lw=2.5, solid_capstyle="round", zorder=4)
        ref([195, 224], [611, 611], lw=1.2)
        ax.add_patch(Rectangle((224, 605), 10, 12, fc="#222", ec="none", zorder=4))
        ax.text(238, 611, "PD_mon", va="center", fontsize=7.5, color=NEW)
    # reference beam follows every path (filter blocks pass 630)
    ref([195, 820], [580, 580])
    ref([370, 370], [580, 113]); ref([580, 580], [580, 120]); ref([820, 820], [580, 127])
    ref([370, 1020, 1080], [113, 113, 118]); ref([580, 1080], [120, 120]); ref([820, 1020, 1080], [127, 127, 122])
    # DM2 after the analyzer: 810 on to the PI-MAX, 630 down to two pinholes + photodiodes
    ax.plot([1068, 1092], [108, 132], color=NEW, lw=4, solid_capstyle="round", zorder=4)
    ax.text(1080, 92, "DM2", ha="center", fontsize=8, color=NEW)
    ref([1080, 1080], [120, 200], lw=1.6)
    for x0, x1 in ((1054, 1069), (1075, 1085), (1091, 1106)):        # pinhole plate, two holes
        ax.plot([x0, x1], [200, 200], color="#222", lw=3, solid_capstyle="butt", zorder=4)
    ref([1072, 1072], [200, 214]); ref([1088, 1088], [200, 214])
    for xc in (1072, 1088):                                          # photodiodes
        ax.add_patch(Rectangle((xc - 6, 214), 12, 10, fc="#222", ec="none", zorder=4))
    ax.text(1112, 200, "pinholes", va="center", fontsize=7.5, color=NEW)
    ax.text(1080, 240, "PD1  PD2", ha="center", va="top", fontsize=8, color=NEW)
    # PC + Newport XPS driving the slide rotation stages
    ax.add_patch(Rectangle((875, 382), 185, 50, fc="#d9f2ec", ec=NEW, lw=1.4, zorder=5))
    ax.text(967, 398, "PC + Newport XPS", ha="center", fontsize=9, fontweight="bold", color=NEW, zorder=6)
    sub_txt = "hold PD1, PD2 / PD_mon" if power_monitor else "hold PD1, PD2 constant"
    ax.text(967, 418, sub_txt, ha="center", fontsize=7, color=NEW, zorder=6)
    dash = dict(color=CTL, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.plot([1080, 1080, 1060], [256, 408, 408], **dash)
    ax.plot([875, 440], [408, 408], **dash)
    for cx, th, axis in ((370, s.theta_A_deg, 1), (580, s.theta_B_deg, 2)):
        r = np.deg2rad(th)
        tip = (cx + 30 * np.cos(r), 340 - 30 * np.sin(r) + 4)       # just right of the slide's end
        ax.plot([cx + 70, cx + 70], [408, 372], **dash)
        ax.add_patch(FancyArrowPatch((cx + 70, 372), tip, arrowstyle="-|>", mutation_scale=12,
                                     color=CTL, lw=1.2, ls=(0, (4, 3)), zorder=6))
        ax.text(cx + 76, 394, f"XPS axis {axis}", fontsize=7, color=CTL, va="center")
    ax.text(
        30, 380,
        "red: 810 nm\norange: 630 nm reference\ndashed: feedback via XPS\n\nHWPs achromatic\n"
        "beam blocks: short-pass\nfilters (stop 810, pass 630)",
        fontsize=8, color="#444", va="top",
    )


# ----------------------------------------------------------------- phase compensation
def wrap(phi):
    """Wrap to (-pi, pi]."""
    return (np.asarray(phi) + np.pi) % (2 * np.pi) - np.pi


# 9-point circular disk quadrature (centre + 8 evenly spaced points at r = R/sqrt(2))
# Exact for all polynomials up to degree 3 on a circular aperture of radius R.
_DISK_ANGLES = np.linspace(0.0, 2 * np.pi, 8, endpoint=False)
_DISK_DX = np.concatenate(([0.0], np.cos(_DISK_ANGLES) / np.sqrt(2.0)))
_DISK_DY = np.concatenate(([0.0], np.sin(_DISK_ANGLES) / np.sqrt(2.0)))
_DISK_W = np.concatenate(([1.0 / 3.0], np.full(8, 2.0 / 24.0)))   # sums to 1.0


def pinhole_intensity(s: "Setup", x_mm, d_um: float = 50.0,
                      _beams: dict | None = None) -> np.ndarray:
    """Mean intensity through circular pinholes of diameter `d_um` centred at
    `x_mm` (y = 0). Uses a 9-point disk quadrature (or direct evaluation when
    `d_um <= 0`)."""
    x_arr = np.atleast_1d(np.asarray(x_mm, dtype=float))
    if d_um <= 0.0:
        return s.intensity(x_arr, np.zeros_like(x_arr), _beams=_beams)
    radius_mm = 0.5 * d_um * 1e-3
    X = x_arr[:, None] + radius_mm * _DISK_DX[None, :]
    Y = np.broadcast_to(radius_mm * _DISK_DY[None, :], X.shape)
    vals = s.intensity(X, Y, _beams=_beams)
    return vals @ _DISK_W


def slide_jacobian(s: "Setup", x_mm, d_um: float = 50.0, h_deg: float = 2e-4) -> np.ndarray:
    """dI/dtheta (per degree) at each pinhole for slides A and B. In the lab
    this is measured at start-up by stepping each slide a little and recording
    the photodiodes."""
    x_arr = np.atleast_1d(np.asarray(x_mm, dtype=float))
    J = np.zeros((len(x_arr), 2), dtype=float)
    jones_cached = s._jones_all()
    for j, attr in enumerate(("theta_A_deg", "theta_B_deg")):
        orig = getattr(s, attr)
        try:
            setattr(s, attr, orig + h_deg)
            b_up = {p: s._beam_from_jones(p, jones_cached[p]) for p in PATHS}
            I_up = pinhole_intensity(s, x_arr, d_um, _beams=b_up)
            setattr(s, attr, orig - h_deg)
            b_dn = {p: s._beam_from_jones(p, jones_cached[p]) for p in PATHS}
            I_dn = pinhole_intensity(s, x_arr, d_um, _beams=b_dn)
            J[:, j] = (I_up - I_dn) / (2.0 * h_deg)
        finally:
            setattr(s, attr, orig)
    return J


def choose_pinholes(s: "Setup", n: int = 2, half_range_mm: float = 2.5, n_grid: int = 201,
                    d_um: float = 50.0, min_sep_mm: float | None = None,
                    metric: str = "noise") -> np.ndarray:
    """Choose optimal pinhole positions (mm, along x at y = 0) for photodiodes.

    Candidates are bright points (at least 30% of peak intensity) on steep
    fringe slopes.
    - `n = 1`: most sensitive point (largest ||J_i||_2).
    - `n = 2`: pair separated by at least `min_sep_mm` (default max(0.1 mm, 2*d))
      that optimizes:
        * `metric="noise"` (default, A-optimal): minimizes ||J^-1||_F, which
          directly minimizes noise-induced phase RMS while enforcing both high
          slope and low Jacobian condition number.
        * `metric="det"` (D-optimal): maximizes |det(J)|.
    """
    x = np.linspace(-half_range_mm, half_range_mm, n_grid)
    I = pinhole_intensity(s, x, d_um)
    Imax = max(float(I.max()), 1e-12)
    J = slide_jacobian(s, x, d_um) / Imax
    ok = np.where(I > 0.30 * Imax)[0]
    if len(ok) < n:
        ok = np.argsort(I)[-max(n, 10):]
    if n == 1:
        return x[[ok[int(np.argmax(np.linalg.norm(J[ok], axis=1)))]]]

    sep_min = max(0.10, 2.0 * d_um * 1e-3) if min_sep_mm is None else float(min_sep_mm)
    x_ok = x[ok]
    J_ok = J[ok]
    # Vectorized pairwise evaluation over upper triangle
    iu, ju = np.triu_indices(len(ok), k=1)
    valid = np.abs(x_ok[ju] - x_ok[iu]) >= sep_min
    if not np.any(valid):
        valid = np.ones_like(iu, dtype=bool)
    iu, ju = iu[valid], ju[valid]
    det = np.abs(J_ok[iu, 0] * J_ok[ju, 1] - J_ok[iu, 1] * J_ok[ju, 0])
    if metric == "det":
        best_idx = int(np.argmax(det))
    elif metric == "noise":
        # For a 2x2 matrix J, ||J^-1||_F = ||J||_F / |det(J)|.
        # Minimizing ||J^-1||_F maximizes |det(J)| / ||J||_F.
        frob = np.sqrt(
            J_ok[iu, 0] ** 2 + J_ok[iu, 1] ** 2 + J_ok[ju, 0] ** 2 + J_ok[ju, 1] ** 2
        )
        score = det / np.maximum(frob, 1e-12)
        best_idx = int(np.argmax(score))
    else:
        raise ValueError(f"Unknown metric {metric!r}; choose 'noise' or 'det'.")
    pair = (ok[iu[best_idx]], ok[ju[best_idx]])
    return np.sort(x[list(pair)])


class XPSAxis:
    """A slide rotation stage on the Newport XPS: a command takes effect after
    `latency_s` (PC -> XPS -> trajectory start), the stage moves at up to
    `vel_deg_s`, every target is rounded to `step_deg` (minimum incremental
    motion), and optional mechanical `backlash_deg` and `limits_deg` are
    applied."""

    def __init__(self, pos_deg: float, latency_s: float = 0.05, vel_deg_s: float = 2.0,
                 step_deg: float = 0.001, backlash_deg: float = 0.0,
                 limits_deg: tuple[float, float] = (0.5, 45.0)):
        self.pos = self.target = self.cmd = float(pos_deg)
        self.motor_pos = float(pos_deg)
        self.latency = float(latency_s)
        self.vel = float(vel_deg_s)
        self.step = float(step_deg)
        self.backlash = float(backlash_deg)
        self.limits = limits_deg
        self.queue: list[tuple[float, float]] = []

    def command(self, t: float, target_deg: float):
        clamped = float(np.clip(target_deg, self.limits[0], self.limits[1]))
        self.cmd = clamped
        quantized = round(clamped / self.step) * self.step if self.step > 0 else clamped
        self.queue.append((t + self.latency, quantized))

    def advance(self, t: float, dt: float):
        while self.queue and self.queue[0][0] <= t + 1e-12:
            self.target = self.queue.pop(0)[1]
        d = self.target - self.motor_pos
        step_move = float(np.clip(d, -self.vel * dt, self.vel * dt))
        self.motor_pos += step_move
        if self.backlash <= 0.0:
            self.pos = self.motor_pos
        else:
            # Play/backlash model: actual slide lags motor reversal by backlash_deg
            half = 0.5 * self.backlash
            if self.motor_pos - self.pos > half:
                self.pos = self.motor_pos - half
            elif self.pos - self.motor_pos > half:
                self.pos = self.motor_pos + half


class IntensityLockSim:
    """Step-by-step simulation of the 630 nm pinhole-photodiode intensity lock.

    Upgrades over naive integral locking
    ------------------------------------
    * `dead_time_aware=True`: Smith-predictor correction accounting for already
      commanded (in-flight) XPS motion `cmd - pos`, preventing integral windup
      and oscillation when `latency_s >= 1 / loop_hz`.
    * `compensate_dispersion=True`: Uses the known XPS slide angles and glass
      dispersion `n(lam_ref)` vs `n(lam_main)` to shift the 630 nm photodiode
      setpoint dynamically so the **810 nm** phase stays locked to zero instead
      of accumulating ~1% dispersion drift.
    * `ref_power_drift_per_s` / `ref_power_noise` + `use_power_monitor=True`:
      Models 630 nm reference laser power fluctuations and normalization by a
      3rd monitor photodiode tapping off the reference laser.
    * `adaptive_jacobian=True`: Re-linearizes the Jacobian if the slide angle
      moves far from its initial calibration point.
    * Continuous unwrapped phase-error tracking + automatic fringe-slip counter.
    """

    def __init__(
        self,
        main: "Setup",
        n_pd: int = 2,
        ref_nm: float = 630.0,
        pinhole_um: float = 50.0,
        dt_s: float = 0.01,
        loop_hz: float = 10.0,
        latency_s: float = 0.05,
        vel_deg_s: float = 2.0,
        step_deg: float = 0.001,
        backlash_deg: float = 0.0,
        gain: float = 0.5,
        walk_nm: float = 3.0,
        rate_nm_s: dict | None = None,
        pd_noise: float = 0.002,
        ref_power_drift_per_s: float = 0.0,
        ref_power_noise: float = 0.0,
        use_power_monitor: bool = False,
        dead_time_aware: bool = False,
        compensate_dispersion: bool = False,
        adaptive_jacobian: bool = False,
        min_pinhole_sep_mm: float | None = None,
        pinhole_metric: str = "noise",
        ref_hwp_retardance_deg: float | None = None,
        kicks_nm=(),
        seed: int = 1,
    ):
        self.rng = np.random.default_rng(seed)
        self.rate = {"A": 2.0, "B": -1.0, "C": 0.5} if rate_nm_s is None else dict(rate_nm_s)
        self.walk = float(walk_nm)
        self.pd_noise = float(pd_noise)
        self.ref_power_drift_per_s = float(ref_power_drift_per_s)
        self.ref_power_noise = float(ref_power_noise)
        self.use_power_monitor = bool(use_power_monitor)
        self.dead_time_aware = bool(dead_time_aware)
        self.compensate_dispersion = bool(compensate_dispersion)
        self.adaptive_jacobian = bool(adaptive_jacobian)
        self.gain = float(gain)
        self.pinhole_um = float(pinhole_um)
        self.dt = float(dt_s)
        self.kicks = sorted(kicks_nm)

        self.locked = copy.deepcopy(main)
        self.free = copy.deepcopy(main)
        for s_ in (self.locked, self.free):
            for L in s_.launch.values():
                L.drift_rad, L.blocked = 0.0, False
        self.ref = copy.deepcopy(self.locked)
        self.ref.lam_nm = float(ref_nm)
        if ref_hwp_retardance_deg is not None:
            self.ref.hwp_retardance_deg = float(ref_hwp_retardance_deg)

        # Cache Jones vectors once (waveplates and PBSs don't change during a lock run)
        self._jones_main = self.locked._jones_all()
        self._jones_ref = self.ref._jones_all()

        self.x_ph = choose_pinholes(
            self.ref, n=n_pd, d_um=pinhole_um,
            min_sep_mm=min_pinhole_sep_mm, metric=pinhole_metric,
        )
        self.J = slide_jacobian(self.ref, self.x_ph, pinhole_um)
        self.Jinv = np.linalg.pinv(self.J)
        sv = np.linalg.svd(self.J, compute_uv=False)
        self.cond_J = float(sv[0] / sv[-1]) if (len(sv) >= 2 and sv[-1] > 0) else np.inf

        self.I_set = pinhole_intensity(self.ref, self.x_ph, pinhole_um, _beams=self._ref_beams())
        self.I_meas = self.I_set.copy()
        self.I_target = self.I_set.copy()
        self.ref_power = 1.0

        self.axes = [
            XPSAxis(self.locked.theta_A_deg, latency_s, vel_deg_s, step_deg, backlash_deg),
            XPSAxis(self.locked.theta_B_deg, latency_s, vel_deg_s, step_deg, backlash_deg),
        ]
        self.theta0 = np.array([self.locked.theta_A_deg, self.locked.theta_B_deg], dtype=float)
        self.slope_ref0 = np.array([
            slide_slope(self.theta0[0], self.ref.lam_nm, self.ref.slide_t_mm, self.ref.slide_glass),
            slide_slope(self.theta0[1], self.ref.lam_nm, self.ref.slide_t_mm, self.ref.slide_glass),
        ], dtype=float)
        self._slide_opd_main0 = np.array([
            slide_phase(self.theta0[0], self.locked.lam_nm, self.locked.slide_t_mm, self.locked.slide_glass),
            slide_phase(self.theta0[1], self.locked.lam_nm, self.locked.slide_t_mm, self.locked.slide_glass),
        ]) * (self.locked.lam_nm / (2 * np.pi))
        self._slide_opd_ref0 = np.array([
            slide_phase(self.theta0[0], self.ref.lam_nm, self.ref.slide_t_mm, self.ref.slide_glass),
            slide_phase(self.theta0[1], self.ref.lam_nm, self.ref.slide_t_mm, self.ref.slide_glass),
        ]) * (self.ref.lam_nm / (2 * np.pi))

        self.target = self._rel_phase(self.locked, self._jones_main)
        self.dL = {p: 0.0 for p in PATHS}
        self._dLA = self._dLB = self._dLC = 0.0
        self._rA = self.rate["A"] * self.dt
        self._rB = self.rate["B"] * self.dt
        self._rC = self.rate["C"] * self.dt
        self._w_step = self.walk * math.sqrt(self.dt)
        self._n_main2 = n_glass(self.locked.lam_nm, glass=self.locked.slide_glass) ** 2
        self._n_ref2 = n_glass(self.ref.lam_nm, glass=self.ref.slide_glass) ** 2
        self._k_main_nm = 2.0 * math.pi / self.locked.lam_nm
        self._k_ref_nm = 2.0 * math.pi / self.ref.lam_nm
        self._t_nm = self.locked.slide_t_mm * 1e6
        self._base_slide_main = np.array([
            self._slide_phase_fast(self.theta0[0], self._n_main2, self._k_main_nm),
            self._slide_phase_fast(self.theta0[1], self._n_main2, self._k_main_nm),
        ], dtype=float)
        self._deg2rad = math.pi / 180.0
        self.every_loop = max(1, int(round(1.0 / (loop_hz * dt_s))))
        self.i = 0
        self.t = 0.0
        self.n_updates = 0
        self.events: list[tuple[float, str]] = []
        self._last_err_lock = np.zeros(2)
        self.n_slips = np.zeros(2, dtype=int)

    def _slide_phase_fast(self, theta_deg: float, n2: float, k_nm: float) -> float:
        th = theta_deg * (math.pi / 180.0)
        s = math.sin(th)
        return k_nm * self._t_nm * (math.sqrt(n2 - s * s) - math.cos(th))

    def add_kick(self, arm: str, nm: float) -> None:
        """Inject an instantaneous path-length jump (nm) on arm A, B, or C."""
        if arm == "A":
            self._dLA += nm
        elif arm == "B":
            self._dLB += nm
        else:
            self._dLC += nm
        self.dL[arm] = getattr(self, "_dL" + arm)

    def _sync_setups(self) -> None:
        """Push scalar dL and slide angles into the Setup objects."""
        self.dL["A"], self.dL["B"], self.dL["C"] = self._dLA, self._dLB, self._dLC
        km, kr = self._k_main_nm, self._k_ref_nm
        for s_, k in ((self.locked, km), (self.free, km), (self.ref, kr)):
            s_.launch["A"].drift_rad = k * self._dLA
            s_.launch["B"].drift_rad = k * self._dLB
            s_.launch["C"].drift_rad = k * self._dLC
        self.locked.theta_A_deg = self.ref.theta_A_deg = self.axes[0].pos
        self.locked.theta_B_deg = self.ref.theta_B_deg = self.axes[1].pos

    def _ref_beams(self) -> dict:
        return {p: self.ref._beam_from_jones(p, self._jones_ref[p]) for p in PATHS}

    @staticmethod
    def _rel_phase(s_: "Setup", jones_cached: dict) -> np.ndarray:
        ph = {p: s_._beam_from_jones(p, jones_cached[p])["phase"] for p in PATHS}
        return np.array([ph["A"] - ph["C"], ph["B"] - ph["C"]], dtype=float)

    @staticmethod
    def rel(s_: "Setup") -> np.ndarray:
        ph = {p: s_.beam(p)["phase"] for p in PATHS}
        return np.array([ph["A"] - ph["C"], ph["B"] - ph["C"]], dtype=float)

    def _dispersion_setpoint(self) -> np.ndarray:
        """Compute the 630 nm target photodiode setpoint that holds the 810 nm
        relative phases fixed despite glass dispersion between 630 and 810 nm."""
        thA, thB = self.axes[0].pos, self.axes[1].pos
        opd_main_A = self._slide_phase_fast(thA, self._n_main2, 1.0) - self._slide_opd_main0[0]
        opd_main_B = self._slide_phase_fast(thB, self._n_main2, 1.0) - self._slide_opd_main0[1]
        opd_ref_A = self._slide_phase_fast(thA, self._n_ref2, 1.0) - self._slide_opd_ref0[0]
        opd_ref_B = self._slide_phase_fast(thB, self._n_ref2, 1.0) - self._slide_opd_ref0[1]
        dphi_ref_target = np.array([
            self._k_ref_nm * (opd_ref_A - opd_main_A),
            self._k_ref_nm * (opd_ref_B - opd_main_B),
        ], dtype=float)
        return self.I_set + self.J @ (dphi_ref_target / self.slope_ref0)

    def step(self):
        """Advance the simulation by one time step `dt_s`."""
        self.i += 1
        self.t = self.i * self.dt
        if self._w_step > 0.0:
            r0, r1, r2 = self.rng.standard_normal(3)
            self._dLA += self._rA + self._w_step * r0
            self._dLB += self._rB + self._w_step * r1
            self._dLC += self._rC + self._w_step * r2
        else:
            self._dLA += self._rA
            self._dLB += self._rB
            self._dLC += self._rC

        while self.kicks and self.kicks[0][0] <= self.t + 1e-12:
            _, arm, nm = self.kicks.pop(0)
            if arm == "A":
                self._dLA += nm
            elif arm == "B":
                self._dLB += nm
            else:
                self._dLC += nm
            self.events.append((self.t, f"arm {arm} path jumps {nm:+.0f} nm"))

        ax0, ax1 = self.axes[0], self.axes[1]
        ax0.advance(self.t, self.dt)
        ax1.advance(self.t, self.dt)

        # Reference laser power fluctuation
        if self.ref_power_noise > 0.0:
            p_now = 1.0 + self.ref_power_drift_per_s * self.t + self.ref_power_noise * float(self.rng.standard_normal())
            self.ref_power = p_now if p_now > 0.1 else 0.1
        elif self.ref_power_drift_per_s != 0.0:
            p_now = 1.0 + self.ref_power_drift_per_s * self.t
            self.ref_power = p_now if p_now > 0.1 else 0.1

        # Fast scalar unwrapped 810 nm error & fringe-slip detection
        km = self._k_main_nm
        eA = km * (self._dLA - self._dLC) + (self._slide_phase_fast(ax0.pos, self._n_main2, km) - self._base_slide_main[0])
        eB = km * (self._dLB - self._dLC) + (self._slide_phase_fast(ax1.pos, self._n_main2, km) - self._base_slide_main[1])
        inv_2pi = 1.0 / (2.0 * math.pi)
        bA0, bA1 = round(self._last_err_lock[0] * inv_2pi), round(eA * inv_2pi)
        bB0, bB1 = round(self._last_err_lock[1] * inv_2pi), round(eB * inv_2pi)
        if bA1 != bA0:
            self.n_slips[0] += abs(bA1 - bA0)
        if bB1 != bB0:
            self.n_slips[1] += abs(bB1 - bB0)
        self._last_err_lock[0] = eA
        self._last_err_lock[1] = eB

        if self.i % self.every_loop == 0:
            self._sync_setups()
            raw_pd = pinhole_intensity(self.ref, self.x_ph, self.pinhole_um, _beams=self._ref_beams())
            meas_pd = raw_pd * self.ref_power * (
                1.0 + self.pd_noise * self.rng.standard_normal(len(self.x_ph))
            )
            if self.use_power_monitor:
                mon = self.ref_power * (1.0 + self.pd_noise * float(self.rng.standard_normal()))
                self.I_meas = meas_pd / max(mon, 1e-6)
            else:
                self.I_meas = meas_pd

            # Optional adaptive Jacobian scaling as slide slope changes with angle
            if self.adaptive_jacobian:
                slope_now = np.array([
                    slide_slope(ax0.pos, self.ref.lam_nm, self.ref.slide_t_mm, self.ref.slide_glass),
                    slide_slope(ax1.pos, self.ref.lam_nm, self.ref.slide_t_mm, self.ref.slide_glass),
                ])
                ratio = slope_now / np.where(np.abs(self.slope_ref0) > 1e-9, self.slope_ref0, 1.0)
                J_eff = self.J * ratio[None, :]
                Jinv_eff = np.linalg.pinv(J_eff)
            else:
                J_eff = self.J
                Jinv_eff = self.Jinv

            self.I_target = self._dispersion_setpoint() if self.compensate_dispersion else self.I_set

            if self.dead_time_aware:
                inflight = np.array([ax0.cmd - ax0.pos, ax1.cmd - ax1.pos], dtype=float)
                I_pred = self.I_meas + J_eff @ inflight
                d_theta = self.gain * (Jinv_eff @ (self.I_target - I_pred))
            else:
                d_theta = self.gain * (Jinv_eff @ (self.I_target - self.I_meas))

            ax0.command(self.t, ax0.cmd + float(d_theta[0]))
            ax1.command(self.t, ax1.cmd + float(d_theta[1]))
            self.n_updates += 1

    def snapshot(self) -> dict:
        """Current unwrapped & wrapped errors, photodiode signals and stage states."""
        self._sync_setups()
        status = []
        for ax_ in self.axes:
            if ax_.queue:
                status.append("command sent, waiting (XPS latency)")
            elif abs(ax_.motor_pos - ax_.target) > 1e-12:
                status.append("moving")
            else:
                status.append("settled")
        km = self._k_main_nm
        err_free_raw = np.array([km * (self._dLA - self._dLC), km * (self._dLB - self._dLC)], dtype=float)
        err_lock_raw = self._last_err_lock.copy()
        pd_now = pinhole_intensity(self.ref, self.x_ph, self.pinhole_um, _beams=self._ref_beams())
        pd_ratio = (pd_now if self.use_power_monitor else pd_now * self.ref_power) / self.I_set
        return dict(
            t=self.t,
            err_free=err_free_raw,
            err_lock=err_lock_raw,
            err_free_wrapped=wrap(err_free_raw),
            err_lock_wrapped=wrap(err_lock_raw),
            pd=pd_ratio,
            theta=[self.axes[0].pos, self.axes[1].pos],
            cmd=[self.axes[0].cmd, self.axes[1].cmd],
            status=status,
            dL=dict(self.dL),
            ref_power=self.ref_power,
            n_slips=self.n_slips.copy(),
        )


def simulate_intensity_lock(
    main: "Setup",
    n_pd: int = 2,
    ref_nm: float = 630.0,
    pinhole_um: float = 50.0,
    duration_s: float = 300.0,
    dt_s: float = 0.01,
    loop_hz: float = 10.0,
    latency_s: float = 0.05,
    vel_deg_s: float = 2.0,
    step_deg: float = 0.001,
    backlash_deg: float = 0.0,
    gain: float = 0.5,
    walk_nm: float = 3.0,
    rate_nm_s: dict | None = None,
    pd_noise: float = 0.002,
    ref_power_drift_per_s: float = 0.0,
    ref_power_noise: float = 0.0,
    use_power_monitor: bool = False,
    dead_time_aware: bool = False,
    compensate_dispersion: bool = False,
    adaptive_jacobian: bool = False,
    min_pinhole_sep_mm: float | None = None,
    pinhole_metric: str = "noise",
    ref_hwp_retardance_deg: float | None = None,
    record_every_s: float = 0.1,
    seed: int = 1,
    kicks_nm=(),
) -> dict:
    """Run `IntensityLockSim` for `duration_s` and record every `record_every_s`.

    Note: `err_free` and `err_lock` are **true unwrapped** 810 nm phase errors
    (rad), so RMS errors are never artificially capped at +/- pi.
    """
    sim = IntensityLockSim(
        main,
        n_pd=n_pd,
        ref_nm=ref_nm,
        pinhole_um=pinhole_um,
        dt_s=dt_s,
        loop_hz=loop_hz,
        latency_s=latency_s,
        vel_deg_s=vel_deg_s,
        step_deg=step_deg,
        backlash_deg=backlash_deg,
        gain=gain,
        walk_nm=walk_nm,
        rate_nm_s=rate_nm_s,
        pd_noise=pd_noise,
        ref_power_drift_per_s=ref_power_drift_per_s,
        ref_power_noise=ref_power_noise,
        use_power_monitor=use_power_monitor,
        dead_time_aware=dead_time_aware,
        compensate_dispersion=compensate_dispersion,
        adaptive_jacobian=adaptive_jacobian,
        min_pinhole_sep_mm=min_pinhole_sep_mm,
        pinhole_metric=pinhole_metric,
        ref_hwp_retardance_deg=ref_hwp_retardance_deg,
        kicks_nm=kicks_nm,
        seed=seed,
    )
    n = int(round(duration_s / dt_s))
    every_rec = max(1, int(round(record_every_s / dt_s)))
    keys = (
        "t", "err_free", "err_lock", "pd",
        "theta_A", "theta_B", "cmd_A", "cmd_B",
        "dL_A", "dL_B", "dL_C", "ref_power",
    )
    out = {k: [] for k in keys}
    for i in range(1, n + 1):
        sim.step()
        if i % every_rec == 0:
            snap = sim.snapshot()
            for k in ("t", "err_free", "err_lock", "pd", "ref_power"):
                out[k].append(snap[k])
            out["theta_A"].append(snap["theta"][0]); out["theta_B"].append(snap["theta"][1])
            out["cmd_A"].append(snap["cmd"][0]); out["cmd_B"].append(snap["cmd"][1])
            for p in PATHS:
                out["dL_" + p].append(snap["dL"][p])
    out = {k: np.array(v) for k, v in out.items()}
    out.update(
        locked=sim.locked,
        free=sim.free,
        ref=sim.ref,
        x_pinholes=sim.x_ph,
        J=sim.J,
        cond_J=sim.cond_J,
        I_set=sim.I_set,
        n_slips=sim.n_slips.copy(),
    )
    return out


# ----------------------------------------------------------------- Higher-order interference (Sorkin kappa)
def compute_sorkin_maps(frames: dict[str, np.ndarray],
                        variances: dict[str, np.ndarray] | None = None,
                        roi_threshold: float = 0.05) -> dict:
    """Compute Sorkin third-order interference maps and normalized metrics from
    the 8 shutter configurations (`SHUTTER_CONFIGS`).

    Definitions (Sinha et al., Science 2010):
        I_3 = P_ABC - P_AB - P_AC - P_BC + P_A + P_B + P_C - P_0
        I_ij = P_ij - P_i - P_j + P_0
        delta = |I_AB| + |I_AC| + |I_BC|

    Returns
    -------
    dict with:
        * `I3`, `I_AB`, `I_AC`, `I_BC`, `delta`, `roi_mask`
        * `kappa`: signed ROI-integrated Sorkin parameter sum(I3) / sum(delta)
        * `sigma_kappa`: 1-sigma statistical uncertainty on `kappa`
        * `z_kappa`: |kappa| / sigma_kappa
        * `kappa_rms`: spatial RMS residual sqrt(sum(I3^2) / sum(I_AB^2+I_AC^2+I_BC^2))
          — catches oscillating fringe residuals (e.g. phase drift) that cancel in sum(I3)
        * `chi2_red`: reduced chi-squared of pixel-wise I_3 over the ROI (~1.0 for pure noise)
    """
    P = {k: np.asarray(frames[k], dtype=float) for k in SHUTTER_CONFIGS}
    I3 = (P["ABC"] - P["AB"] - P["AC"] - P["BC"]
          + P["A"] + P["B"] + P["C"] - P[""])
    I_AB = P["AB"] - P["A"] - P["B"] + P[""]
    I_AC = P["AC"] - P["A"] - P["C"] + P[""]
    I_BC = P["BC"] - P["B"] - P["C"] + P[""]
    delta = np.abs(I_AB) + np.abs(I_AC) + np.abs(I_BC)

    # Overlap ROI where at least two beams interfere appreciably
    peak_d = float(delta.max())
    roi = delta > roi_threshold * peak_d if peak_d > 0 else np.ones_like(delta, dtype=bool)
    sum_delta = float(delta[roi].sum())
    kappa = float(I3[roi].sum() / sum_delta) if sum_delta > 0 else 0.0

    denom_rms = float(np.sqrt(np.sum(I_AB[roi] ** 2 + I_AC[roi] ** 2 + I_BC[roi] ** 2)))
    kappa_rms = float(np.sqrt(np.sum(I3[roi] ** 2)) / denom_rms) if denom_rms > 0 else 0.0

    if variances is not None:
        var_I3 = sum(np.asarray(variances[k], dtype=float) for k in SHUTTER_CONFIGS)
        sigma_kappa = float(np.sqrt(var_I3[roi].sum()) / sum_delta) if sum_delta > 0 else np.nan
        z_kappa = abs(kappa) / sigma_kappa if (sigma_kappa and sigma_kappa > 0) else 0.0
        safe_v = np.maximum(var_I3[roi], 1e-12)
        chi2_red = float(np.mean((I3[roi] ** 2) / safe_v))
    else:
        sigma_kappa, z_kappa, chi2_red = 0.0, 0.0, 0.0

    return dict(
        I3=I3, I_AB=I_AB, I_AC=I_AC, I_BC=I_BC, delta=delta, roi_mask=roi,
        kappa=kappa, sigma_kappa=sigma_kappa, z_kappa=z_kappa,
        kappa_rms=kappa_rms, chi2_red=chi2_red,
    )


def simulate_sorkin_measurement(
    main: "Setup",
    mode: str = "2pd",
    frame_time_s: float = 5.0,
    n_cycles: int = 1,
    exposure_substeps: int = 5,
    n_view: int = 256,
    stride: int = 2,
    photons_peak: float = 1e4,
    read_noise: float = 3.0,
    dark_counts: float = 5.0,
    nonlinearity: float = 0.0,
    laser_power_drift_per_s: float = 0.0,
    shutter_kick_nm: float = 0.0,
    frame_order: str = "sequential",
    add_noise: bool = True,
    lock_kw: dict | None = None,
    seed: int = 42,
) -> dict:
    """Simulate a full 8-shutter PI-MAX 4 Sorkin (higher-order interference)
    acquisition cycle, integrating each frame over `exposure_substeps` instants
    to capture both inter-frame drift and intra-frame fringe smearing / shutter
    transients.

    Parameters
    ----------
    mode : {"ideal", "free", "1pd", "2pd", "2pd_ff"}
        * "ideal": zero drift, zero phase error (pure noise / detector baseline).
        * "free": uncompensated thermal + random-walk drift.
        * "1pd": 1-photodiode lock (under-constrained).
        * "2pd": 2-photodiode 630 nm intensity lock.
        * "2pd_ff": 2-photodiode lock with dispersion feed-forward + dead-time control.
    frame_time_s : float
        Elapsed time per shutter frame (exposure + shutter switch time).
    n_cycles : int
        Number of 8-frame cycles averaged together.
    exposure_substeps : int
        Number of intensity sub-samples averaged across each frame's exposure.
    photons_peak : float
        Expected peak pixel count in the 3-path (P_ABC) bright fringe per cycle.
    nonlinearity : float
        Quadratic detector saturation coefficient: recorded = mu - nonlinearity * mu^2 / photons_peak.
        Even ~1-2% peak saturation (`nonlinearity=0.02`) produces a real systematic kappa!
    laser_power_drift_per_s : float
        Fractional 810 nm laser power drift per second (e.g. 2e-4 = 0.02%/s).
    shutter_kick_nm : float
        RMS mechanical path-length kick (nm) injected when a shutter toggles.
    frame_order : {"sequential", "random"}
        Order of the 8 shutter states within each cycle.
    """
    rng = np.random.default_rng(seed)
    px = main.pixel_window(n_view)[::stride]
    c = main.px_to_mm(px)
    X, Y = np.meshgrid(c, c)
    norm_ref = main.max_intensity(X, Y)
    scale = photons_peak / max(norm_ref, 1e-12)

    kw = dict(lock_kw or {})
    total_s = 8 * n_cycles * frame_time_s

    sim = None
    if mode != "ideal":
        sim_kw = dict(kw)
        sim_kw.setdefault("dt_s", 0.02)
        sim_kw.setdefault("seed", seed)
        if mode == "1pd":
            sim_kw["n_pd"] = 1
        elif mode == "2pd":
            sim_kw["n_pd"] = 2
        elif mode == "2pd_ff":
            sim_kw["n_pd"] = 2
            sim_kw["compensate_dispersion"] = True
            sim_kw["dead_time_aware"] = True
        else:
            sim_kw["n_pd"] = 2
        sim = IntensityLockSim(main, **sim_kw)

    accum_frames = {k: np.zeros_like(X, dtype=float) for k in SHUTTER_CONFIGS}
    accum_vars = {k: np.zeros_like(X, dtype=float) for k in SHUTTER_CONFIGS}
    phase_err_history = []
    t_now = 0.0
    prev_cfg = ""
    n_sub = max(1, int(exposure_substeps))

    for _ in range(n_cycles):
        order = list(SHUTTER_CONFIGS)
        if frame_order == "random":
            rng.shuffle(order)
        for cfg in order:
            if sim is not None and shutter_kick_nm > 0.0 and cfg != prev_cfg:
                for p in PATHS:
                    if (p in cfg) != (p in prev_cfg):
                        sim.add_kick(p, float(shutter_kick_nm * rng.standard_normal()))
            prev_cfg = cfg

            if sim is not None:
                n_steps_total = max(n_sub, int(round(frame_time_s / sim.dt)))
                sub_counts = np.diff(np.linspace(0, n_steps_total, n_sub + 1, dtype=int))
                I_acc = np.zeros_like(X, dtype=float)
                p_acc = 0.0
                for ns in sub_counts:
                    for _ in range(int(ns)):
                        sim.step()
                    sim._sync_setups()
                    t_now = sim.t
                    state = sim.free if mode == "free" else sim.locked
                    saved_blk = {p: state.launch[p].blocked for p in PATHS}
                    for p in PATHS:
                        state.launch[p].blocked = (p not in cfg)
                    I_acc += state.intensity(X, Y)
                    for p in PATHS:
                        state.launch[p].blocked = saved_blk[p]
                    p_acc += max(0.1, 1.0 + laser_power_drift_per_s * t_now)
                I_raw = I_acc / n_sub
                power_fac = p_acc / n_sub
                snap = sim.snapshot()
                phase_err_history.append(snap["err_free"] if mode == "free" else snap["err_lock"])
            else:
                t_mid = t_now + 0.5 * frame_time_s
                t_now += frame_time_s
                state = copy.deepcopy(main)
                for p in PATHS:
                    state.launch[p].drift_rad = 0.0
                    state.launch[p].blocked = (p not in cfg)
                I_raw = state.intensity(X, Y)
                power_fac = max(0.1, 1.0 + laser_power_drift_per_s * t_mid)
                phase_err_history.append(np.zeros(2))

            mu = I_raw * scale * power_fac + dark_counts
            if nonlinearity != 0.0:
                mu = np.maximum(0.0, mu - nonlinearity * (mu ** 2) / max(photons_peak, 1.0))

            if add_noise:
                counts = rng.poisson(np.maximum(mu, 0.0)).astype(float)
                if read_noise > 0.0:
                    counts += rng.normal(0.0, read_noise, size=counts.shape)
            else:
                counts = mu

            accum_frames[cfg] += counts
            accum_vars[cfg] += np.maximum(mu, 0.0) + read_noise ** 2

    res = compute_sorkin_maps(accum_frames, variances=accum_vars)
    res.update(
        mode=mode,
        px=px,
        frames=accum_frames,
        phase_errors=np.array(phase_err_history),
        duration_s=total_s,
    )
    return res


def sorkin_error_budget(main: "Setup", frame_time_s: float = 10.0, n_cycles: int = 2,
                        n_view: int = 128, stride: int = 2, photons_peak: float = 2e4,
                        lock_kw: dict | None = None, seed: int = 42) -> list[dict]:
    """Run a structured systematics budget comparing individual sources of
    spurious Sorkin parameter kappa in a 3-path PI-MAX 4 measurement."""
    cases = [
        ("Ideal (shot + read noise only)", dict(mode="ideal", add_noise=True)),
        ("No lock (thermal + random drift)", dict(mode="free", add_noise=True)),
        ("1-PD lock (under-constrained)", dict(mode="1pd", add_noise=True)),
        ("2-PD lock (raw 630 nm)", dict(mode="2pd", add_noise=True)),
        ("2-PD + dispersion FF + dead-time", dict(mode="2pd_ff", add_noise=True)),
        ("2-PD + ref power jitter (no monitor)", dict(
            mode="2pd_ff", add_noise=True,
            lock_kw={**(lock_kw or {}), "ref_power_drift_per_s": 5e-4, "ref_power_noise": 0.04, "use_power_monitor": False},
        )),
        ("2-PD + ref power jitter + PD_mon", dict(
            mode="2pd_ff", add_noise=True,
            lock_kw={**(lock_kw or {}), "ref_power_drift_per_s": 5e-4, "ref_power_noise": 0.04, "use_power_monitor": True},
        )),
        ("Ideal + 8% camera saturation", dict(
            mode="ideal", add_noise=True, nonlinearity=0.08,
        )),
        ("2-PD_ff + 40 nm shutter kicks", dict(
            mode="2pd_ff", add_noise=True, shutter_kick_nm=40.0,
        )),
    ]
    rows = []
    for label, opts in cases:
        kw_run = dict(
            frame_time_s=frame_time_s, n_cycles=n_cycles, n_view=n_view, stride=stride,
            photons_peak=photons_peak, seed=seed,
        )
        kw_run["lock_kw"] = opts.pop("lock_kw", lock_kw)
        kw_run.update(opts)
        r = simulate_sorkin_measurement(main, **kw_run)
        rows.append(dict(
            label=label,
            kappa=r["kappa"],
            sigma_kappa=r["sigma_kappa"],
            z_kappa=r["z_kappa"],
            kappa_rms=r["kappa_rms"],
            chi2_red=r["chi2_red"],
            result=r,
        ))
    return rows


def plt_circle(xy, r):
    from matplotlib.patches import Circle
    return Circle(xy, r, fc="#8c96a5", ec="none", zorder=4)


if __name__ == "__main__":
    s = Setup()
    px, I = s.camera()
    print("frame shape:", I.shape)
    print("phases mod 2pi:", {k: round(v, 3) for k, v in s.phases().items()})
    print("fringe periods (px):", {k: round(v, 1) for k, v in s.fringe_periods_px().items()})
    print("dphi/dtheta A (rad/deg):", round(slide_slope(s.theta_A_deg, s.lam_nm, s.slide_t_mm), 3))
    print("equal-intensity HWP angles:", {k: round(v, 3) for k, v in equal_intensity_angles().items()})
    print("power to camera per path:", {k: round(v, 5) for k, v in s.camera_powers().items()})
