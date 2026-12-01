"""Aberrated 3D electron beam optics and quadrature PSF model.

Implements Feature #20:
- Quadrature 3D probe diameter combining virtual source (d_g), Airy diffraction (d_d),
  spherical aberration (d_s), chromatic aberration (d_c), axial defocus (d_def),
  and astigmatism (d_ast) with anisotropic elliptical focal-plane sampling.
- Primary landing energy E_0 in [100 eV, 30 keV], beam current I_b, polar/azimuthal
  beam tilt, physical working distance WD, and temperature-coupled stage thermal drift.
"""

from __future__ import annotations

import math
from dataclasses import InitVar, dataclass
from typing import Any

import numpy as np

from vsem_eb_ss.core.constants import ROOM_TEMP_K, de_broglie_wavelength_nm

MIN_BEAM_ENERGY_EV: float = 100.0
MAX_BEAM_ENERGY_EV: float = 30_000.0
FWHM_TO_SIGMA: float = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))


@dataclass
class BeamConfig:
    """Electron column optics, landing energy, tilt, and stage drift configuration."""

    energy_eV: float = 5000.0
    beam_current_pA: float = 100.0
    source_size_nm: float = 0.5
    convergence_angle_rad: float = 10.0e-3
    spherical_aberration_nm: float = 1.0e6
    chromatic_aberration_nm: float = 1.0e6
    energy_spread_eV: float = 0.5
    defocus_nm: float = 0.0
    astigmatism_nm: float = 0.0
    astigmatism_angle_deg: float = 0.0
    tilt_polar_deg: float = 0.0
    tilt_azimuth_deg: float = 0.0
    working_distance_nm: float = 4.0e6
    emission_z_nm: float = 500.0
    focus_z_nm: float = 0.0
    drift_velocity_nm_s: tuple[float, float] = (0.0, 0.0)
    drift_temp_coeff_nm_s_K: tuple[float, float] = (0.0, 0.0)
    temperature_K: float = ROOM_TEMP_K
    ref_temperature_K: float = ROOM_TEMP_K
    probe_diameter_nm: float | None = None
    semi_angle_rad: InitVar[float | None] = None
    Cs_mm: InitVar[float | None] = None
    Cc_mm: InitVar[float | None] = None
    dE_eV: InitVar[float | None] = None
    tilt_deg: InitVar[float | None] = None
    working_distance_mm: InitVar[float | None] = None

    def __post_init__(
        self,
        semi_angle_rad: float | None = None,
        Cs_mm: float | None = None,
        Cc_mm: float | None = None,
        dE_eV: float | None = None,
        tilt_deg: float | None = None,
        working_distance_mm: float | None = None,
    ) -> None:
        if semi_angle_rad is not None:
            self.convergence_angle_rad = float(semi_angle_rad)
        if Cs_mm is not None:
            self.spherical_aberration_nm = float(Cs_mm) * 1.0e6
        if Cc_mm is not None:
            self.chromatic_aberration_nm = float(Cc_mm) * 1.0e6
        if dE_eV is not None:
            self.energy_spread_eV = float(dE_eV)
        if tilt_deg is not None:
            self.tilt_polar_deg = float(tilt_deg)
        if working_distance_mm is not None:
            self.working_distance_nm = float(working_distance_mm) * 1.0e6
        if self.probe_diameter_nm is not None:
            self.probe_diameter_nm = float(self.probe_diameter_nm)
            if not math.isfinite(self.probe_diameter_nm) or self.probe_diameter_nm < 0.0:
                raise ValueError(
                    f"probe_diameter_nm must be finite and >= 0, got {self.probe_diameter_nm}"
                )
        for fname in (
            "energy_eV",
            "beam_current_pA",
            "source_size_nm",
            "convergence_angle_rad",
            "spherical_aberration_nm",
            "chromatic_aberration_nm",
            "energy_spread_eV",
            "defocus_nm",
            "astigmatism_nm",
            "astigmatism_angle_deg",
            "tilt_polar_deg",
            "tilt_azimuth_deg",
            "working_distance_nm",
            "emission_z_nm",
            "focus_z_nm",
            "temperature_K",
            "ref_temperature_K",
        ):
            val = float(getattr(self, fname))
            if not math.isfinite(val):
                raise ValueError(f"{fname} must be finite, got {getattr(self, fname)}")
        if not (MIN_BEAM_ENERGY_EV <= self.energy_eV <= MAX_BEAM_ENERGY_EV):
            raise ValueError(
                f"energy_eV must be in [{MIN_BEAM_ENERGY_EV}, {MAX_BEAM_ENERGY_EV}] eV, "
                f"got {self.energy_eV}"
            )
        if self.beam_current_pA <= 0.0:
            raise ValueError(f"beam_current_pA must be positive, got {self.beam_current_pA}")
        if self.convergence_angle_rad <= 0.0:
            raise ValueError(
                f"convergence_angle_rad must be positive, got {self.convergence_angle_rad}"
            )
        if self.working_distance_nm <= 0.0:
            raise ValueError(
                f"working_distance_nm must be positive, got {self.working_distance_nm}"
            )
        if self.source_size_nm < 0.0:
            raise ValueError(f"source_size_nm must be >= 0, got {self.source_size_nm}")
        if self.spherical_aberration_nm < 0.0:
            raise ValueError(
                f"spherical_aberration_nm must be >= 0, got {self.spherical_aberration_nm}"
            )
        if self.chromatic_aberration_nm < 0.0:
            raise ValueError(
                f"chromatic_aberration_nm must be >= 0, got {self.chromatic_aberration_nm}"
            )
        if self.energy_spread_eV < 0.0:
            raise ValueError(f"energy_spread_eV must be >= 0, got {self.energy_spread_eV}")
        if self.astigmatism_nm < 0.0:
            raise ValueError(f"astigmatism_nm must be >= 0, got {self.astigmatism_nm}")
        if not (0.0 <= self.tilt_polar_deg < 89.5):
            raise ValueError(
                f"tilt_polar_deg must be in [0.0, 89.5) deg, got {self.tilt_polar_deg}"
            )
        if self.emission_z_nm <= self.focus_z_nm:
            raise ValueError(
                f"emission_z_nm ({self.emission_z_nm}) must be > focus_z_nm ({self.focus_z_nm})"
            )
        if self.temperature_K <= 0.0:
            raise ValueError(f"temperature_K must be positive, got {self.temperature_K}")
        if self.ref_temperature_K <= 0.0:
            raise ValueError(f"ref_temperature_K must be positive, got {self.ref_temperature_K}")
        self.drift_velocity_nm_s = (
            float(self.drift_velocity_nm_s[0]),
            float(self.drift_velocity_nm_s[1]),
        )
        self.drift_temp_coeff_nm_s_K = (
            float(self.drift_temp_coeff_nm_s_K[0]),
            float(self.drift_temp_coeff_nm_s_K[1]),
        )
        if not all(math.isfinite(v) for v in self.drift_velocity_nm_s):
            raise ValueError(f"drift_velocity_nm_s must be finite, got {self.drift_velocity_nm_s}")
        if not all(math.isfinite(v) for v in self.drift_temp_coeff_nm_s_K):
            raise ValueError(
                f"drift_temp_coeff_nm_s_K must be finite, got {self.drift_temp_coeff_nm_s_K}"
            )


@dataclass(frozen=True)
class PSFBreakdown:
    """Component-by-component quadrature breakdown of the 3D electron probe PSF."""

    wavelength_nm: float
    d_g_nm: float
    d_d_nm: float
    d_s_nm: float
    d_c_nm: float
    d_def_nm: float
    d_ast_nm: float
    d_tot_nm: float
    d_major_nm: float
    d_minor_nm: float
    sigma_major_nm: float
    sigma_minor_nm: float
    astigmatism_angle_deg: float


class BeamOptics:
    """Aberrated 3D SEM/EBI beam optics model with quadrature PSF and ray sampling."""

    def __init__(self, config: BeamConfig | None = None, **kwargs: Any) -> None:
        if config is None and kwargs:
            self.config = BeamConfig(**kwargs)
        else:
            self.config = config if config is not None else BeamConfig()

    def psf_breakdown(self) -> PSFBreakdown:
        """Compute exact quadrature PSF components and elliptical Gaussian sigmas."""
        cfg = self.config
        lam = de_broglie_wavelength_nm(cfg.energy_eV)
        if cfg.probe_diameter_nm == 0.0:
            return PSFBreakdown(
                wavelength_nm=lam,
                d_g_nm=0.0,
                d_d_nm=0.0,
                d_s_nm=0.0,
                d_c_nm=0.0,
                d_def_nm=0.0,
                d_ast_nm=0.0,
                d_tot_nm=0.0,
                d_major_nm=0.0,
                d_minor_nm=0.0,
                sigma_major_nm=0.0,
                sigma_minor_nm=0.0,
                astigmatism_angle_deg=cfg.astigmatism_angle_deg,
            )

        alpha = cfg.convergence_angle_rad
        if cfg.probe_diameter_nm is not None:
            d_g = float(cfg.probe_diameter_nm)
            d_d = 0.0
            d_s = 0.0
            d_c = 0.0
        else:
            d_g = cfg.source_size_nm
            d_d = 0.6 * lam / alpha
            d_s = 0.5 * cfg.spherical_aberration_nm * (alpha**3)
            d_c = cfg.chromatic_aberration_nm * (cfg.energy_spread_eV / cfg.energy_eV) * alpha
        d_def = 2.0 * alpha * abs(cfg.defocus_nm)
        d_ast = alpha * abs(cfg.astigmatism_nm)

        d_base_sq = d_g**2 + d_d**2 + d_s**2 + d_c**2 + d_def**2
        d_tot = math.sqrt(d_base_sq + d_ast**2)
        d_major = math.sqrt(d_base_sq + 2.0 * (d_ast**2))
        d_minor = math.sqrt(d_base_sq)

        return PSFBreakdown(
            wavelength_nm=lam,
            d_g_nm=d_g,
            d_d_nm=d_d,
            d_s_nm=d_s,
            d_c_nm=d_c,
            d_def_nm=d_def,
            d_ast_nm=d_ast,
            d_tot_nm=d_tot,
            d_major_nm=d_major,
            d_minor_nm=d_minor,
            sigma_major_nm=d_major * FWHM_TO_SIGMA,
            sigma_minor_nm=d_minor * FWHM_TO_SIGMA,
            astigmatism_angle_deg=cfg.astigmatism_angle_deg,
        )

    def psf_diameter_nm(self) -> float:
        """Return total quadrature probe diameter d_tot in nm."""
        return self.psf_breakdown().d_tot_nm

    def probe_components_nm(self) -> dict[str, float]:
        """Return quadrature probe diameter components ``{dg, dd, ds, dc, ddef, dast}`` in nm."""
        psf = self.psf_breakdown()
        return {
            "dg": psf.d_g_nm,
            "dd": psf.d_d_nm,
            "ds": psf.d_s_nm,
            "dc": psf.d_c_nm,
            "ddef": psf.d_def_nm,
            "dast": psf.d_ast_nm,
        }

    def probe_diameter_nm(self) -> float:
        """Return total quadrature probe diameter in nm (alias for ``psf_diameter_nm``)."""
        return self.psf_diameter_nm()

    def spot_sigma_xy_nm(self, z_offset_nm: float = 0.0) -> tuple[float, float]:
        """Return Gaussian probe sigmas ``(sigma_x, sigma_y)`` (nm) at axial plane ``z_offset_nm``.

        With astigmatism ``Delta_z_ast``, the two principal line foci lie at
        ``defocus_nm + z_offset_nm = +/- 0.5 * astigmatism_nm``, while
        ``defocus_nm + z_offset_nm == 0`` is the circle of least confusion
        (isotropic ``sigma_x == sigma_y``). By contrast, :meth:`psf_breakdown`
        reports the principal line-focus major/minor envelope
        ``(sigma_major_nm, sigma_minor_nm)``; both satisfy the exact RMS identity
        ``hypot(sigma_major_nm, sigma_minor_nm) == hypot(sigma_x, sigma_y)`` at
        ``z_offset_nm = 0.0``.
        """
        cfg = self.config
        if cfg.probe_diameter_nm == 0.0:
            return (0.0, 0.0)
        psf = self.psf_breakdown()
        alpha = cfg.convergence_angle_rad
        d0_sq = psf.d_g_nm**2 + psf.d_d_nm**2 + psf.d_s_nm**2 + psf.d_c_nm**2
        dz_tot = cfg.defocus_nm + float(z_offset_nm)
        dz_x = dz_tot + 0.5 * cfg.astigmatism_nm
        dz_y = dz_tot - 0.5 * cfg.astigmatism_nm
        dx_sq = d0_sq + (2.0 * alpha * dz_x) ** 2
        dy_sq = d0_sq + (2.0 * alpha * dz_y) ** 2
        psi = math.radians(cfg.astigmatism_angle_deg)
        c2 = math.cos(psi) ** 2
        s2 = math.sin(psi) ** 2
        sx = math.sqrt(c2 * dx_sq + s2 * dy_sq) * FWHM_TO_SIGMA
        sy = math.sqrt(s2 * dx_sq + c2 * dy_sq) * FWHM_TO_SIGMA
        return (float(sx), float(sy))

    def _orthonormal_basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return right-handed orthonormal basis (d0, u0, v0) for the tilted beam axis."""
        theta = math.radians(self.config.tilt_polar_deg)
        phi = math.radians(self.config.tilt_azimuth_deg)
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        sin_p = math.sin(phi)
        cos_p = math.cos(phi)

        d0 = np.array([sin_t * cos_p, sin_t * sin_p, -cos_t], dtype=np.float64)
        u0 = np.array([cos_t * cos_p, cos_t * sin_p, sin_t], dtype=np.float64)
        v0 = np.array([-sin_p, cos_p, 0.0], dtype=np.float64)
        return d0, u0, v0

    def nominal_direction(self) -> np.ndarray:
        """Return unit nominal propagation direction vector d0 of shape (3,)."""
        d0, _, _ = self._orthonormal_basis()
        return d0

    def drift_velocity_nm_ns(self, temperature_K: float | None = None) -> tuple[float, float]:
        """Return effective stage thermal drift velocity (vx, vy) in nm/ns."""
        cfg = self.config
        temp = cfg.temperature_K if temperature_K is None else float(temperature_K)
        dt_k = temp - cfg.ref_temperature_K
        vx_nm_s = cfg.drift_velocity_nm_s[0] + cfg.drift_temp_coeff_nm_s_K[0] * dt_k
        vy_nm_s = cfg.drift_velocity_nm_s[1] + cfg.drift_temp_coeff_nm_s_K[1] * dt_k
        return (vx_nm_s * 1.0e-9, vy_nm_s * 1.0e-9)

    def thermal_drift_offset_nm(
        self, scan_time_ns: float, temperature_K: float | None = None
    ) -> tuple[float, float]:
        """Return cumulative stage thermal drift offset (dx, dy) in nm at scan_time_ns."""
        vx, vy = self.drift_velocity_nm_ns(temperature_K=temperature_K)
        return (vx * float(scan_time_ns), vy * float(scan_time_ns))

    def sample_rays_batch(
        self,
        target_xy_nm: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample a batch of N primary rays aimed at target_xy_nm on z = focus_z_nm.

        Returns:
            Tuple ``(pos_emit_nm, dir_unit, energy_eV)`` with shapes
            ``(N, 3)``, ``(N, 3)``, and ``(N,)`` respectively.
        """
        if rng is None:
            rng = np.random.default_rng()

        targets = np.asarray(target_xy_nm, dtype=np.float64)
        if targets.ndim != 2 or targets.shape[1] != 2:
            raise ValueError(f"target_xy_nm must have shape (N, 2), got {targets.shape}")

        n = int(targets.shape[0])
        if n == 0:
            return (
                np.empty((0, 3), dtype=np.float64),
                np.empty((0, 3), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
            )

        cfg = self.config
        psf = self.psf_breakdown()
        d0, u0, v0 = self._orthonormal_basis()

        psi = math.radians(cfg.astigmatism_angle_deg)
        cos_psi = math.cos(psi)
        sin_psi = math.sin(psi)
        u_ast = cos_psi * u0 + sin_psi * v0
        v_ast = -sin_psi * u0 + cos_psi * v0

        du = rng.normal(0.0, psf.sigma_major_nm, size=n) if psf.sigma_major_nm > 0.0 else np.zeros(n)
        dv = rng.normal(0.0, psf.sigma_minor_nm, size=n) if psf.sigma_minor_nm > 0.0 else np.zeros(n)

        p_focus = np.empty((n, 3), dtype=np.float64)
        p_focus[:, 0] = targets[:, 0] + du * u_ast[0] + dv * v_ast[0]
        p_focus[:, 1] = targets[:, 1] + du * u_ast[1] + dv * v_ast[1]
        p_focus[:, 2] = cfg.focus_z_nm + du * u_ast[2] + dv * v_ast[2]

        if cfg.probe_diameter_nm == 0.0:
            # Ideal zero-PSF collimated pencil beam preserving exact target XY
            dirs = np.broadcast_to(d0[None, :], (n, 3)).copy()
        else:
            # Uniformly sample objective aperture cone of semi-angle alpha
            r_alpha = cfg.convergence_angle_rad * np.sqrt(rng.random(n))
            chi = 2.0 * math.pi * rng.random(n)
            sin_r = np.sin(r_alpha)
            cos_r = np.cos(r_alpha)
            cos_chi = np.cos(chi)
            sin_chi = np.sin(chi)

            dirs = (
                cos_r[:, None] * d0[None, :]
                + (sin_r * cos_chi)[:, None] * u0[None, :]
                + (sin_r * sin_chi)[:, None] * v0[None, :]
            )
            # Guard against grazing horizontal rays for extreme tilt + large alpha
            dz_bad = dirs[:, 2] >= -1.0e-6
            if np.any(dz_bad):
                dirs[dz_bad, 2] = -1.0e-6
            norms = np.linalg.norm(dirs, axis=1, keepdims=True)
            dirs /= np.maximum(norms, 1.0e-15)

        # Back-project along ray direction to z = emission_z_nm
        t_back = (cfg.emission_z_nm - p_focus[:, 2]) / dirs[:, 2]
        pos_emit = p_focus + t_back[:, None] * dirs
        pos_emit[:, 2] = cfg.emission_z_nm

        if cfg.energy_spread_eV > 0.0:
            sigma_e = cfg.energy_spread_eV * FWHM_TO_SIGMA
            energies = np.maximum(1.0, rng.normal(cfg.energy_eV, sigma_e, size=n))
        else:
            energies = np.full(n, cfg.energy_eV, dtype=np.float64)

        return pos_emit, dirs, energies

    def sample_ray(
        self,
        target_x_nm: float = 0.0,
        target_y_nm: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Sample a single primary ray aimed at (target_x_nm, target_y_nm, focus_z_nm)."""
        pos_arr, dir_arr, e_arr = self.sample_rays_batch(
            np.array([[target_x_nm, target_y_nm]], dtype=np.float64),
            rng=rng,
        )
        return pos_arr[0], dir_arr[0], float(e_arr[0])
