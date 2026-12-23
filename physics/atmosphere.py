"""U.S. Standard Atmosphere 1976 (ISA 1976) and inverse-square gravity in SI."""

from __future__ import annotations

from dataclasses import dataclass
import math


G0: float = 9.80665
R_STAR: float = 8.31432              # J / (mol * K)
M0_AIR: float = 0.0289644            # kg / mol
R_AIR: float = R_STAR / M0_AIR       # ~287.05287 J / (kg * K)
GAMMA: float = 1.4
P0_PA: float = 101_325.0
T0_K: float = 288.15
R_EARTH_GEOPOT_M: float = 6_356_766.0
R_EARTH_GRAV_M: float = 6_371_000.0
SUTHERLAND_BETA: float = 1.458e-6    # kg / (m * s * K^0.5)
SUTHERLAND_S_K: float = 110.4        # K
H_GEOPOT_MAX_M: float = 84_852.0     # ~86.0 km geometric altitude

# (base geopotential altitude [m], lapse rate [K/m], base temperature [K])
_LAYERS: tuple[tuple[float, float, float], ...] = (
    (0.0,      -0.0065, 288.15),
    (11_000.0,  0.0,    216.65),
    (20_000.0,  0.0010, 216.65),
    (32_000.0,  0.0028, 228.65),
    (47_000.0,  0.0,    270.65),
    (51_000.0, -0.0028, 270.65),
    (71_000.0, -0.0020, 214.65),
)


def _layer_step_pressure(p_base: float, t_base: float, lapse: float, dh: float) -> float:
    t = t_base + lapse * dh
    if lapse == 0.0:
        return p_base * math.exp(-G0 * dh / (R_AIR * t_base))
    return p_base * (t / t_base) ** (-G0 / (R_AIR * lapse))


def _build_base_pressures() -> tuple[float, ...]:
    """Chain layer base pressures from P0 for C0 continuity to machine precision."""
    pressures = [P0_PA]
    for i in range(len(_LAYERS) - 1):
        hb, lapse, tb = _LAYERS[i]
        hb_next = _LAYERS[i + 1][0]
        pressures.append(_layer_step_pressure(pressures[-1], tb, lapse, hb_next - hb))
    return tuple(pressures)


_BASE_PRESSURES_PA: tuple[float, ...] = _build_base_pressures()
_T_TOP_K: float = _LAYERS[-1][2] + _LAYERS[-1][1] * (H_GEOPOT_MAX_M - _LAYERS[-1][0])
_P_TOP_PA: float = _layer_step_pressure(
    _BASE_PRESSURES_PA[-1], _LAYERS[-1][2], _LAYERS[-1][1], H_GEOPOT_MAX_M - _LAYERS[-1][0]
)


@dataclass(frozen=True)
class AtmosphereState:
    temperature_k: float
    pressure_pa: float
    density_kg_m3: float
    speed_of_sound_m_s: float
    viscosity_pa_s: float


def geometric_to_geopotential(alt_m: float) -> float:
    z = max(0.0, float(alt_m))
    return (R_EARTH_GEOPOT_M * z) / (R_EARTH_GEOPOT_M + z)


def gravity(alt_m: float) -> float:
    z = max(0.0, float(alt_m))
    ratio = R_EARTH_GRAV_M / (R_EARTH_GRAV_M + z)
    return G0 * ratio * ratio


def isa_from_geopotential(h_m: float) -> AtmosphereState:
    h = max(0.0, float(h_m))
    if h <= H_GEOPOT_MAX_M:
        idx = 0
        for i in range(len(_LAYERS) - 1):
            if h >= _LAYERS[i + 1][0]:
                idx = i + 1
            else:
                break
        hb, lapse, tb = _LAYERS[idx]
        pb = _BASE_PRESSURES_PA[idx]
        dh = h - hb
        t_k = tb + lapse * dh
        p_pa = _layer_step_pressure(pb, tb, lapse, dh)
    else:
        # Smooth isothermal exponential tail above 86 km geometric.
        t_k = _T_TOP_K
        p_pa = _P_TOP_PA * math.exp(-G0 * (h - H_GEOPOT_MAX_M) / (R_AIR * t_k))

    rho = p_pa / (R_AIR * t_k)
    a_s = math.sqrt(GAMMA * R_AIR * t_k)
    mu = SUTHERLAND_BETA * (t_k ** 1.5) / (t_k + SUTHERLAND_S_K)
    return AtmosphereState(
        temperature_k=t_k,
        pressure_pa=p_pa,
        density_kg_m3=rho,
        speed_of_sound_m_s=a_s,
        viscosity_pa_s=mu,
    )


def isa_1976(alt_m: float) -> AtmosphereState:
    """Return ISA 1976 properties at geometric altitude alt_m (m)."""
    return isa_from_geopotential(geometric_to_geopotential(alt_m))
