"""Small unit table: raw unit strings -> UCUM-style codes, plus safe scalar & vectorized conversions.

No external unit library. Units we do not know raise in strict mode.
Codes in square brackets ([Eh], [logS], [m/z], [U]) are local codes, not official UCUM.
Case-sensitive SI/UCUM symbols (U vs u, mS vs ms, mHz vs MHz, d vs D, Da vs da) live in
`_CASED` so lowercasing never turns one valid unit into a different one.

Performance notes (Round 15):
- Regexes (`_WS_RE`, `_QTY_RE`) are pre-compiled once at module import.
- `_FAST_KNOWN_OR_CASED` dispatches canonical codes and exact case-sensitive SI symbols in a
  single C-dict lookup (~25 ns), while `_resolve_unit_str` LRU-memoizes arbitrary raw unit
  strings across multi-thousand-row assay plates.
- `_resolve_conversion` memoizes `(src, dst)` affine parameters and powers both scalar `convert`
  and SIMD-vectorized `convert_array`.
"""

from __future__ import annotations

from functools import lru_cache
import math
import re

import numpy as np

# Unambiguous case-insensitive aliases (full words and case-invariant symbols, spaces removed)
_ALIASES = {
    "ul": "uL", "µl": "uL", "μl": "uL", "microliter": "uL", "microliters": "uL",
    "ml": "mL", "milliliter": "mL", "milliliters": "mL",
    "l": "L", "liter": "L", "liters": "L",
    "nl": "nL", "nanoliter": "nL", "nanoliters": "nL",
    "g": "g", "mg": "mg", "ug": "ug", "µg": "ug", "μg": "ug", "kg": "kg",
    "gram": "g", "grams": "g", "milligram": "mg", "milligrams": "mg",
    "microgram": "ug", "micrograms": "ug", "kilogram": "kg", "kilograms": "kg",
    "g/mol": "g/mol", "dalton": "g/mol", "daltons": "g/mol", "amu": "g/mol",
    "kg/mol": "kg/mol", "kilodalton": "kg/mol", "kilodaltons": "kg/mol",
    "mol/l": "mol/L", "molar": "mol/L",
    "mmol/l": "mmol/L", "millimolar": "mmol/L",
    "umol/l": "umol/L", "µmol/l": "umol/L", "μmol/l": "umol/L", "micromolar": "umol/L",
    "nmol/l": "nmol/L", "nanomolar": "nmol/L",
    "mol": "mol", "mmol": "mmol",
    "mol/kg": "mol/kg", "mmol/kg": "mmol/kg", "molal": "mol/kg",
    "g/l": "g/L", "gl-1": "g/L", "g/liter": "g/L", "mg/ml": "g/L", "mg/l": "mg/L",
    "°c": "Cel", "ºc": "Cel", "degc": "Cel", "celsius": "Cel", "cel": "Cel",
    "kelvin": "K",
    "millisecond": "ms", "milliseconds": "ms",
    "microsecond": "us", "microseconds": "us",
    "nanosecond": "ns", "nanoseconds": "ns",
    "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "min": "min", "mins": "min", "minute": "min", "minutes": "min",
    "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
    "day": "d", "days": "d",
    "enzymeunit": "[U]", "enzymeunits": "[U]",
    "siemens": "S", "millisiemens": "mS", "microsiemens": "uS", "megasiemens": "MS",
    "hartree": "[Eh]", "ha": "[Eh]", "eh": "[Eh]", "[eh]": "[Eh]",
    "ev": "eV", "electronvolt": "eV", "electronvolts": "eV",
    "kcal/mol": "kcal/mol", "kj/mol": "kJ/mol",
    "angstrom": "Ao", "angstroms": "Ao", "å": "Ao", "ao": "Ao", "ang": "Ao", "bohr": "[a0]",
    "ev/angstrom": "eV/Ao", "ev/å": "eV/Ao", "ev/ao": "eV/Ao",
    "hartree/bohr": "[Eh]/[a0]",
    "debye": "[D]", "debyes": "[D]", "[d]": "[D]",
    "bohr^3": "[a0]3", "a0^3": "[a0]3", "bohr3": "[a0]3", "bohr^2": "[a0]2", "a0^2": "[a0]2",
    "cal/molk": "cal/(mol.K)", "cal/(mol·k)": "cal/(mol.K)", "cal/(mol.k)": "cal/(mol.K)",
    "hertz": "Hz", "millihertz": "mHz", "kilohertz": "kHz", "megahertz": "MHz", "gigahertz": "GHz",
    "fps": "Hz",
    "nm": "nm", "nanometer": "nm", "nanometers": "nm",
    "cm-1": "/cm", "cm^-1": "/cm", "cm⁻¹": "/cm", "1/cm": "/cm", "/cm": "/cm",
    "wavenumber": "/cm", "ramanshift": "/cm", "ramanshift(cm^-1)": "/cm",
    "deg": "deg", "°": "deg", "degree": "deg", "degrees": "deg",
    "2theta": "deg", "2-theta": "deg", "deg2theta": "deg", "deg(2theta)": "deg",
    "rad": "rad", "radian": "rad", "radians": "rad",
    "m/z": "[m/z]", "mz": "[m/z]", "[m/z]": "[m/z]", "th": "[m/z]",
    "thomson": "[m/z]", "da/e": "[m/z]",
    "watt": "W", "watts": "W", "milliwatt": "mW", "milliwatts": "mW",
    "kilowatt": "kW", "megawatt": "MW",
    "db": "dB", "decibel": "dB", "decibels": "dB",
    "pascal": "Pa", "pascals": "Pa", "kilopascal": "kPa", "megapascal": "MPa",
    "bar": "bar", "mbar": "mbar", "millibar": "mbar", "atm": "atm",
    "volt": "V", "volts": "V", "millivolt": "mV", "millivolts": "mV",
    "ampere": "A", "amperes": "A", "milliampere": "mA", "milliamperes": "mA",
    "microampere": "uA", "microamperes": "uA",
    "ma/cm2": "mA/cm2", "ma/cm^2": "mA/cm2", "ma/cm²": "mA/cm2",
    "ohm": "Ohm", "ohms": "Ohm", "kilohm": "kOhm", "kiloohm": "kOhm", "kiloohms": "kOhm",
    "ml/min": "mL/min", "ul/s": "uL/s", "µl/s": "uL/s", "μl/s": "uL/s",
    "{counts}": "{counts}", "counts": "{counts}", "cnt": "{counts}",
    "{arb}": "{arb}", "a.u.": "{arb}", "au": "{arb}", "arb.units": "{arb}",
    "ppm": "[ppm]", "%": "%", "percent": "%", "percentage": "%",
    "rpm": "{rpm}", "xg": "{g-force}", "g-force": "{g-force}", "rcf": "{g-force}",
    "log(mol/l)": "[logS]", "logs": "[logS]", "log10(mol/l)": "[logS]", "[logs]": "[logS]",
    "logd": "[logD]", "logd7.4": "[logD]", "logd(ph7.4)": "[logD]", "[logd]": "[logD]",
    "ph": "[pH]", "[ph]": "[pH]",
    "absorbance": "1", "abs": "1",
    "1": "1", "": "1", "unitless": "1", "dimensionless": "1",
}

# Case-sensitive symbols (whitespace stripped, case preserved): checked before lowercasing.
_CASED = {
    "M": "mol/L", "mM": "mmol/L", "uM": "umol/L", "µM": "umol/L", "μM": "umol/L",
    "nM": "nmol/L", "pM": "pmol/L",
    "U": "[U]", "[U]": "[U]", "mU": "m[U]", "U/mL": "[U]/mL", "U/L": "[U]/L",
    "u": "g/mol", "Da": "g/mol", "kDa": "kg/mol",
    "d": "d", "D": "[D]",
    "s": "s", "S": "S",
    "ms": "ms", "mS": "mS", "MS": "MS",
    "us": "us", "µs": "us", "μs": "us",
    "uS": "uS", "µS": "uS", "μS": "uS",
    "ns": "ns",
    "Hz": "Hz", "mHz": "mHz", "kHz": "kHz", "MHz": "MHz", "GHz": "GHz",
    "W": "W", "mW": "mW", "kW": "kW", "MW": "MW",
    "Pa": "Pa", "mPa": "mPa", "kPa": "kPa", "MPa": "MPa",
    "V": "V", "mV": "mV",
    "A": "A", "mA": "mA", "uA": "uA", "µA": "uA", "μA": "uA",
    "mA/cm2": "mA/cm2", "mA/cm^2": "mA/cm2", "mA/cm²": "mA/cm2",
    "Ohm": "Ohm", "kOhm": "kOhm", "Ω": "Ohm", "kΩ": "kOhm",
    "mL/min": "mL/min", "uL/s": "uL/s", "µL/s": "uL/s", "μL/s": "uL/s",
    "C": "Cel", "K": "K",
    "mS/cm": "mS/cm", "mScm-1": "mS/cm", "mScm^-1": "mS/cm", "mS·cm-1": "mS/cm",
    "S/cm": "S/cm", "Scm-1": "S/cm", "Scm^-1": "S/cm",
    "S/m": "S/m", "Sm-1": "S/m", "Sm^-1": "S/m",
    "uS/cm": "uS/cm", "µS/cm": "uS/cm", "μS/cm": "uS/cm",
}
KNOWN = set(_ALIASES.values()) | set(_CASED.values())

# Physical dimensionality group per canonical unit code (used for batch dimensionality checks)
UNIT_DIMENSIONS: dict[str, str] = {
    "uL": "volume", "mL": "volume", "L": "volume", "nL": "volume",
    "g": "mass", "mg": "mass", "ug": "mass", "kg": "mass",
    "g/mol": "molar_mass", "kg/mol": "molar_mass",
    "mol/L": "molar_concentration", "mmol/L": "molar_concentration",
    "umol/L": "molar_concentration", "nmol/L": "molar_concentration",
    "pmol/L": "molar_concentration",
    "mol": "amount", "mmol": "amount",
    "mol/kg": "molality", "mmol/kg": "molality",
    "g/L": "mass_concentration", "mg/L": "mass_concentration",
    "Cel": "temperature", "K": "temperature",
    "ns": "time", "us": "time", "ms": "time", "s": "time", "min": "time", "h": "time", "d": "time",
    "[U]": "catalytic_activity", "m[U]": "catalytic_activity",
    "[U]/mL": "catalytic_concentration", "[U]/L": "catalytic_concentration",
    "S": "conductance", "mS": "conductance", "uS": "conductance", "MS": "conductance",
    "mS/cm": "conductivity", "S/cm": "conductivity", "S/m": "conductivity", "uS/cm": "conductivity",
    "[Eh]": "energy", "eV": "energy",
    "kcal/mol": "molar_energy", "kJ/mol": "molar_energy",
    "Ao": "length", "[a0]": "length", "nm": "length",
    "eV/Ao": "force", "[Eh]/[a0]": "force",
    "[D]": "electric_dipole",
    "[a0]3": "polarizability_volume",
    "[a0]2": "area",
    "cal/(mol.K)": "molar_heat_capacity",
    "Hz": "frequency", "mHz": "frequency", "kHz": "frequency", "MHz": "frequency", "GHz": "frequency",
    "/cm": "wavenumber",
    "deg": "angle", "rad": "angle",
    "[m/z]": "mass_to_charge",
    "W": "power", "mW": "power", "kW": "power", "MW": "power",
    "dB": "sound_level",
    "Pa": "pressure", "mPa": "pressure", "kPa": "pressure", "MPa": "pressure",
    "bar": "pressure", "mbar": "pressure", "atm": "pressure",
    "V": "electric_potential", "mV": "electric_potential",
    "A": "electric_current", "mA": "electric_current", "uA": "electric_current",
    "mA/cm2": "current_density",
    "Ohm": "electric_resistance", "kOhm": "electric_resistance",
    "mL/min": "volumetric_flow_rate", "uL/s": "volumetric_flow_rate",
    "{counts}": "count",
    "{arb}": "arbitrary",
    "[ppm]": "dimensionless", "%": "dimensionless", "1": "dimensionless",
    "{rpm}": "rotational_speed",
    "{g-force}": "acceleration",
    "[logS]": "log_solubility",
    "[logD]": "log_partition",
    "[pH]": "ph",
}

# (from, to) -> multiplicative factor for safe conversions
_FACTORS = {
    ("[Eh]", "eV"): 27.211386245988,
    ("eV", "[Eh]"): 1 / 27.211386245988,
    ("kcal/mol", "kJ/mol"): 4.184,
    ("kJ/mol", "kcal/mol"): 1 / 4.184,
    ("[Eh]", "kcal/mol"): 627.509474,
    ("mL", "uL"): 1000.0, ("uL", "mL"): 0.001, ("L", "mL"): 1000.0, ("mL", "L"): 0.001,
    ("[a0]", "Ao"): 0.529177210903, ("Ao", "[a0]"): 1 / 0.529177210903,
    ("[Eh]/[a0]", "eV/Ao"): 27.211386245988 / 0.529177210903,
    ("mS/cm", "S/m"): 0.1, ("S/m", "mS/cm"): 10.0,
    ("S/cm", "mS/cm"): 1000.0, ("mS/cm", "S/cm"): 0.001,
    ("mS/cm", "uS/cm"): 1000.0, ("uS/cm", "mS/cm"): 0.001,
    ("S", "mS"): 1000.0, ("mS", "S"): 0.001,
    ("mS", "uS"): 1000.0, ("uS", "mS"): 0.001,
    ("MS", "S"): 1_000_000.0, ("S", "MS"): 1e-6,
    ("deg", "rad"): math.pi / 180.0, ("rad", "deg"): 180.0 / math.pi,
    ("Hz", "mHz"): 1000.0, ("mHz", "Hz"): 0.001,
    ("kHz", "Hz"): 1000.0, ("Hz", "kHz"): 0.001,
    ("MHz", "Hz"): 1_000_000.0, ("Hz", "MHz"): 1e-6,
    ("GHz", "Hz"): 1_000_000_000.0, ("Hz", "GHz"): 1e-9,
    ("s", "ms"): 1000.0, ("ms", "s"): 0.001,
    ("s", "us"): 1_000_000.0, ("us", "s"): 1e-6,
    ("ms", "us"): 1000.0, ("us", "ms"): 0.001,
    ("min", "s"): 60.0, ("s", "min"): 1 / 60.0,
    ("h", "s"): 3600.0, ("s", "h"): 1 / 3600.0,
    ("h", "min"): 60.0, ("min", "h"): 1 / 60.0,
    ("d", "s"): 86400.0, ("s", "d"): 1 / 86400.0,
    ("d", "h"): 24.0, ("h", "d"): 1 / 24.0,
    ("d", "min"): 1440.0, ("min", "d"): 1 / 1440.0,
    ("W", "mW"): 1000.0, ("mW", "W"): 0.001,
    ("kW", "W"): 1000.0, ("W", "kW"): 0.001,
    ("MW", "W"): 1_000_000.0, ("W", "MW"): 1e-6,
    ("g/L", "mg/L"): 1000.0, ("mg/L", "g/L"): 0.001,
    ("V", "mV"): 1000.0, ("mV", "V"): 0.001,
    ("A", "mA"): 1000.0, ("mA", "A"): 0.001,
    ("mA", "uA"): 1000.0, ("uA", "mA"): 0.001,
    ("A", "uA"): 1_000_000.0, ("uA", "A"): 1e-6,
    ("kOhm", "Ohm"): 1000.0, ("Ohm", "kOhm"): 0.001,
    ("bar", "mbar"): 1000.0, ("mbar", "bar"): 0.001,
    ("mbar", "Pa"): 100.0, ("Pa", "mbar"): 0.01,
    ("kPa", "Pa"): 1000.0, ("Pa", "kPa"): 0.001,
    ("uL/s", "mL/min"): 0.06, ("mL/min", "uL/s"): 1.0 / 0.06,
}

# Pre-compiled regexes and direct O(1) lookup table for canonical codes and exact cased symbols
_WS_RE = re.compile(r"\s+")
_QTY_RE = re.compile(r"^([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*[: ]?\s*(.*)$")
_FAST_KNOWN_OR_CASED: dict[str, str] = {**_CASED, **{code: code for code in KNOWN}}


class UnitError(ValueError):
    pass


@lru_cache(maxsize=8192)
def _resolve_unit_str(raw: str) -> str | None:
    """Resolve an arbitrary unit string to its canonical code, or None if unknown."""
    if raw in KNOWN:
        return raw
    s = raw.strip()
    if s in KNOWN:
        return s
    no_ws = _WS_RE.sub("", s) if (" " in s or "\t" in s or "\n" in s or "\r" in s) else s
    # Fallback to full regex if any other Unicode whitespace remains
    if no_ws != s or not no_ws.isascii():
        no_ws = _WS_RE.sub("", s)
    if no_ws in _CASED:
        return _CASED[no_ws]
    if no_ws in KNOWN:
        return no_ws
    key = no_ws.lower()
    return _ALIASES.get(key)


def to_code(raw: str, strict: bool = True) -> str:
    """Map a raw unit string to its canonical code. Unknown -> UnitError (strict) or raw."""
    if type(raw) is str:
        fast = _FAST_KNOWN_OR_CASED.get(raw)
        if fast is not None:
            return fast
        code = _resolve_unit_str(raw)
        if code is not None:
            return code
        if strict:
            raise UnitError(f"unknown unit: {raw!r}")
        return raw

    code = _resolve_unit_str(str(raw))
    if code is not None:
        return code
    if strict:
        raise UnitError(f"unknown unit: {raw!r}")
    return raw


def is_known(code: str) -> bool:
    return code in KNOWN


def dimension_of(unit: str, strict: bool = False) -> str | None:
    """Return the physical dimension group for `unit` (raw or canonical), or None if unknown."""
    code = to_code(unit, strict=strict)
    return UNIT_DIMENSIONS.get(code)


def compatible_units(u1: str, u2: str) -> bool:
    """Return True if two raw/canonical units share a known physical dimension."""
    d1 = dimension_of(u1, strict=False)
    return d1 is not None and d1 == dimension_of(u2, strict=False)


def parse_quantity(text: str, strict: bool = True):
    """Parse '25:microliter' (Autoprotocol) or '25 uL' into (value, code, raw_unit)."""
    s = text.strip() if type(text) is str else str(text).strip()
    m = _QTY_RE.match(s)
    if not m:
        raise UnitError(f"cannot parse quantity: {s!r}")
    value, raw_unit = float(m.group(1)), m.group(2).strip()
    return value, to_code(raw_unit, strict=strict), raw_unit


# Conversion opcodes: 0 = identity, 1 = scale, 2 = Cel->K (+273.15), 3 = K->Cel (-273.15)
@lru_cache(maxsize=4096)
def _resolve_conversion(src: str, dst: str) -> tuple[str, str, int, float]:
    src_code, dst_code = to_code(src), to_code(dst)
    if src_code == dst_code:
        return src_code, dst_code, 0, 1.0
    if (src_code, dst_code) == ("Cel", "K"):
        return src_code, dst_code, 2, 273.15
    if (src_code, dst_code) == ("K", "Cel"):
        return src_code, dst_code, 3, -273.15
    factor = _FACTORS.get((src_code, dst_code))
    if factor is not None:
        return src_code, dst_code, 1, factor
    raise UnitError(f"no conversion {src} -> {dst}")


def convert(value: float, src: str, dst: str) -> float:
    """Convert between supported unit pairs. Raises UnitError for unsupported pairs."""
    _, _, op, param = _resolve_conversion(src, dst)
    if op == 0:
        return value
    if op == 1:
        return value * param
    if op == 2:
        return value + 273.15
    return value - 273.15


def convert_array(values, src: str, dst: str) -> np.ndarray:
    """Vectorized float64 SIMD unit conversion over a 1D/ND array of values."""
    arr = np.asarray(values, dtype=np.float64)
    _, _, op, param = _resolve_conversion(src, dst)
    if op == 0:
        return arr.copy()
    if op == 1:
        return arr * param
    if op == 2:
        return arr + 273.15
    return arr - 273.15


def normalize_unit_column(raw_units, strict: bool = False) -> list[str]:
    """Batch-normalize a sequence of unit strings via unique-value dictionary dispatch."""
    local_map: dict = {}
    out: list[str] = []
    append = out.append
    get = local_map.get
    for u in raw_units:
        code = get(u)
        if code is None:
            code = to_code(u, strict=strict)
            local_map[u] = code
        append(code)
    return out


def convert_quantity(q, dst: str):
    """Return a copy of Quantity `q` converted to canonical unit `dst`, propagating uncertainty."""
    from .schema import Quantity, Uncertainty

    src_code, dst_code, op, param = _resolve_conversion(q.unit, dst)
    raw_str = q.raw_unit_str or q.unit
    if op == 0:
        unc_copy = (
            Uncertainty.model_construct(
                kind=q.uncertainty.kind,
                std=q.uncertainty.std,
                low=q.uncertainty.low,
                high=q.uncertainty.high,
                n=q.uncertainty.n,
                method=q.uncertainty.method,
            )
            if q.uncertainty is not None
            else None
        )
        return Quantity.model_construct(
            value=q.value, unit=dst_code, raw_unit_str=raw_str, uncertainty=unc_copy
        )

    if q.value is None:
        val = None
    elif op == 1:
        val = q.value * param
    elif op == 2:
        val = q.value + 273.15
    else:
        val = q.value - 273.15

    unc = None
    if q.uncertainty is not None:
        u0 = q.uncertainty
        if op in (2, 3):
            # Temperature interval width (std) is invariant between Celsius and Kelvin; bounds shift.
            low = (u0.low + 273.15 if op == 2 else u0.low - 273.15) if u0.low is not None else None
            high = (u0.high + 273.15 if op == 2 else u0.high - 273.15) if u0.high is not None else None
            std = u0.std
        else:
            std = u0.std * abs(param) if u0.std is not None else None
            low = u0.low * param if u0.low is not None else None
            high = u0.high * param if u0.high is not None else None
        unc = Uncertainty.model_construct(
            kind=u0.kind, std=std, low=low, high=high, n=u0.n, method=u0.method
        )

    return Quantity.model_construct(
        value=val, unit=dst_code, raw_unit_str=raw_str, uncertainty=unc
    )


def unit_cache_info() -> dict[str, dict]:
    """Return LRU cache statistics for unit string and conversion dispatch."""
    u_info = _resolve_unit_str.cache_info()
    c_info = _resolve_conversion.cache_info()
    return {
        "resolve_unit_str": {
            "hits": u_info.hits,
            "misses": u_info.misses,
            "currsize": u_info.currsize,
            "maxsize": u_info.maxsize,
        },
        "resolve_conversion": {
            "hits": c_info.hits,
            "misses": c_info.misses,
            "currsize": c_info.currsize,
            "maxsize": c_info.maxsize,
        },
    }


def clear_unit_caches() -> None:
    """Clear internal LRU caches for unit string and conversion resolution."""
    _resolve_unit_str.cache_clear()
    _resolve_conversion.cache_clear()
