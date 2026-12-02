"""Подготовка исходных объявлений для обучения и прогноза."""
import pandas as pd
import numpy as np

NUMERIC = ["year", "km_driven", "mileage", "engine", "max_power"]
CATEGORIES = ["fuel", "seller_type", "transmission", "owner"]
FEATURES = NUMERIC + CATEGORIES + ["seats"]
UNITS = {"mileage": r"(?:kmpl|km/kg)", "engine": "cc", "max_power": "bhp"}


def clean_units(frame):
    result = frame.drop(columns="torque", errors="ignore").copy()
    for col, unit in UNITS.items():
        values = result[col].astype("string").str.strip().str.lower()
        number = values.str.extract(r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:" + unit + r")?$", expand=False)
        result[col] = pd.to_numeric(number, errors="coerce").astype(float)
    return result


def prepare_input(frame):
    missing = [col for col in FEATURES if col not in frame]
    if missing:
        raise ValueError("Отсутствуют столбцы " + ", ".join(missing))
    result = clean_units(frame[FEATURES])
    for col in NUMERIC + ["seats"]:
        values = pd.to_numeric(result[col], errors="coerce").astype(float)
        source = frame[col].astype("string").str.strip().str.lower()
        empty = source.isna() | source.eq("")
        if col in UNITS:
            empty |= source.str.fullmatch(UNITS[col], na=False)
        invalid = ~empty & (~np.isfinite(values) | values.isna())
        if invalid.any():
            pos = int(np.flatnonzero(invalid.to_numpy(dtype=bool))[0]) + 1
            raise ValueError(f"Проверьте поле {col} в записи {pos}.")
        result[col] = values
    for col in CATEGORIES:
        result[col] = result[col].astype("string").str.strip().replace("", pd.NA).astype(object)
        result[col] = result[col].where(result[col].notna(), np.nan)
    return result
