"""CII RT-153 Appendix F & D dataset loader and feature encoder."""

from __future__ import annotations

import numpy as np
import pandas as pd

INFLATION_FACTOR_2026: float = (1.0 + 0.03) ** 25
COST_ANCHOR_2026: float = 10.0 * INFLATION_FACTOR_2026

SECTOR_RISK_MAP: dict[str, float] = {
    "Chemical Plant": 1.25,
    "Oil/Gas": 1.25,
    "Power Plant": 1.00,
    "Paper Plant": 1.00,
    "Food Processing": 1.00,
    "Mfg Facility": 1.00,
    "Steel/Alum": 1.00,
    "Transportation": 0.80,
}

RAW_CRAFT_WEIGHTS: dict[str, float] = {
    "Piping": 1.83,
    "Electrical & Instrumentation": 1.10,
    "Equipment Installation": 0.90,
    "Civil": 0.70,
    "Structural": 0.70,
    "Other Crafts": 0.60,
}

_APPENDIX_F_RECORDS: list[dict] = [
    {"id": 1, "state": "TX", "sector": "Chemical Plant", "cost_2001": 36.5, "engr_comp": "61-80%", "engr_val": 0.70, "rework_pct": 1.2, "cost_growth": -12.3},
    {"id": 2, "state": "TX", "sector": "Chemical Plant", "cost_2001": 145.0, "engr_comp": "41-60%", "engr_val": 0.50, "rework_pct": 1.0, "cost_growth": -6.9},
    {"id": 3, "state": "FL", "sector": "Paper Plant", "cost_2001": 47.8, "engr_comp": "41-60%", "engr_val": 0.50, "rework_pct": 7.0, "cost_growth": -14.9},
    {"id": 4, "state": "non-US", "sector": "Chemical Plant", "cost_2001": 125.0, "engr_comp": "<20%", "engr_val": 0.10, "rework_pct": 13.6, "cost_growth": 20.0},
    {"id": 5, "state": "TX", "sector": "Oil/Gas", "cost_2001": 0.7, "engr_comp": ">95%", "engr_val": 0.98, "rework_pct": 1.0, "cost_growth": -6.9},
    {"id": 6, "state": "TX", "sector": "Oil/Gas", "cost_2001": 0.8, "engr_comp": "41-60%", "engr_val": 0.50, "rework_pct": 5.5, "cost_growth": -2.5},
    {"id": 7, "state": "TX", "sector": "Oil/Gas", "cost_2001": 4.2, "engr_comp": ">95%", "engr_val": 0.98, "rework_pct": 2.0, "cost_growth": -28.6},
    {"id": 8, "state": "LA", "sector": "Oil/Gas", "cost_2001": 4.4, "engr_comp": ">95%", "engr_val": 0.98, "rework_pct": 3.6, "cost_growth": 7.5},
    {"id": 9, "state": "LA", "sector": "Oil/Gas", "cost_2001": 7.5, "engr_comp": ">95%", "engr_val": 0.98, "rework_pct": 4.0, "cost_growth": 5.5},
    {"id": 10, "state": "LA", "sector": "Oil/Gas", "cost_2001": 7.8, "engr_comp": ">95%", "engr_val": 0.98, "rework_pct": 25.0, "cost_growth": 3.5},
    {"id": 11, "state": "TX", "sector": "Power Plant", "cost_2001": 151.4, "engr_comp": "21-40%", "engr_val": 0.30, "rework_pct": 1.0, "cost_growth": 0.7},
    {"id": 12, "state": "LA", "sector": "Chemical Plant", "cost_2001": 0.3, "engr_comp": ">95%", "engr_val": 0.98, "rework_pct": 6.9, "cost_growth": -39.8},
    {"id": 13, "state": "LA", "sector": "Chemical Plant", "cost_2001": 0.5, "engr_comp": ">95%", "engr_val": 0.98, "rework_pct": 0.9, "cost_growth": -6.0},
    {"id": 14, "state": "LA", "sector": "Chemical Plant", "cost_2001": 0.5, "engr_comp": "81-95%", "engr_val": 0.88, "rework_pct": 3.5, "cost_growth": 1.2},
    {"id": 15, "state": "LA", "sector": "Chemical Plant", "cost_2001": 2.8, "engr_comp": "61-80%", "engr_val": 0.70, "rework_pct": 1.3, "cost_growth": -6.6},
    {"id": 16, "state": "LA", "sector": "Chemical Plant", "cost_2001": 17.8, "engr_comp": ">95%", "engr_val": 0.98, "rework_pct": 5.7, "cost_growth": -15.0},
    {"id": 17, "state": "TX", "sector": "Oil/Gas", "cost_2001": 26.3, "engr_comp": ">95%", "engr_val": 0.98, "rework_pct": 4.5, "cost_growth": -8.7},
    {"id": 18, "state": "TX", "sector": "Steel/Alum", "cost_2001": 4.6, "engr_comp": "21-40%", "engr_val": 0.30, "rework_pct": 0.5, "cost_growth": 10.9},
    {"id": 19, "state": "MN", "sector": "Power Plant", "cost_2001": 25.0, "engr_comp": "21-40%", "engr_val": 0.30, "rework_pct": 7.0, "cost_growth": 43.2},
    {"id": 22, "state": "TX", "sector": "Chemical Plant", "cost_2001": 43.3, "engr_comp": "61-80%", "engr_val": 0.70, "rework_pct": 4.0, "cost_growth": -4.5},
    {"id": 23, "state": "WV", "sector": "Chemical Plant", "cost_2001": 171.0, "engr_comp": "41-60%", "engr_val": 0.50, "rework_pct": 0.5, "cost_growth": -1.8},
    {"id": 24, "state": "TX", "sector": "Chemical Plant", "cost_2001": 149.5, "engr_comp": "21-40%", "engr_val": 0.30, "rework_pct": 6.0, "cost_growth": -6.4},
    {"id": 25, "state": "LA", "sector": "Chemical Plant", "cost_2001": 17.0, "engr_comp": "61-80%", "engr_val": 0.70, "rework_pct": 8.9, "cost_growth": 9.4},
    {"id": 26, "state": "IL", "sector": "Transportation", "cost_2001": 71.3, "engr_comp": "<20%", "engr_val": 0.10, "rework_pct": 1.1, "cost_growth": 17.8},
    {"id": 27, "state": "PA", "sector": "Chemical Plant", "cost_2001": 2.2, "engr_comp": "81-95%", "engr_val": 0.88, "rework_pct": 0.9, "cost_growth": 16.0},
    {"id": 33, "state": "CA", "sector": "Mfg Facility", "cost_2001": 0.7, "engr_comp": "21-40%", "engr_val": 0.30, "rework_pct": 6.0, "cost_growth": 6.0},
    {"id": 34, "state": "non-US", "sector": "Power Plant", "cost_2001": 15.4, "engr_comp": "41-60%", "engr_val": 0.50, "rework_pct": 7.5, "cost_growth": 8.4},
    {"id": 36, "state": "TX", "sector": "Chemical Plant", "cost_2001": 76.3, "engr_comp": "21-40%", "engr_val": 0.30, "rework_pct": 0.7, "cost_growth": 1.0},
    {"id": 37, "state": "GA", "sector": "Paper Plant", "cost_2001": 11.0, "engr_comp": "<20%", "engr_val": 0.10, "rework_pct": 1.6, "cost_growth": -6.8},
    {"id": 38, "state": "OH", "sector": "Food Processing", "cost_2001": 210.0, "engr_comp": "21-40%", "engr_val": 0.30, "rework_pct": 12.0, "cost_growth": 33.3},
    {"id": 39, "state": "IA", "sector": "Mfg Facility", "cost_2001": 2.0, "engr_comp": ">95%", "engr_val": 0.98, "rework_pct": 4.0, "cost_growth": -15.0},
    {"id": 40, "state": "NC", "sector": "Mfg Facility", "cost_2001": 18.5, "engr_comp": "61-80%", "engr_val": 0.70, "rework_pct": 22.0, "cost_growth": 10.8},
    {"id": 41, "state": "WY", "sector": "Oil/Gas", "cost_2001": 87.7, "engr_comp": "<20%", "engr_val": 0.10, "rework_pct": 3.0, "cost_growth": 1.6},
    {"id": 42, "state": "TX", "sector": "Chemical Plant", "cost_2001": 116.0, "engr_comp": "21-40%", "engr_val": 0.30, "rework_pct": 5.0, "cost_growth": 22.2},
    {"id": 43, "state": "PA", "sector": "Steel/Alum", "cost_2001": 5.8, "engr_comp": ">95%", "engr_val": 0.98, "rework_pct": 7.0, "cost_growth": -1.7},
    {"id": 44, "state": "AL", "sector": "Steel/Alum", "cost_2001": 52.7, "engr_comp": "41-60%", "engr_val": 0.50, "rework_pct": 1.0, "cost_growth": 0.0},
    {"id": 46, "state": "AL", "sector": "Chemical Plant", "cost_2001": 6.8, "engr_comp": "5%", "engr_val": 0.05, "rework_pct": 12.0, "cost_growth": -26.3},
    {"id": 47, "state": "MN", "sector": "Mfg Facility", "cost_2001": 24.0, "engr_comp": "10%", "engr_val": 0.10, "rework_pct": 6.0, "cost_growth": -12.5},
    {"id": 48, "state": "IL", "sector": "Chemical Plant", "cost_2001": 1.0, "engr_comp": "60%", "engr_val": 0.60, "rework_pct": 9.0, "cost_growth": 4.1},
    {"id": 50, "state": "MO", "sector": "Food Processing", "cost_2001": 1.6, "engr_comp": "0%", "engr_val": 0.00, "rework_pct": 11.0, "cost_growth": 11.2},
    {"id": 52, "state": "CO", "sector": "Food Processing", "cost_2001": 12.5, "engr_comp": "22%", "engr_val": 0.22, "rework_pct": 2.0, "cost_growth": 20.0},
    {"id": 53, "state": "TX", "sector": "Food Processing", "cost_2001": 1.0, "engr_comp": "80%", "engr_val": 0.80, "rework_pct": 4.4, "cost_growth": 71.8},
    {"id": 56, "state": "Singapore", "sector": "Mfg Facility", "cost_2001": 107.3, "engr_comp": "32%", "engr_val": 0.32, "rework_pct": 0.7, "cost_growth": 4.4},
    {"id": 57, "state": "Singapore", "sector": "Mfg Facility", "cost_2001": 169.7, "engr_comp": "58.5%", "engr_val": 0.585, "rework_pct": 0.2, "cost_growth": -7.5},
    {"id": 58, "state": "IL", "sector": "Oil/Gas", "cost_2001": 24.0, "engr_comp": "70%", "engr_val": 0.70, "rework_pct": 6.5, "cost_growth": -12.5},
    {"id": 62, "state": "LA", "sector": "Oil/Gas", "cost_2001": 15.5, "engr_comp": "60%", "engr_val": 0.60, "rework_pct": 2.7, "cost_growth": -1.3},
    {"id": 63, "state": "LA", "sector": "Oil/Gas", "cost_2001": 15.8, "engr_comp": "70%", "engr_val": 0.70, "rework_pct": 0.7, "cost_growth": 1.2},
    {"id": 65, "state": "LA", "sector": "Oil/Gas", "cost_2001": 16.9, "engr_comp": "75%", "engr_val": 0.75, "rework_pct": 1.9, "cost_growth": 7.7},
    {"id": 73, "state": "WV", "sector": "Chemical Plant", "cost_2001": 73.0, "engr_comp": "60%", "engr_val": 0.60, "rework_pct": 3.0, "cost_growth": 5.5},
    {"id": 74, "state": "SC", "sector": "Chemical Plant", "cost_2001": 87.5, "engr_comp": "65%", "engr_val": 0.65, "rework_pct": 8.0, "cost_growth": 4.9},
    {"id": 75, "state": "AL", "sector": "Mfg Facility", "cost_2001": 48.0, "engr_comp": "90%", "engr_val": 0.90, "rework_pct": 3.3, "cost_growth": 22.3},
    {"id": 76, "state": "TX", "sector": "Chemical Plant", "cost_2001": 1.3, "engr_comp": "10%", "engr_val": 0.10, "rework_pct": 0.6, "cost_growth": 1.5},
    {"id": 77, "state": "AL", "sector": "Steel/Alum", "cost_2001": 38.4, "engr_comp": "50%", "engr_val": 0.50, "rework_pct": 1.5, "cost_growth": -6.9},
    {"id": 78, "state": "AL", "sector": "Steel/Alum", "cost_2001": 10.2, "engr_comp": "50%", "engr_val": 0.50, "rework_pct": 1.1, "cost_growth": 1.5},
    {"id": 79, "state": "LA", "sector": "Chemical Plant", "cost_2001": 0.9, "engr_comp": "0%", "engr_val": 0.00, "rework_pct": 2.4, "cost_growth": -3.2},
    {"id": 80, "state": "LA", "sector": "Chemical Plant", "cost_2001": 9.9, "engr_comp": "5%", "engr_val": 0.05, "rework_pct": 0.7, "cost_growth": -17.6},
    {"id": 81, "state": "LA", "sector": "Chemical Plant", "cost_2001": 1.1, "engr_comp": "0%", "engr_val": 0.00, "rework_pct": 11.6, "cost_growth": 3.7},
    {"id": 83, "state": "IN", "sector": "Steel/Alum", "cost_2001": 1.2, "engr_comp": "5%", "engr_val": 0.05, "rework_pct": 2.0, "cost_growth": -11.2},
    {"id": 86, "state": "LA", "sector": "Chemical Plant", "cost_2001": 4.0, "engr_comp": "50%", "engr_val": 0.50, "rework_pct": 4.0, "cost_growth": 50.0},
    {"id": 88, "state": "OH", "sector": "Steel/Alum", "cost_2001": 16.1, "engr_comp": "20%", "engr_val": 0.20, "rework_pct": 3.0, "cost_growth": -18.6},
    {"id": 90, "state": "PA", "sector": "Power Plant", "cost_2001": 10.0, "engr_comp": "0%", "engr_val": 0.00, "rework_pct": 13.0, "cost_growth": -4.5},
    {"id": 94, "state": "PA", "sector": "Power Plant", "cost_2001": 8.4, "engr_comp": "5%", "engr_val": 0.05, "rework_pct": 13.0, "cost_growth": 13.8},
    {"id": 95, "state": "Ontario", "sector": "Power Plant", "cost_2001": 4.8, "engr_comp": "15%", "engr_val": 0.15, "rework_pct": 0.4, "cost_growth": -0.5},
    {"id": 96, "state": "TX", "sector": "Oil/Gas", "cost_2001": 109.4, "engr_comp": "47%", "engr_val": 0.47, "rework_pct": 1.2, "cost_growth": -4.4},
    {"id": 101, "state": "TX", "sector": "Chemical Plant", "cost_2001": 9.7, "engr_comp": "40%", "engr_val": 0.40, "rework_pct": 6.0, "cost_growth": -2.9},
    {"id": 103, "state": "LA", "sector": "Chemical Plant", "cost_2001": 62.1, "engr_comp": "50%", "engr_val": 0.50, "rework_pct": 5.3, "cost_growth": 65.6},
    {"id": 106, "state": "LA", "sector": "Chemical Plant", "cost_2001": 39.5, "engr_comp": "60%", "engr_val": 0.60, "rework_pct": 4.8, "cost_growth": 31.6},
    {"id": 107, "state": "LA", "sector": "Transportation", "cost_2001": 25.0, "engr_comp": "0%", "engr_val": 0.00, "rework_pct": 0.1, "cost_growth": -32.0},
    {"id": 108, "state": "TX", "sector": "Mfg Facility", "cost_2001": 13.8, "engr_comp": "70%", "engr_val": 0.70, "rework_pct": 17.0, "cost_growth": 18.1},
    {"id": 109, "state": "AL", "sector": "Steel/Alum", "cost_2001": 8.6, "engr_comp": "5%", "engr_val": 0.05, "rework_pct": 3.6, "cost_growth": -3.3},
    {"id": 110, "state": "AL", "sector": "Steel/Alum", "cost_2001": 4.5, "engr_comp": "15%", "engr_val": 0.15, "rework_pct": 8.0, "cost_growth": -11.3},
    {"id": 114, "state": "LA", "sector": "Chemical Plant", "cost_2001": 2.8, "engr_comp": "0%", "engr_val": 0.00, "rework_pct": 1.8, "cost_growth": -6.6},
    {"id": 115, "state": "LA", "sector": "Chemical Plant", "cost_2001": 1.1, "engr_comp": "0%", "engr_val": 0.00, "rework_pct": 0.9, "cost_growth": -4.4},
    {"id": 116, "state": "MS", "sector": "Chemical Plant", "cost_2001": 63.5, "engr_comp": "30%", "engr_val": 0.30, "rework_pct": 1.8, "cost_growth": -15.0},
    {"id": 117, "state": "MS", "sector": "Chemical Plant", "cost_2001": 237.2, "engr_comp": "40%", "engr_val": 0.40, "rework_pct": 2.0, "cost_growth": -9.7},
    {"id": 118, "state": "TX", "sector": "Chemical Plant", "cost_2001": 229.0, "engr_comp": "40%", "engr_val": 0.40, "rework_pct": 1.0, "cost_growth": -13.1},
    {"id": 127, "state": "TX", "sector": "Oil/Gas", "cost_2001": 298.0, "engr_comp": "90%", "engr_val": 0.90, "rework_pct": 3.0, "cost_growth": 51.0},
    {"id": 129, "state": "TX", "sector": "Steel/Alum", "cost_2001": 205.0, "engr_comp": "80%", "engr_val": 0.80, "rework_pct": 6.0, "cost_growth": 7.8},
    {"id": 137, "state": "TX", "sector": "Chemical Plant", "cost_2001": 0.5, "engr_comp": "40%", "engr_val": 0.40, "rework_pct": 0.6, "cost_growth": 66.0},
    {"id": 152, "state": "CA", "sector": "Oil/Gas", "cost_2001": 21.0, "engr_comp": "40%", "engr_val": 0.40, "rework_pct": 0.75, "cost_growth": 1.9},
]


def load_cii_rt153_dataframe() -> pd.DataFrame:
    """Return the 80-project CII RT-153 Appendix F dataset escalated to 2026 USD.

    Returns
    -------
    pd.DataFrame
        DataFrame with escalated `cost_2026`, `log_cost_2026`, `sector_risk`,
        continuous `rework_pct`, and binary `high_rework` (>= 5.0%).
    """
    df = pd.DataFrame(_APPENDIX_F_RECORDS)
    df["cost_2026"] = (df["cost_2001"] * INFLATION_FACTOR_2026).round(2)
    df["log_cost_2026"] = np.log(df["cost_2026"])
    df["sector_risk"] = df["sector"].map(SECTOR_RISK_MAP)
    df["high_rework"] = (df["rework_pct"] >= 5.0).astype(int)
    return df


def load_cii_features_targets(
    task: str = "regression",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return numeric feature matrix X and target vector y for CII RT-153.

    Parameters
    ----------
    task : {"regression", "classification"}, default="regression"
        If "regression", `y` is continuous `rework_pct`.
        If "classification", `y` is binary `high_rework` (`rework_pct >= 5.0`).

    Returns
    -------
    X : np.ndarray of shape (80, 3)
        Columns: `[engr_val, sector_risk, log_cost_2026]`.
    y : np.ndarray of shape (80,)
        Target array.
    feature_names : list[str]
        Names of the three feature columns.
    """
    if task not in {"regression", "classification"}:
        raise ValueError(f"task must be 'regression' or 'classification', got {task!r}.")

    df = load_cii_rt153_dataframe()
    feature_names = ["engr_val", "sector_risk", "log_cost_2026"]
    X = df[feature_names].to_numpy(dtype=np.float64)
    y = (
        df["rework_pct"].to_numpy(dtype=np.float64)
        if task == "regression"
        else df["high_rework"].to_numpy(dtype=np.int64)
    )
    return X, y, feature_names
