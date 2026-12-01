from pathlib import Path
from typing import Literal
import pandas as pd
import requests
from causal_uplift.config import DATA_RAW_DIR, HILLSTROM_FILENAME, HILLSTROM_URLS

TreatmentArm = Literal["Mens E-Mail", "Womens E-Mail", "Any E-Mail"]
CONTROL_SEGMENT = "No E-Mail"
VALID_SEGMENTS = {"Mens E-Mail", "Womens E-Mail", CONTROL_SEGMENT}

NUM_FEATURES = ("recency", "history", "mens", "womens", "newbie")
CAT_FEATURES = ("zip_code", "channel")
FEATURE_COLS = NUM_FEATURES + CAT_FEATURES
OUTCOME_COLS = ("visit", "conversion", "spend")
REQUIRED_COLUMNS = set(FEATURE_COLS) | set(OUTCOME_COLS) | {"history_segment", "segment"}


def download_hillstrom(
    dest: Path = DATA_RAW_DIR / HILLSTROM_FILENAME, force: bool = False
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000 and not force:
        return dest

    errors: list[str] = []
    for url in HILLSTROM_URLS:
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            if len(resp.content) < 1_000_000 or b"recency,history_segment" not in resp.content[:200]:
                raise ValueError(f"Unexpected payload from {url} ({len(resp.content)} bytes)")
            dest.write_bytes(resp.content)
            return dest
        except Exception as exc:
            errors.append(f"{url} -> {exc}")
    raise RuntimeError("Failed to download Hillstrom dataset:\n" + "\n".join(errors))


def validate_hillstrom(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required Hillstrom columns: {sorted(missing)}")
    if df.isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        raise ValueError(f"Unexpected NaN values in columns: {bad}")
    unknown_arms = set(df["segment"].unique()) - VALID_SEGMENTS
    if unknown_arms:
        raise ValueError(f"Unknown treatment segments: {sorted(unknown_arms)}")
    for col in ("visit", "conversion", "mens", "womens", "newbie"):
        if not set(df[col].unique()).issubset({0, 1}):
            raise ValueError(f"Column '{col}' must be binary {{0, 1}}")


def load_hillstrom(
    path: Path = DATA_RAW_DIR / HILLSTROM_FILENAME, auto_download: bool = True
) -> pd.DataFrame:
    if not path.exists():
        if not auto_download:
            raise FileNotFoundError(f"Dataset not found at {path}")
        download_hillstrom(path)
    df = pd.read_csv(path)
    validate_hillstrom(df)
    return df


def prepare_binary_rct(
    df: pd.DataFrame, treatment_arm: TreatmentArm = "Any E-Mail"
) -> pd.DataFrame:
    """Slice a clean binary RCT frame with explicit 0/1 'treatment' indicator."""
    validate_hillstrom(df)
    if treatment_arm == "Any E-Mail":
        out = df.copy()
        out["treatment"] = (out["segment"] != CONTROL_SEGMENT).astype(int)
    else:
        out = df.loc[df["segment"].isin([treatment_arm, CONTROL_SEGMENT])].copy()
        out["treatment"] = (out["segment"] == treatment_arm).astype(int)
    return out.reset_index(drop=True)
