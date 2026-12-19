#! python3

import re
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
SOURCE_XLSX = ROOT_DIR / "data" / "213.xlsx"
OUT_213 = ROOT_DIR / "data" / "213" / "bath_213.csv"
OUT_215 = ROOT_DIR / "data" / "215" / "bath_215.csv"

INVALID_COMMENTS_213 = (
    "פסולה",
    "לא התווסף",
    "ללא ערבוב",
    "לא בוצע",
    "לא עבדה",
    "תקלה",
)
PH_BALANCE_KEYWORDS = ("איזון PH", "אזון PH", "תיקון PH", "איזון pH")

YEAR_FIXES_213: dict[int, int] = {
    2009: 2019,
    2010: 2020,
    2012: 2023,
    2004: 2024,
    2006: 2026,
}


def _parse_datetime(raw_date: Any, raw_time: Any) -> datetime | None:
    if isinstance(raw_date, datetime):
        dt_date = raw_date.date()
    elif isinstance(raw_date, date):
        dt_date = raw_date
    elif isinstance(raw_date, str):
        first_line = raw_date.strip().split("\n")[0]
        parsed_date: date | None = None
        for fmt in ("%d/%m/%y", "%d/%m/%Y"):
            try:
                parsed_date = datetime.strptime(first_line, fmt).date()
                break
            except ValueError:
                continue
        if parsed_date is None:
            return None
        dt_date = parsed_date
    else:
        return None

    if isinstance(raw_time, time):
        dt_time = raw_time
    elif isinstance(raw_time, datetime):
        dt_time = raw_time.time()
    elif isinstance(raw_time, str):
        cleaned = raw_time.strip().replace(".", ":")
        try:
            dt_time = datetime.strptime(cleaned, "%H:%M").time()
        except ValueError:
            dt_time = time(0, 0)
    else:
        dt_time = time(0, 0)

    return datetime.combine(dt_date, dt_time)


def _to_float(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return float("nan")


def _parse_number(value: Any) -> float:
    """Parse numeric cells and unit-suffixed strings like '3l' or '158720 m2'."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.replace(",", "")
        match = re.search(r"(\d+(?:\.\d+)?)", cleaned)
        if match:
            return float(match.group(1))
    return float("nan")


def _has_marker(value: Any) -> float:
    return 1.0 if (value is not None and str(value).strip() != "") else 0.0


def _merge_same_day_dose(df: pd.DataFrame, target_cols: list[str]) -> pd.DataFrame:
    """Merge measurement-only rows followed by an action row on the same day."""
    keep_rows: list[int] = []
    df = df.copy().reset_index(drop=True)
    i = 0
    while i < len(df):
        if i + 1 < len(df):
            cur = df.iloc[i]
            nxt = df.iloc[i + 1]
            same_day = cur["dt"].date() == nxt["dt"].date()
            cur_has_action = any(float(cur[col]) > 0.0 for col in target_cols)
            nxt_has_action = any(float(nxt[col]) > 0.0 for col in target_cols)
            if same_day and not cur_has_action and nxt_has_action:
                # Skip duplicate pre-action snapshot; nxt already carries its state.
                i += 1
                continue
        keep_rows.append(i)
        i += 1
    return df.iloc[keep_rows].reset_index(drop=True)


def prepare_213(workbook: openpyxl.Workbook) -> pd.DataFrame:
    ws = workbook["213"]
    seen: set[tuple[Any, ...]] = set()
    rows: list[dict[str, Any]] = []

    for r in range(3, ws.max_row + 1):
        raw = tuple(ws.cell(r, c).value for c in range(1, ws.max_column + 1))
        if all(v is None for v in raw) or raw in seen:
            continue
        seen.add(raw)

        comment = f"{raw[3] or ''} {raw[4] or ''}".strip()
        is_bath_change = _has_marker(raw[16])
        is_cube_change = _has_marker(raw[14])
        is_filter_change = _has_marker(raw[17])

        # Keep bath/cube change rows even if a lab test note marked the row invalid.
        if (
            is_bath_change == 0.0
            and is_cube_change == 0.0
            and any(kw in comment for kw in INVALID_COMMENTS_213)
        ):
            continue
        if "biocide" in str(raw[12] or "").lower():
            continue

        dt = _parse_datetime(raw[1], raw[2])
        if dt is None:
            continue
        if dt.year in YEAR_FIXES_213:
            dt = dt.replace(year=YEAR_FIXES_213[dt.year])
        elif dt.year < 2018 or dt.year > 2026:
            continue

        ph_balance = 1.0 if any(kw in comment for kw in PH_BALANCE_KEYWORDS) else 0.0
        dose_l = _to_float(raw[13])
        dose_s = _to_float(raw[12])
        # Exclude fresh bath makeup (150 L) from routine dosing targets.
        if is_bath_change == 1.0 or (not np.isnan(dose_l) and dose_l >= 100.0):
            dose_l = 0.0
            dose_s = 0.0
        else:
            dose_l = 0.0 if np.isnan(dose_l) else dose_l
            dose_s = dose_l * 180.0 if (np.isnan(dose_s) and dose_l > 0.0) else (0.0 if np.isnan(dose_s) else dose_s)

        ph_lab = _to_float(raw[9])
        if not np.isnan(ph_lab) and (ph_lab < 2.0 or ph_lab > 7.0):
            ph_lab = float("nan")

        rows.append(
            {
                "dt": dt,
                "year": dt.year,
                "month": dt.month,
                "day": dt.day,
                "hour": dt.hour,
                "minute": dt.minute,
                "total_acid": _to_float(raw[6]),
                "cr3": _to_float(raw[7]),
                "ph_lab": ph_lab,
                "fe_ppm": _to_float(raw[10]),
                "zr": _to_float(raw[11]),
                "baskets_since_dose": _to_float(raw[15]),
                "m2_since_bath_change": _parse_number(raw[18]),
                "baskets_since_bath_change": _parse_number(raw[19]),
                "replace_cube": is_cube_change,
                "replace_bath": is_bath_change,
                "replace_filter": is_filter_change,
                "add_seconds": dose_s,
                "add_surtec_l": dose_l,
                "ph_balance": ph_balance,
            },
        )

    df = pd.DataFrame(rows).sort_values("dt").reset_index(drop=True)

    # Carry forward latest known readings within each bath cycle.
    # Shift cycle so a bath-change row keeps the pre-change bath state.
    prev_cycle = (df["replace_bath"] == 1.0).cumsum().shift(1, fill_value=0)
    for col in [
        "total_acid",
        "cr3",
        "ph_lab",
        "fe_ppm",
        "zr",
        "baskets_since_dose",
        "m2_since_bath_change",
        "baskets_since_bath_change",
    ]:
        df[col] = df.groupby(prev_cycle)[col].ffill()

    # Sparse cumulative bath counters default to 0 before the first recorded value.
    df["m2_since_bath_change"] = df["m2_since_bath_change"].fillna(0.0)
    df["baskets_since_bath_change"] = df["baskets_since_bath_change"].fillna(0.0)

    prev_dose = df["dt"].where(df["add_surtec_l"] > 0.0).shift(1).ffill()
    prev_filter = df["dt"].where(df["replace_filter"] == 1.0).shift(1).ffill()
    df["days_since_last_dose"] = (df["dt"] - prev_dose).dt.total_seconds() / 86400.0
    df["days_since_filter_change"] = (
        df["dt"] - prev_filter
    ).dt.total_seconds() / 86400.0

    required_cols = [
        "total_acid",
        "cr3",
        "ph_lab",
        "fe_ppm",
        "zr",
        "baskets_since_dose",
        "days_since_last_dose",
        "days_since_filter_change",
    ]
    action_cols = [
        "add_surtec_l",
        "add_seconds",
        "ph_balance",
        "replace_filter",
        "replace_bath",
        "replace_cube",
    ]
    df = df.dropna(subset=required_cols)
    df = _merge_same_day_dose(df, action_cols)

    output_order = [
        "year",  # Stored for reference; ignored during training
        "month",
        "day",
        "hour",
        "minute",
        "total_acid",
        "cr3",
        "ph_lab",
        "fe_ppm",
        "zr",
        "baskets_since_dose",
        "days_since_last_dose",
        "days_since_filter_change",
        "m2_since_bath_change",
        "baskets_since_bath_change",
        "replace_cube",
        "replace_bath",
        "replace_filter",
        "add_seconds",
        "add_surtec_l",
        "ph_balance",
    ]
    return df[output_order].round(3)


def prepare_215(workbook: openpyxl.Workbook) -> pd.DataFrame:
    ws = workbook["215"]
    seen: set[tuple[Any, ...]] = set()
    rows: list[dict[str, Any]] = []

    for r in range(4, ws.max_row + 1):
        raw = tuple(ws.cell(r, c).value for c in range(1, ws.max_column + 1))
        if all(v is None for v in raw) or raw in seen:
            continue
        seen.add(raw)

        dt = _parse_datetime(raw[1], raw[2])
        if dt is None:
            continue
        if dt.year == 2027:
            dt = dt.replace(year=2024)
        elif dt.year == 1900:
            dt = dt.replace(year=2025, month=7, day=27)

        ph_lab = _to_float(raw[7])
        if not np.isnan(ph_lab) and (ph_lab < 2.0 or ph_lab > 12.0):
            ph_lab = float("nan")

        display_us = _to_float(raw[9])
        conductivity_us = _to_float(raw[10])
        # Comment on row 94 notes sensor BE2620 reads 0 for low conductivity values.
        if not np.isnan(conductivity_us) and conductivity_us == 0.0:
            conductivity_us = float("nan")

        chem = str(raw[13] or "").strip().lower()
        amt = _parse_number(raw[14])
        add_biocide_l = amt if ("biocid" in chem and not np.isnan(amt)) else 0.0
        replace_columns = _has_marker(raw[15])
        replace_bath = _has_marker(raw[16])
        comment_215 = f"{raw[3] or ''} {raw[4] or ''}".strip()
        # Row 506 marks 'החלפת קולונות' in comments with 'X' shifted into the bath column.
        if "החלפת קולונות" in comment_215 and replace_columns == 0.0 and replace_bath == 1.0:
            replace_columns = 1.0
            replace_bath = 0.0

        rows.append(
            {
                "dt": dt,
                "year": dt.year,
                "month": dt.month,
                "day": dt.day,
                "hour": dt.hour,
                "minute": dt.minute,
                "ph_lab": ph_lab,
                "display_us": display_us,
                "conductivity_us": conductivity_us,
                "add_biocide_l": add_biocide_l,
                "replace_columns": replace_columns,
                "replace_bath": replace_bath,
            },
        )

    df = pd.DataFrame(rows).sort_values("dt").reset_index(drop=True)

    # Shift cycle so a bath-change row keeps measurements right before replacement.
    prev_cycle = (df["replace_bath"] == 1.0).cumsum().shift(1, fill_value=0)
    for col in ["ph_lab", "display_us", "conductivity_us"]:
        df[col] = df.groupby(prev_cycle)[col].ffill()

    prev_bath = df["dt"].where(df["replace_bath"] == 1.0).shift(1).ffill()
    prev_col = df["dt"].where(df["replace_columns"] == 1.0).shift(1).ffill()
    prev_bio = df["dt"].where(df["add_biocide_l"] > 0.0).shift(1).ffill()
    df["days_since_bath_change"] = (df["dt"] - prev_bath).dt.total_seconds() / 86400.0
    df["days_since_column_change"] = (df["dt"] - prev_col).dt.total_seconds() / 86400.0
    df["days_since_biocide"] = (df["dt"] - prev_bio).dt.total_seconds() / 86400.0

    required_cols = [
        "ph_lab",
        "display_us",
        "conductivity_us",
        "days_since_bath_change",
        "days_since_column_change",
        "days_since_biocide",
    ]
    target_cols = ["add_biocide_l", "replace_columns", "replace_bath"]
    df = df.dropna(subset=required_cols)
    df = _merge_same_day_dose(df, target_cols)

    output_order = [
        "year",  # Stored for reference; ignored during training
        "month",
        "day",
        "hour",
        "minute",
        *required_cols,
        *target_cols,
    ]
    return df[output_order].round(3)


def main() -> None:
    workbook = openpyxl.load_workbook(SOURCE_XLSX, data_only=True)

    df_213 = prepare_213(workbook)
    OUT_213.parent.mkdir(parents=True, exist_ok=True)
    df_213.to_csv(OUT_213, index=False)
    print(
        f"Saved {OUT_213} ({len(df_213)} rows | "
        f"dose={int((df_213['add_surtec_l'] > 0).sum())}, "
        f"ph_bal={int((df_213['ph_balance'] > 0).sum())}, "
        f"filter={int((df_213['replace_filter'] > 0).sum())}, "
        f"bath={int((df_213['replace_bath'] > 0).sum())}, "
        f"cube={int((df_213['replace_cube'] > 0).sum())}, "
        f"m2>0={int((df_213['m2_since_bath_change'] > 0).sum())}, "
        f"bsk_bath>0={int((df_213['baskets_since_bath_change'] > 0).sum())})",
    )

    df_215 = prepare_215(workbook)
    OUT_215.parent.mkdir(parents=True, exist_ok=True)
    df_215.to_csv(OUT_215, index=False)
    print(
        f"Saved {OUT_215} ({len(df_215)} rows | "
        f"biocide={int((df_215['add_biocide_l'] > 0).sum())}, "
        f"col={int((df_215['replace_columns'] > 0).sum())}, "
        f"bath={int((df_215['replace_bath'] > 0).sum())})",
    )


if __name__ == "__main__":
    main()
