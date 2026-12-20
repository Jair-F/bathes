#! python3

import re
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
SOURCE_XLSX = ROOT_DIR / "data" / "215.xlsx"
if not SOURCE_XLSX.exists():
    SOURCE_XLSX = ROOT_DIR / "data" / "213.xlsx"

OUT_213 = ROOT_DIR / "data" / "213" / "bath_213.csv"
OUT_215 = ROOT_DIR / "data" / "215" / "bath_215.csv"

DEFAULT_MISSING_TIME = time(8, 0)

INVALID_COMMENTS_213 = (
    "פסולה",
    "לא התווסף",
    "ללא ערבוב",
    "לא בוצע",
    "לא עבדה",
    "תקלה",
)
PH_BALANCE_KEYWORDS = ("איזון PH", "אזון PH", "תיקון PH", "איזון pH")
POST_PH_BALANCE_KEYWORDS = ("לאחר איזון", "אחרי איזון")

YEAR_FIXES_213: dict[int, int] = {
    2009: 2019,
    2010: 2020,
    2012: 2023,
    2004: 2024,
    2006: 2026,
    2016: 2026,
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
    elif isinstance(raw_time, str) and raw_time.strip() != "":
        cleaned = raw_time.strip().replace(".", ":")
        parsed_time: time | None = None
        for tfmt in ("%H:%M", "%H:%M:%S"):
            try:
                parsed_time = datetime.strptime(cleaned, tfmt).time()
                break
            except ValueError:
                continue
        dt_time = parsed_time if parsed_time is not None else DEFAULT_MISSING_TIME
    else:
        dt_time = DEFAULT_MISSING_TIME

    return datetime.combine(dt_date, dt_time)


def _to_float(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return float("nan")


def _parse_number(value: Any) -> float:
    """Parse numeric cells and unit-suffixed strings like '3l' or '158720 m2'."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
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
    """Merge pre-action measurement rows and split-action pairs on the same day."""
    df = df.copy().reset_index(drop=True)
    merged_rows: list[pd.Series] = []
    i = 0
    while i < len(df):
        cur = df.iloc[i].copy()
        if i + 1 < len(df):
            nxt = df.iloc[i + 1]
            same_day = cur["dt"].date() == nxt["dt"].date()
            hours_apart = (nxt["dt"] - cur["dt"]).total_seconds() / 3600.0
            cur_has_action = any(float(cur[col]) > 0.0 for col in target_cols)
            nxt_has_action = any(float(nxt[col]) > 0.0 for col in target_cols)

            if same_day and not cur_has_action and nxt_has_action:
                i += 1
                continue

            if (
                same_day
                and 0.0 <= hours_apart <= 3.0
                and "add_surtec_l" in target_cols
                and float(cur["add_surtec_l"]) == 0.0
                and float(cur.get("ph_balance", 0.0)) == 1.0
                and float(nxt["add_surtec_l"]) > 0.0
                and float(nxt["baskets_since_dose"]) >= float(cur["baskets_since_dose"])
            ):
                combined = nxt.copy()
                for col in target_cols:
                    combined[col] = max(float(cur[col]), float(nxt[col]))
                merged_rows.append(combined)
                i += 2
                continue

        merged_rows.append(cur)
        i += 1
    return pd.DataFrame(merged_rows).reset_index(drop=True)


def prepare_213(workbook: openpyxl.Workbook) -> pd.DataFrame:
    ws = workbook["213"]
    seen: set[tuple[Any, ...]] = set()
    rows: list[dict[str, Any]] = []

    for r in range(3, ws.max_row + 1):
        raw = tuple(ws.cell(r, c).value for c in range(1, 21))
        if all(v is None for v in raw) or raw in seen:
            continue
        seen.add(raw)

        comment = f"{raw[3] or ''} {raw[4] or ''}".strip()
        is_bath_change = _has_marker(raw[16])
        is_cube_change = _has_marker(raw[14])
        is_filter_change = _has_marker(raw[17])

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
        if raw[1] == datetime(2016, 6, 14, 0, 0):
            dt = dt.replace(year=2026, month=9, day=14)
        elif dt.year in YEAR_FIXES_213:
            dt = dt.replace(year=YEAR_FIXES_213[dt.year])
        elif dt.year < 2018 or dt.year > 2026:
            continue

        is_post_ph = any(kw in comment for kw in POST_PH_BALANCE_KEYWORDS)
        ph_balance = (
            1.0
            if (not is_post_ph and any(kw in comment for kw in PH_BALANCE_KEYWORDS))
            else 0.0
        )

        dose_l = _to_float(raw[13])
        dose_s = _to_float(raw[12])
        if is_bath_change == 1.0 or (not np.isnan(dose_l) and dose_l >= 100.0):
            dose_l = 0.0
            dose_s = 0.0
        else:
            dose_l = 0.0 if np.isnan(dose_l) else dose_l
            dose_s = (
                dose_l * 180.0
                if (np.isnan(dose_s) and dose_l > 0.0)
                else (0.0 if np.isnan(dose_s) else dose_s)
            )

        ph_lab = _to_float(raw[9])
        if np.isnan(ph_lab):
            ph_lab = _to_float(raw[8])
        if not np.isnan(ph_lab) and (ph_lab < 2.0 or ph_lab > 7.0):
            ph_lab = float("nan")

        rows.append(
            {
                "dt": dt,
                "year": dt.year,
                "month": dt.month,
                "day": dt.day,
                "day_of_week": dt.weekday(),
                "hour": dt.hour,
                "minute": dt.minute,
                "total_acid": _to_float(raw[6]),
                "cr3": _to_float(raw[7]),
                "ph_lab": ph_lab,
                "fe_ppm": _to_float(raw[10]),
                "zr": _to_float(raw[11]),
                "baskets_since_dose": _parse_number(raw[15]),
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

    prev_bath_cycle = (df["replace_bath"] == 1.0).cumsum().shift(1, fill_value=0)
    for col in [
        "total_acid",
        "cr3",
        "ph_lab",
        "fe_ppm",
        "zr",
        "m2_since_bath_change",
        "baskets_since_bath_change",
    ]:
        df[col] = df.groupby(prev_bath_cycle)[col].ffill()

    prev_dose_cycle = (
        ((df["add_surtec_l"] > 0.0) | (df["replace_bath"] == 1.0))
        .cumsum()
        .shift(1, fill_value=0)
    )
    df["baskets_since_dose"] = df.groupby(prev_dose_cycle)["baskets_since_dose"].ffill()

    prev_dose = df["dt"].where(df["add_surtec_l"] > 0.0).shift(1).ffill()
    prev_filter = df["dt"].where(df["replace_filter"] == 1.0).shift(1).ffill()
    df["days_since_last_dose"] = (df["dt"] - prev_dose).dt.total_seconds() / 86400.0
    df["days_since_filter_change"] = (
        df["dt"] - prev_filter
    ).dt.total_seconds() / 86400.0

    post_dose_missing_bsk = df["baskets_since_dose"].isna() & (
        df["days_since_last_dose"] <= 1.0
    )
    df.loc[post_dose_missing_bsk, "baskets_since_dose"] = 0.0

    df["m2_since_bath_change"] = df["m2_since_bath_change"].fillna(0.0)
    df["baskets_since_bath_change"] = df["baskets_since_bath_change"].fillna(0.0)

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
        "year",
        "month",
        "day",
        "day_of_week",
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
        raw = tuple(ws.cell(r, c).value for c in range(1, 20))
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
        if not np.isnan(conductivity_us) and conductivity_us == 0.0:
            conductivity_us = float("nan")

        chem = str(raw[13] or "").strip().lower()
        amt = _parse_number(raw[14])
        add_biocide_l = amt if ("biocid" in chem and not np.isnan(amt)) else 0.0
        replace_columns = _has_marker(raw[15])
        replace_bath = _has_marker(raw[16])
        comment_215 = f"{raw[3] or ''} {raw[4] or ''}".strip()
        if (
            "החלפת קולונות" in comment_215
            and replace_columns == 0.0
            and replace_bath == 1.0
        ):
            replace_columns = 1.0
            replace_bath = 0.0

        rows.append(
            {
                "dt": dt,
                "year": dt.year,
                "month": dt.month,
                "day": dt.day,
                "day_of_week": dt.weekday(),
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
        "year",
        "month",
        "day",
        "day_of_week",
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
        f"filter={int((df_213['replace_filter'] > 0).sum())})",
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