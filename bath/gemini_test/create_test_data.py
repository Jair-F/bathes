#! python3

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)


def generate_bath_dataset(n_samples: int, seed: int = 42) -> pd.DataFrame:
    r = np.random.default_rng(seed)

    years = r.integers(2025, 2027, size=n_samples)
    months = r.integers(1, 13, size=n_samples)
    days = r.integers(1, 29, size=n_samples)
    hours = r.integers(0, 24, size=n_samples)
    minutes = r.integers(0, 60, size=n_samples)

    # 0 = cleaning bath, 1 = color/coat bath
    bath_is_color = r.integers(0, 2, size=n_samples)

    target_tank_l = 1000.0
    bath_level_l = np.where(
        bath_is_color == 1,
        r.uniform(880.0, 1000.0, size=n_samples),
        r.uniform(850.0, 1000.0, size=n_samples),
    )

    ph = np.where(
        bath_is_color == 1,
        r.normal(6.2, 0.6, size=n_samples),
        r.normal(9.2, 0.8, size=n_samples),
    )
    conductivity_us_cm = np.where(
        bath_is_color == 1,
        r.normal(1200.0, 250.0, size=n_samples),
        r.normal(2400.0, 500.0, size=n_samples),
    )
    temperature_c = r.normal(28.0, 4.0, size=n_samples)
    solids_pct = np.where(
        bath_is_color == 1,
        r.normal(16.0, 2.5, size=n_samples),
        r.normal(1.5, 0.5, size=n_samples),
    )
    titration_pts = r.normal(12.0, 3.0, size=n_samples)
    viscosity_sec = np.where(
        bath_is_color == 1,
        r.normal(24.0, 4.0, size=n_samples),
        r.normal(12.5, 1.0, size=n_samples),
    )
    color_delta_e = np.where(
        bath_is_color == 1,
        np.abs(r.normal(1.4, 0.9, size=n_samples)),
        np.zeros(n_samples),
    )

    # Simulated maintenance dosing rules + noise (all non-negative)
    add_di_water_l = np.clip(
        (target_tank_l - bath_level_l) * 0.9 + r.normal(0, 3.0, size=n_samples),
        0.0,
        None,
    )

    target_ph = np.where(bath_is_color == 1, 6.3, 9.3)
    add_ph_adjuster_ml = np.clip(
        np.abs(target_ph - ph) * 180.0 + r.normal(0, 15.0, size=n_samples),
        0.0,
        None,
    )

    add_cleaner_surfactant_l = np.where(
        bath_is_color == 0,
        np.clip(
            (14.0 - titration_pts) * 0.65 + (conductivity_us_cm - 2200) * 0.001 + r.normal(0, 0.4, size=n_samples),
            0.0,
            None,
        ),
        np.clip(r.normal(0.05, 0.05, size=n_samples), 0.0, None),
    )

    add_resin_binder_l = np.where(
        bath_is_color == 1,
        np.clip(
            (17.5 - solids_pct) * 2.2 + r.normal(0, 0.8, size=n_samples),
            0.0,
            None,
        ),
        np.zeros(n_samples),
    )

    add_pigment_paste_ml = np.where(
        bath_is_color == 1,
        np.clip(
            color_delta_e * 220.0 + (17.5 - solids_pct) * 45.0 + r.normal(0, 25.0, size=n_samples),
            0.0,
            None,
        ),
        np.zeros(n_samples),
    )

    add_solvent_ml = np.where(
        bath_is_color == 1,
        np.clip(
            (viscosity_sec - 23.0) * 85.0 + r.normal(0, 20.0, size=n_samples),
            0.0,
            None,
        ),
        np.clip(r.normal(10.0, 8.0, size=n_samples), 0.0, None),
    )

    add_defoamer_ml = np.clip(
        np.maximum(0.0, temperature_c - 27.0) * 18.0
        + np.where(bath_is_color == 0, 35.0, 15.0)
        + r.normal(0, 10.0, size=n_samples),
        0.0,
        None,
    )

    # Slightly higher biocide in warmer months
    warm_month_factor = np.where((months >= 5) & (months <= 9), 1.4, 1.0)
    add_biocide_ml = np.clip(
        40.0 * warm_month_factor + r.normal(0, 6.0, size=n_samples),
        0.0,
        None,
    )

    return pd.DataFrame(
        {
            "year": years,
            "month": months,
            "day": days,
            "hour": hours,
            "minute": minutes,
            "bath_is_color": bath_is_color,
            "ph": np.round(ph, 3),
            "conductivity_us_cm": np.round(conductivity_us_cm, 1),
            "temperature_c": np.round(temperature_c, 2),
            "solids_pct": np.round(solids_pct, 2),
            "titration_pts": np.round(titration_pts, 2),
            "viscosity_sec": np.round(viscosity_sec, 2),
            "color_delta_e": np.round(color_delta_e, 3),
            "bath_level_l": np.round(bath_level_l, 1),
            "add_di_water_l": np.round(add_di_water_l, 2),
            "add_ph_adjuster_ml": np.round(add_ph_adjuster_ml, 1),
            "add_cleaner_surfactant_l": np.round(add_cleaner_surfactant_l, 2),
            "add_resin_binder_l": np.round(add_resin_binder_l, 2),
            "add_pigment_paste_ml": np.round(add_pigment_paste_ml, 1),
            "add_solvent_ml": np.round(add_solvent_ml, 1),
            "add_defoamer_ml": np.round(add_defoamer_ml, 1),
            "add_biocide_ml": np.round(add_biocide_ml, 1),
        }
    )


train_df = generate_bath_dataset(1600 * 3, seed=101)
test_df = generate_bath_dataset(400 * 3, seed=202)

train_df.to_csv("train_bath_data.csv", index=False)
test_df.to_csv("test_bath_data.csv", index=False)
print("Saved train_bath_data.csv and test_bath_data.csv")
