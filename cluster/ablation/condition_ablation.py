"""
Condition-field ablation for the Stage 5 tree model.

Retrains the tuned tree model with and without the `condition` column and scores both on
the tune window (13,052 sales). The test and calibration windows are never scored.
Data loading, cleaning, splitting and features copy notebooks/stage5_price_model.ipynb.
"""

import hashlib
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

CSV_SHA256 = "32ba3ce51664e6a12c0c927ed193b41e3c4743fdf18bc0317389892aed27f556"
EXPECTED_CLEAN_SALES = 548_202
EXPECTED_SALES = {"learn": 384_673, "tune and calibration": 77_205, "test": 86_324}
LEARN_END = pd.Timestamp("2015-03-05")
TUNE_END = pd.Timestamp("2015-05-04")
NUMERIC = ["mmr", "odometer", "condition", "age_at_sale", "year"]
TEXT = ["make", "model", "trim", "body", "transmission", "state", "color", "interior", "seller"]
TARGET = "sellingprice"
SEED = 42
# The notebook's Optuna winner (section 6 output).
BEST_TREE_PARAMS = {
    "learning_rate": 0.05514718587869894,
    "max_iter": 600,
    "max_leaf_nodes": 50,
    "min_samples_leaf": 128,
    "l2_regularization": 0.004207988669606638,
}
NOTEBOOK_TUNE_MAE = 1226  # the best trial's tune MAE, used to check this script reproduces it
# Colab and the cluster run different scikit-learn builds; $2 apart was seen, so allow $5.
REPRODUCE_TOLERANCE = 5
N_RESAMPLES = 10_000


def load_car_sales(path: str) -> pd.DataFrame:
    with open(path, "rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != CSV_SHA256:
        raise ValueError(f"{path} has SHA-256 {actual}, expected {CSV_SHA256}.")
    return pd.read_csv(path)


def clean_sales(cars: pd.DataFrame) -> pd.DataFrame:
    clean = cars.copy()
    clean = clean[~(clean["sellingprice"].isna() | clean["mmr"].isna())]
    clean = clean[~(clean["make"].isna() & clean["model"].isna())]
    clean = clean[~clean["saledate"].isna()]
    clean = clean[clean["sellingprice"] > 100]
    clean = clean[clean["mmr"] > 100]
    clean = clean[~(clean["odometer"] > 500000)]
    clean = clean[~clean.duplicated(subset=["vin", "saledate"], keep="first")]
    clean["transmission"] = clean["transmission"].fillna("unknown")
    clean["sale_dt"] = pd.to_datetime(
        clean["saledate"].str.split(" ").str[:4].str.join(" "), format="%a %b %d %Y", errors="coerce"
    )
    clean = clean.dropna(subset=["sale_dt"])
    clean["age_at_sale"] = clean["sale_dt"].dt.year - clean["year"]
    clean = clean[clean["age_at_sale"].between(-1, 50)]
    if len(clean) != EXPECTED_CLEAN_SALES:
        raise ValueError(f"Expected {EXPECTED_CLEAN_SALES:,} sales, got {len(clean):,}.")
    return clean


def split_learn_and_tune(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Stage 3's 70/85 split by sale day, then the tune half of the held-out block.
    sales_per_day = frame.groupby("sale_dt").size().sort_index()
    cumulative = sales_per_day.cumsum().to_numpy()
    total = len(frame)
    train_end_pos = np.argmin(np.abs(cumulative[:-2] - 0.70 * total))
    later = np.arange(train_end_pos + 1, len(sales_per_day) - 1)
    val_end_pos = later[np.argmin(np.abs(cumulative[later] - 0.85 * total))]
    train_end, val_end = sales_per_day.index[train_end_pos], sales_per_day.index[val_end_pos]

    learn = frame[frame["sale_dt"] <= train_end]
    held_out = frame[(frame["sale_dt"] > train_end) & (frame["sale_dt"] <= val_end)]
    test = frame[frame["sale_dt"] > val_end]
    sizes = {"learn": len(learn), "tune and calibration": len(held_out), "test": len(test)}
    if sizes != EXPECTED_SALES:
        raise ValueError(f"Test plan expects {EXPECTED_SALES}, this split gives {sizes}.")
    tune = held_out[held_out["sale_dt"] <= TUNE_END]
    # WARNING: only learn and tune leave this function. Test and calibration are never scored.
    assert learn["sale_dt"].max() == LEARN_END
    assert tune["sale_dt"].max() == TUNE_END
    return learn.copy(), tune.copy()


def prepare(learn: pd.DataFrame, tune: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    medians = learn[NUMERIC].median()
    out = []
    for window in (learn, tune):
        w = window.copy()
        for c in TEXT:
            w[c] = w[c].astype("string").str.strip().str.lower().astype("object")
            w[c] = w[c].fillna("missing").astype(str)
        for c in NUMERIC:
            w[c] = w[c].fillna(medians[c]).astype("float32")
        out.append(w)
    return out[0], out[1]


def tree_frame(frame: pd.DataFrame, learn: pd.DataFrame, numeric: list[str]) -> pd.DataFrame:
    low_card = [c for c in TEXT if learn[c].nunique() <= 255]
    high_card = [c for c in TEXT if learn[c].nunique() > 255]
    out = frame[numeric].copy()
    for c in low_card:
        out[c] = pd.Categorical(frame[c], categories=sorted(learn[c].unique()))
    for c in high_card:
        codes = {v: i for i, v in enumerate(sorted(learn[c].unique()))}
        out[c] = frame[c].map(codes).fillna(-1).astype("int32")
    return out


def fit_and_score(learn: pd.DataFrame, tune: pd.DataFrame, numeric: list[str]) -> np.ndarray:
    x_learn = tree_frame(learn, learn, numeric)
    x_tune = tree_frame(tune, learn, numeric)
    # WARNING: positions are rebuilt per feature set. Dropping `condition` shifts every
    # column after it, so reusing the notebook's position list would mark the wrong columns.
    categorical = [i for i, c in enumerate(x_learn.columns) if str(x_learn[c].dtype) == "category"]
    trees = HistGradientBoostingRegressor(
        loss="absolute_error",
        categorical_features=categorical,
        random_state=SEED,
        early_stopping=False,
        **BEST_TREE_PARAMS,
    )
    r_learn = (learn[TARGET] - learn["mmr"]).to_numpy("float32")
    trees.fit(x_learn, r_learn)
    predicted_price = trees.predict(x_tune) + tune["mmr"].to_numpy("float32")
    return np.abs(predicted_price - tune[TARGET].to_numpy("float32"))


def day_resampled_range(diff: np.ndarray, days: np.ndarray) -> tuple[float, float]:
    # Resample whole sale days, as the notebook does, so same-day sales stay together.
    rng = np.random.default_rng(SEED)
    frame = pd.DataFrame({"day": days, "diff": diff})
    per_day = frame.groupby("day")["diff"].agg(["sum", "count"])
    sums, counts = per_day["sum"].to_numpy(), per_day["count"].to_numpy()
    draws = rng.integers(0, len(per_day), size=(N_RESAMPLES, len(per_day)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main(csv_path: str) -> None:
    start = time.time()
    learn, tune = split_learn_and_tune(clean_sales(load_car_sales(csv_path)))
    learn, tune = prepare(learn, tune)
    print(f"learn {len(learn):,} sales (to {learn['sale_dt'].max():%Y-%m-%d}), "
          f"tune {len(tune):,} sales (to {tune['sale_dt'].max():%Y-%m-%d})")

    mmr_error = np.abs(tune["mmr"] - tune[TARGET]).to_numpy("float32")
    with_condition = fit_and_score(learn, tune, NUMERIC)
    without_condition = fit_and_score(learn, tune, [c for c in NUMERIC if c != "condition"])

    if abs(with_condition.mean() - NOTEBOOK_TUNE_MAE) > REPRODUCE_TOLERANCE:
        raise ValueError(
            f"With condition the tune MAE is ${with_condition.mean():,.0f}; the notebook's "
            f"best trial was ${NOTEBOOK_TUNE_MAE:,}. The script does not reproduce it."
        )

    print(f"Reproduces the notebook: ${with_condition.mean():,.0f} vs ${NOTEBOOK_TUNE_MAE:,} (sklearn {sklearn.__version__})")
    diff = without_condition - with_condition
    low, high = day_resampled_range(diff, tune["sale_dt"].to_numpy())
    print(f"MMR alone, tune window:          ${mmr_error.mean():,.0f}")
    print(f"Trees with condition:            ${with_condition.mean():,.0f}")
    print(f"Trees without condition:         ${without_condition.mean():,.0f}")
    print(f"Cost of dropping condition:      ${diff.mean():,.0f} a car "
          f"(95% day-resampled range ${low:,.0f} to ${high:,.0f})")

    tune = tune.assign(abs_with=with_condition, abs_without=without_condition, mmr_abs=mmr_error)
    bands = pd.cut(tune["condition"], [0, 10, 20, 30, 40, 50], labels=["1-10", "11-20", "21-30", "31-40", "41-49"])
    by_band = tune.groupby(bands, observed=True).agg(
        sales=("abs_with", "size"),
        mmr=("mmr_abs", "mean"),
        trees_with=("abs_with", "mean"),
        trees_without=("abs_without", "mean"),
    )
    by_band["cost_of_dropping"] = by_band["trees_without"] - by_band["trees_with"]
    print("\nBy condition code (tune window, dollars of average error):")
    print(by_band.round(0).to_string())
    print(f"\nFinished in {time.time() - start:.0f} s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python condition_ablation.py <path to car_prices.csv>")
    main(sys.argv[1])
