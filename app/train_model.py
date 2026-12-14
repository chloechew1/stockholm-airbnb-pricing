"""Train the fair-price model used by the Streamlit app.

Run once, after putting listings.csv in the repo's data/ folder:
    python app/train_model.py

It repeats the cleaning from the notebook (sections 3 and 4.2), trains the
gradient boosting price model on listing features only (the notebook showed
review features don't help: 867 vs 872 SEK test RMSE), and saves:
    app/model/price_model.joblib   the fitted pipeline + everything the app needs
    app/model/comparables.csv      a slim table of listings for the comparison chart
    app/requirements.txt           the app's packages, with scikit-learn pinned to the
                                   version that trained the model (a saved model only
                                   loads reliably in the same version)
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

APP_DIR = Path(__file__).resolve().parent
DATA = APP_DIR.parent / "data" / "listings.csv"
RANDOM_STATE = 42
SNAPSHOT = pd.Timestamp("2026-09-25")
CENTRE_LAT, CENTRE_LON = 59.3293, 18.0686  # Stockholm City Hall
AMENITIES = ["Wifi", "Kitchen", "Washer", "Dishwasher", "Free parking", "Elevator",
             "Balcony", "Sauna", "Dedicated workspace", "Self check-in"]
AMEN_COLS = ["has_" + a.lower().replace(" ", "_").replace("-", "_") for a in AMENITIES]
NUM = ["accommodates", "bedrooms", "beds", "bathrooms", "minimum_nights",
       "hosts_time_as_host_years", "dist_centre_km", "host_is_superhost"] + AMEN_COLS
CAT = ["room_type", "neighbourhood_cleansed", "property_type"]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["price"] = pd.to_numeric(df["price"].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
    df = df[df["price"].notna() & (df["price"] > 0)]
    df = df[df["price"] <= df["price"].quantile(0.99)]
    df["last_review"] = pd.to_datetime(df["last_review"], errors="coerce")
    df = df[df["last_review"] >= SNAPSHOT - pd.DateOffset(months=12)].copy()

    df["bathrooms"] = pd.to_numeric(df["bathrooms_text"].astype(str).str.extract(r"([\d.]+)")[0], errors="coerce")
    for col in ["beds", "bedrooms", "minimum_nights", "bathrooms", "hosts_time_as_host_years"]:
        df[col] = df[col].fillna(df[col].median())
    df["host_is_superhost"] = (df["host_is_superhost"] == "t").astype(int)
    amen = df["amenities"].fillna("").str.lower()
    for a, col in zip(AMENITIES, AMEN_COLS):
        df[col] = amen.str.contains(a.lower(), regex=False).astype(int)
    df["dist_centre_km"] = haversine_km(df["latitude"], df["longitude"], CENTRE_LAT, CENTRE_LON)
    df["log_price"] = np.log(df["price"])
    return df.reset_index(drop=True)


def make_pipeline() -> Pipeline:
    pre = ColumnTransformer([("num", "passthrough", NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), CAT)])
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=RANDOM_STATE)
    return Pipeline([("pre", pre), ("m", model)])


def main(path=DATA):
    df = clean(pd.read_csv(path))
    print(f"{len(df):,} listings after cleaning")

    # Same 80/20 split as the notebook: report honest test error, then refit on everything
    tr, te = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
    pipe = make_pipeline().fit(tr[NUM + CAT], tr["log_price"])
    pred = np.exp(pipe.predict(te[NUM + CAT]))
    rmse = float(np.sqrt(mean_squared_error(te["price"], pred)))
    mdape = float(np.median(np.abs(pred / te["price"] - 1)))
    print(f"Test RMSE {rmse:,.0f} SEK | median absolute % error {mdape:.1%}")

    final = make_pipeline().fit(df[NUM + CAT], df["log_price"])

    by_area = df.groupby("neighbourhood_cleansed")
    bundle = {
        "model": final,
        "num": NUM,
        "cat": CAT,
        "amenities": dict(zip(AMEN_COLS, AMENITIES)),
        "defaults": df[NUM].median().to_dict(),
        "area_distance_km": by_area["dist_centre_km"].median().round(2).to_dict(),
        "area_counts": by_area.size().to_dict(),
        "property_types": {rt: g["property_type"].value_counts().loc[lambda s: s >= 5].index.tolist()
                           for rt, g in df.groupby("room_type")},
        "test_rmse": rmse,
        "test_mdape": mdape,
        "n_listings": len(df),
        "snapshot": str(SNAPSHOT.date()),
    }
    out = APP_DIR / "model"
    out.mkdir(exist_ok=True)
    joblib.dump(bundle, out / "price_model.joblib", compress=3)
    df[["neighbourhood_cleansed", "room_type", "bedrooms", "accommodates", "price",
        "review_scores_rating"]].to_csv(out / "comparables.csv", index=False)
    (APP_DIR / "requirements.txt").write_text(
        f"streamlit>=1.40\npandas\nnumpy\naltair\njoblib\nscikit-learn=={sklearn.__version__}\n")
    print(f"Saved the model to {out} (scikit-learn {sklearn.__version__})")


if __name__ == "__main__":
    main()
