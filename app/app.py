"""Is this Stockholm Airbnb fairly priced?

Run locally:  streamlit run app.py
Needs model/price_model.joblib and model/comparables.csv (made by train_model.py).
"""
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Stockholm Airbnb fair price", page_icon="🏠", layout="wide")


@st.cache_resource
def load():
    here = Path(__file__).parent / "model"
    return joblib.load(here / "price_model.joblib"), pd.read_csv(here / "comparables.csv")


bundle, comps = load()
model, NUM, CAT = bundle["model"], bundle["num"], bundle["cat"]
err = bundle["test_mdape"]


def predict(rows: list[dict]) -> np.ndarray:
    return np.exp(model.predict(pd.DataFrame(rows)[NUM + CAT]))


# ---------- inputs ----------
st.sidebar.header("Describe the listing")
areas = sorted(bundle["area_distance_km"], key=lambda a: -bundle["area_counts"][a])
area = st.sidebar.selectbox("Neighbourhood", areas)
room_type = st.sidebar.selectbox("Room type", sorted(bundle["property_types"]))
prop_types = bundle["property_types"][room_type] or ["Entire rental unit"]
prop = st.sidebar.selectbox("Property type", prop_types)
c1, c2 = st.sidebar.columns(2)
guests = c1.number_input("Guests", 1, 16, 2)
bedrooms = c2.number_input("Bedrooms", 0, 8, 1)
beds = c1.number_input("Beds", 0, 12, max(1, int(bedrooms)))
baths = c2.number_input("Bathrooms", 0.0, 5.0, 1.0, step=0.5)
min_nights = st.sidebar.number_input("Minimum nights", 1, 365, 2)
superhost = st.sidebar.checkbox("Superhost")
st.sidebar.subheader("Amenities")
amen = {col: st.sidebar.checkbox(label, value=col in ("has_wifi", "has_kitchen"))
        for col, label in bundle["amenities"].items()}
st.sidebar.subheader("Price")
price = st.sidebar.number_input("Listed price per night (SEK)", 100, 20000, 1500, step=50)

row = dict(bundle["defaults"])
row.update({"neighbourhood_cleansed": area, "room_type": room_type, "property_type": prop,
            "accommodates": guests, "bedrooms": bedrooms, "beds": beds, "bathrooms": baths,
            "minimum_nights": min_nights, "host_is_superhost": int(superhost),
            "dist_centre_km": bundle["area_distance_km"][area],
            **{k: int(v) for k, v in amen.items()}})

fair = float(predict([row])[0])
gap = price / fair - 1

# ---------- headline ----------
st.title("Is this Stockholm Airbnb fairly priced?")
st.caption(f"A gradient boosting model trained on {bundle['n_listings']:,} active Stockholm listings "
           f"(Inside Airbnb, {bundle['snapshot']}). Fill in the listing on the left.")

m1, m2, m3 = st.columns(3)
m1.metric("Fair price", f"{fair:,.0f} SEK")
m2.metric("Listed price", f"{price:,.0f} SEK", f"{gap:+.0%} vs fair", delta_color="inverse")
m3.metric("Typical range", f"{fair * (1 - err):,.0f}–{fair * (1 + err):,.0f}",
          help=f"The model's median error on unseen listings is about {err:.0%}.")

if gap <= -0.30:
    st.success("**Looks underpriced.** At least 30% below the fair price, which is beyond the model's usual error. "
               "Worth a closer look, but check the minimum stay, cleaning fee and recent reviews first.")
elif gap >= 0.30:
    st.warning("**Looks overpriced** for its size, type and location. It may have something the model can't see "
               "(view, design, a great host), or it may be priced too high.")
elif abs(gap) <= err:
    st.info("**Fairly priced.** Within the model's usual error of the fair price.")
else:
    side = "below" if gap < 0 else "above"
    st.info(f"**A little {side} the fair price**, but not by more than the model's error can explain.")

# ---------- comparables ----------
st.subheader("How it compares with similar listings")
sim = comps[(comps.room_type == room_type) & (comps.bedrooms == bedrooms)]
ROOM_PLURAL = {"Entire home/apt": "entire homes", "Private room": "private rooms",
               "Shared room": "shared rooms", "Hotel room": "hotel rooms"}
scope = (f"{ROOM_PLURAL.get(room_type, room_type.lower())} with {bedrooms} "
         f"bedroom{'s' if bedrooms != 1 else ''} across Stockholm")
if (sim.neighbourhood_cleansed == area).sum() >= 15:
    sim = sim[sim.neighbourhood_cleansed == area]
    scope = scope.replace("across Stockholm", f"in {area}")
if len(sim) >= 5:
    base = alt.Chart(sim).mark_bar(color="#b8bec7").encode(
        x=alt.X("price:Q", bin=alt.Bin(maxbins=30), title="Price per night (SEK)"),
        y=alt.Y("count()", title="Listings"))
    marks = pd.DataFrame({"price": [fair, price], "label": ["Fair price", "Listed price"]})
    rules = alt.Chart(marks).mark_rule(strokeWidth=3).encode(
        x="price:Q", color=alt.Color("label:N", scale=alt.Scale(range=["#2f6db5", "#e8772e"]), title=None))
    st.altair_chart((base + rules).properties(height=260), width="stretch")
    st.caption(f"{len(sim)} {scope}. Median {sim.price.median():,.0f} SEK.")
else:
    st.caption("Too few similar listings to compare.")

# ---------- what would raise the price ----------
missing = [c for c, on in amen.items() if not on]
if missing:
    st.subheader("What would add the most value?")
    rows = [dict(row, **{c: 1}) for c in missing]
    gains = predict(rows) - fair
    tab = (pd.DataFrame({"Add": [bundle["amenities"][c] for c in missing], "SEK per night": gains.round(0)})
           .sort_values("SEK per night", ascending=False).reset_index(drop=True))
    st.dataframe(tab[tab["SEK per night"] > 5], hide_index=True, width="content")
    st.caption("Model-predicted change in fair price if the listing had this amenity. "
               "An association across listings, not a guaranteed gain.")

with st.expander("How this works and its limits"):
    st.markdown(f"""
- **Model:** scikit-learn gradient boosting on log price, using size, room and property type, neighbourhood,
  distance from the centre, minimum stay, superhost status and 10 amenities.
- **Accuracy:** on listings it had never seen, the median error is about **{err:.0%}**
  (RMSE {bundle['test_rmse']:,.0f} SEK). That is why the verdict only flags gaps of 30% or more.
- **Distance** is the neighbourhood's median distance from City Hall, not the exact address.
- **Limits:** one snapshot (no seasonality), listed price is not the price paid, and the model can't see photos,
  views, cleaning fees or cancellation rules.
- Full analysis: [GitHub repo](https://github.com/chloechew1/stockholm-airbnb-pricing).
""")
