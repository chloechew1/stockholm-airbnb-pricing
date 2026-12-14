# Stockholm Airbnb: Finding Fair Prices

**Which Stockholm Airbnb listings are underpriced, and what can hosts change to earn more?**
I cleaned 4,574 Inside Airbnb listings and 130,705 guest reviews, built price and demand models in scikit-learn, and turned the results into evidence-graded recommendations for hosts and guests.

![Predicted vs actual price on the held-out test set](images/7_1_predicted_vs_actual.png)

## Key results
| | Result |
|---|---|
| **Fair-price model** | Gradient boosting prices a listing to within about **20%** (median error). Test RMSE is **872 SEK**, against **1,447 SEK** for a neighbourhood × room-type baseline, a 40% cut. |
| **What drives price** | Bedrooms, room type, distance from the centre and capacity. What guests write in reviews **does not** improve the model (867 vs 872 SEK on the test set). |
| **Demand** | Only moderately predictable (test ROC AUC **0.73**). The strongest signal, minimum stay, is partly a measurement artefact, which I traced and documented. |
| **Pricing and revenue** | Within the same size, the highest-priced quartile of 1-bedroom homes earns about **146,000 SEK** a year vs **75,000 SEK** for the lowest, despite fewer bookings (13% vs 21% of the year). An association, not a causal effect. |
| **Best value for guests** | **120** well-reviewed listings (11% of 1,122) are priced at least 30% below their predicted fair price. Half are in Södermalm, Enskede-Årsta-Vantör and Hägersten-Liljeholmen. |

**Try it:** [Is this listing fairly priced? (Streamlit app)](https://YOUR-APP.streamlit.app): describe a listing and get its fair price, how it compares with similar listings, and which amenities would add the most value.

Slides: [`slides/Stockholm_Airbnb_Analysis.pdf`](slides/Stockholm_Airbnb_Analysis.pdf) · Notebook: [`stockholm_airbnb.ipynb`](stockholm_airbnb.ipynb)

## Recommendations
Strength reflects how directly the data supports each one.

| # | For | Recommendation | Evidence | Strength |
|---|---|---|---|---|
| H1 | Hosts | Price from comparable listings (same size, room type, area), and test moving up rather than undercutting | §7, §8b | Moderate |
| H2 | Hosts | Choose a market that fits your property: compact flats are booked twice as often, large homes charge 2.5× more | §6, §8b | Moderate |
| H3 | Hosts | Add amenities only where the gain covers the cost (dishwasher or sauna ≈ +120 SEK a night) | §4.9, §9 | Weak to moderate |
| H4 | Hosts | Don't rely on a higher review score to fill your calendar | §4.8, §8 | Weak |
| G1 | Guests | Filter on rating ≥ 4.7 with at least 10 reviews | §5.3, §9 | Moderate |
| G2 | Guests | Look closer at listings 30% or more below their fair price | §7, §9 | Moderate |
| G3 | Guests | Start in Södermalm, Enskede-Årsta-Vantör or Hägersten-Liljeholmen | §4.2, §9 | Moderate |
| G4 | Guests | Check minimum stay, cleaning fee and recent reviews before booking a cheap listing | §10 | Practical check |

## Questions and methods
**Headline:** How can Stockholm Airbnb hosts improve demand and revenue, based on what guests value, and where can guests find the best value?

| # | Question | Method | Section |
|---|---|---|---|
| Q1 | What does the market look like by neighbourhood and room type? | EDA, maps, Spearman correlation with distance | 4 |
| Q2 | Who are the guests, and what do they value? | Review keyword themes, VADER sentiment, language detection | 5 |
| Q3 | What types of listings exist? | PCA + k-means, silhouette score | 6 |
| Q4 | What price should a listing charge, and do review features help? | Baseline → linear → ridge → random forest → gradient boosting | 7 |
| Q5 | Which listings get high demand, and why? | Logistic regression, gradient boosting, permutation importance | 8 |
| Q5b | Does charging more cost a host revenue? | Price quartiles within the same size | 8b |
| Q6 | What should hosts change, and which listings are the best value? | Out-of-fold fair price, model-based amenity what-ifs | 9 |

## Model results
**Price** (target: log price; 80/20 train/test split, 5-fold CV on the training set, errors converted back to SEK):

| Model | CV RMSE (SEK) | CV R² (log price) |
|---|---|---|
| Baseline (neighbourhood × room type median) | 1,406 | 0.37 |
| Linear regression | 948 | 0.71 |
| Ridge | 946 | 0.71 |
| Random forest | 849 | 0.77 |
| **Gradient boosting** | **838** | **0.78** |

Held-out test: gradient boosting 872 SEK (R² 0.77) vs baseline 1,447 SEK (R² 0.39).

**Demand** (target: top third of listings by share of the next 30 days unavailable):

| Features | Model | Test ROC AUC | Precision | Recall |
|---|---|---|---|---|
| Listing | Logistic regression | 0.725 | 0.66 | 0.40 |
| Listing + reviews | Logistic regression | 0.734 | 0.62 | 0.40 |
| Listing + reviews | Gradient boosting | 0.715 | 0.58 | 0.44 |

## Data
- Source: [Inside Airbnb](https://insideairbnb.com/get-the-data/), Stockholm snapshot of 25 September 2026: `listings.csv`, `reviews.csv`, `neighbourhoods.geojson`. Data is not committed to this repo; see [`data/README.md`](data/README.md) to download it.
- Cleaning: 4,574 → 2,267 listings. 1,617 had no price (inactive), 30 were above the 99th percentile, and 660 had no review in the last 12 months.

## Limitations
- **One snapshot**, so no seasonality, and listed price is not the price paid.
- **Demand is estimated, not observed.** Yearly occupancy and revenue are Inside Airbnb estimates from review counts. The 30-day calendar measure counts blocked nights as booked, which inflates demand for listings with long minimum stays.
- **Associations, not causes.** The amenity and pricing results describe differences between listings, not what happens when one host changes something.
- Sentiment covers English reviews only, and review language is a rough proxy for where guests come from.

## Next steps
1. Several snapshots over time, to model seasonality and price changes within the same listing.
2. One demand measure (nights booked a year) for both EDA and modelling.
3. Compare Stockholm with Singapore using the same pipeline.

## How to run
```bash
git clone https://github.com/chloechew1/stockholm-airbnb-pricing.git
cd stockholm-airbnb-pricing
pip install -r requirements.txt
# put listings.csv, reviews.csv and neighbourhoods.geojson in data/ (see data/README.md)
jupyter notebook stockholm_airbnb.ipynb
```
Run all cells from the top. Charts are written to `images/`. Tested with Python 3.12.

To run the app locally: `python app/train_model.py`, then `streamlit run app/app.py` (details in [`app/DEPLOY.md`](app/DEPLOY.md)).

## Repo structure
```
├── README.md
├── stockholm_airbnb.ipynb    # full analysis, sections 1–10
├── requirements.txt
├── data/                     # raw data goes here (not committed)
│   └── README.md
├── images/                   # charts saved by the notebook
├── slides/
│   └── Stockholm_Airbnb_Analysis.pdf
└── app/                      # Streamlit fair-price app
    ├── app.py
    ├── train_model.py        # trains and saves the model the app uses
    ├── requirements.txt      # written by train_model.py
    └── model/
```

**Skills used:** Python (pandas, NumPy), data cleaning, EDA and geospatial plots (matplotlib, seaborn, plotly), NLP (VADER, langdetect, keyword themes), unsupervised learning (PCA, k-means), supervised learning (linear/ridge, random forest, gradient boosting, logistic regression), cross-validation, permutation importance, model deployment (Streamlit).

*Chew Rui Qi Chloe · NUS Business Analytics*
