# Stockholm Airbnb: Finding Fair Prices

> One-line summary: *What drives demand and fair prices for [N] Stockholm Airbnb listings, using [M] guest reviews, turned into advice for hosts and best-value picks for guests.*

## Key results
<!-- Fill these in last. Recruiters often read only this section. -->
- **Demand model:** predicts high-demand listings with ROC AUC **[A]**. Features built from guest reviews raised it from **[B]** to **[A]**.
- **Price model:** gradient boosting predicts nightly price within **[X] SEK** (RMSE), vs **[Y] SEK** for a neighbourhood-median baseline.
- **For hosts:** **[change 1]**, **[change 2]** and **[change 3]** are most linked to higher demand. **[Z]%** of well-reviewed listings are priced at least 15% below their predicted fair price.

## Business questions
**Headline:** How can Stockholm Airbnb hosts improve demand and revenue, based on what guests value, and where can guests find the best value?

| # | Question | Method | Notebook section |
|---|---|---|---|
| Q1 | What does the Stockholm market look like by neighbourhood and room type? | EDA, map | 4 |
| Q2 | Who are the guests, and what do they value? | Review language, keyword shares, VADER sentiment, turned into features | 5 |
| Q3 | What types of listings exist? | PCA + k-means | 6 |
| Q4 | What price should a listing charge, and do review features help? | Baseline, linear, ridge, random forest, LightGBM | 7 |
| Q5 | Which listings get high demand and revenue, and what drives it? | Logistic regression, LightGBM classifier, SHAP | 8 |
| Q6 | What should hosts change, and which listings are the best value for guests? | SHAP drivers, predicted vs actual price | 9 |

## Data
- Source: [Inside Airbnb](https://insideairbnb.com/get-the-data/), Stockholm snapshot of 25 September 2026
- Files used: `listings.csv.gz` (detailed listings), `reviews.csv.gz` (guest reviews) and `neighbourhoods.geojson`
- Rows: [before cleaning] → [after cleaning]. See section 3 of the notebook.

## Approach
1. **Cleaning:** price text → number, outliers removed, inactive listings dropped, amenities turned into yes/no features
2. **EDA:** price by neighbourhood, room type and size
3. **Guest analysis:** review language, keyword themes and sentiment, aggregated into features for each listing
4. **Segmentation:** PCA + k-means to find listing types
5. **Price and demand models:** baseline → linear → ridge → random forest → LightGBM, using 5-fold cross-validation, with and without review features
6. **Recommendations:** SHAP drivers turned into advice for hosts; best value = predicted price − actual price

## Results
<!-- Model comparison table + 2–3 charts from images/ -->
| Model | RMSE (SEK) | R² |
|---|---|---|
| Baseline (neighbourhood × room type median) | | |
| Linear regression | | |
| Ridge | | |
| Random forest | | |
| LightGBM | | |

## Limitations and next steps
- A single snapshot: prices change with season and events, and dynamic pricing isn't modelled.
- Listed price is not the price actually paid, and availability is only a proxy for bookings.
- Sentiment covers English reviews only, and review language is a rough proxy for where guests come from.
- Next: compare with Singapore, or build a Streamlit "is this listing fairly priced?" app.

## How to run
```bash
pip install -r requirements.txt
# download listings.csv.gz, reviews.csv.gz and neighbourhoods.geojson into data/ (see data/README.md)
jupyter notebook stockholm_airbnb.ipynb
```

## Repo structure
```
├── README.md
├── stockholm_airbnb.ipynb
├── slides/stockholm_airbnb.pdf
├── images/            # charts saved from the notebook
├── data/README.md     # how to download the data
└── requirements.txt
```
