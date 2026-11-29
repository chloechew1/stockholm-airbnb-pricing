# Stockholm Airbnb: Finding Fair Prices

> One-line summary: *Predicting a fair nightly price for [N] Stockholm Airbnb listings to show hosts where they are underpricing and help guests find better value for the same quality.*

## Key results
<!-- Fill these in last. Recruiters often read only this section. -->
- **Price model:** gradient boosting predicts nightly price within **[X] SEK** (RMSE), vs **[Y] SEK** for a neighbourhood-median baseline.
- **Underpricing:** **[Z]%** of well-reviewed listings charge at least 15% below their predicted fair price.
- **Price drivers:** **[feature 1]**, **[feature 2]** and **[feature 3]** add the most SEK per night.

## Business questions
**Headline:** How can Stockholm hosts price their listings better, and how can guests find underpriced listings of the same quality?

| # | Question | Method | Notebook section |
|---|---|---|---|
| Q1 | What does the Stockholm market look like by neighbourhood and room type? | EDA, map | 4 |
| Q2 | What types of listings exist? | PCA + k-means | 5 |
| Q3 | What price should a listing charge, given its features? | Linear regression, ridge, random forest, LightGBM | 6 |
| Q4 | Which listings are in high demand, and why? *(stretch)* | Logistic regression, gradient boosting | 7 |
| Q5 | Which listings are underpriced for their quality, and what should hosts and guests do? | Predicted vs actual price, SHAP | 8 |

## Data
- Source: [Inside Airbnb](https://insideairbnb.com/get-the-data/), Stockholm snapshot of 25 September 2026
- Files used: `listings.csv.gz` (detailed listings) and `neighbourhoods.geojson`
- Rows: [before cleaning] → [after cleaning]. See section 3 of the notebook.

## Approach
1. **Cleaning:** price text → number, outliers removed, inactive listings dropped, amenities turned into yes/no features
2. **EDA:** price by neighbourhood, room type and size
3. **Segmentation:** PCA + k-means to find listing types
4. **Price model:** baseline → linear → ridge → random forest → LightGBM, using 5-fold cross-validation
5. **Recommendations:** underpricing gap = predicted price − actual price, with drivers explained by SHAP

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
- Next: compare with Singapore, or build a Streamlit "is this listing fairly priced?" app.

## How to run
```bash
pip install -r requirements.txt
# download listings.csv.gz and neighbourhoods.geojson into data/ (see data/README.md)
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
