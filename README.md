# Stockholm Airbnb: Finding Fair Prices

> What drives price and demand for 4,574 Stockholm Airbnb listings (2,267 after cleaning), using 130,705 guest reviews, turned into recommendations for hosts and best-value picks for guests.

## Key results
- **Price model:** gradient boosting predicts nightly price within about **870 SEK** on held-out listings (RMSE), against about **1,450 SEK** for a neighbourhood × room-type median baseline. Size, room type and distance from the centre matter most. Review features do not improve the held-out error (867 SEK without, 872 SEK with).
- **Demand model:** logistic regression reaches test ROC AUC **0.73**. Review features add about 0.01. Demand is only moderately predictable from this data, because it is measured by one month of calendar availability.
- **Price and revenue:** within the same size, higher-priced entire homes earn more per year, even though they are booked less often. For 1-bedroom homes, median yearly revenue rises from about 75,000 SEK to 146,000 SEK across price quartiles, while occupancy falls from 21% to 13%. This is an association, not a measured effect of a price change.
- **Market segments:** compact central flats (72% of listings, about 60 nights booked a year) and large homes (28%, about 30 nights). Large homes earn more per listing but depend on fewer bookings.
- **Best value for guests:** 120 listings (about 11% of 1,122 well-reviewed listings) are priced at least 30% below their predicted fair price.

## Recommendations

Each recommendation links to the section that supports it. Strength is **strong**, **moderate**, **weak** or **caution**.

| # | Recommendation | Evidence | Strength |
|---|---|---|---|
| H1 | Price near comparable listings (same size, room type and area), with room to move up | Sections 7, 8b | Moderate |
| H2 | Choose a market (flats or large homes) based on your property and costs | Sections 6, 8b | Moderate |
| H3 | Add amenities only where the price gain covers their cost | Sections 4.9, 9 | Weak to moderate |
| H4 | Do not rely on a higher review score to fill your calendar | Sections 4.8, 8 | Weak |
| G1 | Filter on quality: rating 4.7 or higher, with at least 10 reviews | Sections 5.3, 9 | Moderate |
| G2 | Compare with the fair price and check listings 30% or more below it | Sections 7, 9 | Moderate |
| G3 | Start in Södermalm, Enskede-Årsta-Vantörs and Hägersten-Liljeholmens | Sections 4.2, 9 | Moderate |
| G4 | Check why a listing is cheap before booking (cancellation, cleaning fee, recent reviews) | Section 10 | Practical check |

## Business questions
**Headline:** How can Stockholm Airbnb hosts improve demand and revenue, based on what guests value, and where can guests find the best value?

| # | Question | Method | Notebook section |
|---|---|---|---|
| Q1 | What does the Stockholm market look like by neighbourhood and room type? | EDA, map, distance check | 4 |
| Q2 | Who are the guests, and what do they value? | Review keywords, VADER sentiment, language sample | 5 |
| Q3 | What types of listings exist? | PCA + k-means | 6 |
| Q4 | What price should a listing charge, and do review features help? | Baseline, linear, ridge, random forest, gradient boosting | 7 |
| Q5 | Which listings get high demand, and what drives it? | Logistic regression, gradient boosting, permutation importance | 8 |
| Q5b | Does charging more cost a host revenue? | Price quartiles within the same size | 8b |
| Q6 | What should hosts change, and which listings are the best value for guests? | Fair-price model, counterfactual amenity comparisons | 9 |

## Data
- Source: [Inside Airbnb](https://insideairbnb.com/get-the-data/), Stockholm snapshot of 25 September 2026.
- Files used: `listings.csv` (detailed listings), `reviews.csv` (guest reviews) and `neighbourhoods.geojson`.
- Rows: 4,574 listings before cleaning, 2,267 after (see section 3 of the notebook). Reviews used: 130,705 for 2,266 listings, dated before the snapshot.

## Approach
1. **Cleaning:** price text → number, outliers above the 99th percentile removed, inactive listings dropped, amenities turned into yes/no features.
2. **EDA:** price by neighbourhood, room type and size, plus distance from the city centre.
3. **Guest analysis:** review themes (keyword shares), sentiment and language, aggregated to one row per listing.
4. **Segmentation:** PCA and k-means. The best silhouette score is for two segments, but the separation is weak (0.18).
5. **Price and demand models:** baseline → linear → ridge → random forest → gradient boosting for price, and logistic regression and gradient boosting for demand. Evaluated with 5-fold cross-validation and a held-out test set, with and without review features.
6. **Price and revenue:** within each size group, compare price quartiles on occupancy and yearly revenue.
7. **Recommendations:** permutation importance and counterfactual comparisons, each linked to its evidence. Best value = actual price at least 30% below the out-of-fold fair price, with a rating of at least 4.7 and at least 10 reviews.

## Results
Price models, 5-fold cross-validation on the training set, with review features:

| Model | CV RMSE (SEK) | CV R² (log price) |
|---|---|---|
| Baseline (neighbourhood × room type median) | 1,406 | 0.37 |
| Linear regression | 948 | 0.71 |
| Ridge | 946 | 0.71 |
| Random forest | 849 | 0.77 |
| Gradient boosting (held-out test: 872) | 838 | 0.78 |

Demand models, held-out test set:

| Features | Model | Test ROC AUC | Test precision | Test recall |
|---|---|---|---|---|
| Base | Logistic regression | 0.725 | 0.66 | 0.40 |
| Base + reviews | Logistic regression | 0.734 | 0.62 | 0.40 |
| Base + reviews | Gradient boosting | 0.715 | 0.58 | 0.44 |

Charts are saved in `images/` when the notebook runs.

## Limitations and next steps
- A single snapshot: prices change with season and events, and dynamic pricing isn't modelled.
- Listed price is not the price paid. Availability and yearly revenue are Inside Airbnb estimates derived from review counts, and blocked nights count as booked, so minimum-stay rules can inflate the demand measure.
- Sentiment covers English reviews only, and review language is a rough proxy for where guests come from.
- Effects are associations from models, not causal effects. The price-versus-revenue result does not show what happens when one host changes a price.
- Next steps: several snapshots over time, a continuous demand measure (nights booked a year), host-level price tests, and a comparison with Singapore. A Streamlit "is this listing fairly priced?" app is also possible.

## How to run
```bash
pip install -r requirements.txt
# download listings.csv, reviews.csv and neighbourhoods.geojson into data/ (see data/README.md)
jupyter notebook stockholm_final_v4.ipynb
```
The models use scikit-learn, so LightGBM and SHAP are not required. The language cell needs `langdetect`, the sentiment cell needs `vaderSentiment`, and the neighbourhood map needs `plotly`.

## Repo structure
```
├── README.md
├── stockholm_airbnb.ipynb
├── images/            
├── data/
└── requirements.txt
```
