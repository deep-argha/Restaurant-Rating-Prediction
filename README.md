# Restaurant Rating Prediction Using Machine Learning

A Streamlit app that predicts a Pune restaurant's dining rating from its listing details.

## Problem statement and objectives
Estimate a restaurant's dining rating from category, price, locality and rating activity.
The project cleans the data, explores it, compares three regression models and serves the best one in a web app.

## Data
Two restaurant listing datasets: Pune (4,797 rows) and Bangalore (5,109 rows).
Both are cleaned and explored. **The models are trained and evaluated on Pune only.**
The raw CSV files are not included in this repository.

## Tech stack
Python 3.12, pandas, NumPy, scikit-learn, Matplotlib, joblib, Streamlit

## Project structure
    main.py            training pipeline
    src/               loading, cleaning, EDA, features, training, prediction, app
    models/            saved model, label encoders, feature names
    outputs/figures/   EDA charts

## Pipeline
- **Cleaning:** drop duplicate rows, fill numeric gaps with the median and text gaps with "Unknown".
- **Features:** Category, Pricing for 2, Locality, Dining Review Count, Delivery Rating, Delivery Rating Count.
  Category and Locality are label encoded.
- **Split:** 80% train, 20% test (`random_state=42`).

## Results (Pune test set)
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 0.2358 | 0.2886 | 0.3854 |
| Decision Tree | 0.2407 | 0.3090 | 0.2954 |
| **Random Forest (100 trees)** | **0.1775** | **0.2233** | **0.6322** |

Dining Review Count is the most influential feature in the Random Forest.

## EDA
![Pune rating distribution](outputs/figures/pune_restaurants_dining_rating_hist.png)
![Pune correlation heatmap](outputs/figures/pune_restaurants_correlation_heatmap.png)

## Run locally
    pip install -r requirements.txt
    streamlit run src/app.py

Choose a category and locality, enter the price, review count, delivery rating and delivery rating count, then click **Predict Rating**.

Retraining with `python main.py` needs the two CSV files in `data/`.

## Limitations
- Predictions apply to Pune only.
- Review and rating counts are needed, so it is not suited to brand-new restaurants.
- Many delivery ratings were missing and were filled with the median.
- Category is treated as one label per cuisine combination (2,322 values).

## Future improvements
Split categories into individual cuisines, add cross-validation and hyperparameter tuning, and add Bangalore support.

## Live demo
https://restaurant-rating-argha.streamlit.app
