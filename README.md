# Delhi Climate Forecasting

Multivariate time-series forecasting of daily Delhi weather (temperature,
humidity, wind speed, pressure) with an LSTM, including data cleaning,
one-step and multi-step forecasting, and hyperparameter sensitivity analysis.

## Results

One-step-ahead forecast accuracy on the held-out test set (physical units):

| Feature | RMSE | MAE | R² |
|---|---|---|---|
| Mean temperature | **1.996 °C** | 1.579 | **0.885** |
| Humidity | 6.930 | 5.519 | 0.815 |
| Mean pressure | 2.147 | 1.688 | 0.834 |
| Wind speed | 3.343 | 2.653 | 0.153 |

![R² by feature](images/r2_by_feature.png)

Temperature, humidity, and pressure are forecast well (R² > 0.81). Wind speed
is close to noise (R² 0.15) — an honest finding: it is far less
auto-correlated than the other signals, so short-window history carries little
predictive information.

## Approach

1. **Cleaning & EDA** — parsed dates, handled outliers and inconsistent
   pressure readings. Before/after cleaning:

   ![Raw series](images/raw_series.png)
   ![Cleaned series](images/cleaned_series.png)

2. **Windowing** — framed the series as a supervised problem with a sliding
   lookback window; scaled features before training.
3. **Modelling** — an LSTM (PyTorch) trained to forecast the next day, then
   rolled forward for multi-step forecasting (84-day horizon, temperature
   RMSE 7.6 °C).
4. **Tuning** — swept the learning rate and lookback window and reported the
   effect on test error rather than picking values arbitrarily.

   ![Learning-rate sensitivity](images/lr_ablation.png)

   Best learning rate **0.001** (2.03 °C RMSE); a 7-day window was as good as
   longer ones, so the shorter, cheaper model was kept.

## Dataset

`data/DailyDelhiClimateTrain.csv` and `DailyDelhiClimateTest.csv` — daily mean
temperature, humidity, wind speed, and pressure for Delhi.

## Tech stack

Python · pandas · scikit-learn · PyTorch (LSTM) · matplotlib

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebook/delhi_climate_forecasting.ipynb
```

## Note

Group academic project (team of 4) for a Deep Learning course.
**My contributions:** _[TODO: e.g. data cleaning, LSTM training, hyperparameter
sweep — fill in your specific parts]._
