# London Cycle Hire Forecasting with DeepAR

A time-series forecasting project that predicts daily London bicycle hire demand using Amazon's probabilistic DeepAR model and external covariates.

## Project Overview

Cycle hire demand varies with weather, public holidays, and transport disruptions. This project uses historical daily demand data to forecast the next 14 days of London bicycle hires.

The implementation is contained in [`DeepAR - London Bike Rentals.ipynb`](DeepAR%20-%20London%20Bike%20Rentals.ipynb) and uses the [GluonTS](https://ts.gluon.ai/) implementation of DeepAR.

## Data

The source data is [`Data/LondonBikeRentalData.csv`](Data/LondonBikeRentalData.csv).

The model uses:

- **Target:** `number_of_bicycle_hires`
- **Time index:** `day`
- **Dynamic covariates:**
  - `average_temp`
  - `bank_holiday_flag`
  - `strike_flag`

The notebook standardizes the source column names, removes thousands separators from hire counts, converts dates to a datetime format, and sorts observations chronologically.

## Methodology

1. **Chronological validation**
   - The final 14 observations form the test set.
   - The preceding 14 observations form the validation set.
   - The remaining observations form the training set.
   - No random shuffling is used, preventing future observations from leaking into training.

2. **Daily series preparation**
   - Duplicate timestamps are aggregated.
   - Missing calendar days are inserted.
   - Missing values are handled and the data is formatted for GluonTS.

3. **Covariate engineering**
   - Temperature and event flags are supplied as dynamic real features.
   - Future covariates are extended using values shifted by 364 days, providing an approximately one-year seasonal reference.

4. **Probabilistic forecasting**
   - A DeepAR recurrent neural forecasting model predicts 100 possible future trajectories.
   - A Student-T output distribution models forecast uncertainty.
   - The reported forecast is the mean across sampled trajectories.

## Model Configuration

Databricks AutoML identified the following hyperparameters:

| Parameter | Value |
|---|---:|
| Forecast horizon | 14 days |
| Context length | 14 days |
| Maximum epochs | 20 |
| Batch size | 32 |
| Output distribution | Student-T |
| Forecast samples | 100 |

Training includes early stopping based on validation loss. MLflow records experiment parameters, metrics, and serialized model artifacts.

## Evaluation

The notebook backtests the final 14-day period and reports the following test results:

| Metric | Test result |
|---|---:|
| sMAPE | 26.82% |
| MAPE | 26.99% |
| RMSE | 5,542.46 hires |
| MSE | 30,718,839 |

sMAPE is used as the primary metric because it provides a scale-independent comparison of forecast accuracy. These results represent a useful baseline forecast, while more confidence would require comparison with statistical baselines and testing across multiple historical periods.

## Forecast Output

The notebook generates a 14-day daily forecast and plots it alongside recent historical observations. It also produces forecast dates and mean expected hire counts from 1 December to 14 December 2026.

## Tools and Libraries

- Python
- Pandas
- PyTorch
- GluonTS / DeepAR
- PyTorch Lightning
- MLflow
- Matplotlib
- Databricks AutoML

## How to Run

1. Open [`DeepAR - London Bike Rentals.ipynb`](DeepAR%20-%20London%20Bike%20Rentals.ipynb) in a Databricks or Jupyter environment.
2. Install the required GluonTS package:

```bash
pip install "gluonts[torch]==0.15.1"
```

3. Ensure `Data/LondonBikeRentalData.csv` is available locally or update the `csv_path` configuration to point to its location.
4. Run the notebook cells from top to bottom.

## Limitations and Next Steps

- The covariates must include valid known values for the forecast period. This notebook approximates future covariates using the previous year's observations.
- The implementation demonstrates a forecasting workflow rather than an operational forecasting system.
- The AutoML-selected configuration should be validated with rolling-origin backtests and compared against seasonal naive, weekly, or classical time-series baselines.
- Additional rolling-origin evaluation would provide a more robust estimate of out-of-sample performance than a single 14-day holdout period.
