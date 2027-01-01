# Hotel Revenue Analytics & Overbooking Optimisation

**Independent portfolio project | Operations Research & Business Analytics**

An end-to-end hotel revenue management case study that combines historical booking analysis, cancellation probability modelling and risk-constrained overbooking optimisation. The objective is to translate predictive analytics into a practical booking-limit decision under uncertain arrivals, balancing expected room contribution against the cost and risk of relocating guests.

> This is an independent educational project using publicly available historical data. It is not a project undertaken for Trip.com or based on its internal data.

## Key results

| Metric | Result |
|---|---:|
| Historical reservations | 119,390 |
| Overall cancellation rate | 37.04% |
| Cancelled reservations | 44,224 |
| Final model | Gradient Boosting |
| Held-out test reservations | 26,565 |
| Held-out ROC-AUC | 0.7044 |
| Held-out Brier score | 0.1926 |
| Constant-probability baseline Brier score | 0.2183 |
| Relative Brier score reduction | 11.8% |
| Robust individual-probability booking limit | 129 bookings |
| Worst-case scenario overbooking probability | 9.88% |
| Expected base-case contribution at robust limit | €13,161.88 |

The booking-limit and contribution figures are **simulated outcomes for an illustrative 100-room property**, not observed hotel profits.

## Business questions

1. Which hotel types, market segments and booking lead times exhibit the highest cancellation rates?
2. Can reservation information provide useful cancellation probability estimates?
3. How can those probabilities support an economically attractive booking limit while controlling overbooking risk?
4. How sensitive is the decision to changes in the cancellation rate?

## Analytical workflow

```mermaid
flowchart LR
    A[Public booking data] --> B[Data cleaning and exploration]
    B --> C[SQLite and SQL analysis]
    B --> D[Temporal model validation]
    D --> E[Cancellation probabilities]
    E --> F[Stochastic and robust optimisation]
    C --> G[Power BI reporting]
    E --> G
    F --> G
```

### 1. Data preparation and business analysis

- Analysed 119,390 bookings across a city hotel and a resort hotel, covering arrivals from July 2015 to August 2017.
- Assessed missing values, unusual average daily rates (ADR), zero-guest reservations and zero-night stays. Retained all 119,390 records in the prepared dataset and created data-quality indicators.
- Created stay-length and guest-count features and investigated cancellation patterns using pandas and SQL.
- Estimated cancelled booking value from ADR multiplied by booked nights for records meeting the data-quality checks. This is a booking-value proxy, not actual lost revenue, since rebooking, fees and other outcomes are unobserved.

| Segment | Cancellation rate |
|---|---:|
| City hotel | 41.73% |
| Resort hotel | 27.76% |
| Groups | 61.06% |
| Online travel agencies | 36.72% |
| Offline travel agencies / tour operators | 34.32% |
| Corporate | 18.73% |
| Direct | 15.34% |

Cancellation rates also increased across lead-time bands, from 18.56% for reservations made 0–30 days before arrival to 57.01% for reservations made more than 180 days in advance. These are associations, not causal estimates.

### 2. Cancellation probability modelling

The target variable is `is_canceled`. The predictors are hotel type, lead time, market segment and distribution channel. Booking dates were reconstructed from scheduled arrivals and lead times. A chronological split with an outcome-availability restriction and a maturity buffer was used to reduce temporal leakage and outcome-dependent selection bias. The final model was evaluated on a later held-out booking cohort.

Three classifiers were compared using the same validation data.

| Model | Validation ROC-AUC | Validation Brier score |
|---|---:|---:|
| Gradient Boosting | **0.6601** | **0.1912** |
| Random Forest | 0.6443 | 0.1938 |
| Logistic Regression | 0.6350 | 0.1966 |

Gradient Boosting was selected based on its validation performance. On 26,565 held-out reservations, it achieved a ROC-AUC of 0.7044 and a Brier score of 0.1926, against 0.2183 for a constant-probability baseline. The average predicted cancellation probability was 29.98%, compared with an observed rate of 31.63%.

Probability calibration was also assessed across risk bands because the downstream optimisation requires usable probability estimates, not simply binary cancellation predictions.

### 3. Stochastic and robust overbooking optimisation

A stylised 100-room, single-night scenario was used to model arrival uncertainty. The objective maximises expected net contribution while limiting the probability that arrivals exceed available rooms.

**Illustrative assumptions**

| Parameter | Value |
|---|---:|
| Room capacity | 100 |
| Contribution per occupied room | €150 |
| Cost per relocated reservation | €350 |
| Booking limits considered | 100–180 |
| Cancellation stress scenarios | Base rate ±5 percentage points |
| Robust maximum scenario overbooking risk | 10% |

For arrivals A and capacity C, scenario contribution is:

```text
Contribution = 150 × min(A, C) − 350 × max(A − C, 0)
```

The homogeneous-probability analysis uses binomial arrival probabilities; the individual-probability analysis allows booking-specific cancellation estimates. Monte Carlo simulation, expected-value optimisation, risk constraints and stress scenarios are used to compare policies.

| Policy | Booking limit | Relevant overbooking risk | Base expected contribution |
|---|---:|---:|---:|
| Homogeneous, unconstrained | 138 | 23.79% (base) | €14,068.75 |
| Homogeneous, 10% risk constraint | 133 | 7.94% (base) | €13,858.21 |
| Homogeneous, robust | 125 | 7.96% (worst scenario) | €13,124.62 |
| Individual probabilities, robust | 129 | 9.88% (worst scenario) | €13,161.88 |

The individual robust scenario has an expected worst-scenario contribution of €12,200.25 and a base-case overbooking probability of 0.57%. The homogeneous and individual policies use different probability assumptions and are not directly comparable as a controlled performance experiment.

### 4. Power BI reporting

Four report pages communicate the results to decision-makers:

- **Executive Overview** — booking volume, ADR and cancellation KPIs.
- **Booking Behaviour** — cancellation patterns by booking characteristics and segment.
- **Predictive Analytics** — model comparison, holdout metrics and calibration.
- **Revenue Optimisation** — booking limits, risk constraints and scenario sensitivity.

### Dashboard Preview

#### Executive Overview
![Executive Overview](dashboard/executive_overview.png)

#### Booking Behaviour
![Booking Behaviour](dashboard/booking_behaviour.png)

#### Predictive Analytics
![Predictive Analytics](dashboard/predictive_analytics.png)

#### Revenue Optimisation
![Revenue Optimisation](dashboard/revenue_optimisation.png)

The dashboard is designed in Power BI using DAX measures and the CSV outputs from the Python pipeline. Data paths can be configured through the Power Query `ProjectFolder` parameter.

## Repository structure

```text
Hotel_Revenue_Analytics/
├── explore_data.py
├── create_database.py
├── sql_analysis.py
├── predict_cancellations.py
├── overbooking_optimisation.py
├── requirements.txt
├── .gitignore
├── outputs/
│   ├── booking_limits.csv
│   ├── dataset_comparison.csv
│   ├── individual_analysis.csv
│   ├── model_calibration.csv
│   ├── model_comparison.csv
│   ├── model_metrics.csv
│   ├── risk_analysis.csv
│   ├── robust_analysis.csv
│   └── sensitivity_analysis.csv
└── README.md
```

Raw data, generated row-level predictions, local database files and virtual environments are excluded from version control. The local `data/` directory is required to run the analysis.

## Reproducing the analysis

**Tools:** Python 3.14, pandas, NumPy, SciPy, scikit-learn, SQLite, SQL, PyCharm and Power BI Desktop.

1. Download the combined hotel booking CSV from the [TidyTuesday dataset page](https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-02-11) or the [Kaggle hotel booking demand dataset](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand). Place the combined 119,390-row CSV at `data/hotels.csv`. The original dataset is attributed below. Confirm that the file has the expected 32 columns and that its header names match the scripts.
2. Create and activate a Python virtual environment, then install the recorded dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment using `.\.venv\Scripts\Activate.ps1` before installing dependencies, or use `.\.venv\Scripts\python.exe` directly. Create `data/` and `outputs/` if they do not already exist.

3. Run the scripts in order from the project directory:

```bash
python explore_data.py
python create_database.py
python sql_analysis.py
python predict_cancellations.py
python overbooking_optimisation.py
```

4. If using the Power BI project, open its `.pbip` file, change the `ProjectFolder` parameter to the local repository path and refresh the report after generating the CSV outputs.

## Limitations and practical implications

- The historical sample contains two hotels, not a representative sample of the entire accommodation market.
- The model uses a small set of booking characteristics. Its predictive accuracy and calibration may change over time, across hotels and under different booking policies.
- Reconstructed booking dates and final recorded booking attributes may not perfectly reflect information available at the time of reservation.
- The optimisation assumes one-night, one-room reservations, independent cancellation outcomes, fixed capacity and illustrative financial costs. Real-world operations require room-type constraints, multi-night stays, time-dependent cancellations, demand and operational validation.
- The robust risk threshold holds for the specified stress scenarios, not every possible real-world demand or cancellation shock.

The business recommendation is to evaluate booking limits against both expected contribution and operational risk, then validate the policy under property-specific costs, demand and constraints before deployment.

## Data attribution

Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49. [https://doi.org/10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126). The original open-access article is published under the [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/).

The combined CSV is publicly available through [TidyTuesday (11 February 2020)](https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-02-11) and [Jesse Mostipak's Kaggle dataset](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand).

## Author

**Kiarash Jahanbani**  
M.Sc. Operations Research and Business Analytics — Otto von Guericke University Magdeburg

Independent project combining business intelligence, machine learning and operations research for revenue management.
