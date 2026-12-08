# Space Weather & Satellite Solar Array Telemetry Analytics

**Course Challenge – Data Analysis & Algorithm Engineering**

- **Student Name:** Abdulla Mohammed Abdelrazek
- **Student ID:** 931260135

## Overview

This project analyzes May 2024 satellite solar-array telemetry (1-minute resolution, 38,876 rows) alongside GOES/OMNI space-weather observations (5-minute resolution, 8,641 rows) to:

1. Build a clean, properly time-aligned 5-minute dataset (resolving the 15-minute clock offset between GOES and OMNI column blocks, validated against published May 2024 geomagnetic storm landmarks).
2. Forecast total array power (`Total_Solar_Power_W`) **15 minutes ahead** using strictly causal features and time-aware validation (rolling-origin CV with 1-orbit embargo + untouched 23–27 May hold-out week).
3. Compare a physics-based seasonal-naive reference (2-orbit mean) against Ridge regression, Random Forest, and RBF-SVR, with orbit-level statistical validation (Friedman, Wilcoxon + Holm, block bootstrap CIs, and practical significance testing).
4. Investigate whether the May 2024 geomagnetic storm (`SYM-H` down to −497 nT) produced any statistically or practically meaningful effect on solar-array voltage, current, or power (bonus analysis).

## Repository Structure

```text
.
├── Solar_Array_Power_Analysis.ipynb          # Complete executable analysis notebook (63 code cells)
├── Solar_Array_Presentation.pptx             # 19-slide summary presentation
├── requirements.txt                          # Python package requirements
├── README.md                                 # Project overview & run instructions
└── data/
    ├── RAW_Satellite_Power_Panel1_Panel2_May2024.csv
    └── All_spaceweather_5M.xlsx
```

## Key Results

| Model | Hold-out MAE [W] | Hold-out RMSE [W] | Orbit-Energy Error [%] |
|---|---:|---:|---:|
| Persistence (sanity check) | 1.517 | 2.456 | 1.91 |
| Seasonal naive (reference) | 0.107 | 0.205 | 1.54 |
| Ridge (linear) | 0.118 | 0.198 | 1.71 |
| **Random Forest (recommended)** | **0.095** | **0.174** | **1.50** |
| SVR (RBF) | 0.096 | 0.180 | 1.55 |

- **Feature selection:** Four orbit-memory features (`P_lag6`, `P_orbit_echo`, `P_orbit_echo2`, `P_lit_std_orbit`) match the full 28-feature set while avoiding kernel degradation under extreme space-weather conditions.
- **Statistical validation:** Random Forest and SVR significantly outperform the seasonal reference (Holm-adjusted Wilcoxon *p* = 0.0012 and 0.0003 over 78 orbits), though the ~0.012 W mean gain is below the 0.021 W practical orbit-energy threshold. Random Forest and SVR are statistically indistinguishable (*p* = 0.61), making Random Forest preferred on engineering grounds.
- **Bonus (storm impact):** No statistically or practically meaningful storm impact on total array power across conditions or 0–24 h lags (95% CI within ±0.4%, inside the ±1% equivalence band).

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook Solar_Array_Power_Analysis.ipynb
```

Ensure both raw data files remain inside the `data/` directory and run all cells from top to bottom (~2 minutes).
