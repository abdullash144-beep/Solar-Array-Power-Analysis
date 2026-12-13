# Solar Forecast | May 2024

**Abdulla Mohammed Abdelrazek**  •  Student ID **931260135**

Open Solar_Array_Presentation.pptx for the 16-slide presentation. Solar_Array_Power_Analysis.ipynb contains the complete executable analysis, results, diagnostic plots and decision log. The source script provides an equivalent command-line route.

## Reproduce

1. Extract the archive. Keep the two original course files in data/ with their names unchanged.
2. For the tested setup, use Python 3.12.14 and run `python -m pip install -r requirements-tested.txt` in a fresh virtual environment. To let pip choose compatible versions within broader ranges, use `python -m pip install -r requirements.txt` instead. Only the pinned combination has been tested. The flexible ranges do not guarantee support for every Python or Colab runtime.
3. Run `python analysis.py` then `python verify.py`. Existing result tables and figures are regenerated. Timing and model bytes depend on hardware and versions. Numerical results can differ slightly across BLAS implementations.
4. Alternatively open Solar_Array_Power_Analysis.ipynb in Jupyter from the project root and run all cells. In Google Colab open the notebook, run all and select both originals from data/ together if prompted. Use a fresh CPU runtime. The notebook includes its own analysis code.

The slide deck is a snapshot of the submitted run. The independent checks in verify.py target the supplied May files. The analysis deliberately stops if timestamps or electrical identities break. Do not use the analysis unchanged for other months.

## Evidence map

- Input audit and clock checks appear in the notebook and results/quality.csv, telemetry.csv, weather.csv and clock.png.
- Feature engineering, computational costs and selection appear in Decisions.md and results/acf.csv, correlation.csv, ranking.csv and folds.csv.
- The trained-object timings and sizes appear in results/cost.csv. Model code is in analysis.py.
- Independent holdout predictions appear in results/test.csv. See metrics.csv, daily.csv, conditions.csv, worst.csv and dm.csv for performance and inference.
- The storm study uses results/passes.csv, pass_summary.csv, bonus.csv and lags.csv. H denotes SYM-H. P1 and P2 in pass tables denote panel power. Lowercase p10 in weather data denotes particle flux.
- Input sources are the two course files. External clock cross-checks are cited in the notebook and slide 3. The empirical period and inferred time alignment are specific to these files.

The archive contains course data. Share with authorized course recipients according to course rules.
