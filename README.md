# Exploratory Data Analysis — Iris

A reproducible exploratory data analysis of the real, corrected Iris dataset bundled with scikit-learn. The dataset contains 150 flower observations, 4 numerical measurements in centimeters, and a species label. Original source: Fisher, R. A. (1936), [UCI Iris](https://archive.ics.uci.edu/dataset/53/iris), DOI: 10.24432/C56C76. The actual version used is [scikit-learn load_iris](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html), which corrects two measurement errors in the UCI version. `data/iris.csv` is included, so no dataset download is required.

## Setup (Python 3.11 recommended)

```bash
python -m pip install -r requirements.txt
python analysis.py
python -m unittest discover -s tests -v
jupyter notebook
```

Open `iris_eda.ipynb` and run all cells. `analysis.py` regenerates the cleaned CSV, statistics, charts and standalone HTML report. Open `outputs/report.html` in any browser; it is self-contained and works offline.

### Required YData profiling deliverable

```bash
python -m pip install -r requirements-profiling.txt
python profile_ydata.py
```

Open `outputs/ydata_report.html`. The official YData report is **not included** because the dependency was unavailable in the testing environment. The bundled `outputs/report.html` is a separately implemented Pandas/Matplotlib profiling report, not YData output. Generate the official report locally before submitting if your rubric requires YData.

## Analysis workflow

Load CSV → inspect shape/types/missingness → validate numeric values and species → audit identical rows → flag potential outliers with IQR → summary statistics → univariate and bivariate analysis → grouped comparisons → correlations → HTML report and insights.

Identical rounded measurements may represent distinct specimens, so the primary analysis retains all 150 valid records. `outputs/deduplicated_sensitivity.csv` removes the one identical row for comparison. Four plausible observations flagged by the global IQR rule are retained. No missing values are present, so imputation is unnecessary. This is EDA rather than a prediction task; no ML model is needed.

## Results and insights
- The dataset has 150 valid observations and 4 numeric measurements; species counts are setosa: 50, versicolor: 50, virginica: 50.
- There are 0 missing cells and 0 invalid rows in the supplied dataset.
- 1 identical row(s) after the first occurrence were retained because independent flowers may share rounded measurements; removing them changes any overall feature mean by at most 0.009 cm.
- The global IQR rule flags 4 observations; all are retained because statistical rarity is not proof of a data error.
- Petal length and width are strongly positively correlated (Pearson r = 0.963); correlation is not causation.
- Setosa has mean petal length 1.462 cm, compared with 4.260 for versicolor and 5.552 for virginica. Petal plots separate setosa clearly; the other two groups overlap.
- The balanced, small, historically collected sample supports descriptive comparisons, not conclusions about all iris populations. No predictive model is required for this EDA.

## Visualizations

![Petal relationship](outputs/05_petal_scatter.png)

![Correlation matrix](outputs/04_correlation.png)

Other outputs include histograms, boxplots, species distribution, group means, pairplot, and outlier counts. `outputs/metrics.json`, `cleaning_log.json`, `summary_statistics.csv`, `species_summary.csv`, `correlation.csv`, `outlier_summary.csv`, `flagged_observations.csv`, and `insights.md` document the analysis.

## Tests and limitations

Automated tests cover dataset dimensions, species balance, missing columns, invalid values, duplicate handling, IQR, correlation, and label normalization. The small historical dataset is not representative of every iris population. The correlation and group comparisons are descriptive. The official YData report generation has not been executed here.

## GitHub submission

Create a public repository named `iris-exploratory-data-analysis`. Commit the project, notebook, HTML reports, charts and README, then submit the public URL. Do not claim that the YData report has been generated until you have run the profiling script.

## References

- https://archive.ics.uci.edu/dataset/53/iris
- https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html
- https://pandas.pydata.org/docs/user_guide/
- https://docs.profiling.ydata.ai/latest/getting-started/quickstart/
- https://seaborn.pydata.org/tutorial.html
- https://docs.github.com/en/get-started
