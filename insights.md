# Key insights

- The dataset has 150 valid observations and 4 numeric measurements; species counts are setosa: 50, versicolor: 50, virginica: 50.
- There are 0 missing cells and 0 invalid rows in the supplied dataset.
- 1 identical row(s) after the first occurrence were retained because independent flowers may share rounded measurements; removing them changes any overall feature mean by at most 0.009 cm.
- The global IQR rule flags 4 observations; all are retained because statistical rarity is not proof of a data error.
- Petal length and width are strongly positively correlated (Pearson r = 0.963); correlation is not causation.
- Setosa has mean petal length 1.462 cm, compared with 4.260 for versicolor and 5.552 for virginica. Petal plots separate setosa clearly; the other two groups overlap.
- The balanced, small, historically collected sample supports descriptive comparisons, not conclusions about all iris populations. No predictive model is required for this EDA.
