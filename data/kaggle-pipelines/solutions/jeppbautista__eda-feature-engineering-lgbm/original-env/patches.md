# Правки ноутбука jeppbautista/eda-feature-engineering-lgbm для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, imbalanced-learn 0.14.2,
LightGBM 4.7.0), из рабочей папки с частями `tools/parts.py`.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части по домохозяйствам (20.10/9).
- Вывод: посылка в `out/submissions.csv` (ячейка 127).
- Пропущены ячейки только с графиками: 16–17 (missingno), 21, 51, 64, 70, 72, 74, 76, 77, 83, 102; на модель не
  влияют. Ячейки 67 и 69 оставлены: 67 переводит колонки train в category (ячейка 86 возвращает их в int).
- Совместимость, без изменения логики: сняты импорты matplotlib, gridspec, seaborn и `sns.set()`, а также
  неиспользуемый `import xgboost as xgb` (ячейки 98 и 118; xgboost нигде не вызывается, в окружении его нет);
  `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2018 года (иначе в
  `dependency`, `edjefe`, `edjefa` нельзя записать число); `np.max(x[['edjefa','edjefe']])` → `axis=0`: pandas 2018
  сводил `np.max` таблицы по колонкам (Series максимумов, при присваивании по индексу строк — пропуски, затем 0),
  нынешний сводит в одно число; `fit_sample` → `fit_resample` (imbalanced-learn). `silent=True` у LightGBM оставлен:
  LightGBM 4 только предупреждает о неизвестном параметре.
- Шумовой запуск: `SMOTETomek(random_state=0)` → `random_state=1`. Лес отбора признаков (ячейка 100) и
  `StratifiedKFold` (ячейка 119) автор не сидирует, так что и два запуска с одним seed различаются.
- Контрольный запуск (вне сверки): `RandomForestClassifier(random_state=0)` и
  `StratifiedKFold(..., random_state=0)` — совпадает с адаптером на seed 0 на всех 598 главах домохозяйств.
