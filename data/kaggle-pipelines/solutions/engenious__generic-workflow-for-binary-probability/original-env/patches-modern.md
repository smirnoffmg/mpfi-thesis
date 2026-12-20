# Правки скрипта engenious/generic-workflow-for-binary-probability для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2);
  `submission.csv` и `results_analysis.csv` — в каталог вывода.
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки как `object`, как их
  читал pandas 2016 года (от этого зависят проверка `dtype == 'object'` и заполнение `-9999`);
  `sklearn.grid_search`, `sklearn.cross_validation` → `sklearn.model_selection`; `Series.ravel()` →
  `.to_numpy().ravel()` и `df_data_types[i]` → `.iloc[i]` (pandas 3 убрал оба); `early_stopping_rounds` и
  `eval_metric` переданы модели XGBoost, а не `fit` (xgboost 2+); в печатаемом log loss регрессора предсказания
  обрезаны до `[1e-15, 1 - 1e-15]`, как это делал сам `log_loss` старого scikit-learn (новый отвергает значения вне
  `[0, 1]`); на посылку это не влияет.
- Шумовой запуск: `g['rs']` = 2017 вместо 2016 (одно число задаёт seed всех трёх моделей и разбиения 65/35).
