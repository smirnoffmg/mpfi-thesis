# Правки ноутбука yifanxie/porto-seguro-tutorial-end-to-end-ensemble для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
LightGBM 4.7.0).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2);
  `sample_submission.csv` не читается, его кадр — колонка `id` отложенной части в её порядке; снят
  листинг `../input` (ячейка 0). `/work/` в правках — рабочий каталог сверки, при запуске заменяется
  на путь в /private/tmp.
- Вывод: посылка ячейки 76 пишется в `/work/out/stacking_demonstration.csv` без gzip.
- Ячейки не пропускаются: `train.head` и печать оценки обучения (ячейки 18, 74) ничего не меняют,
  ячейка 52 (xgboost второго уровня без рангов) перезаписывается ячейкой 54.
- Совместимость, без изменения логики: `freq.columns=[[col,col_freq]]` → `freq.columns=[col,col_freq]`
  (ячейка 6: старый pandas делал из списка списков одноуровневый MultiIndex и всё равно сливал по `col`,
  pandas 3 отказывает «The column label 'ps_ind_02_cat' is not unique»; значения те же, меняются только
  имена колонок частот); `ntree_limit=bst.best_ntree_limit` → `iteration_range=(0,
  bst.best_iteration + 1)` (xgboost 2 убрал `ntree_limit`; у gbtree с одним деревом на раунд это те же
  деревья); `early_stopping_rounds=30, verbose_eval=...` в `lgb.train` → `callbacks=[lgb.early_stopping(30)]`
  (LightGBM 4). В режиме dart LightGBM 4 раннюю остановку отключает с предупреждением, поэтому каждая
  модель LightGBM строит все 4000 раундов — и в оригинале, и в адаптере.
- Шумовой запуск (`patches-noise.json`): те же правки и смена всех seed автора на соседние —
  `StratifiedKFold` 2017 → 2018, `random_state` трёх лесов и трёх логистических регрессий 0 → 1, `seed`
  xgboost 0 → 1 (`xgb_params` первого и второго уровня, `xgb_lv3_params` третьего); LightGBM автор не сеет —
  его seed по умолчанию (data 1, feature_fraction 2, bagging 3, drop 4, objective 5, extra 6) сдвинуты на 1
  явными параметрами. Так же адаптер сдвигает их при seed 1.
