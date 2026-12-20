# Правки скрипта kobakhit/0-84-score-with-36-features-only для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба полные, пути — заглушка `/work/`.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2).
- Вывод: `submission.csv` → `/work/out/submission.csv` (ID, TARGET — вероятность, как у автора).
- Пропущены строки 53–58 (график важностей ExtraTrees, `savefig('1.png')`, `plt.show()`): только показ, в посылку
  ничего не идёт; вместе с ними снят импорт matplotlib (в окружении его нет, запуск падал на импорте).
- Совместимость (каждая правка — по ошибке запуска): `sklearn.cross_validation` → `sklearn.model_selection`
  (модуль удалён в scikit-learn 0.20); `eval_metric="auc"` перенесён из `fit` в конструктор XGBClassifier
  (xgboost 3 не принимает его в `fit`); на модель не влияет — ранней остановки нет.
- Потоки: `nthread=-1` у xgboost → 4, ExtraTreesClassifier получил `n_jobs=4` (общий Mac); на результат деревьев не
  влияет.
- Шумовой запуск: `ExtraTreesClassifier(random_state=1729)` → 1730, `seed=1729` у xgboost → 1730. Разбиение автора
  `train_test_split(..., random_state=1729)` в обоих запусках остаётся 1729 (seed, зафиксированный автором на
  разбиении, не меняется).
