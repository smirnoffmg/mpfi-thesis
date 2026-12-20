# Правки ноутбука paulinechow/python-xgboost-starter-with-pca-099872 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: пути автора `../input/...` не тронуты; скрипт запускается из папки прогона, рядом с которой лежит `input/`
  с пятью файлами, собранными из общей обучающей части и отложенной (`train_numeric`, `train_date`, `test_numeric`,
  `test_date` для тех же Id, `sample_submission` с Id отложенной части). Обучающая часть — 80 000 строк, поэтому
  чтение кусками по 100 000 (ячейка 2) даёт один кусок, и 5 % выборки — 4000 строк.
- Вывод: после ячейки 15 вероятности `predict_proba` пишутся в `proba.csv` для сверки по AUC и печатается число
  отобранных колонок и порог; посылка `submission.csv.gz` (метки при пороге 0,01) осталась как у автора.
- Пропущена ячейка 8: `cross_val_score` PCA(100) + XGBoost на выборке только печатает оценки, на модель не влияет.
- Совместимость: `sklearn.cross_validation` → `sklearn.model_selection` (модуль удалён); в ячейке 12
  `StratifiedKFold(y_new, n_folds = 2)` → `StratifiedKFold(n_splits=2)` (старая сигнатура; объект не используется,
  цикл по фолдам закомментирован автором); сняты импорт matplotlib и seaborn, `matplotlib.style.use`,
  `plt.hist` (ячейка 10) и `plt.plot` (ячейка 13) — только графики.
- Seed (решение 01.11 (a)): выборка `sample(frac=0.05)` в ячейке 2 и PCA в ячейке 12 у автора без seed; им, а также
  обоим XGBClassifier (ячейки 9, 12; без subsample seed их не меняет) дан `random_state=SEED`. Прогон автора —
  `SEED=0`, шумовой — `SEED=1`. PCA в этом окружении выбирает решатель `covariance_eigh`, seed его не касается.
