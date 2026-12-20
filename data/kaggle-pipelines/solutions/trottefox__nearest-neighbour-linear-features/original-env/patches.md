# Правки скрипта trottefox/nearest-neighbour-linear-features для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1). Два файла правок, каждый
полный: `patches.json` — прогон автора (rnd = 12), `patches-noise.json` — шумовой прогон (то же плюс `rnd=12` → `rnd=13`;
rnd идёт и в `random.seed` перестановки колонок, и в `random_state` ExtraTrees). Пути — заглушка `/work/`.

- Ввод и вывод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и
  отложенная части общего разбиения 20.10/2); `sample_submission.csv` для отложенной части не существует, посылка
  собирается как `pd.DataFrame({'ID': id_test, 'PredictedProb': 0.5})` — у автора из файла берутся только ID в
  порядке test, вероятности перезаписываются (стр. 128–130); посылка в `/work/out/addNNLinearFt.csv` с
  `float_format='%.17g'`. Снят вывод `ls ../input` (стр. 12).
- Пропущено: `submission.PredictedProb.hist(bins=30)` (стр. 132) — только график после посылки, ничего не передаёт
  в модель; matplotlib не нужен.
- Потоки: `n_jobs=-1` → `n_jobs=4` у обеих LinearRegression (стр. 54, 69) и у ExtraTreesClassifier (стр. 123).
  Проверка user/real: дымовой прогон 10k — 33,2/10,7 = 3,1; полные прогоны — 360/96 = 3,8 и 376/100 = 3,8;
  вложенных пулов сверх 4 потоков нет.
- Совместимость, каждая после ошибки прогона:
  1. `pd.set_option('future.infer_string', False)` после импорта pandas — строки как `object`, как их читал pandas
     2016 года. Ошибка (дымовой прогон 1, run.py:114): `TypeError: type str doesn't define __round__ method` —
     в pandas 3 текстовая колонка без пропусков остаётся `str`, после `fillna(-999)` не проходит проверку
     `dtype=='O'` (стр. 109) и идёт в ветку `round(5)`; колонка с пропусками становится `object`, так что тип
     выбирался бы по наличию пропусков.
  2. `normalize=True` снят у LinearRegression (стр. 54, 69). Ошибка (дымовой прогон 2): `TypeError:
     LinearRegression.__init__() got an unexpected keyword argument 'normalize'`. Параметр удалён в 1.2; по
     what's new 1.0 он «did not take any effect if fit_intercept was set to False» — у автора `fit_intercept=False`,
     логика не меняется.
  3. `metrics.log_loss(y, clf.predict(...))` → `metrics.log_loss(y, np.clip(clf.predict(...), 1e-15, 1 - 1e-15))`
     (стр. 56). Ошибка (дымовой прогон 3): `ValueError: y_prob contains values greater than 1: 9.221680453059149`.
     Старый log_loss (eps=1e-15) сам обрезал предсказания до [eps, 1 − eps] перед подсчётом; это по чтению
     исходников старых версий, не проверено запуском (непроверено).
- Seed: автор задаёт rnd = 12 сам (стр. 20–21, 37, 123); прогон автора оставляет 12, шумовой — 13.
