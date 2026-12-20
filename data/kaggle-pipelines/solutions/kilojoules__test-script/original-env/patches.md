# Правки скрипта kilojoules/test-script для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.5.3).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`/work/train_part.csv`,
  `/work/test_part.csv`).
- Вывод: посылка в `/work/out/forest_homesite.csv`; рядом пишутся вероятности `proba.csv`
  (`trees.predict_proba(X_test)[:, 1]`, с QuoteNumber) для сверки по AUC — автор посылает метки `predict`.
- Совместимость: `pd.set_option('future.infer_string', False)` — строки читаются как `object`, как в pandas автора
  (иначе `fillna(-1)` и проверка `dtype=='object'` в цикле кодирования ведут себя иначе); `train.ix[rows]` →
  `train.loc[rows]` (`.ix` удалён из pandas; индекс — номера строк 0…n−1, `ix` по нему выбирает те же строки).
- Seed (решение 01.11 a): `random.sample` (откладывание пятой части обучающих строк) и `BaggingClassifier` у автора без
  seed. Прогон «автора» (`patches.json`): `random.seed(0)` перед `random.sample`, `random_state=0` у бэггинга —
  как адаптер при seed модели 0. Шумовой прогон (`patches-noise.json`): `random.seed(1)`, `random_state=1`.
- Не тронуто: точность на отложенной автором пятой части (строки 75–80) печатается, на посылку не влияет;
  `n_jobs=4` у бэггинга.
