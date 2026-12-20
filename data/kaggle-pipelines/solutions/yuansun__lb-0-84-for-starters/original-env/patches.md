# Правки скрипта yuansun/lb-0-84-for-starters для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба полные, пути — заглушка `/work/`.
Номера строк — по `original/lb-0-84-for-starters.py`.

- Ввод: `../input/train.csv`, `../input/test.csv` (стр. 26–27) → обучающая и отложенная части общего разбиения
  (`/work/train_part.csv`, `/work/test_part.csv`); листинг каталога `ls ../input` (стр. 20) → `ls /work/`.
- Вывод: `submission.csv` (стр. 74) → `/work/out/submission.csv`.
- Seed (01.11 a): разбиение `train_test_split(X_train, y_train, test_size=0.3)` (стр. 63) у автора без seed;
  добавлен `random_state=4242` (запуск автора; то же число, что seed xgboost автора, — так адаптер с seed прогона
  4242 повторяет оба) и `random_state=4243` в шумовом запуске. Разбиение выбирает только eval_set ранней остановки.
- Шумовой запуск: кроме разбиения, `seed=4242` у XGBClassifier (стр. 61) → `seed=4243`. Больше ничего.
- Потоки: автор сам ставит `nthread=4` (стр. 61); правка не нужна. Проверка вложенных пулов: user/real 1,2 на
  пробном прогоне (10000 строк), 1,9 на полном прогоне оригинала (user 14,90 с, real 7,69 с).

Правки совместимости, каждая после ошибки в прогоне:

- Снят `import matplotlib.pyplot as plt` (стр. 6; в скрипте не используется, графиков нет):
  `ModuleNotFoundError: No module named 'matplotlib'` (smoke1.log, `run.py`, line 6).
- `from sklearn.cross_validation import train_test_split` → `sklearn.model_selection` (стр. 10):
  `ModuleNotFoundError: No module named 'sklearn.cross_validation'` (smoke2.log, line 9).
- `early_stopping_rounds=20, eval_metric="auc"` перенесены из `fit` в `clf.set_params(...)` перед `fit` (стр. 66):
  `TypeError: XGBClassifier.fit() got an unexpected keyword argument 'early_stopping_rounds'` (smoke3.log, line 65).
  Логика та же: остановка после 20 раундов без роста AUC на eval_set. В xgboost 3 после ранней остановки
  `predict_proba` берёт `best_iteration` (документация xgboost, `predict_proba`); у автора eval_set — 30 % тех же
  строк, на которых модель учится, AUC на нём растёт все 350 раундов, остановка не срабатывает (best_iteration 349
  в обоих запусках), так что используются все деревья, как и в старом xgboost (поведение старой версии не
  проверено запуском).

Ничего не пропущено: печать «Overall AUC» на обучающих строках (стр. 68) и прочие строки скрипта выполняются.
