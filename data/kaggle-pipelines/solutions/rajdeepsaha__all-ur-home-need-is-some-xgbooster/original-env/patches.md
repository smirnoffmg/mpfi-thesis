# Правки скрипта rajdeepsaha/all-ur-home-need-is-some-xgbooster для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`/work/train_part.csv`,
  `/work/test_part.csv`).
- Вывод: посылка `xgboost_nodate_nan.csv` → `/work/out/xgboost_nodate_nan.csv`.
- Совместимость, каждая по ошибке запуска: снят импорт `matplotlib.pylab` (пакета нет в окружении, `plt` нигде не
  используется); `sklearn.cross_validation` → `sklearn.model_selection` (модуль удалён; `train_test_split` не
  вызывается); `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2015 года
  (иначе проверка автора `dtype=='object'` не находит текстовых колонок и `xgb.DMatrix` падает на колонке `str`).
- Потоки: в `params` добавлен `"nthread": 4` (разрешённая правка: машину делят три агента; адаптер обучается так же, с `CES_N_JOBS=4`).
- Шумовой запуск (`patches-noise.json`): то же и `"seed": 1` в `params` (у автора seed не задан, по умолчанию xgboost
  берёт 0).
