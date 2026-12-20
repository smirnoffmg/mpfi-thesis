# Правки скрипта zusmani/lgb-esemble-xgb-be-in-top-100-with-lb-0-285 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1,
xgboost 3.4.1, LightGBM 4.7.0). `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск;
каждый файл полный, пути — заглушка `/work/`.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения 20.10/2).
- Вывод: `xgb_submission.csv` и `lgb_esm_submission.csv` пишутся и читаются из `/work/out/` (промежуточные
  посылки, которые автор читает обратно для смешивания; их формат `%.5f` и формат по умолчанию сохранены);
  `final_submission.csv` — в `/work/out/` с `float_format='%.17g'` вместо `'%.6f'`, чтобы сверка шла по
  полным значениям.
- Ограничение потоков (разрешённая правка): `'nthread': 4` в `params` xgboost, `n_jobs=4` у четырёх
  `LGBMClassifier`. LogisticRegression — lbfgs, своих потоков не берёт. Проверка вложенных пулов: на полном
  прогоне user/real = 98,58/55,84 = 1,77 (seed автора) и 95,92/51,22 = 1,87 (шум), на пробном 26,45/21,20.
- Совместимость, каждая — после ошибки прогона на пробном срезе 10 000 строк (логи в рабочей папке E71,
  `smoke1.log`–`smoke6.log`):
  - `set_start_method("fork")` после `from multiprocessing import *`. Ошибка `smoke1.log`:
    `RuntimeError: An attempt has been made to start a new process before the current process has finished
    its bootstrapping phase` — на macOS Python 3.12 по умолчанию `spawn`, и каждый рабочий процесс `Pool`
    заново исполняет скрипт без `if __name__ == '__main__'`. `fork` — способ запуска по умолчанию на Linux,
    где работал Kaggle. Правка платформенная (нужна только на macOS).
  - `np.array_split(df, cpu_count())` → `[df.iloc[i] for i in np.array_split(np.arange(len(df)), cpu_count())]`.
    Ошибка `smoke2.log`: `KeyError: 'ps_car_13'` в `transform_df` — numpy 2 / pandas 3 режут DataFrame на
    массивы без имён колонок; правка возвращает куски строк как DataFrame, как в pandas того времени.
  - `np.int` → `int` (три места). Ошибка `smoke3.log`: `AttributeError: module 'numpy' has no attribute 'int'`.
  - `xgb.train(..., feval=gini_xgb, ...)` → `custom_metric=gini_xgb`. Ошибка `smoke4.log`:
    `TypeError: train() got an unexpected keyword argument 'feval'`. Метрика получает вероятности, как и
    `feval` для встроенной цели; ранняя остановка идёт по последней метрике — `valid-gini` (видно в логе).
  - `ntree_limit=model.best_ntree_limit+45` → `iteration_range=(0, model.best_iteration+1+45)`. Ошибка
    `smoke5.log`: `AttributeError: 'Booster' object has no attribute 'best_ntree_limit'`. В старом xgboost
    `best_ntree_limit` = `best_iteration + 1` при одном дереве на раунд (не проверено запуском старой версии).
- Не изменено и не пропущено ничего из вычислений: печать `cross_val_score` стекера (строки 155–156) остаётся
  в оригинале; в адаптере её нет, она ни на что не влияет.
- Seed. Запуск автора: xgboost `seed` 99, первые три LightGBM `random_state` 99, четвёртый LightGBM без seed —
  умолчания LightGBM (05.11 m). Разбиение `train_test_split(..., random_state=99)` (строка 47) и фолды
  `StratifiedKFold(random_state=2016)` (строка 131) — seed автора, в обоих запусках не меняются.
  Шумовой запуск (`patches-noise.json`): `seed` 100, `random_state` 100 у трёх LightGBM, у четвёртого —
  умолчания + 1 (`data_random_seed=2, feature_fraction_seed=3, bagging_seed=4, drop_seed=5,
  objective_seed=6, extra_seed=7`). Так же сдвигает seed адаптер (seed s → 99 + s и умолчания + s).
- Недетерминизм LightGBM: без `deterministic` два запуска оригинала с одним seed расходятся в шестом знаке
  счёта стекера (адаптер на срезе 10 000 строк: до 2,9e-6 между двумя запусками); оригинал оставлен как
  написан, адаптер ставит `deterministic=True, force_row_wise=True`.
