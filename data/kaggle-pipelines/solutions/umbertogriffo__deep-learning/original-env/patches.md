# Правки скрипта umbertogriffo/deep-learning для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, tensorflow 2.21.0,
keras 3.15.1, scikeras 0.13.0). `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой; файлы
полные и отличаются только seed Keras (42 и 43) и каталогами вывода (`out_a`/`seed_a` и `out_b`/`seed_b`).

## Ввод и вывод

- `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная части
  общего разбиения); `ls ../input` (l. 17) → `ls /work/`.
- Посылка `keras-baseline.csv` (l. 334) → `/work/seed_a/keras-baseline.csv` с `float_format='%.17g'`;
  посылки фолдов (l. 222) и чекпойнт `keras_model.h5` (l. 34) → `/work/out_a/` (в шумовом запуске `out_b`, `seed_b`),
  чтобы в каталоге seed лежала одна посылка. Каталоги создаются до запуска.

## Пропущено (только графики)

- Импорты `matplotlib.pyplot` и `pylab.savefig` (l. 9, 11), графики истории (l. 280–300) и график предсказаний на
  валидации (l. 306–317, включая `predicted = estimator.predict(X_val)`, который идёт только в график).

## Потоки, детерминизм и seed (01.11 a), до первого прогона

- В начало: `tf.config.threading.set_intra_op_parallelism_threads(4)`, `set_inter_op_parallelism_threads(1)` —
  ограничение потоков, как `CES_N_JOBS=4` в адаптере; `tf.config.experimental.enable_op_determinism()`.
- Автор задаёт только `np.random.seed(42)` (l. 38); в Keras 3 он не задаёт ни весов, ни dropout, ни перемешивания.
  После него — `keras.utils.set_random_seed(42)` (шум: 43), и тот же вызов ещё раз прямо перед итоговым `fit`
  (l. 266), чтобы итоговая модель не зависела от того, сколько случайных чисел съела кросс-валидация. Seed 42
  у `KFold` (l. 178) и `train_test_split` (l. 263) — авторские, не меняются.
- Пользователь/реальное время: смоук на 1000 строк 61,8/39,1 с; полные прогоны 153,6/81,4 с и 115,9/64,7 с —
  меньше 4, вложенных пулов нет.

## Совместимость (каждая — после ошибки в прогоне оригинала)

1. `from keras.wrappers.scikit_learn import KerasRegressor` → `from scikeras.wrappers import KerasRegressor`
   (в Keras 3 обёртки нет, scikeras — её преемник). Ошибка: смоук 1, строка 12 лога,
   `ModuleNotFoundError: No module named 'keras.wrappers.scikit_learn'`.
2. Снят `nb_epoch=300` (l. 157). Ошибка: смоук 2, строка 99, `TypeError: model() got an unexpected keyword argument
   'nb_epoch'` — scikeras передаёт незнакомые параметры в функцию сборки. Обёртка Keras 2 принимала `nb_epoch` для
   совместимости и не использовала его, число эпох задаёт `epochs=500` в `fit` (не проверено запуском).
3. `K.sum`, `K.square`, `K.mean` в `r2_keras` (l. 102–103) → `keras.ops.sum`, `keras.ops.square`, `keras.ops.mean`
   (`K.epsilon()` оставлен). Ошибка: смоук 3, строка 144, `AttributeError: module 'keras.backend' has no attribute 'sum'`.
4. `pd.get_dummies(total[cf], ...)` (l. 62–65) + `dtype=np.uint8`. Ошибка: смоук 4, строка 144,
   `ValueError: Invalid dtype: object` в `model.fit`: pandas 2+ делает bool-дамми, и `.values` из int64 и bool —
   массив object; pandas автора делал uint8 (изменение умолчания в pandas 2.0).
5. `history.history.keys()` (l. 278) → `history.history_.keys()`. Ошибка: смоук на 1000 строк, строка 5499,
   `AttributeError: 'KerasRegressor' object has no attribute 'history'. Did you mean: 'history_'?` — `fit` в scikeras
   возвращает сам оценщик.
6. `estimator.set_params(callbacks=callbacks)` перед обоими `estimator.fit` (l. 199, 267). Тихое изменение без
   ошибки, вызванное правкой 1: scikeras выбрасывает `callbacks`, переданные в `fit` (scikeras/wrappers.py,
   `_fit_keras_model`: `fit_args = {k: v ... if not k.startswith("callbacks")}`, затем `fit_args["callbacks"] =
   self._fit_callbacks`), а обёртка Keras 2 передавала их в `model.fit`. Проявилось в прогонах: в полноразмерном
   смоуке фолд 0 прошёл 437 эпох без остановки при patience 20, в смоуке на 1000 строк все четыре фолда и итоговый
   `fit` прошли по 500 эпох; чекпойнт не записан (базовый прогон адаптера упал на `load_model`:
   `FileNotFoundError ... keras_model.h5`), и оригинал предсказывал бы весами последней эпохи через ветку
   `os.path.isfile` (l. 303). После правки: ранняя остановка на эпохах 31–107, чекпойнт пишется.

## Не исправлено (05.11 s)

- В Keras 3 и scikeras метрика `r2_keras` получает `y_true` формы (batch,) и `y_pred` формы (batch, 1): разность
  `y_true - y_pred` растягивается в матрицу batch × batch, и `val_r2_keras` в логе около −50 вместо R². Это поведение
  библиотек, а не кода автора; по нему работают EarlyStopping и ModelCheckpoint — одинаково в адаптере и в оригинале.
  Что Keras 2 расширял цель до (n, 1) и метрика была R², не проверено запуском.
