# Правки ноутбука willkoehrsen/a-walkthrough-and-a-challenge для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, matplotlib 3.11.2,
seaborn 0.13.2). `patches.json` — прогон автора (seed 100 везде, как у автора), `patches-noise.json` — шумовой прогон.
Скрипт: `to_script.py <ipynb> original.py patches.json`, затем `/work/` заменяется на рабочую папку один раз.
Сценарий запускается из отдельной рабочей папки: ранние посылки (`sub_lr_simple.csv`, `sub_rf_simple.csv`,
`sub_rf_8_features.csv`, `sub_rf_frac_time.csv`, `sub_rf_all_features.csv`) пишутся в текущую папку, как у автора,
и не сравниваются.

## Ввод и вывод

- `../input/train.csv` → `/work/train_part.csv` (обучающая часть общего разбиения, 80 000 строк; `nrows = 5_000_000`
  остаётся и на нашей части ничего не отсекает, 05.11 v), `../input/test.csv` → `/work/test_part.csv` (отложенная часть).
- Последняя посылка (ячейка 184, `sub_rf_tuned.csv`, 21.10/1) → `/work/out/sub_rf_tuned.csv` с `float_format='%.17g'`.

## Пропущенные ячейки (только графики и показ, в посылку ничего не идёт)

8, 17, 18, 20, 29, 31 (карта Нью-Йорка по URL), 32, 38, 39, 43, 47, 48, 60, 63, 66, 77, 80, 81, 83 и 112 (`data.corr()`
только для графика), 101, 130, 141, 143, 145, 147, 152, 162, 168, 172–174 (предсказание леса на валидации только для
графиков и `describe`). В смешанных ячейках убраны только строки графиков: 13 (столбики корзин), 36
(`plot_data = data.sample(1_000_000, ...)` — выборка только для графиков 38–39), 56 и 57 (kdeplot), 118 (distplot),
132 и 184 (гистограммы). matplotlib и seaborn остаются: `palette` из ячейки 1 нужна ячейке 34, цвет из ячейки 36
убирает из списка признаков ячейка 166.

## Ограничение потоков (разрешённая правка)

`n_jobs = -1` → `n_jobs = 4` у леса ячейки 115, леса по умолчанию в `model_rf` (ячейка 126), `RandomizedSearchCV`
(ячейка 177) и `model.n_jobs` (ячейка 182). Лес внутри поиска остаётся с `n_jobs=None`: вложенных пулов нет
(user/real 3,8 на прогоне 10 000 строк и 3,8 на полном прогоне адаптера).

## Правки после ошибок (по одной на ошибку, логи прогонов на срезе 10 000 строк)

1. Ячейки 88 и 155: `test_size = 1_000_000` → `test_size = 0.2`. Ошибка (smoke1.log):
   `ValueError: test_size=1000000 should be either positive and smaller than the number of samples 9575`. На полной
   нашей части после фильтров 76 647 строк — меньше миллиона. 02.11 (e) / 05.11 (v): та же доля, что у автора
   (1 000 000 из 5 000 000 прочитанных в ячейке 3 строк; ячейка 87: «validation set with 1 million observations»).
   Выбор доли — вопрос REVIEW (см. check.json).
2. Ячейка 1: `pd.set_option("future.infer_string", False)`. Ошибка (smoke2.log): `ValueError: Input contains NaN`
   в стратификации ячейки 88. В pandas 3 `pd.cut(...).astype(str)` (ячейка 13) оставляет NaN вместо строки `'nan'` и
   пишет корзины как `'(0.0, 5.0]'`, поэтому ни `== 'nan'`, ни `== '(5, 10]'` не срабатывают (проверено пробой:
   `['(0.0, 5.0]', '(5.0, 10.0]', nan]` против `['(0, 5]', '(5, 10]', 'nan']` с опцией). Так же сделано в принятом
   skooch/xgboost. Метки корзин задают порядок классов стратифицированного разбиения.
3. Ячейка 99: `lr.predict(test[[...]].fillna(0))`. Ошибка (smoke3.log): `ValueError: Input X contains NaN.
   LinearRegression does not accept missing values` — строка 16485 отложенной части без координат высадки. 02.11 (e);
   это ранняя посылка линейной регрессии, в последнюю посылку не идёт. Лес (ячейки 118, 128, 184) пропуски принимает
   сам, в адаптере правки нет.
4. Ячейка 135: `pd.datetime(1900, 1, 1)` → `pd.Timestamp(1900, 1, 1)`. Ошибка (smoke4.log): `AttributeError: module
   'pandas' has no attribute 'datetime'`. Значение по умолчанию не используется: автор передаёт `start_ref`.
5. Ячейка 135: `fld.dt.week` → `fld.dt.isocalendar().week`. Ошибка (smoke5.log): `AttributeError:
   'DatetimeProperties' object has no attribute 'week'` (удалено в pandas 2; замена по документации pandas).
   `pickup_Week` в признаки последней модели не входит.
6. Ячейка 179: `data.sample(100_000, ...)` → `data.sample(min(100_000, len(data)), ...)`. Ошибка (smoke6.log):
   `ValueError: Cannot take a larger sample than population when 'replace=False'`. 02.11 (e) / 05.11 (v): ограничение
   выше нашего числа строк, берутся все строки в перемешанном порядке.
7. Ячейка 177: `'max_features': ['auto', ...]` → `[1.0, ...]`. Ошибка (smoke7.log): `UserWarning: One or more of the
   test scores are non-finite` — 9 из 100 кандидатов поиска с `'auto'` падают при обучении и получают nan. По
   документации scikit-learn (whats_new 1.1) `'auto'` у RandomForestRegressor равен 1.0, объявлен устаревшим в 1.1 и
   удалён в 1.3. Позиция в списке та же, поэтому выборки ParameterSampler не меняются.

## Сиды

Автор задаёт `RSEED = 100` разбиению (ячейки 88, 155), выборке для поиска (179), поиску и лесу (177): прогон автора
идёт с ними. Шумовой прогон (`patches-noise.json`): `RandomForestRegressor(random_state = RSEED + 1)` и
`RandomizedSearchCV(..., random_state=RSEED + 1)`; сиды разбиения и выборки фиксированы автором и не меняются.
Леса ячеек 115 и 126 без сида (05.11 p): их посылки не последние, глобальное состояние numpy последняя модель не читает.
