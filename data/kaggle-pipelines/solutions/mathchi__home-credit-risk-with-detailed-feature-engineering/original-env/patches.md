# Правки ноутбука mathchi/home-credit-risk-with-detailed-feature-engineering для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
Два файла правок: `patches.json` — запуск автора (seed LightGBM по умолчанию), `patches-noise.json` — шумовой
запуск, тот же файл плюс `random_state=1` в `LGBMClassifier`.

## Ввод и вывод

- `original-env/inputs.py WORKDIR` строит входные файлы автора из частей `tools/parts.py`: `application_train.csv` и
  `application_test.csv` — обучающая и отложенная части общего разбиения (20.10/2), только собственные колонки
  заявки (кадр адаптера несёт ещё агрегаты побочных таблиц PREV_/CCB_/BB_, которые автор считает сам), скопированные
  как текст; шесть побочных таблиц — целые таблицы Kaggle (ссылки), как их читает автор.
- Пути `../input/home-credit-default-risk/<файл>` → `/work/<файл>`; посылка → `/work/out/submission_lightgbm.csv`
  с `float_format='%.17g'`.

## Пропущено (только графики и вывод на экран, в посылку ничего не идёт)

- Ячейка 6 (`display_importances`, график важности) и её вызов в ячейке 31; ячейка 7 (печать сердечка ASCII).
  Импорты matplotlib и seaborn сняты вместе с ними. Расчёт out-of-fold AUC и таблица важности в ячейке 31 оставлены.

## Ограничение потоков

- `n_jobs = -1` → `n_jobs = 4` у `LGBMClassifier` (ячейка 31; разрешённая правка совместимости, три агента делят
  12 ядер). Другого пула нет: pandas и scikit-learn здесь однопоточны. user/real: smoke 1,56, полный запуск автора
  2,47, шумовой 2,33 — вложенных пулов нет.

## Совместимость (20.10/7), каждая — после ошибки в smoke-запуске оригинала (10000 строк обучения, 2000 отложенных)

1. `df = df.append(test_df).reset_index()` → `pd.concat([df, test_df]).reset_index()` (ячейка 9). Запуск 1, строка 16
   лога: `AttributeError: 'DataFrame' object has no attribute 'append'` (pandas 2 убрал `append`).
2. `if df_prev[i].dtypes == "O":` → `... or pd.api.types.is_string_dtype(df_prev[i])` (ячейка 21), как в принятом
   shivamb. Запуск 2, строка 65: `KeyError: "Label(s) ['CHANNEL_TYPE_AP+ (Cash loan)', ...] do not exist"` — в pandas 3
   текстовые колонки имеют тип `str`, а не `object`, и не попадали в one-hot.
3. `clf.fit(..., verbose = 200, early_stopping_rounds = 200)` → `callbacks = [early_stopping(200),
   log_evaluation(200)]`, импорт двух функций из lightgbm (ячейки 3, 31). Запуск 3, строка 53:
   `TypeError: LGBMClassifier.fit() got an unexpected keyword argument 'verbose'` (LightGBM 4).
4. `df['DAYS_EMPLOYED'].replace(365243, np.nan, inplace = True)` → `df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)`
   (ячейка 9). Ошибки нет, но изменение молчаливое: запуск 3, строка 3 лога — `ChainedAssignmentError: ... Such inplace
   method never works to update the original DataFrame or Series ... (due to Copy-on-Write)`; без правки значение
   365243 оставалось бы в колонке (17892 из 100000 строк кадра). Та же запись в адаптере.
5. `pd.get_dummies(CCB, columns= ['NAME_CONTRACT_STATUS'] )` → `..., dtype=np.uint8)` (ячейка 18). Запуск 4, строки
   68–69: `ValueError: pandas dtypes must be int, float or bool. Fields with bad pandas dtypes:
   CCB_NAME_CONTRACT_STATUS_Active_MIN: object, CCB_NAME_CONTRACT_STATUS_Active_MAX: object`. pandas 2+ делает
   bool-дамми, их min/max после левого слияния с NaN становятся object; pandas 1.x делал uint8 (тогда min/max после
   слияния — float). uint8 возвращает поведение старого pandas, значения те же 0/1.

## Оставлено как у автора

- `df_prev[(...)]['NEW_INSURANCE'] = np.nan` (ячейка 21) пишет в копию и в старом pandas, и в новом (в pandas 3 —
  предупреждение `ChainedAssignmentError`, запуск 3, строка 20); ничего не меняет, правки нет.
- `silent=-1` у `LGBMClassifier`: LightGBM 4 передаёт его как неизвестный параметр, без ошибки.
- `bb_agg['STATUS_2_SUM']^2` и т.д. (ячейка 11) — XOR, не степень; ошибка автора, перенесена.
- Остановка: в списке eval_set первым идёт обучающий фолд; ранняя остановка LightGBM 4 его пропускает (в логе лучшие
  итерации берутся по `valid_1`). Делал ли это LightGBM автора — не проверено.

## Seed

- Автор не задаёт `random_state` у `LGBMClassifier`: запуск автора оставляет seed LightGBM по умолчанию (05.11 m;
  feature_fraction_seed 2 — единственный случайный шаг, bagging выключен: subsample без subsample_freq). Шумовой
  запуск: `random_state=1`. KFold автора с `random_state=1001` не меняется.
