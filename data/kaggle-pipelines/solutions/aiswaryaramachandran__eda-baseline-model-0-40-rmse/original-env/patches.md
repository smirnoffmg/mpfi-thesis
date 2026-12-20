# Правки ноутбука aiswaryaramachandran/eda-baseline-model-0-40-rmse для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`tools/parts.py`, каталог
  `work/` во временной папке сверки). В таблице соревнования нет `dropoff_datetime` (TRAIN_ONLY), поэтому сняты строки,
  которые её разбирают: `pd.to_datetime` (ячейка 3) и `dropoff_date`/`dropoff_day`/`dropoff_hour`/`dropoff_day_of_week`
  (ячейка 11), и эти пять колонок убраны из `drop_cols` ячейки 88. Автор их только создаёт и выбрасывает.
- Вывод: посылка случайного леса (ячейка 109) пишется в `$E71_OUT/submission_random_forest_baseline.csv`. Промежуточные
  `input_training.csv`/`input_testing.csv` (ячейки 95, 97) пишутся и читаются в рабочем каталоге запуска, как у автора
  (скрипт запускается из отдельной папки `run_a/`, `run_b/`).
- Пропущены ячейки 5, 8, 19–59, 65–82 кроме оставленных (разведка, таблицы выбросов, карты folium и графики), 91 (печать
  размеров), 101–104 (линейная регрессия и её посылка: последняя посылка — лес, 21.10/1), 108 (оценка на валидации
  автора), 110 (пустая). Ячейка 79 (`avg_speed_kph` и график) пропущена, колонка убрана из `drop_cols` ячейки 88: автор
  её создаёт только для графиков и выбрасывает. Оставлены 0, 1, 3, 11, 13, 15, 16, 17, 62, 63, 73, 85, 88, 90, 93–99,
  106, 107, 109.
- Совместимость, без изменения логики: сняты импорты matplotlib, seaborn, folium и стиль графиков, строки графика в
  ячейке 73 после KMeans; `pd.set_option('display.max_colwidth', -1)` → `None` (pandas 3 не принимает -1);
  `sklearn.preprocessing.Imputer` → `sklearn.impute.SimpleImputer as Imputer` (класс удалён; автор его не вызывает,
  `imputation=False`); `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2018 года,
  иначе `LabelEncoding` (ячейка 96, проверка `dtype == 'object'`) не кодирует `store_and_fwd_flag` и лес падает на 'N'.
  KMeans берёт сегодняшний `n_init='auto'` — так же и в адаптере.
- Seed: у автора всё с seed (KMeans `random_state=0`, `train_test_split(..., random_state=42)`, лес `random_state=42`).
  Запуск автора — без изменений; шумовой запуск — `RandomForestRegressor(n_estimators = 100, random_state = 1)`
  (замена в сгенерированном скрипте), KMeans и разбиение автора не меняются ни в одном запуске, как и в адаптере.
