# Правки ноутбука akkibansal/box-office-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения, 20.10/2).
- Вывод: последняя посылка (ячейка 81, GradientBoosting; 21.10/1) → `/work/out/submission_GradientBoosting.csv`.
- Пропущены ячейки разведки и графиков (2, 3, 9, 11, 15, 17, 20, 26, 30, 34, 36, 37, 39, 43, 46, 54, 55, 72),
  печать кросс-валидации LinearRegression и леса (61, 63) и ранние посылки (66, 67, 69, 71, 73, 74, 76–79):
  посылкой переносится последняя. Ни одна пропущенная ячейка не тратит глобальный генератор numpy до ячейки 70
  (лес в 63 с `random_state=0`).
- Совместимость: сняты импорты matplotlib, seaborn, wordcloud и строки `sns.catplot`/`plt.title` в ячейках 5, 7, 23,
  49 (только графики; признаки этих ячеек оставлены).
- Seed (решение 01.11 a): у автора `train_test_split` (ячейка 70) и `GradientBoostingRegressor()` (ячейка 80) без
  seed; в прогоне автора `patches.json` им дан `random_state=0`, в шумовом `patches-noise.json` — `random_state=1`.
  В адаптере оба получают seed модели.
- Без правки оставлено: ячейка 38 берёт даты теста из обучающей таблицы (`test['release_date']=pd.to_datetime(data['release_date'])`),
  pandas выравнивает по индексу; ячейка 51 заполняет пропуски `runtime` теста средним самого теста.
