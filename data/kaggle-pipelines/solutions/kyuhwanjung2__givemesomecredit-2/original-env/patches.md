# Правки ноутбука kyuhwanjung2/givemesomecredit-2 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод и вывод: `/kaggle/input/GiveMeSomeCredit/cs-training.csv`, `cs-test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`); вместо `sampleEntry.csv` таблица посылки собирается из колонки
  `Unnamed: 0` отложенной части (у нас нет файла-образца на эти строки; `Id` ячейка 21 всё равно перезаписывает);
  посылка в `/work/out/sub2.csv`.
- В ячейке 12 `test.drop(columns = 'SeriousDlqin2yrs')` → `test.copy()`: в тестовом файле Kaggle колонка цели
  пустая, в нашей отложенной части её нет (правка ввода, 02.11 (e)).
- Пропущены ячейки 6–9: импорт matplotlib и seaborn и три графика.
- Правок совместимости не понадобилось.
- Запуск с сидом автора — `patches.json`: автор не задаёт seed, `XGBRegressor()` берёт seed по умолчанию 0.
  Шумовой запуск — `patches-noise.json`: те же правки и `XGBRegressor()` → `XGBRegressor(random_state=1)`;
  предсказания не меняются (модель без подвыборок).
- `/work/` при запуске на Mac подставляется путём рабочей папки; оба запуска с `OMP_NUM_THREADS=4`.
