# Правки ноутбука danielsousa/lightgbm-rfecv-bayessearchcv для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0), из
папки прогона (`seed_a/`, `seed_b/`) рядом с частями `tools/parts.py`.

- Ввод: `../input/train.csv`, `test.csv` → `../train_part.csv`, `../test_part.csv` — обучающая и отложенная части
  по домохозяйствам (20.10/9). Вывод не менялся: автор пишет `prediction.csv` в текущую папку.
- Пропущены ячейки 74–76: проверка автора на случайном разбиении людей 80/20, только печатает F1; модель затем
  обучается заново на всех строках (ячейка 85). `early_stopping_rounds` в `fit` LightGBM 4 не принимает.
- Совместимость, без изменения логики: сняты импорты matplotlib и skopt (нужны только закомментированному поиску и
  графикам в строковых литералах ячеек 65–70); `pd.set_option('future.infer_string', False)` — строки как `object`,
  как их читал pandas 2018 года (автор выбирает edjefe/edjefa по `dtypes == object`); в `correct_targets`
  `int(series)` → `int(series.iloc[0])` (pandas 3 не приводит Series к int).
- Seed (решение пользователя 01.11/a): у автора `random_state=None`; прогон автора — `random_state=0`
  (`patches.json`), шумовой прогон — `random_state=1` (`patches-noise.json`).
