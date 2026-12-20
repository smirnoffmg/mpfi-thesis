# Правки скрипта dimitrislev/xgboost-benchmark для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1):
`tools/to_script.py original/xgboost-benchmark.py original.py original-env/patches.json`, затем `/work/` → рабочая папка.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения, 20.10/2).
- Вывод: `sample_submission.csv` для отложенной части нет, поэтому `QuoteNumber` берётся из `/work/test_part.csv`;
  колонка посылки записывается как `sample['QuoteConversion_Flag'] = ...` (присваивание атрибутом новую колонку
  не создаёт), файл — `/work/out/xgb_benchmark.csv` с `float_format='%.17g'`, чтобы float32 не терял знаков в тексте.
- Потоки: `nthread=-1` → `nthread=4` до первого прогона (разрешённая правка ограничения потоков; на смоук-прогоне
  user/real = 10,89/6,79 с ≈ 1,6, на полном 54,19/20,31 ≈ 2,7 — вложенных пулов нет).
- Совместимость, каждая после ошибки прогона:
  - `from sklearn.cross_validation import train_test_split` → `sklearn.model_selection` (смоук-прогон 1,
    `ModuleNotFoundError: No module named 'sklearn.cross_validation'`); функция в скрипте не вызывается.
  - `clf.fit(train, y, eval_metric="auc")` → `clf.set_params(eval_metric="auc")` и `clf.fit(train, y)` (смоук-прогон 2,
    `TypeError: XGBClassifier.fit() got an unexpected keyword argument 'eval_metric'`); набора для оценки автор
    не передаёт, метрика ни на что не влияет.
  - `pd.set_option('future.infer_string', False)` после импорта pandas (смоук-прогон 3, `ValueError: DataFrame.dtypes
    for data must be int, float, bool or category ... Invalid columns:Field6: str, Field10: str, ...`): в pandas 3
    текстовые колонки без пропусков читаются как `str`, проверка автора `dtype=='object'` их пропускала
    (кодировались только 7 колонок с пропусками, где `fillna(-1)` делал `object`), и xgboost отказывался от строк.
    С опцией строки читаются как `object`, как у pandas 2015 года: кодируются все 27 текстовых колонок.
- Не правилось: `silent=True` — xgboost 3 пишет «Parameters: { "silent" } are not used», на обучение не влияет.
- Шумовой запуск (`patches-noise.json`): то же плюс `seed = k*100+22` → `k*100+23` (зерно каждой из трёх моделей + 1,
  как адаптер с seed 1).
