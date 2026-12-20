# Правки ноутбука mikhailtokar/ml-rgr-dgk для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — запуск с seed автора (42), `patches-noise.json` — шумовой запуск (43); файлы отличаются только seed.

- Ввод и вывод: `../input/DontGetKicked/training.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv`
  (общее разбиение 20.10/2, `tools/parts.py`); посылка `lightgbm_baseline.csv` → `/work/out/`.
- Пропущены ячейки разведки и графиков (7–24, 33, 35, 41–46, 50, 52, 54), график корреляций в конце ячейки 32,
  столбчатая диаграмма в ячейке 55, импорт matplotlib и seaborn (только графики), и логистическая регрессия с
  посылкой `log_reg.csv` (ячейки 60–64): автор называет финальной модель LightGBM (ячейка 66; 21.10/1).
- Совместимость, без изменения логики:
  - `train.median()` → `median(numeric_only=True)` (ячейка 37): pandas 3 падает на категориальных колонках, старый
    pandas их молча отбрасывал;
  - `train["Transmission"].replace("Manual", "MANUAL", inplace=True)` → присваивание с
    `.cat.remove_categories("Manual")` (ячейка 47): цепочка с `inplace` в pandas 3 (copy-on-write) не меняет таблицу,
    а `replace` на категориальной колонке оставляет неиспользуемую категорию "Manual" — она дала бы лишнюю нулевую
    колонку `Transmission_Manual` только в обучающей таблице, и LightGBM отказал бы предсказывать. В pandas 1.x
    `Categorical.replace` при замене на уже существующую категорию удалял старую (по исходному коду pandas 1.3.5,
    `pandas/core/arrays/categorical.py`; версия pandas образа Kaggle автора не записана, не запускалось);
  - `pd.get_dummies(..., columns=<set>, prefix=<set>)` → `sorted(...)` (ячейка 51): pandas 3 не принимает множество
    как список колонок; порядок обхода множества строк у автора зависел от хеширования строк процесса, то есть
    был случайным; сортировка фиксирует его так же, как в адаптере;
  - `train.drop("IsBadBuy",1)` → `axis=1` (ячейка 68): позиционный `axis` удалён в pandas 2.
- Seed (решение 01.11 a): несидированная выборка с возвращением при балансировке (ячейка 55,
  `df_class_1.sample(count_class_0, replace=True)`) получает `random_state=42` в запуске автора и `43` в шумовом.
  LGBMClassifier оставлен как у автора (параметры по умолчанию, без `random_state`, все потоки): без подвыборки
  строк и признаков seed LightGBM на результат не влияет (адаптер с `random_state=42` и 4 потоками совпал с
  оригиналом точно).
