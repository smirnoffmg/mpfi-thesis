# Правки ноутбука ivarvb/notebookte1 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `/kaggle/input/shelter-animal-outcomes/train.csv.gz`, `test.csv.gz` → обучающая и отложенная части общего
  разбиения (`/work/train_part.csv`, `/work/test_part.csv`, пишет `tools/parts.py`); `sample_submission.csv.gz` →
  `/work/sample_submission.csv`, который строит `make_sample_submission.py` (лежит здесь же) по образцу Kaggle:
  `ID` 1..n, `Adoption` 1, остальные 0, целые числа. Запуск: `make_sample_submission.py <workdir>` до скрипта.
- Вывод: `mysubmission.csv` → `/work/out/mysubmission.csv`.
- Ячеек не пропущено (в ноутбуке одна ячейка кода).
- Совместимость: перед `df_submission.iloc[:,1:] = y_tes_predic_proba` столбцы вероятностей приводятся к float.
  pandas 3 отказывается записывать дробные вероятности в целые столбцы образца (`LossySetitemError` в пробном
  запуске); старый pandas молча повышал тип. Значения те же.
- Без правки: `df_train['OutcomeType'].replace([...], [0, 1, 2, 3, 4], inplace=True)` (строки 49–50) под Copy-on-Write
  pandas 3 ничего не делает (`ChainedAssignmentError` в логе), метки остаются строками. Отсортированные строки идут
  в том же порядке, что коды автора 0–4, и в порядке столбцов посылки, поэтому лес и вероятности те же; адаптер
  обучается на тех же строках.
- Потоки: лес автора без `n_jobs` (один поток), ограничение не нужно.
- Шумовой запуск (`patches-noise.json`): `RandomForestClassifier(n_estimators=100, random_state=0)` → `random_state=1`;
  разбиение автора `random_state=42` не меняется.
