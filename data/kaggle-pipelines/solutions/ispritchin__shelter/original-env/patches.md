# Правки ноутбука ispritchin/shelter для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).
`patches.json` — запуск автора (seed 0), `patches-noise.json` — шумовой запуск (seed 10000); файлы
отличаются только seed модели в ячейке 61.

- Ввод: `/kaggle/input/shelter-animal-outcomes/train.csv.gz`, `test.csv.gz` (ячейка 9) →
  `/work/train_part.csv`, `/work/test_part.csv` — обучающая и отложенная части общего разбиения (20.10/2).
- Вывод: столбец `ID` посылки (ячейка 64) берётся из `AnimalID` файла `/work/test_part.csv` (в отложенной
  части train нет столбца `ID` теста Kaggle); посылка пишется в `/work/out/submission.csv` (ячейка 65).
- Пропущены ячейки, которые только рисуют или показывают и ничего не дают посылке: 7 (настройка графиков),
  17, 19, 21, 22, 25, 28, 33–36, 39 (графики seaborn), 63 (показ `sample_submission`, файл нигде больше не
  читается). С ними снят импорт seaborn и matplotlib (ячейка 5); `%matplotlib inline` снимает `to_script.py`.
  Остальные ячейки показа (`head()`, `isna().mean()`, важность признаков) оставлены: в скрипте это выражения
  без действия.
- Совместимость, без изменения логики:
  - `read_csv(..., date_parser=date_parser)` → `read_csv(..., date_format='%Y-%m-%d %H:%M:%S')` (ячейка 9),
    формат — тот же, что в `dateparse` автора. Ошибка первого пробного запуска:
    `TypeError: read_csv() got an unexpected keyword argument 'date_parser'` (pandas 3 убрал параметр;
    замену `date_format` называет предупреждение об устаревании pandas 2).
  - `data_train[common_column_names]` → `data_train[sorted(common_column_names)]`, так же для теста
    (ячейка 9). Ошибка второго пробного запуска: `TypeError: Passing a set as an indexer is not supported.
    Use a list instead.` `sorted` заодно фиксирует порядок, который у множества строк зависит от seed хеша
    (01.11 a); порядок этих колонок до модели не доходит — признаки выбираются по именам (ячейки 41, 54).
- Seed (01.11 a): итоговая `GradientBoostingClassifier()` (ячейка 61) у автора без `random_state`;
  в запуске автора `random_state=0`, в шумовом `random_state=10000`. В адаптере — seed модели прогона.
- Не засеяны (05.11 p): разбиение `train_test_split` и `GradientBoostingClassifier(n_estimators=500)`
  ячейки 57 — их выход (точность и log loss валидации, ячейки 59–60, матрица ошибок) в посылку не идёт;
  вычисление оставлено.
- Дрейф без ошибки, не правится (05.11 s): в pandas 3 строки читаются типом `str`, и `str.contains` на
  пропуске даёт `False` (проверено в pandas 3.0.6; на `object` — `NaN`, как читал строки pandas автора;
  версия автора не запускалась). Поэтому импутер флагов пола (ячейка 48) пропуска не видит, флаги пустого
  `SexuponOutcome` — `False`. В данных это одна строка обучающей части (A667395). Так же в адаптере.
