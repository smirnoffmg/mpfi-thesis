# Правки скрипта cesarboucas/oneclasssvm для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).
Два файла правок: `patches.json` — прогон автора (разбиение с `random_state=0`, вывод в `/work/seed_a/`),
`patches-noise.json` — шумовой прогон (`random_state=1`, вывод в `/work/seed_b/`); в остальном они совпадают.

- Ввод: автор читает `../input/{train,test}_{date,numeric}.csv`. Четыре файла строит `make_inputs.py WORKDIR`
  из `train_part.csv` и `test_part.csv` (tools/parts.py) в `WORKDIR/input/`: 18 колонок дат, которые адаптер
  присоединяет к общему кадру из `train_date`, — в `*_date.csv` вместе с Id, остальные колонки — в
  `*_numeric.csv`; порядок строк и колонок — как в частях, то есть как в файлах Kaggle. Чтобы `../input/`
  указывал на `/work/input/`, сразу после `NROWS = 50000` добавлен `os.chdir('/work/seed_a')`
  (`/work/seed_b` в шумовом прогоне). `NROWS` не тронут: обучение — первые 50000 строк обучающей части,
  тест — все 20000 строк отложенной.
- Вывод: автор не пишет посылку — `resultsToCsv` стоит под `if NROWS > 10000000000` (стр. 239–241), условие
  никогда не выполняется; предсказание теста вычисляется и печатается (`np.bincount(response)`, стр. 236).
  После этой печати дописана запись `scores.csv`: Id, метки автора `Response` (выброс = 1) и счёт
  `-clf.decision_function(X_test)`, знак которого и есть метка автора, с `float_format='%.17g'`.
  Сверка идёт по счёту (колонка `score`): метрика протокола — ROC AUC.
- Сид (01.11 a): `train_test_split(X, test_size=0.25)` (стр. 161) у автора без сида; добавлен
  `random_state=0` для прогона автора и `random_state=1` для шумового. Других случайных шагов нет:
  у OneClassSVM нет сида (libsvm без `probability` детерминирован).
- Совместимость, каждая после ошибки дымового прогона (10000 строк), по порядку:
  1. `from sklearn.externals import joblib` → `import joblib`; ошибка: `smoke10k.py, line 4 ...
     ImportError: cannot import name 'joblib' from 'sklearn.externals'`.
  2. `from sklearn.cross_validation import train_test_split` → `from sklearn.model_selection import
     train_test_split`; ошибка: `line 9 ... ModuleNotFoundError: No module named 'sklearn.cross_validation'`.
  3. `from sklearn.preprocessing import Imputer` → `from sklearn.impute import SimpleImputer as Imputer`;
     ошибка: `line 11 ... ImportError: cannot import name 'Imputer' from 'sklearn.preprocessing'`. `Imputer`
     встречается только в закомментированных строках, на вычисления не влияет.
- Ничего не пропущено: валидация (стр. 200–217) и неиспользуемый `loadSet2` остаются в скрипте.
- `inplace=True` в скрипте только у `fillna` целой таблицы (стр. 152, 227), не у выбранной колонки, —
  Copy-on-Write pandas 3 его не отменяет; в журналах прогонов нет `ChainedAssignmentError`.
- Дубли в `usecols` (`L3_S32_F3850`, `L3_S30_F3569`, `L3_S29_F3407` по два раза) pandas 3 принимает и читает
  колонку один раз (прогон: `Train: (50000, 110)`, 108 признаков).
- Потоки: OneClassSVM (libsvm) однопоточный, бустеров нет; полные прогоны user/real 5,90/6,19 и 5,74/5,99 с —
  вложенных пулов нет.
