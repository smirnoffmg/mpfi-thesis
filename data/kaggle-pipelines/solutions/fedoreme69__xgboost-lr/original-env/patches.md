# Правки скрипта fedoreme69/xgboost-lr для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба файла полные, пути — через
заглушку `/work/` (`/work/out/` — каталог посылки этого запуска).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2);
  `ls ../input` (только печать) → `ls /work/`.
- Вывод: дамп деревьев (`gbdt_imbalance_*.txt`, его же скрипт читает обратно в строке 119), файл коэффициентов
  и посылка `gbdt_lr_baseline.csv` пишутся в `/work/out/`.
- Совместимость, без изменения логики:
  - `sklearn.cross_validation` (удалён) → `sklearn.model_selection` для `StratifiedKFold`, `cross_val_score`,
    `KFold` (строки 9, 10, 15);
  - `xgbc.booster()` → `xgbc.get_booster()` (строка 114; в xgboost 3 `booster` — атрибут-строка, вызов падает
    `TypeError: 'NoneType' object is not callable`);
  - `StratifiedKFold(y, n_folds=folds, shuffle=False, random_state=1580)` → `StratifiedKFold(n_splits=folds,
    shuffle=False).split(...)` (строки 153–160); `skf1` сразу превращён в список, потому что строка 171 берёт
    `list(skf1)[i]` в каждом проходе, а генератор `split` исчерпался бы после первого. `random_state` при
    `shuffle=False` ни на что не влиял, новая версия его запрещает;
  - `LogisticRegression(penalty='l1', ...)` дополнен `solver='liblinear'` (строка 162): до scikit-learn 0.22
    liblinear был решателем по умолчанию, нынешний `lbfgs` штраф L1 не принимает
    (`ValueError: Solver lbfgs supports only 'l2' or None penalties, got l1 penalty`).
- Потоки: xgboost получил `nthread=4` (у автора не задано, то есть все ядра), у логистической регрессии
  `n_jobs=-1` → 4 (liblinear этот параметр не использует). На результат не влияет.
- Не тронуто: метка-энкодер строк 79–90 (текстовых колонок нет, до него не доходит; `preprocessing` не
  импортирован), печать AUC на обучающих строках и файл коэффициентов.
- Порядок обхода множества (01.11 a): `for info in feature_set:` → `for info in sorted(feature_set):` (строка 130) в
  обоих файлах правок. Множество строк `feature<value` обходится в порядке, который зависит от хеш-seed процесса,
  от него зависит порядок колонок, а с ним порядок координат liblinear; без фиксации повтор оригинала мог дать
  другие метки (прежний прогон без этой правки разошёлся с адаптером на 8 меток из 15204). Адаптер берёт тот же
  порядок — отсортированные строки разбиений. Ошибки правка не исправляет; это фиксация случайного шага по 01.11 (a).
- Шумовой запуск: `seed=1580` → 1581 у XGBClassifier (без подвыборок не меняет деревья) и `random_state=1580` →
  1581 у логистической регрессии (порядок координат liblinear).
