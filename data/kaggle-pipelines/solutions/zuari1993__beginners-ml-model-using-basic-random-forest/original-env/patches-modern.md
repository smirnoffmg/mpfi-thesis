# Правки скрипта zuari1993/beginners-ml-model-using-basic-random-forest для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1):
`python original.py <work> <out> <seed>`.

- Ввод: `/kaggle/input/homesite-quote-conversion/train.csv.zip`, `test.csv.zip` → `<work>/train_part.csv` и
  `<work>/test_part.csv` — обучающая и отложенная части общего разбиения (20.10/2, `tools/parts.py`); отсюда `import sys`.
  Вывод: посылка (`QuoteNumber` и вероятность класса 1, как у автора) → `<out>/output_submission.csv`.
- Совместимость: сняты импорты `plot_roc_curve`, `plot_confusion_matrix` (удалены из scikit-learn 1.2) и matplotlib
  (его нет в окружении) и строки 81–85 с этими графиками; на модель и посылку они не влияют.
- Детерминизм: `cls_to_encode = set(...)` → `sorted(set(...))`. Порядок обхода множества строк зависит от seed хэша
  процесса, и с ним меняется порядок четырёх колонок one-hot (Field12, PropertyField30, PropertyField37,
  PropertyField5), а значит, и какие признаки вытягивает лес; состав колонок тот же. Адаптер сортирует так же.
- Seed: автор лес не сидирует (глобальный генератор numpy, каждый запуск свой). `RandomForestClassifier(n_jobs=-1)` →
  `RandomForestClassifier(n_jobs=4, random_state=int(sys.argv[3]))`: seed_a — 0, шумовой seed_b — 1. Деревья от
  числа потоков не зависят; `n_jobs=4`, потому что на Mac параллельно идут другие сверки. Разбиение автора
  `train_test_split(..., random_state=42)` не тронуто.
