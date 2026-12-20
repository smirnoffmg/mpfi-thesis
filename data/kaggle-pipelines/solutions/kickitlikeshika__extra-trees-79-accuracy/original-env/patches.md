# Правки ноутбука kickitlikeshika/extra-trees-79-accuracy для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод и вывод: `../input/forest-cover-type-prediction/train.csv`, `test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`); посылка `finsubmission.csv` → `/work/out/`.
- Совместимость (по ошибкам `ModuleNotFoundError` в пробном запуске): из ячейки 1 сняты импорты matplotlib, seaborn,
  xgboost и lightgbm — в окружении адаптера их нет, xgboost и lightgbm ноутбук не использует. Пропущены ячейки только с
  графиками (10 — `sns.boxplot`, 12 — тепловая карта корреляций, 14 — диаграммы рассеяния): без снятых импортов они
  не выполняются, на модель не влияют.
- Seed (01.11 a): автор не задаёт seed ни деревьям, ни разбиению 90/10 (ячейка 39). В `patches.json`
  `ExtraTreesClassifier(..., random_state=0)` и `train_test_split(..., random_state=0)`; в `patches-noise.json` — оба 1.
  Разбиение 90/10 влияет только на печатаемые точность и кросс-валидацию (ячейка 42): посылка строится лесом,
  переобученным на всех строках (ячейка 43).
- Потоки: `n_jobs=4` у `ExtraTreesClassifier` (на Mac параллельно идут другие сверки); на результат леса с заданным
  seed не влияет.
- Шумовой запуск: `patches-noise.json` — тот же файл с seed 1 вместо 0 в двух местах.
