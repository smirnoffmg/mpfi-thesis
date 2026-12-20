# Правки скрипта joydeb28/forest-cover-type-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1). Два файла правок, каждый
полный: `patches.json` — запуск с seed 0 (сид адаптера), `patches-noise.json` — шумовой запуск с seed 1.

- Ввод и вывод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и
  отложенная части общего разбиения); посылка `sampleSubmission.csv` → `/work/out/`.
- Совместимость: `from sklearn import cross_validation` → `from sklearn import model_selection as cross_validation`
  (модуль удалён в scikit-learn 0.20; первый запуск упал с `ImportError: cannot import name 'cross_validation'`).
  `train_test_split` в `model_selection` тот же.
- Сиды (01.11 a): автор не задаёт seed ни `train_test_split` (строка 16), ни лесу (строка 19). В `patches.json` обоим
  дано `random_state=0`, в `patches-noise.json` — `random_state=1`. Посылку даёт только лес строки 26, переобученный
  на всей обучающей части; разбиение 90/10 влияет лишь на печатную точность.
- Потоки: лесу добавлено `n_jobs=4` (разрешённое ограничение; у автора лес однопоточный, `n_jobs` по умолчанию).
- Число деревьев: `RandomForestClassifier()` без параметров. У автора scikit-learn до 0.20 (есть `cross_validation`),
  где по умолчанию 10 деревьев (100 — с 0.22); не проверено запуском. Оригинал и адаптер берут умолчание нынешней
  библиотеки, 100 деревьев (20.10/7). Логика не менялась, ни одна ячейка не пропущена.
