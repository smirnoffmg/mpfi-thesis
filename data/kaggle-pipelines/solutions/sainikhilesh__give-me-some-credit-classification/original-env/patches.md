# Правки ноутбука sainikhilesh/give-me-some-credit-classification для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба полные, пути — заглушка `/work/`.

- Ввод и вывод (ячейка 2): `../input/credit/cs-training.csv`, `cs-test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`). В отложенную часть вставлена пустая колонка `SeriousDlqin2yrs` на
  второе место — так устроен `cs-test.csv` Kaggle, и ячейка 38 её удаляет. Вместо `sampleEntry.csv` таблица посылки
  собирается из колонки `Unnamed: 0` отложенной части (файла-образца на эти строки нет). Посылка XGBoost
  `submission.csv` (ячейка 41) пишется в `/work/out/`.
- Пропущены: графики (ячейки 21, 23, 37); лес на SMOTE, k ближайших соседей и их посылки `submission1.csv`,
  `submission2.csv` (42–68) — переносится XGBoost, который автор назвал подходящей моделью в выводе (ячейка 70;
  21.10/1), и на его посылку эти ячейки не влияют (они идут после записи `submission.csv`).
- Совместимость: сняты импорты seaborn и matplotlib (только графики); `fillna(..., inplace=True)` на колонке →
  присваивание (pandas 3, copy-on-write: в первом прогоне ячейка 18 напечатала 411 пропусков `MonthlyIncome` после
  заполнения); `drop('SeriousDlqin2yrs',1)` → `drop('SeriousDlqin2yrs',axis=1)` (ячейки 24 и 38; pandas 3 не принимает
  ось позиционно — TypeError в первом прогоне).
- Потоки: `XGBClassifier(n_jobs=-1)` → `n_jobs=4` (разрешённая правка, машину делят три агента).
- Seed (01.11 (a)): автор не задаёт seed ни `RandomizedSearchCV`, ни бустеру. Поиску добавлен `random_state=0` в запуске
  автора и `random_state=1` в шумовом; бустер в запуске автора остаётся с seed xgboost по умолчанию (0), в шумовом —
  `random_state=1`. Адаптер при seed 0 соответствует запуску автора.
- `/work/` при запуске на Mac подставляется путём рабочей папки.
