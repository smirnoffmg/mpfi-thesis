# Правки скрипта sanjib03/feature-selection-and-random-forest для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1). Два файла правок,
каждый полный: `patches.json` — запуск с seed автора (10), `patches-noise.json` — шумовой запуск (11).

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения 20.10/2); листинг `ls ../input` (строка 12) смотрит в `/work/`.
- Вывод: `submission.csv` → `/work/out/submission.csv` с `float_format='%.17g'`.
- Пропущены строки 74–79 (график важности признаков, `imp_feat_rf` дальше не используется) и импорт matplotlib
  (строка 20), нужный только им.
- Потоки: обоим `RandomForestClassifier` (строки 67–68 и 93) добавлен `n_jobs=4` (общий Mac). На обучение леса
  не влияет; предсказание на 4 потоках суммирует деревья в порядке завершения потоков — отсюда разница до
  5,6e-17 с адаптером, который предсказывает на одном потоке (check.json, e71.note). user/real прогонов 3,4:
  вложенных пулов нет.
- Совместимость (20.10/7), каждая после ошибки прогона:
  - `from sklearn.grid_search import GridSearchCV` → `sklearn.model_selection` — smoke0.log, строка 8:
    `ModuleNotFoundError: No module named 'sklearn.grid_search'`.
  - `train_x['var3'].replace(-999999,0, inplace=True)` и то же для `test` → присваивание
    `train_x['var3'] = train_x['var3'].replace(-999999,0)`. Ошибки нет, но pandas 3 предупреждает — smoke1.log,
    строки 1 и 8: `ChainedAssignmentError: A value is being set on a copy ... Such inplace method never works`.
    Документация pandas 3.0.6 (user guide «Copy-on-Write»: «Calling replace with inplace=True on df["foo"] is a form
    of chained assignment and will not work under CoW») подтверждает: без правки замена молча не выполняется
    (90 строк обучающей части и 26 строк отложенной с -999999 в var3). В pandas автора (2016) замена работала —
    не проверено запуском старого pandas.
- Шумовой запуск: `random_state=10` → 11 у обоих лесов (`patches-noise.json`); фолды GridSearchCV
  (StratifiedKFold без перемешивания) seed не имеют.
