# Правки скрипта jianyu/my-first-submission для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).
`patches.json` — запуск с seed автора (0), `patches-noise.json` — шумовой запуск (seed 1); оба полные,
пути — заглушка `/work/`.

- Ввод и вывод: `../input/train.csv`, `test.csv` (строки 8–9) → `/work/train_part.csv`, `/work/test_part.csv` —
  обучающая и отложенная части общего разбиения; посылка (строка 122) → `/work/out/submission.csv`.
- Seed (01.11 a): автор не задаёт seed ни `RandomForestRegressor()` (строка 22, вызывается дважды — для train и
  для test), ни `ExtraTreesClassifier` (строка 108). В `patches.json` обоим `random_state=0`, в
  `patches-noise.json` — `random_state=1`; та же замена строки 22 действует на оба вызова `preprocess`.
- Совместимость (20.10/7), тихое изменение pandas 3: строка 24
  `data.Hillshade_3pm.loc[data.Hillshade_3pm==0]=...` под Copy-on-Write ничего не записывает. Первый пробный
  запуск (5000 строк, без правки) напечатал для строки 24 дважды
  `ChainedAssignmentError: A value is being set on a copy of a DataFrame or Series through chained assignment.
  Such chained assignment never works to update the original DataFrame or Series ...`; в обучающей части
  после такой записи остаются все 68 нулей `Hillshade_3pm`, с правкой — ни одного. Правка:
  `data.loc[data.Hillshade_3pm==0, 'Hillshade_3pm']=...` — одна запись `.loc`, как советует сообщение pandas;
  так же в адаптере. При pandas автора цепочечная запись меняла исходную таблицу (с предупреждением
  SettingWithCopy) — не проверено запуском.
- Потоки: в скрипте нет бустингов; леса scikit-learn с `n_jobs` по умолчанию (один поток), не менялись.
  user/real полного запуска 0,97.
- Ничего не пропущено: графиков в скрипте нет, печать (строки 93, 106, 111, 124) оставлена.
