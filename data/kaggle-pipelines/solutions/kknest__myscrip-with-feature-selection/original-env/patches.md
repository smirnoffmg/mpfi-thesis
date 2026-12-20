# Правки скрипта kknest/myscrip-with-feature-selection для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.5.3).
`patches.json` — прогон с seed автора (0), `patches-noise.json` — шумовой прогон (seed 1); файлы различаются только
`random_state` двух лесов.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения 20.10/2).
- Вывод: посылка в `/work/out/homesite_special.csv` с `float_format='%.17g'`; к меткам `rf.predict` автора дописан
  столбец `proba` = `rf.predict_proba(X_special_test)[:, 1]` (метрика соревнования — ROC AUC, сравнение идёт по
  вероятностям, как в адаптере). Перед `predict_proba` у леса ставится `n_jobs = 1`: на нескольких потоках лес
  складывает деревья в порядке завершения потоков, и последний бит суммы меняется от прогона к прогону (так же
  адаптер, `ces_runner.adapter.predict_forests_on_one_thread`). Метки автора вычисляются до этого, как написано.
- Сняты импорты matplotlib и seaborn: график в скрипте закомментирован (строки 90–97), они ничего не дают посылке.
- Потоки: `n_jobs=4` у обоих `RandomForestClassifier` (разрешённая правка; у автора по умолчанию один поток).
  Проверка вложенных пулов: user/real 2,3 на 10k строк, 3,4 на полном прогоне (101,9 с user при 30,2 с real).
- Seed (01.11 a): автор не задаёт seed ни лесу отбора (строка 56), ни итоговому лесу (строка 100); в прогоне
  автора оба получают `random_state=0`, в шумовом — `random_state=1`.
- Совместимость, каждая — после ошибки в прогоне оригинала:
  - `from sklearn.cross_validation import train_test_split` → `sklearn.model_selection` (модуль удалён в
    scikit-learn 0.20). Ошибка: `ModuleNotFoundError: No module named 'sklearn.cross_validation'` (строка 5
    скрипта). Функция в скрипте не вызывается.
  - `pd.set_option('future.infer_string', False)` сразу после импорта pandas: строки как `object`, как их читал
    pandas автора. Ошибка: `TypeError: Invalid value '-1' for dtype 'str'. Value should be a string or missing
    value, got 'int' instead.` на `train.fillna(-1, inplace=True)` (pandas 3 читает строки в тип `str`).
  - `X_train.ix[:,f]` → `X_train.iloc[:,f]` (`.ix` удалён в pandas 1.0; `f` — позиция колонки). Ошибка:
    `AttributeError: 'DataFrame' object has no attribute 'ix'`.
- Не правится (library drift, 05.11 s): лес отбора `RandomForestClassifier()` сейчас строит 100 деревьев; у автора
  scikit-learn был старше 0.20 (есть `sklearn.cross_validation`), а до 0.22 по умолчанию было 10 деревьев
  (журнал изменений scikit-learn 0.22; не запускалось). Меньше деревьев — более шумные важности, и набор отобранных
  колонок сильнее зависит от seed.
- `inplace=True` в скрипте — только на целых таблицах (`fillna`, `drop`), не на выбранной колонке: правка
  Copy-on-Write не нужна.
