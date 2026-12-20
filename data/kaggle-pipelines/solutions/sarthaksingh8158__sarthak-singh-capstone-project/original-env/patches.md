# Правки ноутбука sarthaksingh8158/sarthak-singh-capstone-project для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
matplotlib 3.11.2, seaborn 0.13.2, missingno 0.5.2). Ни одна ячейка не пропущена: графики (24, 26, 28, 52, 54)
рисуются в бэкенде Agg, подгонки ячейки 52 (после посылки) выполняются.

- Ввод и вывод: `cs-training.csv`, `cs-test.csv` → `/work/train_part.csv`, `/work/test_part.csv`; у `cs-test.csv` есть
  пустая колонка `SeriousDlqin2yrs`, в нашей отложенной части её нет, поэтому она добавляется как NaN при чтении
  (без неё ячейка 32 падает: `KeyError: 'SeriousDlqin2yrs'` в `test_targets = test_df[target_col].copy()`, лог smoke-прогона);
  вместо `sampleEntry.csv` (ячейки 4 и 50) таблица посылки собирается из колонки `Unnamed: 0` отложенной части (файла-образца
  на эти строки нет); посылка в `/work/out/submission.csv` с `float_format='%.17g'`. `matplotlib.use('Agg')` — вне Jupyter
  нет экрана.
- Совместимость (20.10/7), каждая после ошибки:
  - ячейка 24: `df[Att] = df[Att].astype(float)` перед обрезкой — pandas 3 не кладёт дробную границу в колонку int64:
    `TypeError: Invalid value '20.801021399268333' for dtype 'int64'` в `df.loc[df[Att]<LL,Att]=LL` (первый smoke-прогон);
    старый pandas в этом случае сам повышал тип до float64 (с предупреждением с 2.1; не проверено запуском), значения те же;
  - ячейка 48: `from IPython.display import HTML` → `HTML = str`: `ModuleNotFoundError: No module named 'IPython'`
    (третий smoke-прогон); `HTML` только строит ссылку на скачивание в ячейке 50, после записи посылки.
- Потоки: `RandomForestClassifier(n_jobs=4)` и `XGBClassifier(n_jobs=4)` — ограничение ядер (xgboost по умолчанию берёт
  все); на результат не влияет. user/real полного прогона 2,2 — вложенных пулов нет.
- Seed (01.11 a): автор не задаёт seed ни выборке `sample(frac=0.06684)` (ячейка 16), ни `train_test_split` (ячейка 41),
  ни лесу, ни дереву. Прогон автора (`patches.json`): всем им `random_state=0`; XGBoost остаётся с seed библиотеки по
  умолчанию (0, 05.11 m). Шумовой прогон (`patches-noise.json`): всем пяти `random_state=1`, XGBoost тоже.
  Подгонки ячейки 52 идут на тех же объектах моделей и потому тоже с этими seed.
- Поведение библиотек без правки: в сетке логистической регрессии 30 из 60 подгонок с `penalty='l1'` падают (lbfgs не
  поддерживает l1), GridSearchCV ставит им nan — так же и в scikit-learn образа автора, где lbfgs по умолчанию с 0.22
  (не проверено запуском). `submission['Probability'] = predicted_target` (массив n×2) в pandas 3.0.6 записывает первую
  колонку, P(класс 0) (проверено запуском), так что `1 - Probability` — вероятность класса 1.
