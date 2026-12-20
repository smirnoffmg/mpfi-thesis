# Правки скрипта kumareshd/extratreesclassifier для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2), пути scratch-папки
  сверки. Вывод: вместо `sample_submission.csv` (строк в нём столько, сколько в тесте Kaggle) пишется колонка
  `QuoteConversion_Flag` с той же `extc.predict_proba(test)[:,1]` в `<argv[1]>/extc_p.csv` (отсюда `import sys`), строки
  в порядке `test_part.csv`.
- Совместимость, логика та же: `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал
  pandas 2015 года (иначе проверка `dtype=='object'` в строке 48 не находит текстовых колонок);
  `sklearn.cross_validation` → `sklearn.model_selection`; `.ix` → `.loc` (строка 16: метки индекса, у прочитанного
  CSV они же позиции) и `.iloc` (строка 60: позиционный срез колонок); `decision_function_shape=None` → `'ovr'`
  (None scikit-learn 1.9 отвергает; у бинарного SVC одна решающая функция при любом значении, `predict_proba` от него
  не зависит). Строки 51–53 не тронуты: Y/N-колонки с пропусками после `fillna(-1)` содержат -1 рядом со строками,
  LabelEncoder получает их списком, numpy превращает его в строки (`'-1'`, `'N'`, `'Y'`), ошибки нет.
- Seed: выборку 40 000 строк с возвращением (строка 15) автор не сидирует — `np.random.choice` берёт глобальный
  генератор numpy, каждый запуск свой. Запуск seed_a — `np.random.seed(0)` перед строкой 15, SVC с авторским
  `random_state=0` (patches-modern.json); шумовой seed_b — `np.random.seed(1)` и `random_state=1`, остальное то же.
  `train_test_split(..., random_state=0)` строки 61 в обоих запусках авторский.
