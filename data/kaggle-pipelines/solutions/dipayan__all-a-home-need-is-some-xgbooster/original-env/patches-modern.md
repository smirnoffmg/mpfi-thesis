# Правки скрипта dipayan/all-a-home-need-is-some-xgbooster для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2), пути scratch-папки
  сверки. Вывод: посылка `take6_xgboost.csv` (`QuoteNumber` и вероятность класса 1) пишется в папку `<argv[1]>`
  (отсюда `import sys`).
- Совместимость, логика та же: `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал
  pandas 2015–2016 годов (в pandas 3 текстовые колонки получают тип `str`, и проверка `dtype=='object'` в строке 83
  их не нашла бы); `sklearn.cross_validation` → `sklearn.model_selection` (модуль удалён, `train_test_split` в
  скрипте не вызывается); снят импорт `matplotlib.pylab` (графиков в скрипте нет). `'silent': 0` оставлен:
  xgboost 3 только предупреждает, что параметр не используется.
- Ресурсы: в `params` добавлен `'nthread': 4` (автор потоков не задаёт, берутся все ядра; на Mac параллельно идут
  другие сверки); деревья от числа потоков не зависят.
- Seed: у бустера автора `'seed': 0` (переменная `seed = 1718` нигде не используется). Запуск seed_a — скрипт как
  есть (patches-modern.json), шумовой seed_b — то же с `'seed': 1`.
