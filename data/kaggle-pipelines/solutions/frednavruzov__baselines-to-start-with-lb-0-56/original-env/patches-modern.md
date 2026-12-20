# Правки ноутбука frednavruzov/baselines-to-start-with-lb-0-56 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части; вывод — `/work/out/xgboost-depth4-pca-ica.csv`
  (при запуске на Mac `/work/` заменён каталогом сверки во временной папке, только путь).
- Совместимость, без изменения логики: `dtype == 'object'` дополнено строковым типом pandas 3 (иначе LabelEncoder
  не кодирует X0–X8, и PCA падает на строках); в начале ячейки 7 снят пробел перед `()` — IPython убирает отступ
  первой строки ячейки, скрипт без этого не разбирается (`IndentationError`), а `()` ничего не делает.
- Ключи `n_trees` и `silent` xgboost 3 игнорирует с предупреждением, как и адаптер, — оставлены.
- Шумовой запуск (`patches-noise.json`): те же правки и `random_state=42` → 43 у PCA и FastICA, `'seed': 1` в
  параметрах xgboost, `seed=1` в `xgb.cv` — как адаптер на seed 1.
