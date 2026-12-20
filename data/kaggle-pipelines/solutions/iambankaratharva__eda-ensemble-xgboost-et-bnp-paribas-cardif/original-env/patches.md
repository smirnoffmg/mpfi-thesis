# Правки ноутбука iambankaratharva/eda-ensemble-xgboost-et-bnp-paribas-cardif для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, catboost 1.2.10, scipy 1.18.1).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба полные.

- Ввод и вывод: `../input/bnp-paribas-cardif-claims-management/train.csv.zip`, `test.csv.zip` → обучающая и
  отложенная части общего разбиения (`/work/train_part.csv`, `/work/test_part.csv`); последняя посылка
  (ячейка 32, `Submission_etc_cat_0.7_0.3.csv`) пишется в `/work/out/`.
- Пропущены ячейки, которые не влияют на последнюю посылку (21.10/1): 8–10, 14, 15 (корреляции и графики),
  20 и 22 (подбор GridSearchCV, только печать), 21 (XGBoost с `gpu_hist`, в последнюю смесь не входит),
  25 (смеси с XGBoost, ячейка 26 их перезаписывает), 27–30 (первые две посылки). Снят импорт seaborn и
  matplotlib (только графики). Ни одна пропущенная ячейка не трогает глобальный генератор numpy, которым
  пользуются оставшиеся шаги (у ExtraTrees и CatBoost свои seed).
- Совместимость: `train.mean()` → `train.mean(numeric_only=True)` в ячейке 4 (pandas 3 не отбрасывает строковые
  колонки сам; падало с `TypeError: Cannot perform reduction 'mean' with string dtype`). После заполнения модой
  в ячейке 3 пропусков не остаётся, так что эта строка ничего не меняет. `n_jobs = -1` → `n_jobs = 4` у
  ExtraTreesClassifier (ячейка 23): результат леса от n_jobs не зависит.
- Seed (решение 01.11 a): ExtraTreesClassifier у автора без seed — запуск автора `random_state = 432013`
  (как seed CatBoost автора, его же получает адаптер), шумовой — `random_state = 1`. CatBoost: `random_seed`
  автора 432013, в шумовом запуске 1. `thread_count` CatBoost не тронут (по умолчанию все ядра); проверено
  на 2 000 и 10 000 строк: предсказания при `thread_count` 4 и −1 совпадают побитово.
- Цикл выбросов ячейки 11 на нашей обучающей части проходит без ошибки и снимает 473 строки (печать оригинала).
