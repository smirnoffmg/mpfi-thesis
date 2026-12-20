# Правки ноутбука anandi1989/my-first-kernel-stacking для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
xgboost 3.4.1). Два файла правок, каждый полный: `patches.json` — запуск с seed автора, `patches-noise.json` —
шумовой запуск. Пути записаны через `/work/`; перед запуском `/work/` заменяется рабочей папкой.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части по домохозяйствам, 20.10/9).
- Вывод (ячейка 28): `sample_submission.csv` → колонка `Id` из `/work/test_part.csv` (тот же порядок строк, что у
  `test_set`; в pandas 3 внутреннее `merge` ячейки 19 сохраняет порядок левой таблицы), посылка в
  `/work/out/Stacking.csv` с `float_format='%.17g'`.
- Пропущены только показ и графики: импорт seaborn и matplotlib, `sns.set`, `sns.set_palette` (ячейка 1);
  ячейки 3, 7, 9 (доли классов и таблицы пропусков, ничего не передают в посылку). Корреляция с целью в ячейке 21
  оставлена (вычисляется, хотя только для закомментированной печати).
- Ограничение потоков (разрешённая правка): `n_jobs=4` у трёх `LGBMClassifier` (ячейка 25); у xgboost автор сам
  задал `nthread=4`; ExtraTrees и LogisticRegression однопоточны по умолчанию. user/real полного прогона 13.67/19.33,
  вложенных пулов нет. sys больше user (15.75 против 13.67) — синхронизация потоков OpenMP LightGBM и xgboost на
  маленьких данных: одна модель LightGBM 1.8 с user / 1.9 с sys, один xgboost 0.8 / 1.7 при real 2.2 и 1.8 с;
  `OMP_WAIT_POLICY=PASSIVE` этого не меняет (sys 16.68), предсказания те же. Правок не требует.
- Совместимость (20.10/7), после ошибки: xgboost 3 принимает только метки 0..n-1. Первый запуск (smoke1.log,
  «Fit XGBClassifier_1 subset 1») упал: `ValueError: Invalid classes inferred from unique values of y.  Expected:
  [0 1 2 3], got [1 2 3 4]`. В ячейке 24 `XGBClassifier` заменён подклассом, который кодирует метки
  `LabelEncoder` в `fit` и декодирует их в `predict` — то, что делал сам sklearn-интерфейс xgboost времени автора
  (не проверено запуском старой версии). Та же правка — `EncodedXGB` в адаптере. Цель `binary:logistic` при
  четырёх классах xgboost и сейчас сам заменяет на `multi:softprob` (предупреждение «scale_pos_weight are not
  used» в логе).
- Шумовой запуск (`patches-noise.json`): к seed автора прибавлена 1 — LightGBM `seed` 99 → 100 (через
  `{**lgb_params_k, 'seed': 100}`), ExtraTrees `random_state` 10 → 11, xgboost `seed` 27 → 28. Seed фолдов 2016 не
  меняется. Так же отображает seed адаптер (99+s, 10+s, 27+s); seed 0 адаптера — запуск автора.
- Не случайны: LogisticRegression (lbfgs). `MLPClassifier(random_state=42)` и `RandomForestClassifier()` автор
  создаёт, но не использует; оставлены как есть.
