# Правки скрипта tgrammat/et-cleanencoded-wo-collinear-attribs для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1), из рабочей папки E71:
пути ввода относительные.

- Ввод: `../input/train.csv`, `test.csv` → `train_part.csv`, `test_part.csv` (обучающая и отложенная части общего
  разбиения).
- Вывод: посылка `tgrammat_submission.csv` в папку из переменной окружения `E71_OUT`.
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки как `object`, как их
  читал pandas автора (иначе проверка `dtype == 'O'` не узнаёт текстовые колонки); `sklearn.preprocessing.Imputer`
  (удалён в scikit-learn 0.22) → `sklearn.impute.SimpleImputer` с `missing_values=np.nan` вместо строки `'NaN'`
  (та же стратегия `mean` по колонке); `pd.factorize(..., na_sentinel=-1)` → `use_na_sentinel=True` (параметр
  удалён в pandas 2, пропуски по-прежнему -1); `Series.append` → `pd.concat` (удалён в pandas 2).
- Seed: автор задаёт лесу `random_state=1`; он заменён на `int(os.environ['E71_SEED'])`. Запуск автора — seed 1,
  шумовой — seed 2. `n_jobs` автора (по умолчанию 1) не тронут.
