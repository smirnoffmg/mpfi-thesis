# Правки ноутбука srinivasdasu/santander-customer-satisfaction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1), из папки
прогона (`seed_a/`, `seed_b/`), части лежат уровнем выше.

- Ввод: `../input/santander-customer-satisfaction/train.csv`, `test.csv` → `../train_part.csv`, `../test_part.csv`
  (обучающая и отложенная части общего разбиения; ID первой колонкой, как у Kaggle).
- Вывод: последняя посылка `submission1` (откалиброванный XGBoost, ячейка 121) пишется в `submission.csv` папки прогона
  вместо `/kaggle/working/submission.csv`.
- Пропущены ячейки только показа: 13, 20, 23, 24, 27, 29, 30, 55, 61 (графики seaborn/matplotlib/plotly) и 28 (импорт
  plotly); в ячейке 79 оставлен импорт `StandardScaler` (им пользуется ячейка 82), вызов `find_pca_components` (график)
  заменён на `pass`. Пропущены модели, которые не дают записанной посылки (21.10/1): отбор признаков
  RandomForest (95–97, `selected_features` нигде не используется), сравнение семи моделей на разбиении автора
  (105–107) и посылка RandomForest (110–113, запись закомментирована).
- Совместимость, без изменения логики: сняты импорты seaborn и matplotlib (только графики); `np.float(` → `float(`
  (ячейка 36), `.astype(np.bool)` → `.astype(bool)` (ячейка 54) — псевдонимы удалены в numpy 1.24; `pca.n_features_`
  → `pca.n_features_in_` (ячейка 81, печать; атрибут удалён в scikit-learn 1.2). `XGBClassifier(..., nthread=4,
  seed=4242)` не тронут: в xgboost 3.4.1 это синонимы `n_jobs` и `random_state` (проверено: те же вероятности).
- Апсэмплинг (ячейка 84, `resample` без `random_state`) берёт глобальный генератор numpy, которому автор seed не задаёт:
  каждый прогон оригинала тянет свои копии миноритарного класса. Это не правилось.
- Шумовой запуск (`patches-noise.json`): `seed=4242` → `4243` у XGBoost ячейки 117; апсэмплинг случаен в обоих прогонах.
