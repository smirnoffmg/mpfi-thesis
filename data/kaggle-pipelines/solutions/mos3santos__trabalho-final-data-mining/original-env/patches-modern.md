# Правки ноутбука mos3santos/trabalho-final-data-mining для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, imbalanced-learn 0.14.2,
xgboost 3.4.1).

- Ввод: `/kaggle/input/costa-rican-household-poverty-prediction/train.csv`, `test.csv` → обучающая и отложенная части
  по домохозяйствам (20.10/9); при запуске на Mac `/work/` в скрипте заменён рабочим каталогом сверки.
- Вывод: посылка (ячейка 33) в `/work/out/submission.csv`.
- Пропущены ячейки 0 (список файлов `/kaggle/input`), 3, 7–14 (разведка, гистограммы, доли цели), 21 и 23
  (AdaBoost и случайный лес: в посылку не идут, ячейки 30–31 закомментированы автором), 24–27 (точность и матрицы
  ошибок на своей пятой части): переносится XGBoost, которым автор делает посылку (ячейка 32).
- Совместимость: снят импорт matplotlib и `plot_confusion_matrix` (удалён в scikit-learn 1.2, нужен только для
  графиков); `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas автора;
  `xgbc.fit(X_ros, y_ros - 1)` и `xgbc.predict(...) + 1` — xgboost 1.6+ не кодирует метки сам (`use_label_encoder`),
  классы должны быть 0–3; старый кодировщик делал то же отображение 1–4 → 0–3.
- Seed: `train_test_split(..., test_size=0.2)` у автора без seed, его запуски различаются; задан `random_state=42`,
  как у сэмплера и бустинга автора, — адаптер получает seed прогона и для разбиения.
- Шумовой запуск: все три `random_state=42` → `1`.
