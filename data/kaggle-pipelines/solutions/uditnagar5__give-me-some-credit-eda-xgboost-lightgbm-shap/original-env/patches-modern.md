# Правки ноутбука uditnagar5/give-me-some-credit-eda-xgboost-lightgbm-shap для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0, scipy 1.18.1).

- Ввод и вывод: `/kaggle/input/GiveMeSomeCredit/cs-training.csv`, `cs-test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`). В отложенной части нет колонки цели, а в `cs-test.csv` она есть
  (пустая), и ячейка 18 её удаляет, поэтому после чтения вставляется пустая `SeriousDlqin2yrs` на её место. Посылка
  (`ID` из `Unnamed: 0` отложенной части, как у автора) пишется в `/work/out/submission.csv`.
- Пропущены: показ таблиц (3, 5, 7), графики (22, 25, 65, 74, 80), случайный поиск LightGBM (86–87; его лучшие
  настройки автор вписал руками в ячейку 89), оценки, ROC, важности и SHAP LightGBM (91–99), поиск и модель XGBoost
  с `tree_method='gpu_hist'` (100–114; ни в одну посылку не идёт), показ посылки (118). На модель ячейки 89 и
  посылку ячейки 116 они не влияют.
- Совместимость: сняты импорты seaborn, xgboost, matplotlib, `matplotlib.gridspec`, mlxtend, shap, catboost и строка
  `plt.style.use` (только графики и пропущенные ячейки; в окружении их нет); `finalTrain[-(маска)]` → `~(маска)`
  (новый numpy не принимает унарный минус у булевой маски; у старого это было логическое отрицание);
  `fillna(..., inplace=True)` на колонке → присваивание в ячейках 54, 60, 70 (pandas 3, copy-on-write, иначе
  пропуски остаются).
- Шум: автор задаёт seed и разбиению (2020), и LightGBM (2020). `seed_a` — как есть (`patches-modern.json`),
  сравнивается с адаптером на сиде 2020; `seed_b` — `random_state=2021` у LightGBM ячейки 89, разбиение то же
  (`patches-modern-seed2021.json`).
- `/work/` при запуске на Mac подставляется путём рабочей папки.
