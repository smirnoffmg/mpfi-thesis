# Правки ноутбука nityeshaga/detailed-analysis-with-a-focus-on-preprocessing для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0, xgboost 3.4.1)
из рабочей папки, где лежат части общего разбиения.

- Ввод: `../input/train.csv`, `test.csv` → `train_part.csv`, `test_part.csv` — обучающая и отложенная части по
  домохозяйствам (20.10/9).
- Вывод: посылка раздела «Submission Models» (ячейка 153) → `out/submissionLGBold.csv`.
- Пропущены ячейки разведки и графиков (4–74, 79–105, 109) и циклы по фолдам LightGBM и XGBoost со своими посылками
  (138–145): переносится модель раздела «Submission Models»; ячейки 147, 155, 156, 158 — строки в кавычках, автор их
  отключил. Оставлены 0, 2, 3, 76, 85, 107, 111, 113, 116, 118, 119, 121, 124–127, 129–135, 150–153.
- Совместимость, без изменения логики: снят импорт matplotlib и seaborn (только графики);
  `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2018 года;
  `all_data.loc[:, col].fillna(..., inplace=True)` → `all_data[col] = all_data[col].fillna(...)` для v2a1, v18q1, meaneduc,
  SQBmeaned (ячейки 107, 111, 113): в pandas 2018 года `.loc[:, col]` отдавал вид колонки и пропуски заполнялись, при
  copy-on-write pandas 3 вызов ничего не меняет.
- Сиды (решение 01.11 (a)): автор не задаёт seed LightGBM (dart выбрасывает деревья случайно, у библиотеки свои seed по
  умолчанию); в ячейку 150 добавлен `random_state=0` для запуска автора, `random_state=1` для шумового запуска. Адаптер
  берёт `random_state` = seed модели; сверка — при seed 0.
