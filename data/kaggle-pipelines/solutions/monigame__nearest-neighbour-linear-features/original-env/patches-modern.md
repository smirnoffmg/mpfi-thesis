# Правки скрипта monigame/nearest-neighbour-linear-features для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод и вывод: `../input/train.csv`, `test.csv` → `train_part.csv`, `test_part.csv` (обучающая и отложенная части
  общего разбиения, скрипт запускается из их каталога); снят вывод `ls ../input` (l. 13). Посылка собирается из
  `id_test` и вероятностей леса, а не из `sample_submission.csv` (у отложенной части его нет), и пишется в
  `out/addNNLinearFt.csv`; снята гистограмма посылки (matplotlib, только график).
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки как `object`, как их
  читал pandas 2016 года (иначе проверка `dtype=='O'` в l. 105 не узнаёт текстовые колонки, а `fillna(-999)` не пишет
  число в строковую колонку); из `LinearRegression` снят `normalize=True` — параметр удалён в scikit-learn 1.2, а
  scikit-learn 0.17 при `fit_intercept=False` его не применял (`center_data` нормирует только при свободном члене);
  `metrics.log_loss` заменён функцией `_log_loss_2016` — это `log_loss` scikit-learn 0.17 (обрезка счёта до
  [1e-15, 1 − 1e-15], перенормировка строк, среднее): нынешний `log_loss` отказывается от счёта вне [0, 1], а
  предсказания линейной регрессии туда выходят.
- Шумовой запуск (`patches-modern-noise.json`): `rnd=12` → `rnd=13`; `rnd` у автора задаёт и перемешивание колонок
  (`random.seed(rnd)`), и `random_state` леса.
