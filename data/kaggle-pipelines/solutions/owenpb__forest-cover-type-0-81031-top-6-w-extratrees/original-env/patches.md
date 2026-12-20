# Правки ноутбука owenpb/forest-cover-type-0-81031-top-6-w-extratrees для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
LightGBM 4.7.0). `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; отличаются только
`random_state` итогового леса (0 и 1).

- Ввод: `/kaggle/input/forest-cover-type-prediction/train.csv` (ячейка 6) и `test.csv` (ячейки 90, 91, 94, 95) →
  `/work/train_part.csv` и `/work/test_part.csv` — обучающая и отложенная части общего разбиения (20.10/2).
- Вывод: файлы посылок ячеек 91 и 95 и `submission.csv` ячейки 98 → `/work/out/`. Ячейка 98 читала посылку
  `etc_best_model_2_predictions.csv` из датасета автора («made on local machine»); ноутбук пишет файл с этим
  именем в ячейке 95 из `etc_best_model_2`, и ячейка 98 читает его из `/work/out/`.
- Пропущены ячейки только с графиками, ничего не передающие в посылку: 19, 22, 26, 29, 32, 34, 36, 38; с ними
  снят импорт seaborn и matplotlib (ячейка 3). Функции ячейки 54 с `plt`/`sns` определяются, но графики нигде
  не вызываются. Все подборы GridSearchCV (ячейки 56–82) и лес ячейки 89 оставлены.
- Совместимость: `LogisticRegression(max_iter=2000, multi_class='multinomial')` → без `multi_class` (ячейка 56).
  Ошибка смоук-прогона: `TypeError: LogisticRegression.__init__() got an unexpected keyword argument
  'multi_class'` (строка 174 скрипта). В нынешнем scikit-learn многоклассовая задача с решателями lbfgs и
  newton-cg и так решается как multinomial.
- Потоки (разрешённая правка, другие агенты делят 12 ядер): `XGBClassifier(n_jobs=4)` (ячейка 71),
  `LGBMClassifier(n_jobs=4)` (ячейка 77), `n_jobs=4` у GridSearchCV логистической регрессии, SVC, KNN, дерева,
  леса, AdaBoost и обоих ExtraTrees (ячейки 56–80). Подборы бустингов идут в одном процессе, бустер на 4 потоках.
  Смоук-прогон: user 1295,95 с при real 732,08 с, отношение 1,77 — вложенных пулов сверх 4 нет.
- Seed (01.11 a): автор не задаёт seed итоговому `ExtraTreesClassifier` (ячейка 93); в `patches.json`
  `random_state=0`, в `patches-noise.json` `random_state=1`. Разбиение 70/30 ячейки 48, все подборы и лес
  ячейки 89 на посылку не влияют и оставлены без seed (05.11 p).
