# Правки ноутбука edwardelson/separate-classifier-for-cats-ad-dogs для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).
`patches.json` — запуск с seed автора (0), `patches-noise.json` — шумовой запуск (seed 1); файлы
отличаются только seed. Пути записаны как `/work/` (обучающая и отложенная части из `tools/parts.py`),
посылка — в `/work/out/`.

- Ввод: `../input/train.csv` → `/work/train_part.csv`; `../input/test.csv` → `/work/test_part.csv`,
  в котором вместо `AnimalID` вставлен столбец `ID` = 1..n по порядку строк (как в тесте Kaggle, где
  `ID` — номер строки): по нему ячейка 17 возвращает предсказания в порядке отложенной части.
  `shelter_train.drop("OutcomeSubtype", ...)` снят — этой колонки нет в обучающей части
  (столбец только train, 12.10/12).
- Вывод: `sample_submission.csv` заменён таблицей с тем же `ID`; к посылке дописан столбец `label`
  (класс с наибольшей вероятностью, `idxmax` по пяти столбцам автора) для сверки; файл — `/work/out/split_animal.csv`.
- Пропущены ячейки 4 и 8 (графики) и 10 (закомментированный PCA); сняты импорты seaborn и matplotlib и
  строки графика важности признаков в ячейках 15–16 (`plt.figure`, `plt.title`, `sns.barplot`).
- Совместимость, без изменения логики: `.as_matrix()` → `.to_numpy()` (pandas 1.0);
  `sklearn.cross_validation` → `sklearn.model_selection` (scikit-learn 0.20);
  `df[col].fillna(..., inplace=True)` → `df[col] = df[col].fillna(...)` для SexuponOutcome и AgeuponOutcome
  (в pandas 3 цепочечное присваивание с Copy-on-Write ничего не меняет; старый pandas заполнял пропуски).
- Seed (решение 01.11 (a)): автор не задаёт seed ни разбиению на валидацию (ячейка 12), ни
  `GradientBoostingClassifier()` (ячейка 14); добавлено `random_state=0` в запуске автора и `random_state=1`
  в шумовом. Валидационное разбиение на посылку не влияет (модели переобучаются на всех строках, ячейки 15–16).
