"""CES adapter: Kaggle kernel jayakumar/variance-xgb-78346 (E70, 03.11.2026).

springleaf-marketing-response: whether a customer responds to a mailing. The author's
script (variance-xgb-78346.py, a .py kernel) re-expressed as a scikit-learn Pipeline;
the script is not executed. Line numbers are those of the script.

  read     — the author's read_csv (lines 512–549): the first 100000 rows of the training
             table (lines 647, 668–669), the columns of FEATURE_COLUMN_NAMES (lines 210–486: every
             column but ID, the target and five constants, VAR_0207, VAR_0213, VAR_0840,
             VAR_0847 and VAR_1428, line 502; VAR_0218 and VAR_0240 of the list do not
             exist in the data), fourteen columns read as text (FEATURE_DTYPES, lines 29–209),
             the sixteen DATE_COLUMN_NAMES (lines 487–492) parsed as '%d%b%y:%H:%M:%S'. The
             frame comes from parquet, not CSV, so `AuthorRead` gives it the types the
             author's read gives the CSV: text columns as Python strings ("False" for a
             boolean read as text), dates as datetime64, and the uint8/uint16 types of
             FEATURE_DTYPES, kept as written: they wrap what does not fit, so the
             placeholder -99999 becomes 97 in many uint8 columns (109 in the
             first 3000 training rows) (the author's bug, the same
             under the pandas of 2015 and of today). A column a disturbance leaves with a
             gap keeps its float type (the author's read would refuse it).
  encode   — the author's FeatureUnion (lines 649–665), kept as written: numeric columns
             with gaps as -2147483648, dates as float32 of their datetime64 value (NaT as
             the smallest int64), text columns with gaps as 'REAL_NA' hashed by
             FeatureHasher(input_type='string') (2**20 columns, the values only, without
             column names); DTypeSelector is the author's class (lines 610–630).
  select   — GenericUnivariateSelect(mode='fwe', param=0.001), f_classif (lines 666, 675–677).
  model    — XGBClassifier(n_estimators=220, learning_rate=0.28, max_depth=8,
             min_child_weight=0, seed 1337; lines 695–697) fitted on every training row
             (line 699: `clf.fit(X, y, ...)`, the development rows included).

The author splits off a quarter of the rows (line 690, unseeded) only for the eval_set of
fit (no early stopping: line 701 is commented out) and for the printed scores of
`evaluate` (lines 552–574); the model never sees the split, so it is not carried over.
The booster has no row or column sampling, so its seed changes nothing: predictions are
the same for every model_seed. Not carried over: memory printing and gc (lines 495–499,
678–687, 704, 712–718), the printed scores, the test batches of `predict` (lines 577–607,
50000 rows at a time — the same transform row by row) and the submission file.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
xgboost builds trees by `hist`, not by the exact/approx methods of 2015; the dates parse to pandas 3's
datetime64 resolution; text read by pandas 3 is object (the original runs with
`future.infer_string` off, as pandas of 2015 read text); DTypeSelector declares itself
fitted (`__sklearn_is_fitted__`), since scikit-learn 1.3+ will not transform through a
Pipeline whose last step keeps no state.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_selection import GenericUnivariateSelect
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import FeatureUnion, Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "jayakumar/variance-xgb-78346"
COMPETITION = "springleaf-marketing-response"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("VAR_1082", "VAR_1180", "VAR_1081")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
TRAIN_ROWS = 100_000
CONSTANT_COLUMNS = ("VAR_0207", "VAR_0213", "VAR_0840", "VAR_0847", "VAR_1428")
TEXT_COLUMNS = (
    "VAR_0008", "VAR_0009", "VAR_0010", "VAR_0011", "VAR_0012", "VAR_0043", "VAR_0196",
    "VAR_0214", "VAR_0226", "VAR_0229", "VAR_0230", "VAR_0232", "VAR_0236", "VAR_0239",
)
DATE_COLUMNS = (
    "VAR_0073", "VAR_0075",
    "VAR_0156", "VAR_0157", "VAR_0158", "VAR_0159",
    "VAR_0166", "VAR_0167", "VAR_0168", "VAR_0169",
    "VAR_0176", "VAR_0177", "VAR_0178", "VAR_0179",
    "VAR_0204", "VAR_0217",
)
DATE_FORMAT = "%d%b%y:%H:%M:%S"


def _vars(numbers: str) -> tuple[str, ...]:
    return tuple(f"VAR_{n}" for n in numbers.split())


# FEATURE_DTYPES (lines 29-209): numeric types the author's read_csv casts to, wrapping
# what does not fit (-99999 becomes 97 in a uint8 column, 31073 in a uint16 one).
UINT8_COLUMNS = _vars("""
0532 0533 0534 0535 0536 0537 0538 0539 0540 0552 0553 0559 0560 0562 0563 0564 0565
0566 0567 0568 0569 0572 0580 0581 0582 0604 0605 0606 0617 0618 0619 0620 0621 0622
0623 0624 0625 0626 0627 0637 0638 0639 0640 0646 0647 0657 0658 0662 0663 0664 0665
0666 0667 0668 0685 0686 0689 0690 0696 0697 0703 0708 0709 0710 0711 0712 0713 0714
0715 0716 0717 0718 0719 0720 0721 0722 0723 0724 0725 0726 0727 0728 0729 0730 0731
0732 0733 0734 0735 0736 0737 0738 0739 0740 0741 0742 0743 0744 0745 0746 0747 0748
0749 0750 0751 0752 0753 0754 0755 0756 0758 0759 0760 0761 0762 0763 0764 0765 0766
0767 0768 0769 0770 0771 0772 0773 0774 0775 0776 0777 0778 0779 0780 0781 0782 0783
0784 0785 0786 0787 0788 0789 0790 0791 0792 0793 0794 0795 0796 0797 0798 0799 0800
0801 0802 0803 0804 0805 0806 0807 0808 0809 0810 0812 0813 0814 0815 0816 0817 0818
0819 0820 0821 0822 0823 0824 0825 0826 0827 0828 0829 0830 0831 0832 0833 0834 0835
0836 0837 0838 0839 0841 0842 0843 0844 0845 0846 0848 0849 0850 0851 0852 0853 0854
0855 0856 0857 0859 0877 0878 0879 0885 0886 0911 0914 0915 0916 0923 0924 0925 0926
0927 0940 0945 0947 0952 0954 0959 0962 0963 0969 0973 0974 0975 0983 0984 0985 0986
0987 0988 0989 0990 0991 0992 0993 0994 0995 0996 0997 0998 0999 1000 1001 1002 1003
1004 1005 1006 1007 1008 1009 1010 1011 1012 1013 1014 1015 1016 1017 1018 1019 1020
1021 1022 1023 1024 1025 1026 1027 1028 1029 1030 1031 1032 1033 1034 1035 1036 1037
1038 1039 1040 1041 1042 1043 1044 1045 1046 1047 1048 1049 1050 1051 1052 1053 1054
1055 1056 1057 1058 1059 1060 1061 1062 1063 1064 1065 1066 1067 1068 1069 1070 1071
1072 1073 1080 1108 1109 1161 1162 1163 1164 1165 1166 1167 1168 1175 1176 1177 1178
1185 1186 1187 1188 1189 1190 1191 1192 1193 1194 1195 1196 1197 1198 1212 1213 1217
1218 1224 1225 1226 1229 1230 1231 1232 1233 1234 1235 1236 1237 1238 1239 1267 1268
1269 1270 1271 1272 1273 1274 1275 1276 1277 1278 1279 1280 1281 1282 1283 1284 1285
1286 1287 1288 1289 1290 1291 1292 1293 1294 1295 1296 1297 1298 1299 1300 1301 1302
1303 1304 1305 1306 1307 1338 1339 1340 1345 1346 1347 1348 1349 1350 1351 1352 1359
1360 1361 1362 1363 1364 1365 1366 1367 1368 1369 1386 1387 1388 1389 1392 1393 1394
1395 1396 1404 1405 1406 1407 1408 1409 1410 1411 1412 1413 1414 1415 1416 1417 1427
1429 1430 1431 1432 1433 1434 1435 1449 1450 1456 1457 1458 1459 1460 1461 1462 1463
1464 1465 1466 1467 1468 1469 1470 1471 1472 1473 1474 1475 1476 1477 1478 1479 1480
1481 1482 1532 1533 1534 1535 1537 1538 1539 1540 1542 1543 1544 1545 1546 1547 1548
1549 1551 1552 1553 1554 1556 1557 1558 1559 1561 1562 1563 1564 1565 1566 1567 1568
1569 1570 1571 1572 1574 1575 1576 1577 1578 1579 1583 1584 1585 1586 1587 1588 1589
1590 1591 1592 1593 1594 1595 1596 1597 1598 1599 1600 1601 1602 1603 1604 1605 1606
1607 1608 1609 1610 1656 1657 1658 1659 1660 1661 1662 1663 1664 1665 1666 1667 1668
1669 1670 1671 1672 1673 1674 1675 1676 1677 1678 1679 1680 1681 1682 1683 1713 1714
1721 1722 1723 1724 1725 1726 1727 1728 1740 1741 1742 1743 1744 1745 1746 1752 1753
1760 1761 1762 1763 1764 1765 1766 1767 1768 1769 1770 1771 1772 1773 1774 1775 1776
1777 1778 1779 1780 1781 1782 1783 1784 1785 1786 1787 1788 1789 1790 1791 1792 1793
1794 1843 1844 1853 1854 1855 1856 1857 1866 1867 1872 1873 1874 1875 1876 1877 1878
1879 1880 1881 1882 1883 1884 1885 1886 1887 1888 1903 1904 1905 1906 1907 1908 1909
1910 1920 1921 1925 1926 1927
""")
UINT16_COLUMNS = _vars("""
0002 0003 0545 0546 0547 0548 0549 0550 0551 0554 0555 0556 0557 0558 0561 0570 1928
1930
""")
NARROW = {**dict.fromkeys(UINT8_COLUMNS, "uint8"), **dict.fromkeys(UINT16_COLUMNS, "uint16")}


def _as_text(value: Any) -> Any:
    return value if pd.isna(value) else str(value)


class AuthorRead(BaseEstimator, TransformerMixin):
    """The types the author's read_csv gives the columns of FEATURE_COLUMN_NAMES."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorRead":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        dropped = {"ID", TARGET, *CONSTANT_COLUMNS}
        out = X[[c for c in X.columns if c not in dropped]].copy()
        for column in out.columns:
            if column in TEXT_COLUMNS:
                out[column] = out[column].astype(object).map(_as_text).astype(object)
            elif column in DATE_COLUMNS:
                out[column] = pd.to_datetime(out[column], format=DATE_FORMAT)
            elif column in NARROW and out[column].notna().all():
                out[column] = out[column].astype(NARROW[column])
            elif not pd.api.types.is_numeric_dtype(out[column]):
                out[column] = out[column].astype(object)
        return out


class DTypeSelector(BaseEstimator, TransformerMixin):
    def __init__(self, key: str = "number") -> None:
        self.key = key

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DTypeSelector":
        return self

    def __sklearn_is_fitted__(self) -> bool:
        # sklearn 1.3+ refuses to transform with a Pipeline whose last step keeps no state.
        return True

    def transform(self, data_frame: pd.DataFrame) -> np.ndarray:
        if self.key == 'object':
            return data_frame.select_dtypes(
                include=['object']).fillna('REAL_NA').values.astype(str)
        if self.key == 'datetime':
            return data_frame.select_dtypes(
                include=['datetime64']).values.astype('float32')
        return data_frame.select_dtypes(
            include=['number'],
            exclude=['datetime64']).fillna(-2147483648).values.astype('float32')


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    feature_encoder = FeatureUnion(transformer_list=[
        ('number', Pipeline([('separator', DTypeSelector(key='number'))])),
        ('datetime', Pipeline([('separator', DTypeSelector(key='datetime'))])),
        ('object', Pipeline([('separator', DTypeSelector(key='object')),
                             ('encoder', FeatureHasher(input_type='string'))])),
    ])
    model = xgb.XGBClassifier(n_estimators=220, learning_rate=0.28, max_depth=8,
                              min_child_weight=0, random_state=1337, n_jobs=N_JOBS)
    return Pipeline([
        ("read", AuthorRead()),
        ("encode", feature_encoder),
        ("select", GenericUnivariateSelect(mode='fwe', param=0.001)),
        ("model", model),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    fit_rows = features.loc[~test].iloc[:TRAIN_ROWS]
    pipeline.fit(fit_rows, frame.loc[fit_rows.index, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
