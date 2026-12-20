"""Model families over the 721-solution frame (solutions.csv).

Run from ~/my/mpfi: uv run python -I <this file>. CES-sample solutions get no
flow_components call: it computes MPFI components, which K11 forbids before the freeze.
"""
import ast, csv, os, re, sys, warnings, json
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts/src"))
from kaggle_frame import solutions
def kernel_source(folder):
    nb = sorted(folder.glob("*.ipynb"))
    if nb: return solutions.notebook_source(nb[0].read_text(errors="replace"))
    py = sorted(folder.glob("*.py"))
    return (py[0].read_text(errors="replace"), 0) if py else ("", 0)
from mpfi.dataflow import flow_components
warnings.filterwarnings("ignore")

ROOT = HERE.parents[1] / "dataset/kaggle_solutions"
CES = {p.name for p in Path(os.environ.get("CES_ADAPTERS", str(HERE.parents[1] / "data/kaggle-pipelines/solutions"))).expanduser().iterdir() if p.is_dir()}
FAMILIES = [
    ("LightGBM", r"^(LGBM\w*|lgb\.train|lightgbm\.train)$"),
    ("XGBoost", r"^(XGB\w*|xgb\.train|xgboost\.train)$"),
    ("CatBoost", r"^(CatBoost\w*|catboost\.train)$"),
    ("RandomForest/ExtraTrees", r"^(RandomForest\w+|ExtraTrees\w+)$"),
    ("sklearn GBM", r"^(GradientBoosting\w+|HistGradientBoosting\w+|AdaBoost\w+)$"),
    ("Одно дерево", r"^DecisionTree\w+$"),
    ("Линейные", r"^(LinearRegression|LogisticRegression\w*|Ridge\w*|Lasso\w*|ElasticNet\w*|SGD\w+|BayesianRidge|Lars\w*|FTRL|FM_FTRL|HuberRegressor|LinearSVC|LinearSVR|PassiveAggressive\w+|Perceptron)$"),
    ("Нейросети", r"^(Sequential|Model|MLP\w+|KerasClassifier|KerasRegressor)$"),
    ("kNN", r"^KNeighbors\w+$"),
    ("SVM", r"^(SVC|SVR|NuSVC|NuSVR)$"),
    ("Наивный Байес", r"^\w*NB$"),
    ("Ансамбли sklearn", r"^(Voting\w+|Stacking\w+|Bagging\w+)$"),
    ("AutoML/прочее", r"^(H2O\w+|TPOT\w+|RGF\w+|FastRGF\w+)$"),
]
TREES = {"LightGBM", "XGBoost", "CatBoost", "RandomForest/ExtraTrees", "sklearn GBM", "Одно дерево"}

def name_of(f):
    if isinstance(f, ast.Name): return f.id
    if isinstance(f, ast.Attribute):
        b = name_of(f.value); return f"{b}.{f.attr}" if b else f.attr
    return None

def family(cn):
    if not cn: return None
    for fam, pat in FAMILIES:
        if re.match(pat, cn) or re.match(pat, cn.rsplit(".", 1)[-1]): return fam
    return None

def final_family(tree, line, ctors, assigns):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node, "lineno", None) == line:
            if (fam := family(name_of(node.func))): return fam, "прямо"
            if isinstance(node.func, ast.Attribute):
                recv = node.func.value
                if isinstance(recv, ast.Call) and (fam := family(name_of(recv.func))): return fam, "прямо"
                if isinstance(recv, ast.Name):
                    before = [c for l, t, c in assigns if t == recv.id and l <= line] or [c for l, t, c in assigns if t == recv.id]
                    for c in reversed(before):
                        if (fam := family(c)): return fam, "прямо"
    prior = [f for l, f in ctors if l <= line]
    return (prior[-1], "ближайший конструктор") if prior else (None, None)

rows = list(csv.DictReader((ROOT / "solutions.csv").open()))
out = []
for r in rows:
    slug = r["ref"].replace("/", "__")
    src, _ = kernel_source(ROOT / r["competition"] / slug)
    rec = {"competition": r["competition"], "ref": r["ref"], "ces": slug in CES,
           "anywhere": [], "final": None, "how": None}
    try: tree = ast.parse(src)
    except SyntaxError: rec["final"] = "(не разбирается)"; out.append(rec); continue
    ctors, assigns, fams = [], [], set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and (fam := family(name_of(node.func))):
            fams.add(fam); ctors.append((node.lineno, fam))
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and (cn := name_of(node.value.func)):
            assigns += [(node.lineno, t.id, cn) for t in node.targets if isinstance(t, ast.Name)]
    ctors.sort()
    rec["anywhere"] = sorted(fams)
    if not rec["ces"]:
        line = flow_components(src).sink_line
        if line is None: rec["final"] = "(нет итогового fit)"
        else:
            fam, how = final_family(tree, line, ctors, assigns)
            rec["final"], rec["how"] = fam or "(не определено)", how
    out.append(rec)

(HERE / "frame.json").write_text(json.dumps(out, ensure_ascii=False, indent=0))
n = len(out); main = [o for o in out if not o["ces"]]
any_c = Counter(f for o in out for f in o["anywhere"])
print(f"решений {n}, из них выборка CES {n-len(main)}")
print("\nесть в решении:")
for k, v in any_c.most_common(): print(f"  {k:26}{v:4} {v/n:5.0%}")
print(f"  {'(ни одной модели)':26}{sum(not o['anywhere'] for o in out):4}")
fc = Counter(o["final"] for o in main); m = len(main)
print(f"\nитоговая модель, {m} решений вне CES:")
for k, v in fc.most_common(): print(f"  {k:26}{v:4} {v/m:5.0%}")
print("  как определено:", Counter(o["how"] for o in main if o["how"]))
known = [o for o in main if o["final"] in {f for f, _ in FAMILIES}]
t = sum(o["final"] in TREES for o in known)
print(f"\nдеревья среди определённых итоговых: {t}/{len(known)} = {t/len(known):.0%}")
print("\nпо соревнованиям: n | деревья/определённые | топ итоговых")
by = defaultdict(list)
for o in main: by[o["competition"]].append(o)
for c in sorted(by):
    k = [o for o in by[c] if o["final"] in {f for f, _ in FAMILIES}]
    tt = sum(o["final"] in TREES for o in k)
    top = Counter(o["final"] for o in k).most_common(3)
    print(f"  {c[:38]:38}{len(by[c]):3} | {tt:2}/{len(k):2} | {', '.join(f'{a} {b}' for a, b in top)}")
ces = [o for o in out if o["ces"]]
print("\nCES-выборка, есть в решении:", Counter(f for o in ces for f in o["anywhere"]).most_common())
