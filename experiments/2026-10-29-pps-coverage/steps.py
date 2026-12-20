"""List the feature steps of one adapter's pipeline and what each could be varied by."""
import json, numbers, sys
from pathlib import Path
from ces_runner import adapter as adapters

SKIP = {"random_state", "n_jobs", "verbose", "copy", "dtype", "memory", "sparse_threshold",
        "transformer_weights", "verbose_feature_names_out", "missing_values", "fill_value"}
STRATEGIES = {"strategy", "encoding", "norm", "method", "output_distribution", "handle_unknown"}

def leaves(obj, path):
    """Every estimator inside obj that is not a container, with its parameter path."""
    from sklearn.pipeline import Pipeline, FeatureUnion
    from sklearn.compose import ColumnTransformer
    if isinstance(obj, Pipeline):
        for name, step in obj.steps:
            yield from leaves(step, f"{path}__{name}" if path else name)
    elif isinstance(obj, (ColumnTransformer,)):
        for name, step, _ in obj.transformers:
            yield from leaves(step, f"{path}__{name}")
    elif isinstance(obj, FeatureUnion):
        for name, step in obj.transformer_list:
            yield from leaves(step, f"{path}__{name}")
    elif hasattr(obj, "get_params"):
        yield path, obj

slug = sys.argv[1]
module = adapters.load(Path(sys.argv[2]), slug)
pipe = module.build_pipeline()
steps = pipe.steps[:-1]
out = []
for name, step in steps:
    for path, est in leaves(step, name):
        cls = type(est)
        params = {k: v for k, v in est.get_params(deep=False).items()
                  if k not in SKIP and not hasattr(v, "get_params")}
        numeric = [k for k, v in params.items()
                   if isinstance(v, numbers.Number) and not isinstance(v, bool) and v not in (0,)]
        strategy = [k for k in params if k in STRATEGIES]
        out.append({"path": path, "class": cls.__name__, "module": cls.__module__.split(".")[0],
                    "numeric": numeric, "strategy": strategy})
print(json.dumps({"slug": slug, "model": type(pipe.steps[-1][1]).__name__, "steps": out}))
