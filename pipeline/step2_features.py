from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from pipeline import config

SCORE_COLS = ["build_vs_protect", "data_score", "infra_score"]


def add_interest_scores(X):
    out = X.copy()
    out["build_vs_protect"] = (X["q7"] + X["q12"]) / 2 - X["q4"]
    out["data_score"] = (X["q3"] + X["q11"]) / 2
    out["infra_score"] = (X["q5"] + X["q6"] + X["q13"]) / 3
    return out


def build_preprocessor(feature_set="all"):
    if feature_set not in config.FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {config.FEATURE_SETS}, got {feature_set!r}")

    parts = [("ratings", StandardScaler(), config.RATING_COLS)]
    if feature_set in ("ratings+scores", "all"):
        parts.append(("scores", StandardScaler(), SCORE_COLS))
    if feature_set in ("ratings+scenarios", "all"):
        options = [config.SCENARIO_OPTIONS[q] for q in config.SCENARIO_COLS]
        parts.append((
            "scenarios",
            OneHotEncoder(categories=options, handle_unknown="ignore", sparse_output=False),
            config.SCENARIO_COLS,
        ))

    return Pipeline([
        ("scores", FunctionTransformer(add_interest_scores)),
        ("columns", ColumnTransformer(parts)),   # columns not listed are dropped
    ])
