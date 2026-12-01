from sklearn.model_selection import GridSearchCV, StratifiedKFold

from pipeline import config


def tune_candidates(candidates, X_train, y_train, param_grids=None):

    grids = config.PARAM_GRIDS if param_grids is None else param_grids
    folds = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)

    results = {}
    for name, pipeline in candidates.items():
        search = GridSearchCV(pipeline, grids[name], scoring="f1_macro", cv=folds)
        search.fit(X_train, y_train)   # refit=True: the best settings are refit on all training rows
        results[name] = {
            "estimator": search.best_estimator_,
            "best_params": search.best_params_,
            "cv_macro_f1": float(search.best_score_),
        }
    return results
