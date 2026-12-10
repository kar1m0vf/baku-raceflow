"""Train the three supervised baselines from the handout (§9.10)."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text

from fis import FEATURES


SEED = 93026


def predict_baselines(x_dev, y_dev, x_test):
    models = {
        "tree_depth_3": DecisionTreeClassifier(max_depth=3, random_state=SEED),
        "tree_depth_6": DecisionTreeClassifier(max_depth=6, random_state=SEED),
        "forest_200": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
    }
    predictions = {name: estimator.fit(x_dev, y_dev).predict(x_test) for name, estimator in models.items()}
    description = export_text(models["tree_depth_3"], feature_names=list(FEATURES), decimals=3)
    return predictions, description
