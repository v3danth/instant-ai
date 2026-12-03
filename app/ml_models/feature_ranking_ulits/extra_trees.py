import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from app.ml_models.feature_ranking_ulits import RANDOM_STATE


def extra_trees(X, Y):
    model = ExtraTreesRegressor(random_state=RANDOM_STATE)
    model.fit(X, Y)
    feature_importances = model.feature_importances_
    featureScores = pd.DataFrame({"Feature": X.columns, "Importance": feature_importances})
    return featureScores.sort_values(by="Importance", ascending=False)
