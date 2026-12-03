from functools import partial

import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_regression

from app.ml_models.feature_ranking_ulits import RANDOM_STATE


def mutual_info(X, Y, k_features):
    bestfeatures = SelectKBest(
        score_func=partial(mutual_info_regression, random_state=RANDOM_STATE), k=k_features
    )
    fit = bestfeatures.fit(X, Y)
    featureScores = pd.DataFrame({"Feature": X.columns, "Score": fit.scores_})
    return featureScores.sort_values(by="Score", ascending=False)
