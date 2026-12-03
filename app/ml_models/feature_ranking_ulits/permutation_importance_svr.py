import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.svm import SVR

from app.ml_models.feature_ranking_ulits import RANDOM_STATE


def permutation_importance_svr(X, Y, k_features, feature_names):
    model = SVR(kernel="linear")
    model.fit(X, Y)
    perm_importance = permutation_importance(model, X, Y, random_state=RANDOM_STATE)

    feature_importances = pd.DataFrame(
        {"Feature": feature_names, "Importance": perm_importance.importances_mean}
    )

    sorted_importances = feature_importances.sort_values(by="Importance", ascending=False)

    # Return top-k features
    return sorted_importances.head(k_features)
