import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')
 
from sklearn.model_selection  import train_test_split
from sklearn.preprocessing    import StandardScaler
from sklearn.impute            import SimpleImputer
from sklearn.linear_model     import LogisticRegression
from sklearn.ensemble         import RandomForestClassifier, GradientBoostingClassifier
from sklearn.inspection        import permutation_importance
from sklearn.metrics           import roc_auc_score


def local_explanation_lr(x_scaled, coefs, intercept, feature_names, top_n=10):
    """
    Decomposes a customer's prediction into feature contributions.
    Accurate for logistic regression.
    log-odds(x) = intercept + Σ coef_i × x_i
    Contribution_i = coef_i × x_i
    Returns: DataFrame of contributions sorted by absolute importance
    """
    contributions = coefs * x_scaled
    log_odds      = intercept + contributions.sum()
    probability   = 1 / (1 + np.exp(-log_odds))  # Fonction sigmoïde
 
    df_contrib = pd.DataFrame({
        'feature'     : feature_names,
        'contribution': contributions,
        'coef'        : coefs,
        'x_scaled'    : x_scaled,
    })
    df_contrib = df_contrib.reindex(
        df_contrib['contribution'].abs().sort_values(ascending=False).index
    )
    return df_contrib.head(top_n), log_odds, probability
    


def generate_refusal_letter(top_factors, probability, loan_amount):
    # Generates a GDPR-compliant credit refusal letter.

# The reasons are taken directly from the waterfall chart.
    risk_factors = [(r['feature'], r['contribution'])
                    for _, r in top_factors.iterrows() if r['contribution'] > 0]
    protective   = [(r['feature'], r['contribution'])
                    for _, r in top_factors.iterrows() if r['contribution'] < 0]
 
    lines = [
        f"Probabilité de défaut prédite : {probability:.1%}",
        f"Décision : {'DENIED' if probability > 0.3 else 'GRANTED WITH SURVEILLANCE'}",
        "",
        "Main risk factors (Art. 22 GDPR) :"
    ]
    for feat, contrib in risk_factors[:3]:
        lines.append(f"  • {feat} (contribution : +{contrib:.3f})")
    if protective:
        lines.append("\nFacteurs favorables :")
        for feat, contrib in protective[:2]:
            lines.append(f"  • {feat} (contribution : {contrib:.3f})")
    return "\n".join(lines)