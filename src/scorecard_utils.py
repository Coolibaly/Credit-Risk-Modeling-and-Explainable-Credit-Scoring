def compute_woe_iv(series, target, bins=5):
    """
    Calcule WoE et IV pour une feature continue.
    Retourne (table_woe, iv_total)
    """
    total_events    = target.sum()
    total_nonevents = (1 - target).sum()
 
    # Discrétisation en quintiles (bins équiprobables)
    try:
        groups = pd.qcut(series, q=bins, duplicates='drop')
    except Exception:
        groups = pd.cut(series, bins=bins)
 
    table = pd.DataFrame({'bin': groups, 'target': target})
    stats = table.groupby('bin', observed=True)['target'].agg(
        n_events='sum',
        n_total='count'
    ).reset_index()
    stats['n_nonevents'] = stats['n_total'] - stats['n_events']
 
    # Ajout d'un "lissage de Laplace" pour éviter ln(0)
    eps = 0.5
    stats['dist_events']    = (stats['n_events']    + eps) / (total_events    + eps)
    stats['dist_nonevents'] = (stats['n_nonevents'] + eps) / (total_nonevents + eps)
 
    # WoE et IV par tranche
    stats['WoE'] = np.log(stats['dist_events'] / stats['dist_nonevents'])
    stats['IV']  = (stats['dist_events'] - stats['dist_nonevents']) * stats['WoE']
 
    iv_total = stats['IV'].sum()
    return stats, iv_total


def score_contribution(feat_name, value):
    """Calcule la contribution en points d'un critère pour une valeur donnée."""
    idx  = FINAL.index(feat_name)
    coef = coefs[idx]
    z    = (value - fe_mean[feat_name]) / fe_std[feat_name]  # standardisation
    pts  = -FACTOR * coef * z  # contribution au score
    return round(pts)



def compute_psi(expected, actual, bins):
    """Calcule le PSI entre deux distributions de scores."""
    exp_counts = np.histogram(expected, bins=bins)[0]
    act_counts = np.histogram(actual,   bins=bins)[0]
 
    # Normalisation en pourcentages (avec lissage pour éviter ln(0))
    exp_pct = np.where(exp_counts == 0, 0.0001, exp_counts / len(expected))
    act_pct = np.where(act_counts == 0, 0.0001, act_counts / len(actual))
 
    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(psi)
