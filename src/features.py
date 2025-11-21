# src/features.py
import pandas as pd

def to_wide_format(df_new: pd.DataFrame):
    df_orig = df_new.copy()

    if 'match_id' not in df_new.columns:
        raise ValueError("Chybí sloupec 'match_id'")

    counts = df_new.groupby('match_id').size()
    good_matches = counts[counts == 2].index
    if len(good_matches) != counts.shape[0]:
        print(f"Warning: {counts.shape[0] - len(good_matches)} матчей без двух игроков — удалено.")

    df_new = df_new[df_new['match_id'].isin(good_matches)].copy()
    df_new['player_num'] = df_new.groupby('match_id').cumcount() + 1

    float_cols = df_new.select_dtypes(include=['float64']).columns
    for c in float_cols:
        df_new[c] = df_new[c].float()

    obj_cols = df_new.select_dtypes(include=['object']).columns
    for c in obj_cols:
        if df_new[c].nunique() / len(df_new) < 0.5:
            df_new[c] = df_new[c].astype('category')

    p1 = df_new[df_new['player_num'] == 1].drop(columns=['player_num']).set_index('match_id')
    p2 = df_new[df_new['player_num'] == 2].drop(columns=['player_num']).set_index('match_id')
    p2 = p2.add_suffix('_p2')

    df_wide = p1.join(p2, how='inner').reset_index()
    df_wide = df_wide.drop_duplicates(subset=['match_id'])

    drop_cols = ['tour_id', 'tour_id_p2', 'player_id', 'player_id_p2']
    df_wide.drop(columns=[col for col in drop_cols if col in df_wide.columns], inplace=True)

    return df_wide, df_orig


def create_features(df_wide: pd.DataFrame, df_orig: pd.DataFrame):
    cols_1 = [col for col in df_wide.columns if not col.endswith('_p2')]
    cols_2 = [col for col in df_wide.columns if col.endswith('_p2')]

    # Убираем нечисловые и целевые колонки из суммирования
    exclude = ['country', 'tour_round', 'serve_success', 'country_p2', 'tour_round_p2', 'serve_success_p2', 'match_id']
    cols_1 = [c for c in cols_1 if c not in exclude]
    cols_2 = [c for c in cols_2 if c.replace('_p2', '') not in exclude]

    X = pd.DataFrame()
    for c1, c2 in zip(cols_1, cols_2):
        col_name = c1 if c1 not in ['tour_round', 'rank'] else c1
        X[col_name] = df_wide[c1] + df_wide[c2]

    if 'tour_round' in df_wide.columns:
        X['tour_round'] = df_wide['tour_round']
    if 'rank' in df_wide.columns:
        X['rank_p1'] = df_wide['rank']
        X['rank_p2'] = df_wide['rank_p2']

    y = df_wide['serve_success'] + df_wide['serve_success_p2']

    return X, y