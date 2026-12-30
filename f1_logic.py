"""Algoritma dari F1_Model_Code (Tahap 15 & 16), tanpa bagian khusus Colab."""
import unicodedata

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)

ALIAS_TIM = {'Alpine': 'Alpine F1 Team', 'Haas': 'Haas F1 Team',
             'Racing Bulls': 'RB F1 Team', 'Audi': 'Sauber'}
ALIAS_DRIVER = {'Alex Albon': 'Alexander Albon'}


def prepare_history(df):
    df = df.copy()
    df['raceDate'] = pd.to_datetime(df['raceDate'])
    return df.sort_values(['raceDate', 'raceId', 'driverId']).reset_index(drop=True)


# ---------------- Tahap 15B: backtest tanpa data leakage ----------------
def build_features(data):
    """7 fitur turunan, hanya dari race SEBELUM race tsb."""
    d = data.copy()
    for prefix, keys in [('driver', 'driverId'), ('track', ['driverId', 'circuitId']),
                         ('team', 'constructorId')]:
        for suffix, col in [('win_rate', 'is_winner'), ('avg_finish', 'positionOrder')]:
            d[f'{prefix}_{suffix}'] = d.groupby(keys)[col].transform(
                lambda x: x.shift(1).expanding().mean())
    d['field_size'] = d.groupby('raceId')['driverId'].transform('count')
    d['qualifying_performance'] = 1 - (d['quali_position'] - 1) / (d['field_size'] - 1)
    return d


def backtest(df, config, train_years, test_year):
    feature_cols = config['feature_cols']
    engineered = list(config['fill_values'])
    d = build_features(df)
    tr = d[d['year'].isin(train_years)].copy()
    te = d[d['year'] == test_year].copy()
    if tr.empty or te.empty:
        raise ValueError("Data train atau test kosong untuk tahun yang dipilih.")

    fv = tr[engineered].mean()                      # fillna hanya dari data train
    tr[engineered] = tr[engineered].fillna(fv)
    te[engineered] = te[engineered].fillna(fv)

    m = XGBClassifier(**config['params'], n_jobs=-1)
    m.fit(tr[feature_cols], tr['is_winner'])
    proba = m.predict_proba(te[feature_cols])[:, 1]
    pred = (proba >= 0.5).astype(int)
    y = te['is_winner'].values

    metrics = {
        'Accuracy': accuracy_score(y, pred),
        'Precision': precision_score(y, pred, zero_division=0),
        'Recall': recall_score(y, pred),
        'F1-Score': f1_score(y, pred),
        'ROC-AUC': roc_auc_score(y, proba),
    }
    te['proba'] = proba
    top1 = top3 = pole = total = 0
    for _, g in te.groupby('raceId'):
        winner = g.loc[g['is_winner'] == 1, 'driverName']
        if winner.empty:
            continue
        total += 1
        ranked = g.sort_values('proba', ascending=False)['driverName'].tolist()
        top1 += ranked[0] == winner.iloc[0]
        top3 += winner.iloc[0] in ranked[:3]
        pole += g.sort_values('grid').iloc[0]['driverName'] == winner.iloc[0]
    race = {'Top-1': top1 / total, 'Top-3': top3 / total,
            'Baseline: start P1 menang': pole / total}
    return metrics, race, total, confusion_matrix(y, pred, labels=[0, 1])


# ---------------- Prediksi (dipakai Tahap 15C dan 16) ----------------
def predict(data, model, config, team_col):
    X = data[config['feature_cols']].copy()
    engineered = list(config['fill_values'])
    X[engineered] = X[engineered].fillna(pd.Series(config['fill_values']))
    raw = model.predict_proba(X)[:, 1].astype(float)
    out = pd.DataFrame({
        'Driver': data['driverName'].values,
        'Tim': data[team_col].values,
        'Start': data['grid'].astype(int).values,
        'Probabilitas (%)': raw / raw.sum() * 100,
    }).sort_values('Probabilitas (%)', ascending=False).reset_index(drop=True)
    out.index += 1
    out.index.name = 'Peringkat'
    return out


# ---------------- Tahap 15C: skenario buatan sendiri ----------------
def build_race_input(df, race, grid_order, driver_overrides=None):
    driver_overrides = driver_overrides or {}
    circuit = race['circuit']
    circ = df[df['circuitName'] == circuit]
    if circ.empty:
        raise ValueError(f"Sirkuit '{circuit}' tidak ada di dataset.")
    last_circ = circ.iloc[-1]
    latest_driver = df.groupby('driverName').tail(1).set_index('driverName')
    latest_team = df.groupby('constructorName').tail(1).set_index('constructorName')
    agg = dict(win=('is_winner', 'mean'), fin=('positionOrder', 'mean'))
    driver_hist = df.groupby('driverName').agg(**agg)
    track_hist = df.groupby(['driverName', 'circuitName']).agg(**agg)
    team_hist = df.groupby('constructorName').agg(**agg)

    n = len(grid_order)
    rows = []
    for pos, name in enumerate(grid_order, start=1):
        ov = driver_overrides.get(name, {})
        drow = latest_driver.loc[name]
        team = drow['constructorName']
        trow = latest_team.loc[team]

        def pick(key, source, fallback):
            if key in ov:
                return ov[key]
            if key in source.index and pd.notna(source[key]):
                return source[key]
            return fallback

        row = {
            'driverName': name, 'team': team,
            'grid': ov.get('grid', pos),
            'quali_position': ov.get('quali_position', pos),
            'best_quali_time_sec': ov.get('best_quali_time_sec', circ['best_quali_time_sec'].mean()),
            'driver_points_before': pick('driver_points_before', drow, 0),
            'driver_position_before': pick('driver_position_before', drow, 20),
            'driver_wins_before': pick('driver_wins_before', drow, 0),
            'constructor_points_before': pick('constructor_points_before', trow, 0),
            'constructor_position_before': pick('constructor_position_before', trow, 10),
            'constructor_wins_before': pick('constructor_wins_before', trow, 0),
            'driver_age': pick('driver_age', drow, 27),
            'driver_win_rate': driver_hist['win'].get(name, np.nan),
            'driver_avg_finish': driver_hist['fin'].get(name, np.nan),
            'track_win_rate': track_hist['win'].get((name, circuit), np.nan),
            'track_avg_finish': track_hist['fin'].get((name, circuit), np.nan),
            'team_win_rate': team_hist['win'].get(team, np.nan),
            'team_avg_finish': team_hist['fin'].get(team, np.nan),
        }
        for key in ('temperature', 'precipitation', 'windspeed',
                    'hist_avg_pit_stops', 'hist_avg_pit_duration_ms'):
            row[key] = race.get(key, last_circ[key])
        rows.append(row)

    out = pd.DataFrame(rows)
    out['qualifying_performance'] = 1 - (out['quali_position'] - 1) / (n - 1) if n > 1 else 1.0
    return out


# ---------------- Tahap 16: Singapore GP 2026 ----------------
def norm(s):
    s = ''.join(c for c in unicodedata.normalize('NFKD', str(s)) if not unicodedata.combining(c))
    return s.lower().strip()


def add_history_features(hist, race):
    hist = hist.copy()
    hist['driver_key'] = hist['driverName'].map(norm)
    agg = dict(win=('is_winner', 'mean'), fin=('positionOrder', 'mean'))
    driver_hist = hist.groupby('driver_key').agg(**agg)
    team_hist = hist.groupby('constructorName').agg(**agg)
    track_hist = hist.groupby(['driver_key', 'circuitName']).agg(**agg)
    circuit = race['circuitName'].iloc[0]

    d = race.copy()
    keys = d['driverName'].map(lambda n: norm(ALIAS_DRIVER.get(n, n)))
    teams = d['constructorName'].map(lambda t: ALIAS_TIM.get(t, t))
    d['driver_win_rate'] = keys.map(driver_hist['win'])
    d['driver_avg_finish'] = keys.map(driver_hist['fin'])
    d['track_win_rate'] = [track_hist['win'].get((k, circuit), np.nan) for k in keys]
    d['track_avg_finish'] = [track_hist['fin'].get((k, circuit), np.nan) for k in keys]
    d['team_win_rate'] = teams.map(team_hist['win'])
    d['team_avg_finish'] = teams.map(team_hist['fin'])
    return d


def terapkan_skenario(race, perubahan):
    d = race.copy()
    for kolom, nilai in perubahan.get('cuaca', {}).items():
        d[kolom] = nilai
    for a, b in perubahan.get('tukar_start', []):
        hilang = [n for n in (a, b) if n not in set(d['driverName'])]
        if hilang:
            raise ValueError(f"Driver tidak ada di file race: {hilang}")
        ia, ib = d.index[d['driverName'] == a][0], d.index[d['driverName'] == b][0]
        for kolom in ('grid', 'quali_position', 'best_quali_time_sec'):
            d.loc[ia, kolom], d.loc[ib, kolom] = d.loc[ib, kolom], d.loc[ia, kolom]
    for nama, kolom_baru in perubahan.get('ubah_driver', {}).items():
        for kolom, nilai in kolom_baru.items():
            d.loc[d['driverName'] == nama, kolom] = nilai
    return d


def prediksi_race(race, model, config):
    d = race.copy()
    d['best_quali_time_sec'] = d['best_quali_time_sec'].fillna(d['best_quali_time_sec'].max())
    d['qualifying_performance'] = 1 - (d['quali_position'] - 1) / (len(d) - 1)
    return predict(d, model, config, 'constructorName')
