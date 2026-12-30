import io
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from xgboost import XGBClassifier

import f1_logic as f1

# Kalau dijalankan dengan "python app.py" / tombol Run, teruskan ke Streamlit.
if __name__ == '__main__' and not st.runtime.exists():
    from streamlit.web import cli
    sys.argv = ['streamlit', 'run', str(Path(__file__).resolve())]
    sys.exit(cli.main())

DATA_DIR = Path(__file__).parent / 'data'
FILES = {
    'data': 'f1_merged_dataset.csv',
    'model': 'f1_winner_model_final.json',
    'config': 'f1_model_config.json',
    'race': 'singapore_gp_2026_features.csv',
}

st.set_page_config(page_title='F1 Race Winner Prediction', page_icon='🏎️', layout='wide')


def read_file(key):
    """Ambil file dari upload sidebar, kalau tidak ada dari folder data/."""
    up = st.session_state.get(f'up_{key}')
    if up is not None:
        return up.getvalue()
    path = DATA_DIR / FILES[key]
    return path.read_bytes() if path.exists() else None


def need(*keys):
    out = [read_file(k) for k in keys]
    missing = [FILES[k] for k, v in zip(keys, out) if v is None]
    if missing:
        st.warning('File belum ada: ' + ', '.join(missing) +
                   '. Taruh di folder `data/` atau upload lewat sidebar.')
        st.stop()
    return out


@st.cache_data
def load_history(raw):
    return f1.prepare_history(pd.read_csv(io.BytesIO(raw)))


@st.cache_resource
def load_model(raw):
    model = XGBClassifier()
    model.load_model(bytearray(raw))
    return model


@st.cache_data
def run_backtest(data_raw, config_raw, train_years, test_year):
    return f1.backtest(load_history(data_raw), json.loads(config_raw), list(train_years), test_year)


def show_result(result, top_n=10):
    winner = result.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric('🏆 Prediksi pemenang', winner['Driver'])
    c2.metric('Tim', winner['Tim'])
    c3.metric('Probabilitas', f"{winner['Probabilitas (%)']:.2f}%")
    top = result.head(top_n)
    chart = alt.Chart(top).mark_bar(color='#e10600').encode(
        x=alt.X('Probabilitas (%):Q'),
        y=alt.Y('Driver:N', sort=None, title=None),
        tooltip=['Driver', 'Tim', 'Start', alt.Tooltip('Probabilitas (%):Q', format='.2f')])
    st.altair_chart(chart, width='stretch')
    st.dataframe(result.round(2), width='stretch')
    st.download_button('Download hasil (CSV)', result.round(2).to_csv(), 'prediksi.csv', 'text/csv')


# ---------------------------------------------------------------- halaman
def page_home():
    st.title('🏎️ F1 Race Winner Prediction')
    st.subheader('Prediksi pemenang balapan Formula 1 dengan XGBoost')
    st.write('Model memperkirakan peluang menang tiap driver dari posisi start, hasil kualifikasi, '
             'klasemen, cuaca, strategi pit, serta histori driver, tim, dan sirkuit.')
    c1, c2, c3 = st.columns(3)
    c1.info('**Akurasi Model**\n\nBacktest tanpa data leakage.')
    c2.info('**Simulasi Race**\n\nAtur sirkuit, cuaca, dan grid sendiri.')
    c3.info('**Singapore GP 2026**\n\nPrediksi dan skenario what-if.')
    raw = read_file('data')
    if raw:
        df = load_history(raw)
        a, b, c = st.columns(3)
        a.metric('Periode data', f"{df['year'].min()} - {df['year'].max()}")
        b.metric('Jumlah race', df['raceId'].nunique())
        c.metric('Jumlah baris', len(df))
    else:
        st.warning('Dataset belum ada. Lihat README.md atau upload lewat sidebar.')


def page_accuracy():
    st.title('📊 Akurasi Model')
    st.write('Model dilatih ulang hanya pada tahun-tahun sebelumnya, lalu diuji pada tahun yang belum dilihat.')
    data_raw, config_raw = need('data', 'config')
    years = sorted(load_history(data_raw)['year'].unique().tolist())
    test_year = st.selectbox('Tahun uji', years[1:], index=len(years) - 2)
    past = [y for y in years if y < test_year]
    train = st.multiselect('Tahun latih', past, default=past, key=f'train_{test_year}')
    if not train or not st.button('Jalankan backtest', type='primary'):
        return
    metrics, race, total, cm = run_backtest(data_raw, config_raw, tuple(sorted(train)), test_year)
    st.subheader(f'Per race ({total} race)')
    for col, (k, v) in zip(st.columns(len(race)), race.items()):
        col.metric(k, f'{v:.1%}')
    st.subheader('Per baris (threshold 0.5)')
    for col, (k, v) in zip(st.columns(len(metrics)), metrics.items()):
        col.metric(k, f'{v:.4f}')
    st.subheader('Confusion matrix')
    st.table(pd.DataFrame(cm, index=['Aktual kalah', 'Aktual menang'],
                          columns=['Prediksi kalah', 'Prediksi menang']))


def page_history():
    st.title('📚 History Race')
    data_raw, = need('data')
    df = load_history(data_raw)

    c1, c2 = st.columns(2)
    year = c1.selectbox('Tahun', sorted(df['year'].unique(), reverse=True))
    season = df[df['year'] == year]
    # urut sesuai kalender; hanya sirkuit yang dipakai pada tahun itu
    circuit = c2.selectbox('Lokasi (sirkuit)', season['circuitName'].unique(), key=f'loc_{year}')
    at_circuit = season[season['circuitName'] == circuit]
    # satu sirkuit bisa dipakai 2 kali dalam semusim
    ids = at_circuit['raceId'].unique().tolist()
    dates = {i: at_circuit.loc[at_circuit['raceId'] == i, 'raceDate'].iloc[0] for i in ids}
    race_id = ids[0]
    if len(ids) > 1:
        race_id = st.radio('Tanggal balapan', ids, horizontal=True,
                           format_func=lambda i: f"{dates[i]:%d-%m-%Y}")
    race = at_circuit[at_circuit['raceId'] == race_id].sort_values('positionOrder')

    name = race['raceName'].iloc[0] if 'raceName' in race else circuit
    st.subheader(f'{name} {year}')
    st.caption(f'{circuit} · {dates[race_id]:%d-%m-%Y}')

    podium = race.head(3)
    for col, medal, (_, r) in zip(st.columns(3), ['🥇', '🥈', '🥉'], podium.iterrows()):
        col.metric(f"{medal} P{r['positionOrder']}", r['driverName'])
        col.caption(f"{r['constructorName']} · start P{int(r['grid'])}")

    w1, w2, w3 = st.columns(3)
    first = race.iloc[0]
    w1.metric('Suhu', f"{first['temperature']:.1f} °C")
    w2.metric('Curah hujan', f"{first['precipitation']:.1f}")
    w3.metric('Angin', f"{first['windspeed']:.1f}")

    st.subheader('Hasil lengkap')
    columns = {'positionOrder': 'Finish', 'driverName': 'Driver', 'constructorName': 'Tim',
               'grid': 'Start', 'quali_position': 'Kualifikasi'}
    table = race[list(columns)].rename(columns=columns)
    st.dataframe(table, hide_index=True, width='stretch')
    st.download_button('Download hasil race (CSV)', table.to_csv(index=False),
                       f'race_{year}_{race_id}.csv', 'text/csv')

    tab1, tab2 = st.tabs([f'Pemenang musim {year}', 'Pemenang di sirkuit ini'])
    winners = df[df['positionOrder'] == 1].rename(
        columns={'year': 'Tahun', 'circuitName': 'Sirkuit', **columns})
    winners['Tanggal'] = winners['raceDate'].dt.strftime('%d-%m-%Y')
    tab1.dataframe(winners.loc[winners['Tahun'] == year, ['Tanggal', 'Sirkuit', 'Driver', 'Tim', 'Start']],
                   hide_index=True, width='stretch')
    tab2.dataframe(winners.loc[winners['Sirkuit'] == circuit, ['Tanggal', 'Driver', 'Tim', 'Start']],
                   hide_index=True, width='stretch')


ABU_DHABI = ['Lando Norris', 'Oscar Piastri', 'Carlos Sainz', 'Max Verstappen', 'Pierre Gasly',
             'George Russell', 'Nico Hülkenberg', 'Fernando Alonso', 'Valtteri Bottas',
             'Sergio Pérez', 'Yuki Tsunoda', 'Liam Lawson', 'Lance Stroll', 'Kevin Magnussen',
             'Guanyu Zhou', 'Lewis Hamilton', 'Jack Doohan', 'Alexander Albon',
             'Charles Leclerc', 'Franco Colapinto']
FRONT = ['Max Verstappen', 'Oscar Piastri', 'Carlos Sainz', 'Lando Norris']
MONACO = ['Charles Leclerc', 'Lando Norris', 'Max Verstappen', 'Oscar Piastri', 'Carlos Sainz',
          'George Russell', 'Lewis Hamilton', 'Sergio Pérez', 'Fernando Alonso', 'Yuki Tsunoda']
PRESETS = {
    'Abu Dhabi, kering, grid asli 2024': ('Yas Marina Circuit', 26.0, 0.0, 15.0, ABU_DHABI, {}),
    'Abu Dhabi, Verstappen pole': ('Yas Marina Circuit', 26.0, 0.0, 15.0,
                                   FRONT + [d for d in ABU_DHABI if d not in FRONT], {}),
    'Monaco, hujan deras, Leclerc pole': (
        'Circuit de Monaco', 18.0, 8.0, 20.0, MONACO,
        {'Charles Leclerc': {'driver_points_before': 150, 'driver_position_before': 2}}),
}


def page_simulation():
    st.title('🛠️ Simulasi Race')
    data_raw, model_raw, config_raw = need('data', 'model', 'config')
    df = load_history(data_raw)
    name = st.selectbox('Preset skenario', list(PRESETS))
    circuit, temp, rain, wind, grid, overrides = PRESETS[name]
    circuits = sorted(df['circuitName'].unique())
    drivers = sorted(df['driverName'].unique())
    c1, c2, c3, c4 = st.columns(4)
    circuit = c1.selectbox('Sirkuit', circuits,
                           index=circuits.index(circuit) if circuit in circuits else 0,
                           key=f'c_{name}')
    temp = c2.number_input('Suhu (°C)', -10.0, 55.0, temp, key=f't_{name}')
    rain = c3.number_input('Curah hujan', 0.0, 100.0, rain, key=f'r_{name}')
    wind = c4.number_input('Angin', 0.0, 100.0, wind, key=f'w_{name}')
    order = st.multiselect('Grid start (urutan pilihan = P1, P2, ...)', drivers,
                           default=[d for d in grid if d in drivers], key=f'g_{name}')
    if len(order) < 2:
        st.info('Pilih minimal 2 driver.')
        return
    race = {'circuit': circuit, 'temperature': temp, 'precipitation': rain, 'windspeed': wind}
    data = f1.build_race_input(df, race, order, overrides)
    show_result(f1.predict(data, load_model(model_raw), json.loads(config_raw), 'team'))


def page_singapore():
    st.title('🇸🇬 Singapore GP 2026')
    data_raw, model_raw, config_raw, race_raw = need('data', 'model', 'config', 'race')
    hist = load_history(data_raw)
    race = f1.add_history_features(hist, pd.read_csv(io.BytesIO(race_raw)))
    model, config = load_model(model_raw), json.loads(config_raw)
    drivers = race['driverName'].tolist()

    kosong = race.loc[race['driver_win_rate'].isna(), 'driverName'].tolist()
    if kosong:
        st.caption('Driver tanpa histori (diisi rata-rata data training): ' + ', '.join(kosong))

    mode = st.radio('Skenario', ['Data asli', 'Hujan deras', 'Norris tukar start dengan Verstappen',
                                 'Antonelli tukar start dengan Verstappen + hujan', 'Buat sendiri'])
    change = {}
    if mode == 'Hujan deras':
        change = {'cuaca': {'precipitation': 8, 'temperature': 26}}
    elif mode.startswith('Norris'):
        change = {'tukar_start': [('Lando Norris', 'Max Verstappen')]}
    elif mode.startswith('Antonelli'):
        change = {'tukar_start': [('Kimi Antonelli', 'Max Verstappen')],
                  'cuaca': {'precipitation': 8}}
    elif mode == 'Buat sendiri':
        first = race.iloc[0]
        c1, c2, c3 = st.columns(3)
        change['cuaca'] = {
            'temperature': c1.number_input('Suhu (°C)', value=float(first['temperature'])),
            'precipitation': c2.number_input('Curah hujan', 0.0, value=float(first['precipitation'])),
            'windspeed': c3.number_input('Angin', 0.0, value=float(first['windspeed'])),
        }
        a = c1.selectbox('Tukar start: driver A', ['-'] + drivers)
        b = c2.selectbox('Tukar start: driver B', ['-'] + drivers)
        if '-' not in (a, b):
            change['tukar_start'] = [(a, b)]
        who = st.selectbox('Ubah poin klasemen driver', ['-'] + drivers)
        if who != '-':
            now = float(race.loc[race['driverName'] == who, 'driver_points_before'].iloc[0])
            points = st.number_input('Poin', 0.0, value=now, key=f'p_{who}')
            change['ubah_driver'] = {who: {'driver_points_before': points}}
    try:
        data = f1.terapkan_skenario(race, change)
    except ValueError as e:
        st.error(str(e))
        return
    show_result(f1.prediksi_race(data, model, config))


nav = st.navigation([
    st.Page(page_home, title='Beranda', icon='🏠', default=True),
    st.Page(page_history, title='History Race', icon='📚'),
    st.Page(page_accuracy, title='Akurasi Model', icon='📊'),
    st.Page(page_simulation, title='Simulasi Race', icon='🛠️'),
    st.Page(page_singapore, title='Singapore GP 2026', icon='🏁'),
], position='top')

with st.sidebar:
    st.header('File data')
    for key, fname in FILES.items():
        st.file_uploader(fname, type=fname.rsplit('.', 1)[1], key=f'up_{key}')

nav.run()
