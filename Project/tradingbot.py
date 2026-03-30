import numpy as np
import pandas as pd
import yfinance as yf
import os
import random
import warnings
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, f1_score, recall_score, confusion_matrix
from sklearn.model_selection import TimeSeriesSplit
from sklearn.utils.class_weight import compute_class_weight

os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['PYTHONHASHSEED'] = '42'

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, LayerNormalization, GlobalAveragePooling1D, MultiHeadAttention, Add
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import RMSprop
import tensorflow as tf

np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)
tf.keras.utils.set_random_seed(42)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.experimental.enable_op_determinism()
warnings.filterwarnings('ignore')


# Specifikacija koju treba da zadrzis:
# - TRAIN_RATIO = 0.70
# - VAL_RATIO = 0.15 (test je ostatak 0.15)
# - CLASS_THRESHOLD = 0.01

# Prag klase: Pad < -threshold, Rast > threshold
CLASS_THRESHOLD = 0.01

# Sekvenciranje i podela
LOOKBACK = 30
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

# Dodatna validacija kada je mali skup
SMALL_DATA_THRESHOLD = 1000
SMALL_DATA_FOLDS = 3

# Transformer arhitektura
HEAD_SIZE = 64
NUM_HEADS = 2
FF_DIM = 64
TRANSFORMER_DROPOUT = 0.1
DENSE_DROPOUT = 0.3
DENSE_UNITS = 32

# Trening
LEARNING_RATE = 0.0005 #akcija
EPOCHS = 100
BATCH_SIZE = 12 #akcija
EARLY_STOPPING_PATIENCE = 10
REDUCE_LR_FACTOR = 0.3
REDUCE_LR_PATIENCE = 3 #akcija
REDUCE_LR_MIN = 1e-6

# Minimalni dodatni fokus samo na klasu Pad
PAD_CLASS_BOOST = 1.0
RAST_CLASS_BOOST = 1.0

# Parametri za TimeSeriesSplit granu
SMALL_CV_EPOCHS = 30
SMALL_CV_BATCH_SIZE = 16
SMALL_CV_PATIENCE = 5

# Stabilniji izbor modela: vise pokusaja, pa najbolji po val macro F1.
MULTI_RUNS = 3
BASE_RUN_SEED = 42
MIN_VAL_RAST_RECALL = 0.05
MIN_VAL_PAD_RECALL = 0.05

PLOTS_DIR = os.path.join(os.path.dirname(__file__), 'analysis_plots')


def ensure_plots_dir():
    os.makedirs(PLOTS_DIR, exist_ok=True)


def safe_series(col):
    if isinstance(col, pd.DataFrame):
        return col.iloc[:, 0]
    return col


def flatten_columns_if_multiindex(df):
    # Rešava problem MultiIndex kolona koje se nekad pojave pri preuzimanju podataka sa yfinance
    # Parametri: df (Pandas DataFrame sa potencijalno složenim zaglavljima)

    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        flat_cols = []
        for col in df.columns:
            if isinstance(col, tuple):
                flat_cols.append(col[0])
            else:
                flat_cols.append(col)
        df.columns = flat_cols
    return df


def plot_gold_price_timeline(df):
    ensure_plots_dir()
    out_path = os.path.join(PLOTS_DIR, 'gold_price_timeline.png')
    close = safe_series(df['Close'])

    plt.figure(figsize=(12, 5))
    plt.plot(df.index, close, color='goldenrod', linewidth=1.5)
    plt.title('Kretanje cene zlata kroz vreme')
    plt.xlabel('Datum')
    plt.ylabel('Cena zatvaranja')
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()

    start_price = float(close.iloc[0])
    end_price = float(close.iloc[-1])
    total_return = ((end_price / start_price) - 1.0) * 100
    ann_vol = float(close.pct_change().dropna().std() * np.sqrt(252) * 100)

    print('\n[Grafik 1] gold_price_timeline.png')
    print('- Sta vidimo: dugorocni trend cene zlata i periode povecane/smanjene volatilnosti.')
    print(f'- Pocetna cena: {start_price:.2f}, zavrsna cena: {end_price:.2f}, ukupan prinos: {total_return:.2f}%.')
    print(f'- Procenjena godisnja volatilnost (iz dnevnih prinosa): {ann_vol:.2f}%.')
    print('- Zakljucak: serija je volatilna i sa promenama rezima, pa je vremenski kontekst kljucan.')


def plot_correlation_matrix(df_feat, features):
    ensure_plots_dir()
    out_path = os.path.join(PLOTS_DIR, 'correlation_matrix.png')
    corr = df_feat[features].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr.values, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(features)))
    ax.set_yticks(np.arange(len(features)))
    ax.set_xticklabels(features, rotation=90)
    ax.set_yticklabels(features)
    ax.set_title('Korelaciona matrica feature-a')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()

    pairs = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            pairs.append((features[i], features[j], float(corr.iloc[i, j])))
    pairs_sorted = sorted(pairs, key=lambda x: abs(x[2]), reverse=True)

    print('\n[Grafik 2] correlation_matrix.png')
    print('- Sta vidimo: jacinu i smer linearne veze izmedju ulaznih feature-a.')
    print('- Top 5 korelacija po apsolutnoj vrednosti:')
    for f1, f2, val in pairs_sorted[:5]:
        print(f'  * {f1} vs {f2}: {val:.3f}')
    print('- Zakljucak: deo feature-a nosi slicnu informaciju, ali model koristi njihove kombinacije kroz vreme.')


def class_counts_and_pct(y):
    y = np.asarray(y)
    total = max(1, len(y))
    counts = [int(np.sum(y == 0)), int(np.sum(y == 1)), int(np.sum(y == 2))]
    pcts = [(c / total) * 100 for c in counts]
    return counts, pcts


def plot_class_distribution(train_y, val_y, test_y):
    ensure_plots_dir()
    out_path = os.path.join(PLOTS_DIR, 'class_distribution.png')

    train_c, train_p = class_counts_and_pct(train_y)
    val_c, val_p = class_counts_and_pct(val_y)
    test_c, test_p = class_counts_and_pct(test_y)

    labels = ['Pad', 'Stabilno', 'Rast']
    x = np.arange(len(labels))
    width = 0.25

    plt.figure(figsize=(9, 5))
    plt.bar(x - width, train_c, width=width, label='Train')
    plt.bar(x, val_c, width=width, label='Val')
    plt.bar(x + width, test_c, width=width, label='Test')
    plt.xticks(x, labels)
    plt.ylabel('Broj instanci')
    plt.title('Distribucija klasa po skupovima')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()

    print('\n[Grafik 3] class_distribution.png')
    print('- Sta vidimo: raspodelu klasa Pad/Stabilno/Rast kroz train, val i test skup.')
    print(f'- Train %: Pad={train_p[0]:.2f}, Stabilno={train_p[1]:.2f}, Rast={train_p[2]:.2f}')
    print(f'- Val   %: Pad={val_p[0]:.2f}, Stabilno={val_p[1]:.2f}, Rast={val_p[2]:.2f}')
    print(f'- Test  %: Pad={test_p[0]:.2f}, Stabilno={test_p[1]:.2f}, Rast={test_p[2]:.2f}')
    print('- Zakljucak: klase su neuravnotezene, zato accuracy nije dovoljna i treba gledati recall/F1 po klasama.')

# --- VISUALIZATION & INTERPRETATION ---

def plot_confusion_report(y_true, y_pred):
    # Crta matricu konfuzije i uporedni prikaz preciznosti i odziva (Recall)
    # Parametri: y_true (stvarne klase), y_pred (predviđene klase)

    ensure_plots_dir()
    out_path = os.path.join(PLOTS_DIR, 'confusion_report.png')

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(np.arange(3))
    ax.set_yticks(np.arange(3))
    ax.set_xticklabels(['Pad', 'Stabilno', 'Rast'])
    ax.set_yticklabels(['Pad', 'Stabilno', 'Rast'])
    ax.set_xlabel('Predikovana klasa')
    ax.set_ylabel('Stvarna klasa')
    ax.set_title('Normalizovana konfuziona matrica')

    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{cm_norm[i, j]:.2f}', ha='center', va='center')

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()

    recalls = np.diag(cm_norm)
    print('\n[Grafik 4] confusion_report.png')
    print('- Sta vidimo: redovi su stvarne klase, kolone predikcije modela.')
    print(f'- Recall po klasama: Pad={recalls[0]:.3f}, Stabilno={recalls[1]:.3f}, Rast={recalls[2]:.3f}')
    print('- Zakljucak: dijagonala su pogodjeni primeri, a van dijagonale su tipicne greske modela.')

# --- EVALUATION & CALIBRATION ---

def predict_with_scales(probs, scales, min_per_class=10):
    # Primenjuje naučene skale na verovatnoće i vrši finalnu klasifikaciju uz proveru min_per_class
    # Parametri: probs (verovatnoće), scales (niz od 3 težinska faktora), min_per_class

    scaled = probs * np.array(scales, dtype=np.float32)
    pred = scaled.argmax(axis=1)
    pred = enforce_all_classes(pred, scaled, min_per_class=min_per_class)
    return pred


def plot_feature_importance(model, X_test, y_test, scales, features):
    # Izračunava i crta uticaj svakog pojedinačnog feature-a na odluke modela (Feature Importance)
    # Parametri: model, X_test, y_test, scales, feature_names (nazivi kolona)

    ensure_plots_dir()
    out_path = os.path.join(PLOTS_DIR, 'feature_importance.png')
    rng = np.random.default_rng(123)

    base_probs = model.predict(X_test, verbose=0)
    base_pred = predict_with_scales(base_probs, scales, min_per_class=10)
    base_da = float(np.mean(base_pred == y_test))

    importances = []
    for j, name in enumerate(features):
        X_perm = X_test.copy()
        perm_idx = rng.permutation(X_perm.shape[0])
        X_perm[:, :, j] = X_perm[perm_idx, :, j]

        perm_probs = model.predict(X_perm, verbose=0)
        perm_pred = predict_with_scales(perm_probs, scales, min_per_class=10)
        perm_da = float(np.mean(perm_pred == y_test))
        importances.append((name, base_da - perm_da))

    importances.sort(key=lambda x: x[1], reverse=True)
    top15 = importances[:15]

    names = [x[0] for x in top15][::-1]
    vals = [x[1] for x in top15][::-1]

    plt.figure(figsize=(10, 6))
    plt.barh(names, vals)
    plt.xlabel('Pad Directional Accuracy nakon permutacije')
    plt.title('Permutation Feature Importance (Top 15)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()

    print('\n[Grafik 5] feature_importance.png')
    print('- Sta vidimo: koliko DA opada kada se jedan feature nasumicno poremeti.')
    print(f'- Osnovni DA (bez permutacije): {base_da * 100:.2f}%')
    print('- Top 5 feature-a po uticaju na DA:')
    for name, drop in importances[:5]:
        print(f'  * {name}: pad DA = {drop * 100:.2f} pp')
    print('- Zakljucak: veci pad DA znaci veci znacaj feature-a za odluke modela.')

def get_data():
    # Preuzima istorijske podatke za zlato i makroekonomske indikatore (nafta, dolar, SP500, itd.)
    # Parametri: Nema direktnih parametara (koristi globalne konstante za tickere i periode)

    df_gold = yf.download('GC=F', start='2010-01-01', end='2025-05-01')[['Open','High','Low','Close','Volume']]  # MENJAJ: period podataka
    df_dxy = yf.download('DX-Y.NYB', start='2010-01-01', end='2025-05-01')[['Close']].rename(columns={'Close': 'DXY'})
    df_oil = yf.download('CL=F', start='2010-01-01', end='2025-05-01')[['Close']].rename(columns={'Close': 'Oil'})
    df_tnx = yf.download('^TNX', start='2010-01-01', end='2025-05-01')[['Close']].rename(columns={'Close': '10Y_Treasury'})
    df_tip = yf.download('TIP', start='2010-01-01', end='2025-05-01')[['Close']].rename(columns={'Close': 'TIP'})
    df_sp500 = yf.download('^GSPC', start='2010-01-01', end='2025-05-01')[['Close']].rename(columns={'Close': 'SP500'})
    df_vix = yf.download('^VIX', start='2010-01-01', end='2025-05-01')[['Close']].rename(columns={'Close': 'VIX'})
    df = df_gold.join([df_dxy, df_oil, df_tnx, df_tip, df_sp500, df_vix], how='inner')
    df = df.ffill()
    return df

def engineer_features(df):
    # Izračunava tehničke indikatore (RSI, MACD, Bollinger Bands, ATR, OBV) i stope promene
    # Parametri: df (DataFrame sa osnovnim cenama i volumenom)

    df = df.copy()
    df['MA20'] = df['Close'].rolling(20).mean()
    df['EMA20'] = df['Close'].ewm(span=20).mean()
    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    df['RSI14'] = 100 - 100/(1 + up.ewm(com=13).mean()/down.ewm(com=13).mean())
    df['MACD'] = df['Close'].ewm(span=12).mean() - df['Close'].ewm(span=26).mean()
    tr = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - df['Close'].shift()).abs(),
        (df['Low'] - df['Close'].shift()).abs()
    ], axis=1).max(axis=1)
    df['ATR14'] = tr.rolling(14).mean()
    mid = df['Close'].rolling(20).mean()
    std = df['Close'].rolling(20).std()
    df['BB_UP'] = mid + 2 * std
    df['BB_LO'] = mid - 2 * std
    df['OBV'] = (np.sign(delta) * df['Volume']).cumsum()
    df['Price_Change'] = (df['Close'] - df['Open']) / df['Open']
    df['Volatility'] = df['High'] - df['Low']
    df['Volume_Change'] = df['Volume'].diff()
    df.dropna(inplace=True)
    return df

def get_trend_classes(close):
    # Klasifikuje promenu cene u 3 kategorije: 0 (Pad > 1%), 1 (Stabilno), 2 (Rast > 1%)
    # Parametri: close_series (Pandas Series sa zaključnim cenama zlata)

    future_returns = close.pct_change().shift(-1)
    y = np.select([future_returns < -CLASS_THRESHOLD, future_returns > CLASS_THRESHOLD], [0, 2], default=1)
    return y[:-1]

def create_sequences(data, labels, lookback=LOOKBACK):
    # Transformiše podatke u 3D tenzore (uzorci, vremenski koraci, karakteristike) za Transformer
    # Parametri: data (skalirani niz podataka), labels (niz labela), lookback (dužina istorijskog prozora)

    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i-lookback:i])
        y.append(labels[i])
    return np.array(X), np.array(y)


def print_class_distribution(name, y):
    y = np.asarray(y)
    total = len(y)
    if total == 0:
        print(f'{name}: 0 instanci')
        return

    unique, counts = np.unique(y, return_counts=True)
    labels_map = {0: 'Pad', 1: 'Stabilno', 2: 'Rast'}
    parts = []
    for cls, cnt in zip(unique, counts):
        pct = (cnt / total) * 100
        parts.append(f"{labels_map.get(int(cls), str(cls))}={cnt} ({pct:.2f}%)")
    print(f"{name}: {total} instanci | " + ' | '.join(parts))

# --- EVALUATION & CALIBRATION ---

def tune_class_scales(y_true, probs):
    # Pronalazi optimalne skale za verovatnoće klasa kako bi se maksimizovao Recall na validacionom skupu
    # Parametri: y_true (stvarne vrednosti), y_probs (verovatnoće koje je model predvideo)
    # Kalibracija odluke preko validacije: balans DA i manjinskih klasa.
    candidates_0 = [0.95, 1.0, 1.1, 1.2, 1.3, 1.4]
    candidates_1 = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    candidates_2 = [1.0, 1.1, 1.2, 1.3, 1.5, 1.7, 2.0]

    best_scales = (1.0, 1.0, 1.0)
    best_obj = -1.0
    best_f1 = -1.0
    best_acc = -1.0
    best_pad_recall = -1.0
    best_rast_recall = -1.0

    for s0 in candidates_0:
        for s1 in candidates_1:
            for s2 in candidates_2:
                scaled = probs * np.array([s0, s1, s2], dtype=np.float32)
                pred = scaled.argmax(axis=1)
                macro = f1_score(y_true, pred, average='macro', labels=[0, 1, 2], zero_division=0)
                acc = float(np.mean(pred == y_true))
                pad_recall = recall_score(y_true, pred, labels=[0], average='macro', zero_division=0)
                rast_recall = recall_score(y_true, pred, labels=[2], average='macro', zero_division=0)

                # 3-klasni balans first: osigurava da Pad i Rast ne nestanu.
                obj = 0.55 * macro + 0.35 * min(pad_recall, rast_recall) + 0.10 * acc

                if (obj > best_obj) or (np.isclose(obj, best_obj) and acc > best_acc):
                    best_obj = obj
                    best_f1 = macro
                    best_acc = acc
                    best_pad_recall = pad_recall
                    best_rast_recall = rast_recall
                    best_scales = (s0, s1, s2)

    return best_scales, best_f1, best_acc, best_pad_recall, best_rast_recall

# --- VALIDATION & ROBUSTNESS ---

def enforce_all_classes(y_pred, probs, min_per_class=1):
    # Forsira da se u predikcijama pojavi barem minimalan broj uzoraka svake klase (zbog analize)
    # Parametri: y_pred (inicijalne predikcije), probs (verovatnoće modela), min_per_class (donja granica)
    # Decision floor: osigurava da se svaka klasa pojavi makar min_per_class puta.

    y_adj = y_pred.copy()
    n = len(y_adj)
    for cls in [0, 1, 2]:
        current = int(np.sum(y_adj == cls))
        need = max(0, min_per_class - current)
        if need == 0:
            continue

        candidates = np.argsort(-probs[:, cls])
        taken = 0
        for idx in candidates:
            if y_adj[idx] != cls:
                y_adj[idx] = cls
                taken += 1
                if taken >= need:
                    break
    return y_adj


def set_run_seed(seed):
    # Fiksira sve generatore nasumičnih brojeva radi determinizma i ponovljivosti rezultata
    # Parametri: seed (ceo broj koji služi kao klica za randomizaciju)

    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)


def run_small_data_tscv(feature_data, labels, lookback, n_splits):
    # Vrši TimeSeries unakrsnu validaciju na malim skupovima podataka bez korišćenja test skupa
    # Parametri: feature_data, labels, lookback, n_splits (broj foldova za podelu)

    print('\n[Info] Mali skup podataka detektovan: aktivirana dodatna TimeSeriesSplit validacija (bez test skupa).')

    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []

    for fold_idx, (tr_idx, va_idx) in enumerate(tscv.split(feature_data), start=1):
        X_tr_df = feature_data.iloc[tr_idx]
        X_va_df = feature_data.iloc[va_idx]
        y_tr_raw = labels[tr_idx]
        y_va_raw = labels[va_idx]

        scaler_fold = MinMaxScaler()
        X_tr_scaled = scaler_fold.fit_transform(X_tr_df)
        X_va_scaled = scaler_fold.transform(X_va_df)

        X_tr, y_tr = create_sequences(X_tr_scaled, y_tr_raw, lookback)
        X_va, y_va = create_sequences(X_va_scaled, y_va_raw, lookback)

        if len(X_tr) == 0 or len(X_va) == 0:
            print(f'Fold {fold_idx}: preskocen (premalo sekvenci).')
            continue

        model = build_model((lookback, X_tr.shape[-1]), n_classes=3)
        es = EarlyStopping(
            monitor='val_loss',
            patience=SMALL_CV_PATIENCE,
            restore_best_weights=True,
            mode='min'
        )

        cls = np.unique(y_tr)
        cw = compute_class_weight(class_weight='balanced', classes=cls, y=y_tr)
        class_weights = {int(c): float(w) for c, w in zip(cls, cw)}

        model.fit(
            X_tr,
            y_tr,
            validation_data=(X_va, y_va),
            epochs=SMALL_CV_EPOCHS,
            batch_size=SMALL_CV_BATCH_SIZE,
            callbacks=[es],
            class_weight=class_weights,
            shuffle=False,
            verbose=0,
        )

        y_va_pred = model.predict(X_va, verbose=0).argmax(axis=1)
        fold_macro_f1 = f1_score(y_va, y_va_pred, average='macro', labels=[0, 1, 2], zero_division=0)
        scores.append(fold_macro_f1)
        print(f'Fold {fold_idx}: macro F1 = {fold_macro_f1:.4f}')

    if scores:
        print(f'CV macro F1 (mean ± std): {np.mean(scores):.4f} ± {np.std(scores):.4f}')
    else:
        print('CV nije dao validne foldove (premalo podataka za definisani lookback).')

# --- MODEL ARCHITECTURE (TRANSFORMER) ---

def transformer_encoder(inputs, head_size=HEAD_SIZE, num_heads=NUM_HEADS, ff_dim=FF_DIM, dropout=TRANSFORMER_DROPOUT):
    # Implementira jedan blok Transformer Enkodera sa Multi-Head Attention mehanizmom
    # Parametri: inputs (ulazni tenzor), head_size, num_heads, ff_dim (dimenzija feed-forward mreže), dropout

    x = LayerNormalization(epsilon=1e-6)(inputs)
    x = MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(x, x)
    x = Add()([x, inputs])
    x = LayerNormalization(epsilon=1e-6)(x)
    x_ff = Dense(ff_dim, activation="relu")(x)
    x_ff = Dropout(dropout)(x_ff)
    x_ff = Dense(inputs.shape[-1])(x_ff)
    return Add()([x, x_ff])

def build_model(input_shape, n_classes):
    # Sklapa kompletnu arhitekturu modela (Input -> Transformer Blocks -> Pooling -> Dense -> Output)
    # Parametri: input_shape (oblik ulaza: lookback x features), n_classes (broj izlaznih klasa, ovde 3)

    inputs = Input(shape=input_shape)
    x = transformer_encoder(inputs)
    x = transformer_encoder(x)
    x = GlobalAveragePooling1D()(x)
    x = Dropout(DENSE_DROPOUT)(x)
    x = Dense(DENSE_UNITS, activation='relu')(x)
    outputs = Dense(n_classes, activation='softmax')(x)
    model = Model(inputs, outputs)
    model.compile(optimizer=RMSprop(learning_rate=LEARNING_RATE),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# --- EXECUTION ---

def main():
    # Glavna funkcija koja upravlja celim pipeline-om: podaci -> trening -> selekcija modela -> test
    # Parametri: Nema direktnih parametara
    
    df = get_data()
    df = flatten_columns_if_multiindex(df)
    plot_gold_price_timeline(df)
    df_feat = engineer_features(df)

    features = ['Close','MA20','EMA20','RSI14','MACD','ATR14','BB_UP','BB_LO',
                'OBV','Price_Change','Volatility','Volume_Change',
                'DXY','Oil','10Y_Treasury','TIP','SP500','VIX']

    plot_correlation_matrix(df_feat, features)

    labels = get_trend_classes(df_feat['Close'])
    feature_data = df_feat[features].iloc[:-1].copy()

    if len(feature_data) != len(labels):
        raise ValueError('Feature i label duzine nisu uskladjene.')

    if not np.isclose(TRAIN_RATIO + VAL_RATIO, 0.85):
        raise ValueError('Za specifikaciju treba da vazi TRAIN_RATIO + VAL_RATIO = 0.85 (test = 0.15).')

    n_total = len(feature_data)
    train_end = int(n_total * TRAIN_RATIO)
    val_end = int(n_total * (TRAIN_RATIO + VAL_RATIO))

    train_df = feature_data.iloc[:train_end]
    val_df = feature_data.iloc[train_end:val_end]
    test_df = feature_data.iloc[val_end:]

    y_train_raw = labels[:train_end]
    y_val_raw = labels[train_end:val_end]
    y_test_raw = labels[val_end:]

    print_class_distribution('TRAIN raw', y_train_raw)
    print_class_distribution('VAL raw', y_val_raw)
    print_class_distribution('TEST raw', y_test_raw)
    plot_class_distribution(y_train_raw, y_val_raw, y_test_raw)

    if n_total < SMALL_DATA_THRESHOLD:
        run_small_data_tscv(feature_data.iloc[:val_end], labels[:val_end], LOOKBACK, SMALL_DATA_FOLDS)

    # Integritet: skaliranje se uci iskljucivo na trening skupu.
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_df)
    val_scaled = scaler.transform(val_df)
    test_scaled = scaler.transform(test_df)

    X_train, y_train = create_sequences(train_scaled, y_train_raw, LOOKBACK)
    X_val, y_val = create_sequences(val_scaled, y_val_raw, LOOKBACK)
    X_test, y_test = create_sequences(test_scaled, y_test_raw, LOOKBACK)

    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        print('Nedovoljno podataka za sekvence po svim skupovima. Smanji LOOKBACK ili povecaj period.')
        return

    print(f'Ukupno uzoraka: {n_total}')
    print(f'Train/Val/Test (tacke): {len(train_df)}/{len(val_df)}/{len(test_df)}')
    print(f'Train/Val/Test (sekvence): {len(X_train)}/{len(X_val)}/{len(X_test)}')
    print('Napomena: test skup nije koriscen za optimizaciju hiperparametara niti za treniranje.')

    y_train_flat = y_train.flatten()
    classes = np.unique(y_train_flat)
    cw = compute_class_weight(class_weight='balanced', classes=classes, y=y_train_flat)
    class_weights = {int(cls): float(weight) for cls, weight in zip(classes, cw)}
    if 0 in class_weights:
        class_weights[0] *= PAD_CLASS_BOOST
    if 2 in class_weights:
        class_weights[2] *= RAST_CLASS_BOOST

    best_weights = None
    best_scales = (1.0, 1.0, 1.0)
    best_run = -1
    best_val_macro_f1 = -1.0
    best_val_acc = -1.0
    best_val_pad_recall = -1.0
    best_val_rast_recall = -1.0

    for run_idx in range(MULTI_RUNS):
        run_seed = BASE_RUN_SEED + run_idx
        set_run_seed(run_seed)
        print(f'\n[Run {run_idx + 1}/{MULTI_RUNS}] seed={run_seed}')

        model = build_model((LOOKBACK, len(features)), n_classes=3)
        es = EarlyStopping(
            monitor='val_loss',
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            mode='min'
        )
        rlr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=REDUCE_LR_MIN,
            mode='min'
        )

        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[es, rlr],
            class_weight=class_weights,
            shuffle=False,
            verbose=0
        )

        val_probs = model.predict(X_val, verbose=0)
        scales, val_macro_f1, val_acc, val_pad_recall, val_rast_recall = tune_class_scales(y_val, val_probs)
        val_pred = (val_probs * np.array(scales, dtype=np.float32)).argmax(axis=1)
        print(
            f'Val skale (Pad, Stabilno, Rast): {scales} | '
            f'Val macro F1: {val_macro_f1:.4f} | Val acc: {val_acc:.4f} | '
            f'Val recall Pad: {val_pad_recall:.4f} | '
            f'Val recall Rast: {val_rast_recall:.4f}'
        )

        if (val_pad_recall >= MIN_VAL_PAD_RECALL) and (val_rast_recall >= MIN_VAL_RAST_RECALL):
            current_min_recall = min(val_pad_recall, val_rast_recall)
            best_min_recall = min(best_val_pad_recall, best_val_rast_recall)
            if (current_min_recall > best_min_recall) or \
               (np.isclose(current_min_recall, best_min_recall) and val_macro_f1 > best_val_macro_f1) or \
               (np.isclose(current_min_recall, best_min_recall) and np.isclose(val_macro_f1, best_val_macro_f1) and val_acc > best_val_acc):
                best_val_macro_f1 = val_macro_f1
                best_val_acc = val_acc
                best_val_pad_recall = val_pad_recall
                best_val_rast_recall = val_rast_recall
                best_run = run_idx + 1
                best_scales = scales
                best_weights = model.get_weights()

    # Fallback: ako nijedan run ne prodje pragove,
    # biramo run sa najboljim minimumom recall-a za Pad/Rast.
    if best_weights is None:
        print('\n[Info] Nijedan run nije prosao minimalne val recall pragove; aktiviran fallback po min(Pad,Rast) recall kriterijumu.')
        for run_idx in range(MULTI_RUNS):
            run_seed = BASE_RUN_SEED + run_idx
            set_run_seed(run_seed)

            model = build_model((LOOKBACK, len(features)), n_classes=3)
            es = EarlyStopping(
                monitor='val_loss',
                patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                mode='min'
            )
            rlr = ReduceLROnPlateau(
                monitor='val_loss',
                factor=REDUCE_LR_FACTOR,
                patience=REDUCE_LR_PATIENCE,
                min_lr=REDUCE_LR_MIN,
                mode='min'
            )

            model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                callbacks=[es, rlr],
                class_weight=class_weights,
                shuffle=False,
                verbose=0
            )

            val_probs = model.predict(X_val, verbose=0)
            scales, val_macro_f1, val_acc, val_pad_recall, val_rast_recall = tune_class_scales(y_val, val_probs)

            current_min_recall = min(val_pad_recall, val_rast_recall)
            best_min_recall = min(best_val_pad_recall, best_val_rast_recall)

            if (current_min_recall > best_min_recall) or \
               (np.isclose(current_min_recall, best_min_recall) and val_macro_f1 > best_val_macro_f1) or \
               (np.isclose(current_min_recall, best_min_recall) and np.isclose(val_macro_f1, best_val_macro_f1) and val_acc > best_val_acc):
                best_val_macro_f1 = val_macro_f1
                best_val_acc = val_acc
                best_val_pad_recall = val_pad_recall
                best_val_rast_recall = val_rast_recall
                best_run = run_idx + 1
                best_scales = scales
                best_weights = model.get_weights()

    if best_weights is None:
        raise RuntimeError('Nije moguce izabrati najbolji run.')

    print(f'\nIzabran run: {best_run}/{MULTI_RUNS}')
    print(f'Najbolji val macro F1: {best_val_macro_f1:.4f} | Val accuracy: {best_val_acc:.4f}')
    print(f'Val recall Pad izabranog run-a: {best_val_pad_recall:.4f}')
    print(f'Val recall Rast izabranog run-a: {best_val_rast_recall:.4f}')
    print(f'Najbolje skale (Pad, Stabilno, Rast): {best_scales}')

    best_model = build_model((LOOKBACK, len(features)), n_classes=3)
    best_model.set_weights(best_weights)

    test_probs = best_model.predict(X_test, verbose=0)
    y_pred = predict_with_scales(test_probs, best_scales, min_per_class=10)
    acc = np.mean(y_pred == y_test) * 100
    print(f"\n Directional Accuracy: {acc:.2f}%")
    print("\n Detaljna klasifikacija:\n")
    print(classification_report(y_test, y_pred, labels=[0, 1, 2], target_names=['Pad', 'Stabilno', 'Rast'], zero_division=0))

    plot_confusion_report(y_test, y_pred)
    plot_feature_importance(best_model, X_test, y_test, best_scales, features)
    print(f"\nSvi EDU grafikoni su sacuvani u: {PLOTS_DIR}")

if __name__ == '__main__':
    main()
