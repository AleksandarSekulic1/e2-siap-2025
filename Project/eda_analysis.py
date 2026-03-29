import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

import tradingbot


OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "analysis_plots")
ANALYSIS_MIN_PER_CLASS = 10


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def _as_series(obj):
    if isinstance(obj, pd.DataFrame):
        return obj.iloc[:, 0]
    return obj


def _flatten_columns_if_multiindex(df):
    if isinstance(df.columns, pd.MultiIndex):
        flat = []
        for col in df.columns:
            if isinstance(col, tuple):
                flat.append(col[0])
            else:
                flat.append(col)
        df = df.copy()
        df.columns = flat
    return df


def plot_gold_price_timeline(df):
    out_path = os.path.join(OUTPUT_DIR, "gold_price_timeline.png")

    close_series = _as_series(df["Close"])

    plt.figure(figsize=(12, 5))
    plt.plot(df.index, close_series, color="goldenrod", linewidth=1.5)
    plt.title("Kretanje cene zlata kroz vreme")
    plt.xlabel("Datum")
    plt.ylabel("Cena zatvaranja")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()

    start_price = float(close_series.iloc[0])
    end_price = float(close_series.iloc[-1])
    total_return = ((end_price / start_price) - 1.0) * 100
    daily_returns = close_series.pct_change().dropna()
    ann_vol = float(daily_returns.std() * np.sqrt(252) * 100)

    print("\n[Grafik 1] gold_price_timeline.png")
    print("- Sta vidimo: dugorocni trend cene zlata i periode vece/nize volatilnosti.")
    print(f"- Pocetna cena: {start_price:.2f}, zavrsna cena: {end_price:.2f}, ukupan prinos: {total_return:.2f}%.")
    print(f"- Procenjena godisnja volatilnost (iz dnevnih prinosa): {ann_vol:.2f}%.")
    print("- Zakljucak: serija ima trend i promene rezima, pa model mora da uci vremenski kontekst.")


def plot_correlation_matrix(df_feat, features):
    out_path = os.path.join(OUTPUT_DIR, "correlation_matrix.png")

    corr = df_feat[features].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(features)))
    ax.set_yticks(np.arange(len(features)))
    ax.set_xticklabels(features, rotation=90)
    ax.set_yticklabels(features)
    ax.set_title("Korelaciona matrica feature-a")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()

    pairs = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            pairs.append((features[i], features[j], float(corr.iloc[i, j])))
    pairs_sorted = sorted(pairs, key=lambda x: abs(x[2]), reverse=True)

    print("\n[Grafik 2] correlation_matrix.png")
    print("- Sta vidimo: jacinu i smer linearne veze izmedju feature-a.")
    print("- Top 5 najjacih korelacija po apsolutnoj vrednosti:")
    for f1, f2, val in pairs_sorted[:5]:
        print(f"  * {f1} vs {f2}: {val:.3f}")
    print("- Zakljucak: deo feature-a nosi slicnu informaciju, ali to nije greska;")
    print("  model uci kombinacije kroz vreme, ne samo pojedinacne kolone.")


def _class_counts_and_pct(y):
    y = np.asarray(y)
    total = max(1, len(y))
    counts = [int(np.sum(y == 0)), int(np.sum(y == 1)), int(np.sum(y == 2))]
    pcts = [(c / total) * 100 for c in counts]
    return counts, pcts


def plot_class_distribution(y_train, y_val, y_test):
    out_path = os.path.join(OUTPUT_DIR, "class_distribution.png")

    classes = ["Pad", "Stabilno", "Rast"]
    train_c, train_p = _class_counts_and_pct(y_train)
    val_c, val_p = _class_counts_and_pct(y_val)
    test_c, test_p = _class_counts_and_pct(y_test)

    x = np.arange(len(classes))
    width = 0.25

    plt.figure(figsize=(9, 5))
    plt.bar(x - width, train_c, width=width, label="Train")
    plt.bar(x, val_c, width=width, label="Val")
    plt.bar(x + width, test_c, width=width, label="Test")
    plt.xticks(x, classes)
    plt.ylabel("Broj instanci")
    plt.title("Distribucija klasa po skupovima")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()

    print("\n[Grafik 3] class_distribution.png")
    print("- Sta vidimo: raspodelu klasa Pad/Stabilno/Rast u train/val/test skupu.")
    print(f"- Train %: Pad={train_p[0]:.2f}, Stabilno={train_p[1]:.2f}, Rast={train_p[2]:.2f}")
    print(f"- Val   %: Pad={val_p[0]:.2f}, Stabilno={val_p[1]:.2f}, Rast={val_p[2]:.2f}")
    print(f"- Test  %: Pad={test_p[0]:.2f}, Stabilno={test_p[1]:.2f}, Rast={test_p[2]:.2f}")
    print("- Zakljucak: skup je neuravnotezen (Stabilno dominira),")
    print("  zato pored accuracy obavezno gledamo recall/F1 po klasama.")


def _predict_with_scales(probs, scales, min_per_class=10):
    scaled = probs * np.array(scales, dtype=np.float32)
    y_pred = scaled.argmax(axis=1)
    y_pred = tradingbot.enforce_all_classes(y_pred, scaled, min_per_class=min_per_class)
    return y_pred


def train_and_predict_for_evaluation(X_train, y_train, X_val, y_val, X_test, y_test, n_features):
    classes = np.unique(y_train)
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(classes, cw)}

    if 0 in class_weights:
        class_weights[0] *= tradingbot.PAD_CLASS_BOOST
    if 2 in class_weights:
        class_weights[2] *= tradingbot.RAST_CLASS_BOOST

    best_weights = None
    best_scales = (1.0, 1.0, 1.0)
    best_val_macro = -1.0
    best_val_acc = -1.0
    best_val_pad_rec = -1.0
    best_val_rast_rec = -1.0
    best_run = -1

    for run_idx in range(tradingbot.MULTI_RUNS):
        seed = tradingbot.BASE_RUN_SEED + run_idx
        tradingbot.set_run_seed(seed)
        print(f"\n[Analiza Run {run_idx + 1}/{tradingbot.MULTI_RUNS}] seed={seed}")

        model = tradingbot.build_model((tradingbot.LOOKBACK, n_features), n_classes=3)
        es = EarlyStopping(
            monitor="val_loss",
            patience=tradingbot.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            mode="min",
        )
        rlr = ReduceLROnPlateau(
            monitor="val_loss",
            factor=tradingbot.REDUCE_LR_FACTOR,
            patience=tradingbot.REDUCE_LR_PATIENCE,
            min_lr=tradingbot.REDUCE_LR_MIN,
            mode="min",
        )

        model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=tradingbot.EPOCHS,
            batch_size=tradingbot.BATCH_SIZE,
            callbacks=[es, rlr],
            class_weight=class_weights,
            shuffle=False,
            verbose=0,
        )

        val_probs = model.predict(X_val, verbose=0)
        scales, val_macro, val_acc, val_pad_rec, val_rast_rec = tradingbot.tune_class_scales(y_val, val_probs)

        print(
            f"Val macro F1={val_macro:.4f}, Val acc={val_acc:.4f}, "
            f"Val recall Pad={val_pad_rec:.4f}, Val recall Rast={val_rast_rec:.4f}, skale={scales}"
        )

        if (val_pad_rec >= tradingbot.MIN_VAL_PAD_RECALL) and (val_rast_rec >= tradingbot.MIN_VAL_RAST_RECALL):
            if (
                (val_acc > best_val_acc)
                or (np.isclose(val_acc, best_val_acc) and val_macro > best_val_macro)
                or (
                    np.isclose(val_acc, best_val_acc)
                    and np.isclose(val_macro, best_val_macro)
                    and min(val_pad_rec, val_rast_rec) > min(best_val_pad_rec, best_val_rast_rec)
                )
            ):
                best_val_macro = val_macro
                best_val_acc = val_acc
                best_val_pad_rec = val_pad_rec
                best_val_rast_rec = val_rast_rec
                best_scales = scales
                best_weights = model.get_weights()
                best_run = run_idx + 1

    if best_weights is None:
        print("\n[Info] Nijedan run nije prosao minimalne recall pragove; fallback na accuracy-first izbor.")

        for run_idx in range(tradingbot.MULTI_RUNS):
            seed = tradingbot.BASE_RUN_SEED + run_idx
            tradingbot.set_run_seed(seed)

            model = tradingbot.build_model((tradingbot.LOOKBACK, n_features), n_classes=3)
            es = EarlyStopping(
                monitor="val_loss",
                patience=tradingbot.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                mode="min",
            )
            rlr = ReduceLROnPlateau(
                monitor="val_loss",
                factor=tradingbot.REDUCE_LR_FACTOR,
                patience=tradingbot.REDUCE_LR_PATIENCE,
                min_lr=tradingbot.REDUCE_LR_MIN,
                mode="min",
            )

            model.fit(
                X_train,
                y_train,
                validation_data=(X_val, y_val),
                epochs=tradingbot.EPOCHS,
                batch_size=tradingbot.BATCH_SIZE,
                callbacks=[es, rlr],
                class_weight=class_weights,
                shuffle=False,
                verbose=0,
            )

            val_probs = model.predict(X_val, verbose=0)
            scales, val_macro, val_acc, val_pad_rec, val_rast_rec = tradingbot.tune_class_scales(y_val, val_probs)

            if (
                (val_acc > best_val_acc)
                or (np.isclose(val_acc, best_val_acc) and val_macro > best_val_macro)
                or (
                    np.isclose(val_acc, best_val_acc)
                    and np.isclose(val_macro, best_val_macro)
                    and min(val_pad_rec, val_rast_rec) > min(best_val_pad_rec, best_val_rast_rec)
                )
            ):
                best_val_macro = val_macro
                best_val_acc = val_acc
                best_val_pad_rec = val_pad_rec
                best_val_rast_rec = val_rast_rec
                best_scales = scales
                best_weights = model.get_weights()
                best_run = run_idx + 1

    if best_weights is None:
        raise RuntimeError("Model nije uspeo da izabere najbolji run za evaluaciju.")

    print(f"\nIzabran analizni run: {best_run}/{tradingbot.MULTI_RUNS}")
    print(
        f"Najbolji val macro F1={best_val_macro:.4f}, val acc={best_val_acc:.4f}, "
        f"val recall Pad={best_val_pad_rec:.4f}, val recall Rast={best_val_rast_rec:.4f}, skale={best_scales}"
    )

    best_model = tradingbot.build_model((tradingbot.LOOKBACK, n_features), n_classes=3)
    best_model.set_weights(best_weights)

    test_probs = best_model.predict(X_test, verbose=0)
    y_pred = _predict_with_scales(test_probs, best_scales, min_per_class=ANALYSIS_MIN_PER_CLASS)

    return best_model, y_pred, best_scales


def plot_confusion_report(y_test, y_pred):
    out_path = os.path.join(OUTPUT_DIR, "confusion_report.png")

    class_names = ["Pad", "Stabilno", "Rast"]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(np.arange(3))
    ax.set_yticks(np.arange(3))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predikovana klasa")
    ax.set_ylabel("Stvarna klasa")
    ax.set_title("Normalizovana konfuziona matrica")

    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()

    recalls = np.diag(cm_norm)
    print("\n[Grafik 4] confusion_report.png")
    print("- Sta vidimo: redovi su stvarne klase, kolone su predikcije modela.")
    print(f"- Recall po klasama: Pad={recalls[0]:.3f}, Stabilno={recalls[1]:.3f}, Rast={recalls[2]:.3f}")
    off = cm.copy()
    np.fill_diagonal(off, 0)
    worst_idx = np.unravel_index(np.argmax(off), off.shape)
    worst_from = class_names[worst_idx[0]]
    worst_to = class_names[worst_idx[1]]
    worst_cnt = int(off[worst_idx])

    print("- Zakljucak: dijagonala predstavlja pogodjene primere.")
    print(f"  Najveca pojedinacna greska je prelazak {worst_from} -> {worst_to} (broj primera: {worst_cnt}).")


def plot_feature_importance(model, X_test, y_test, scales, features):
    out_path = os.path.join(OUTPUT_DIR, "feature_importance.png")

    rng = np.random.default_rng(123)

    base_probs = model.predict(X_test, verbose=0)
    base_pred = _predict_with_scales(base_probs, scales, min_per_class=ANALYSIS_MIN_PER_CLASS)
    base_da = float(np.mean(base_pred == y_test))

    importances = []
    for j, f_name in enumerate(features):
        X_perm = X_test.copy()
        perm_idx = rng.permutation(X_perm.shape[0])
        X_perm[:, :, j] = X_perm[perm_idx, :, j]

        perm_probs = model.predict(X_perm, verbose=0)
        perm_pred = _predict_with_scales(perm_probs, scales, min_per_class=ANALYSIS_MIN_PER_CLASS)
        perm_da = float(np.mean(perm_pred == y_test))
        da_drop = base_da - perm_da

        importances.append((f_name, da_drop))

    importances.sort(key=lambda x: x[1], reverse=True)
    top15 = importances[:15]

    names = [x[0] for x in top15][::-1]
    vals = [x[1] for x in top15][::-1]

    plt.figure(figsize=(10, 6))
    plt.barh(names, vals)
    plt.xlabel("Pad Directional Accuracy nakon permutacije")
    plt.title("Permutation Feature Importance (Top 15)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()

    print("\n[Grafik 5] feature_importance.png")
    print("- Sta vidimo: koliko DA opada kada nasumicno pomesamo jedan feature.")
    print(f"- Osnovni DA (bez permutacije): {base_da * 100:.2f}%")
    print("- Top 5 feature-a po uticaju na DA:")
    for f_name, da_drop in importances[:5]:
        print(f"  * {f_name}: pad DA = {da_drop * 100:.2f} pp")
    print("- Zakljucak: veci pad DA znaci da je feature vazniji za odluke modela.")


def run_analysis():
    ensure_output_dir()

    print("=== POCETAK EDA + EVALUACIONE ANALIZE ===")

    df = tradingbot.get_data()
    df = _flatten_columns_if_multiindex(df)
    plot_gold_price_timeline(df)

    df_feat = tradingbot.engineer_features(df)

    features = [
        "Close",
        "MA20",
        "EMA20",
        "RSI14",
        "MACD",
        "ATR14",
        "BB_UP",
        "BB_LO",
        "OBV",
        "Price_Change",
        "Volatility",
        "Volume_Change",
        "DXY",
        "Oil",
        "10Y_Treasury",
        "TIP",
        "SP500",
        "VIX",
    ]

    plot_correlation_matrix(df_feat, features)

    labels = tradingbot.get_trend_classes(df_feat["Close"])
    feature_data = df_feat[features].iloc[:-1].copy()

    n_total = len(feature_data)
    train_end = int(n_total * tradingbot.TRAIN_RATIO)
    val_end = int(n_total * (tradingbot.TRAIN_RATIO + tradingbot.VAL_RATIO))

    train_df = feature_data.iloc[:train_end]
    val_df = feature_data.iloc[train_end:val_end]
    test_df = feature_data.iloc[val_end:]

    y_train_raw = labels[:train_end]
    y_val_raw = labels[train_end:val_end]
    y_test_raw = labels[val_end:]

    plot_class_distribution(y_train_raw, y_val_raw, y_test_raw)

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_df)
    val_scaled = scaler.transform(val_df)
    test_scaled = scaler.transform(test_df)

    X_train, y_train = tradingbot.create_sequences(train_scaled, y_train_raw, tradingbot.LOOKBACK)
    X_val, y_val = tradingbot.create_sequences(val_scaled, y_val_raw, tradingbot.LOOKBACK)
    X_test, y_test = tradingbot.create_sequences(test_scaled, y_test_raw, tradingbot.LOOKBACK)

    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        raise RuntimeError("Nedovoljno podataka za analizu sa LOOKBACK parametrom.")

    model, y_pred, scales = train_and_predict_for_evaluation(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        n_features=len(features),
    )

    da = np.mean(y_pred == y_test) * 100
    print(f"\nDirectional Accuracy (analiza): {da:.2f}%")
    print("\nKlasifikacioni izvestaj (analiza):")
    print(
        tradingbot.classification_report(
            y_test,
            y_pred,
            labels=[0, 1, 2],
            target_names=["Pad", "Stabilno", "Rast"],
            zero_division=0,
        )
    )

    plot_confusion_report(y_test, y_pred)
    plot_feature_importance(model, X_test, y_test, scales, features)

    print("\n=== ANALIZA ZAVRSENA ===")
    print(f"Svi grafici su sacuvani u: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_analysis()
