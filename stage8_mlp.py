# stage8_mlp.py
# WHY: Stage 8 implements locked spec #8 / 12: a small PyTorch MLP built
# from scratch, trained on standardized F2a features (same features as
# XGBoost F2a) and compared honestly with XGBoost on postcode and forward-time
# splits, all/studio and city buckets, with paired cluster bootstrap.

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

import config
from baselines import studio_mask
from features import (
    add_log_target_and_size,
    group_split_by_column,
    load_cleaned,
    split_by_postcode,
    split_forward_time,
)
from stage4b import (
    choose_target_encoding_k,
    evaluate_model_rows,
    make_feature_sets,
)
from stage5b_checks import paired_cluster_bootstrap_diff


# ---------------------------------------------------------------------------
# Determinism + device
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Seed Python, NumPy, PyTorch and CUDA for reproducible MLP runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return CUDA if available else CPU, printing what will be used."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(
            f"[stage8] PyTorch device: {device} "
            f"({torch.cuda.get_device_name(0)})",
            flush=True,
        )
    else:
        device = torch.device("cpu")
        print("[stage8] PyTorch device: cpu (CUDA not available)", flush=True)
    return device


# ---------------------------------------------------------------------------
# Standardization (train only)
# ---------------------------------------------------------------------------

def fit_standardizer(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute feature mean and std from train only for MLP input scaling."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_standardizer(
    X: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Apply train-fitted Z-score and return float32 array."""
    return ((X - mean) / std).astype(np.float32)


# ---------------------------------------------------------------------------
# MLP architecture
# ---------------------------------------------------------------------------

class MLPRegressor(nn.Module):
    """Feed-forward MLP with BatchNorm, ReLU and Dropout per hidden layer.

    WHY: tabular regression baseline neural network. BatchNorm stabilizes
    gradients on Z-scored features; Dropout limits overfitting; single output
    predicts log(baseRent).
    """

    def __init__(
        self,
        in_features: int,
        hidden_dims: list[int],
        dropout: float,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Train MLP with inner postcode-group validation for early stopping
# ---------------------------------------------------------------------------

def train_mlp(
    X_train: np.ndarray,
    y_train_log: np.ndarray,
    X_val: np.ndarray,
    y_val_eur: np.ndarray,
    device: torch.device,
    tag: str,
) -> tuple[MLPRegressor, list[float], list[float], int]:
    """Train MLP with AdamW + MSE on log target; early stop on val MAE EUR.

    WHY: MSE on log target matches XGBoost reg:squarederror and linear
    regression objective; val MAE in euros is our actual selection metric.
    """
    set_seed(config.MLP_SEED)

    in_features = X_train.shape[1]
    model = MLPRegressor(
        in_features,
        config.MLP_HIDDEN_DIMS,
        config.MLP_DROPOUT,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.MLP_LR,
        weight_decay=config.MLP_WEIGHT_DECAY,
    )
    criterion = nn.MSELoss()

    X_tr_t = torch.from_numpy(X_train).to(device)
    y_tr_t = torch.from_numpy(y_train_log.astype(np.float32)).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)

    ds = TensorDataset(X_tr_t, y_tr_t)
    loader = DataLoader(
        ds,
        batch_size=config.MLP_BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )

    best_val_mae = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0
    train_losses: list[float] = []
    val_maes: list[float] = []

    t0 = time.time()
    for epoch in range(1, config.MLP_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for xb, yb in loader:
            # WHY: BatchNorm1d in train mode fails if a batch has size 1.
            if xb.shape[0] == 1:
                continue
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1

        mean_train_loss = epoch_loss / max(1, n_batches)
        train_losses.append(mean_train_loss)

        model.eval()
        with torch.no_grad():
            val_pred_log = model(X_val_t).cpu().numpy()
            val_pred_eur = np.exp(val_pred_log)
            val_mae = float(np.mean(np.abs(val_pred_eur - y_val_eur)))
        val_maes.append(val_mae)

        if val_mae < best_val_mae - 1e-4:
            best_val_mae = val_mae
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            patience_counter = 0
        else:
            patience_counter += 1

        print(
            f"[stage8] {tag} epoch {epoch:02d}/{config.MLP_EPOCHS} "
            f"train_mse={mean_train_loss:.5f} val_MAE={val_mae:.2f} EUR "
            f"best={best_val_mae:.2f} (epoch {best_epoch})",
            flush=True,
        )

        if patience_counter >= config.MLP_PATIENCE:
            print(f"[stage8] {tag} early stopping at epoch {epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    print(
        f"[stage8] {tag} training finished in {time.time() - t0:.1f}s "
        f"(best val MAE={best_val_mae:.2f} EUR at epoch {best_epoch})",
        flush=True,
    )
    return model, train_losses, val_maes, best_epoch


def predict_mlp_eur(
    model: MLPRegressor, X: np.ndarray, device: torch.device
) -> np.ndarray:
    """Predict log rent with MLP and return euro predictions."""
    model.eval()
    X_t = torch.from_numpy(X.astype(np.float32)).to(device)
    with torch.no_grad():
        pred_log = model(X_t).cpu().numpy()
    return np.exp(pred_log)


def plot_mlp_loss_curve(
    train_losses: list[float], val_maes: list[float], tag: str
) -> None:
    """Save train loss and val MAE curves as PNG."""
    epochs = np.arange(1, len(train_losses) + 1)
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(epochs, train_losses, label="train MSE (log target)")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("MSE (log target)")
    ax2 = ax1.twinx()
    ax2.plot(epochs, val_maes, color="orange", label="val MAE (EUR)")
    ax2.set_ylabel("Validation MAE (EUR)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    plt.title(f"PyTorch MLP training curve ({tag})")
    plt.tight_layout()
    out_png = config.REPORTS_DIR / f"stage8_mlp_curve_{tag}.png"
    plt.savefig(out_png, dpi=120)
    plt.close()
    print(f"[stage8] saved {out_png}", flush=True)


# ---------------------------------------------------------------------------
# Run MLP on one split + compare vs XGBoost F2a
# ---------------------------------------------------------------------------

def run_mlp_for_split(
    split_name: str,
    tr: pd.DataFrame,
    te: pd.DataFrame,
    city_counts: pd.Series,
    chosen_k: float,
    xgb_params: dict,
    device: torch.device,
) -> tuple[list[dict], pd.DataFrame]:
    """Train MLP on F2a, evaluate, and compare vs XGBoost F2a (paired bootstrap)."""
    tr = tr.reset_index(drop=True)
    te = te.reset_index(drop=True)

    fsets = make_feature_sets(tr, te, chosen_k, config.RANDOM_SEED)
    X_tr_df, X_te_df = fsets["F2a"]
    y_tr_log = tr["log_baseRent"].to_numpy(dtype=float)
    y_te_eur = te[config.TARGET_COL].to_numpy(dtype=float)

    X_tr_raw = X_tr_df.to_numpy(dtype=np.float32)
    X_te_raw = X_te_df.to_numpy(dtype=np.float32)

    # Split 10% of TRAIN postcodes for inner validation/early stopping.
    inner_tr, inner_val = group_split_by_column(
        tr, "geo_plz", config.MLP_VAL_FRACTION, config.RANDOM_SEED + 7
    )
    tr_idx = inner_tr.index.to_numpy()
    val_idx = inner_val.index.to_numpy()

    # Standardize using inner train only (no val/test leakage).
    mean, std = fit_standardizer(X_tr_raw[tr_idx])
    X_tr_std = apply_standardizer(X_tr_raw[tr_idx], mean, std)
    X_val_std = apply_standardizer(X_tr_raw[val_idx], mean, std)
    X_te_std = apply_standardizer(X_te_raw, mean, std)

    y_tr_inner_log = y_tr_log[tr_idx]
    y_val_eur = tr[config.TARGET_COL].to_numpy(dtype=float)[val_idx]

    model, tr_losses, val_maes, best_epoch = train_mlp(
        X_tr_std,
        y_tr_inner_log,
        X_val_std,
        y_val_eur,
        device,
        tag=split_name,
    )
    plot_mlp_loss_curve(tr_losses, val_maes, split_name)

    pred_mlp_eur = predict_mlp_eur(model, X_te_std, device)

    # XGBoost F2a comparison (same params as Stage 5b/Stage 7)
    t0 = time.time()
    xgb_model = xgb.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="mae",
        tree_method=config.XGB_TREE_METHOD,
        max_depth=xgb_params["max_depth"],
        min_child_weight=xgb_params["min_child_weight"],
        learning_rate=xgb_params["learning_rate"],
        n_estimators=xgb_params["n_estimators"],
        subsample=config.XGB_SUBSAMPLE,
        colsample_bytree=config.XGB_COLSAMPLE_BYTREE,
        reg_lambda=config.XGB_REG_LAMBDA,
        random_state=config.XGB_RANDOM_STATE,
        n_jobs=config.XGB_N_JOBS,
    )
    xgb_model.fit(X_tr_df.to_numpy(dtype=np.float32), y_tr_log, verbose=False)
    pred_xgb_eur = np.exp(xgb_model.predict(X_te_df.to_numpy(dtype=np.float32)))
    print(
        f"[stage8] {split_name} XGBoost F2a fit+predict {time.time() - t0:.1f}s",
        flush=True,
    )

    # Evaluation rows via Stage 4b helper (all/studio, city buckets, CIs)
    clusters = te["geo_plz"].fillna("__MISSING_CLUSTER__").astype(str).to_numpy()
    rows: list[dict] = []
    rows.extend(
        evaluate_model_rows(
            split_name,
            "pytorch_MLP_F2a",
            te,
            pred_mlp_eur,
            city_counts,
            clusters,
            config.RANDOM_SEED,
        )
    )
    rows.extend(
        evaluate_model_rows(
            split_name,
            "xgboost_F2a_stage8_ref",
            te,
            pred_xgb_eur,
            city_counts,
            clusters,
            config.RANDOM_SEED,
        )
    )

    # Paired cluster bootstrap: MLP - XGBoost (negative = MLP better)
    pair_rows = []
    studio = studio_mask(te).to_numpy()
    for subset_name, mask in (
        ("all", np.ones(len(te), dtype=bool)),
        ("studio", studio),
    ):
        diff, lo, hi, inc_zero = paired_cluster_bootstrap_diff(
            y_te_eur,
            pred_mlp_eur,
            pred_xgb_eur,
            clusters,
            mask,
            n_boot=config.PAIRED_BOOTSTRAP_N,
            seed=config.BOOTSTRAP_SEED,
        )
        flag = "OVERLAPS 0" if inc_zero else "EXCLUDES 0"
        print(
            f"[stage8-pair] {split_name} {subset_name}: "
            f"MLP - XGBoost = {diff:+.2f} EUR, 95% CI=({lo:+.2f}, {hi:+.2f}) -> {flag}",
            flush=True,
        )
        pair_rows.append({
            "split": split_name,
            "subset": subset_name,
            "mean_diff_mlp_minus_xgb_eur": round(diff, 2),
            "ci_low": round(lo, 2),
            "ci_high": round(hi, 2),
            "includes_zero": inc_zero,
            "verdict": flag,
        })

    return rows, pd.DataFrame(pair_rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    set_seed(config.MLP_SEED)

    df = load_cleaned()
    df = add_log_target_and_size(df)
    city_counts = df["regio2"].value_counts()

    # --- Postcode split ---
    tr_post, te_post = split_by_postcode(df)
    tr_post = tr_post.reset_index(drop=True)
    te_post = te_post.reset_index(drop=True)
    chosen_k, _ = choose_target_encoding_k(tr_post)
    print(f"[stage8] chosen k={chosen_k}", flush=True)

    xgb_params_post = {
        "max_depth": 10,
        "min_child_weight": 10,
        "learning_rate": 0.05,
        "n_estimators": 470,
    }
    post_rows, post_pair = run_mlp_for_split(
        "postcode",
        tr_post,
        te_post,
        city_counts,
        chosen_k,
        xgb_params_post,
        device,
    )

    # --- Forward-time split ---
    tr_time, te_time = split_forward_time(df)
    tr_time = tr_time.reset_index(drop=True)
    te_time = te_time.reset_index(drop=True)
    xgb_params_time = {
        "max_depth": 8,
        "min_child_weight": 10,
        "learning_rate": 0.05,
        "n_estimators": 655,
    }
    time_rows, time_pair = run_mlp_for_split(
        "time_forward",
        tr_time,
        te_time,
        city_counts,
        chosen_k,
        xgb_params_time,
        device,
    )

    report_df = pd.DataFrame(post_rows + time_rows)
    pair_df = pd.concat([post_pair, time_pair], ignore_index=True)

    report_csv = config.REPORTS_DIR / "stage8_mlp_report.csv"
    report_df.to_csv(report_csv, index=False)
    pair_csv = config.REPORTS_DIR / "stage8_mlp_vs_xgb_paired_bootstrap.csv"
    pair_df.to_csv(pair_csv, index=False)
    print(f"[save] {report_csv}")
    print(f"[save] {pair_csv}")

    print("\n=== STAGE 8 PYTORCH MLP VS XGBOOST (OVERALL ALL & STUDIO) ===")
    headline = report_df[
        (report_df["city_bucket"] == "all")
        & (report_df["subset"].isin(["all", "studio"]))
    ]
    print(headline.to_string(index=False))

    print("\n=== STAGE 8 PAIRED CLUSTER BOOTSTRAP (MLP - XGBoost) ===")
    print(pair_df.to_string(index=False))

    summary_lines = [
        f"chosen_k={chosen_k}",
        f"device={device}",
        "\nHeadline results (overall):",
        headline.to_string(index=False),
        "\nPaired cluster bootstrap (MLP - XGBoost):",
        pair_df.to_string(index=False),
    ]
    summary_path = config.REPORTS_DIR / "stage8_mlp_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"[save] {summary_path}")

    assert len(report_df) > 0
    assert np.isfinite(report_df["mae_eur"].dropna()).all()
    assert np.isfinite(pair_df["mean_diff_mlp_minus_xgb_eur"]).all()
    print("[test] all Stage 8 PyTorch MLP assertions passed")


if __name__ == "__main__":
    main()