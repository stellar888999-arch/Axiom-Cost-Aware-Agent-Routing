"""Core functions from the course Axiom implementation, independent of the runtime."""
from collections import defaultdict
from hashlib import sha256
import numpy as np

CONFIGS = ("C0","C1","C2","C3")
LAMBDAS = (0.,0.1,0.25,0.5,1.,1.4,2.)
ALPHAS = np.logspace(-1,3.5,30)
HLE_FEATURE_NAMES = ("log_plan_chars","log_plan_out_tokens","log_plan_reasoning_tokens","neg_is_multiple_choice","log_plan_steps")
APPWORLD_FEATURE_NAMES = ("log_instruction_chars","log_plan_chars","log_plan_out_tokens","log_dag_nodes","log_dag_edges","log_dag_depth","log_accept_criteria","mentioned_apps_count")

def make_grouped_folds(examples, fold_count, seed):
    by_track = defaultdict(set)
    for example in examples:
        by_track[example["track"]].add(example["group"])
    assigned = {}
    for track, groups in by_track.items():
        ordered = sorted(groups, key=lambda g: sha256(f"{seed}:{g}".encode()).hexdigest())
        assigned.update({(track, g): i % fold_count for i, g in enumerate(ordered)})
    return np.array([assigned[e["track"], e["group"]] for e in examples])


def ridge_loocv_fit(Z_tr, y_tr, alphas=ALPHAS):
    """Closed-form Ridge regression with exact LOOCV (including alpha=inf fallback)."""
    y_mean = float(y_tr.mean())
    yc = y_tr - y_mean
    n = len(y_tr)
    best_a = float("inf")
    best_mse = float(np.mean((yc / (1.0 - 1.0 / n)) ** 2))
    U, s, Vt = np.linalg.svd(Z_tr, full_matrices=False)
    uty = U.T @ yc
    for a in alphas:
        filt = (s ** 2) / (s ** 2 + a)
        yhat = U @ (filt * uty)
        h_diag = (U ** 2) @ filt + 1.0 / n
        loo_err = (yc - yhat) / np.maximum(1.0 - h_diag, 1e-6)
        mse = float(np.mean(loo_err ** 2))
        if mse < best_mse:
            best_mse = mse
            best_a = float(a)
    if np.isinf(best_a):
        w = np.zeros(Z_tr.shape[1], dtype=np.float64)
    else:
        w = Vt.T @ ((s / (s ** 2 + best_a)) * uty)
    return {"intercept": y_mean, "coef": w, "alpha": best_a}


def fit_track_model(X_tr, qual_tr, exec_tr):
    """Fit unsupervised complexity PC1 + shared-scale Log-Normal cost + empirical quality."""
    mu = X_tr.mean(axis=0)
    sd = np.maximum(X_tr.std(axis=0), 1e-6)
    Z_tr = (X_tr - mu) / sd
    _, _, Vt = np.linalg.svd(Z_tr, full_matrices=False)
    v1 = Vt[0].copy()
    # Fix sign deterministically: positively aligned with log_plan_out_tokens (index 1 for HLE, 2 for AW)
    anchor_idx = 1 if X_tr.shape[1] == len(HLE_FEATURE_NAMES) else 2
    if v1[anchor_idx] < 0:
        v1 = -v1
    P_tr = (Z_tr @ v1)[:, None]

    log_ec_tr = np.log(exec_tr)
    cfg_log_mu = log_ec_tr.mean(axis=0)
    task_log_tr = (log_ec_tr - cfg_log_mu[None, :]).mean(axis=1)
    ridge = ridge_loocv_fit(P_tr, task_log_tr)
    t_tr_hat = ridge["intercept"] + P_tr @ ridge["coef"]
    # Log-Normal residual variance per configuration
    sigma2 = np.array([
        float(np.var(log_ec_tr[:, j] - (cfg_log_mu[j] + t_tr_hat), ddof=1))
        for j in range(len(CONFIGS))
    ], dtype=np.float64)
    return {
        "feat_mean": mu,
        "feat_std": sd,
        "pc1": v1,
        "q_mean": qual_tr.mean(axis=0),
        "cfg_log_mu": cfg_log_mu,
        "ridge_intercept": ridge["intercept"],
        "ridge_coef": ridge["coef"],
        "ridge_alpha": ridge["alpha"],
        "sigma2": sigma2,
    }


def predict_track_model(model, X, planner_costs):
    Z = (X - model["feat_mean"]) / model["feat_std"]
    P = (Z @ model["pc1"])[:, None]
    t_hat = model["ridge_intercept"] + P @ model["ridge_coef"]
    q_hat = np.broadcast_to(model["q_mean"], (len(X), len(CONFIGS))).copy()
    c_hat = np.zeros((len(X), len(CONFIGS)), dtype=np.float64)
    for j in range(len(CONFIGS)):
        c_hat[:, j] = planner_costs + np.exp(model["cfg_log_mu"][j] + t_hat + 0.5 * model["sigma2"][j])
    return q_hat, c_hat


def evaluate_seed(examples, seed, fold_count=5, preferences=np.array(LAMBDAS)):
    n = len(examples)
    assignment = make_grouped_folds(examples, fold_count, seed)
    cost_all = np.array([e["cost"] for e in examples])
    exec_all = np.array([e["exec_cost"] for e in examples])
    plan_all = np.array([e["planner_cost"] for e in examples])
    qual_all = np.array([e["quality"] for e in examples])
    tracks_all = np.array([e["track"] for e in examples])

    oof_q = np.zeros((n, len(CONFIGS)), dtype=np.float64)
    oof_c_ln = np.zeros((n, len(CONFIGS)), dtype=np.float64)
    oof_c_const = np.zeros((n, len(CONFIGS)), dtype=np.float64)
    gr_picks = np.zeros((n, len(preferences)), dtype=int)
    ln_picks = np.zeros((n, len(preferences)), dtype=int)
    fold_scales = np.zeros(n, dtype=np.float64)

    for fold in range(fold_count):
        train = assignment != fold
        test = ~train
        scale = float(np.median(cost_all[train]))
        fold_scales[test] = scale
        utility = qual_all[:, None, :] - preferences[None, :, None] * cost_all[:, None, :] / scale
        for track in ("hle", "appworld"):
            tr_train = np.flatnonzero(train & (tracks_all == track))
            tr_test = np.flatnonzero(test & (tracks_all == track))
            X_tr = np.array([examples[i]["fvec"] for i in tr_train])
            X_te = np.array([examples[i]["fvec"] for i in tr_test])
            model = fit_track_model(X_tr, qual_all[tr_train], exec_all[tr_train])
            q_hat, c_hat = predict_track_model(model, X_te, plan_all[tr_test])
            oof_q[tr_test] = q_hat
            oof_c_ln[tr_test] = c_hat
            oof_c_const[tr_test] = cost_all[tr_train].mean(axis=0)[None, :]
            gr_picks[tr_test] = utility[tr_train].mean(axis=0).argmax(axis=-1)[None, :]
            u_hat = q_hat[:, None, :] - preferences[None, :, None] * (c_hat / scale)[:, None, :]
            ln_picks[tr_test] = u_hat.argmax(axis=-1)

    util_all = qual_all[:, None, :] - preferences[None, :, None] * (cost_all / fold_scales[:, None])[:, None, :]
    return {
        "assignment": assignment,
        "fold_scales": fold_scales,
        "util_all": util_all,
        "oof_q": oof_q,
        "oof_c_ln": oof_c_ln,
        "oof_c_const": oof_c_const,
        "gr_picks": gr_picks,
        "ln_picks": ln_picks,
    }

def fit_and_predict_variants(X_tr, qual_tr, exec_tr, X_te, plan_te):
    """Fit full struct-lognormal and its three principled component ablations strictly on train fold."""
    mu = X_tr.mean(axis=0)
    sd = np.maximum(X_tr.std(axis=0), 1e-6)
    Z_tr, Z_te = (X_tr - mu) / sd, (X_te - mu) / sd
    _, _, Vt = np.linalg.svd(Z_tr, full_matrices=False)
    anchor_idx = 1 if X_tr.shape[1] == len(HLE_FEATURE_NAMES) else 2
    v1 = Vt[0].copy()
    if v1[anchor_idx] < 0:
        v1 = -v1
    P_tr, P_te = (Z_tr @ v1)[:, None], (Z_te @ v1)[:, None]

    q_bar = qual_tr.mean(axis=0)
    q_hat = np.broadcast_to(q_bar, (len(X_te), len(CONFIGS))).copy()

    log_ec_tr = np.log(exec_tr)
    cfg_log_mu = log_ec_tr.mean(axis=0)
    task_log_tr = (log_ec_tr - cfg_log_mu[None, :]).mean(axis=1)
    ridge_shared = ridge_loocv_fit(P_tr, task_log_tr)
    t_tr_hat = ridge_shared["intercept"] + P_tr @ ridge_shared["coef"]
    t_te_hat = ridge_shared["intercept"] + P_te @ ridge_shared["coef"]

    c_full = np.zeros((len(X_te), len(CONFIGS)))
    c_no_sigma2 = np.zeros((len(X_te), len(CONFIGS)))
    c_no_pc1 = np.zeros((len(X_te), len(CONFIGS)))
    c_no_pool = np.zeros((len(X_te), len(CONFIGS)))

    for j in range(len(CONFIGS)):
        # 1. Full: PC1 + Pooled Log-Normal (+0.5*sigma^2)
        pred_tr = cfg_log_mu[j] + t_tr_hat
        pred_te = cfg_log_mu[j] + t_te_hat
        var_j = float(np.var(log_ec_tr[:, j] - pred_tr, ddof=1))
        c_full[:, j] = plan_te + np.exp(pred_te + 0.5 * var_j)

        # 2. Ablation -no-sigma2: Duan smearing instead of Log-Normal variance premium
        smear = float(np.mean(np.exp(log_ec_tr[:, j] - pred_tr)))
        c_no_sigma2[:, j] = plan_te + np.exp(pred_te) * smear

        # 3. Ablation -no-pc1: Track-level Log-Normal constant (ignores per-task PC1)
        var_const = float(np.var(log_ec_tr[:, j] - cfg_log_mu[j], ddof=1))
        c_no_pc1[:, j] = plan_te + np.exp(cfg_log_mu[j] + 0.5 * var_const)

        # 4. Ablation -no-pooling: Independent per-config log-cost Ridge regression
        r_ind = ridge_loocv_fit(P_tr, log_ec_tr[:, j])
        ind_tr = r_ind["intercept"] + P_tr @ r_ind["coef"]
        ind_te = r_ind["intercept"] + P_te @ r_ind["coef"]
        var_ind = float(np.var(log_ec_tr[:, j] - ind_tr, ddof=1))
        c_no_pool[:, j] = plan_te + np.exp(ind_te + 0.5 * var_ind)

    return q_hat, {
        "struct-lognormal": c_full,
        "ablation-no-sigma2": c_no_sigma2,
        "ablation-no-pc1": c_no_pc1,
        "ablation-no-pooling": c_no_pool,
    }


def solve_mckp_exact(q_mat, c_mat, budget, step_usd=0.001):
    """Exact DP on a grid of rounded costs, maximizing sum q_ij x_ij s.t. sum c_ij x_ij <= budget."""
    n, k = q_mat.shape
    c_int = np.rint(c_mat / step_usd).astype(int)
    c_min = c_int.min(axis=1)
    rem_budget = int(np.floor(budget / step_usd + 1e-9)) - int(c_min.sum())
    if rem_budget < 0:
        raise ValueError("No feasible choice at the rounded budget")
    dp = np.full(rem_budget + 1, -1e18, dtype=np.float64)
    dp[0] = 0.0
    choice = np.zeros((n, rem_budget + 1), dtype=np.int8)
    for i in range(n):
        new_dp = np.full(rem_budget + 1, -1e18, dtype=np.float64)
        for j in range(k):
            dc = int(c_int[i, j] - c_min[i])
            if dc > rem_budget:
                continue
            cand = dp[:rem_budget + 1 - dc] + q_mat[i, j]
            mask = cand > new_dp[dc:]
            new_dp[dc:][mask] = cand[mask]
            choice[i, dc:][mask] = j
        dp = new_dp
    best_val = dp.max()
    b = int(np.flatnonzero(dp >= best_val - 1e-12)[0])
    picks = np.zeros(n, dtype=int)
    for i in range(n - 1, -1, -1):
        j = int(choice[i, b])
        picks[i] = j
        b -= int(c_int[i, j] - c_min[i])
    return picks
