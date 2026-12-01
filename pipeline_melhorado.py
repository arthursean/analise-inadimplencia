"""
pipeline_melhorado.py
=====================
Pipeline ponta a ponta (sem vazamento de dados) corrigindo os bugs identificados
nos notebooks originais (eda.ipynb, feat_eng.ipynb, modelos.ipynb) e adicionando
melhorias de engenharia de atributos, regularização dedicada, transferência OOF
para o modelo comportamental, testes estatísticos (DeLong + Bootstrap 95%) e
figuras SHAP em alta resolução para o relatório.

Uso (no seu ambiente virtual .venv com lightgbm, xgboost, catboost e shap):
    python pipeline_melhorado.py

Saídas:
    - figuras_relatorio/fig_shap_aplicacao.png
    - figuras_relatorio/fig_shap_unico.png
    - figuras_relatorio/fig_shap_comportamental.png
    - resultados_pipeline_melhorado.txt (métricas, Melhores_Params, DeLong e IC 95%)
"""

import os
import re
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import ks_2samp
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import shap

OUT_DIR = "figuras_relatorio"
os.makedirs(OUT_DIR, exist_ok=True)

RMF_MUNICIPIOS = {
    "CAUCAIA", "MARACANAU", "AQUIRAZ", "EUSEBIO", "HORIZONTE", "CASCAVEL",
    "ITAITINGA", "PACAJUS", "SAO GONCALO DO AMARANTE", "MARANGUAPE",
    "PINDORETAMA", "PACATUBA", "CHOROZINHO", "GUAIUBA", "PARACURU",
    "SAO LUIS DO CURU", "PARAIPABA", "TRAIRI",
}

ORDEM_IFOOD_PRECO = ["Nao Cadastrado", "$", "$$", "$$$", "$$$$", "$$$$$"]

ATRASO_ORD_MAP = {
    "(-100, 0]": 0,
    "(0, 2]": 1,
    "(2, 4]": 2,
    "(4, 6]": 3,
    "(6, 10]": 4,
    "(10, 15]": 5,
    "(15, 30]": 6,
    "(30, 60]": 7,
    "(60, 10000000]": 8,
}


# =============================================================================
# 1. MÉTRICAS E TESTES ESTATÍSTICOS (KS, BOOTSTRAP IC 95% E TESTE DE DELONG)
# =============================================================================
def calcular_ks(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    return float(ks_2samp(y_prob[y_true == 0], y_prob[y_true == 1]).statistic)


def bootstrap_ci_metric(y_true, y_prob, metric_fn, n_boot=2000, alpha=0.05, seed=42):
    """Intervalo de confiança estratificado por bootstrap para ROC-AUC ou KS."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    scores = []
    for _ in range(n_boot):
        s_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        s_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([s_pos, s_neg])
        scores.append(metric_fn(y_true[idx], y_prob[idx]))

    low = float(np.percentile(scores, 100 * (alpha / 2)))
    high = float(np.percentile(scores, 100 * (1 - alpha / 2)))
    return float(metric_fn(y_true, y_prob)), low, high


def _compute_midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=float)
    out[j] = t
    return out


def _fast_delong(predictions_sorted_transposed, label_1_count):
    """Implementação rápida do teste de DeLong (Sun & Xu, 2014)."""
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    pos = predictions_sorted_transposed[:, :m]
    neg = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(y_true, y_prob_1, y_prob_2):
    """Teste pareado bilateral de DeLong para comparar duas ROC-AUCs no mesmo conjunto."""
    y_true = np.asarray(y_true).astype(int)
    order = np.argsort(-y_true)
    label_1_count = int(y_true.sum())
    preds = np.vstack([np.asarray(y_prob_1), np.asarray(y_prob_2)])[:, order]
    aucs, cov = _fast_delong(preds, label_1_count)
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    if var <= 0:
        return float(diff), 0.0, 1.0
    z = diff / np.sqrt(var)
    p_value = 2.0 * stats.norm.sf(abs(z))
    return float(diff), float(z), float(p_value)


# =============================================================================
# 2. ENGENHARIA DE ATRIBUTOS (ZERO VAZAMENTO — MAPAS AJUSTADOS SÓ NO TREINO)
# =============================================================================
def parse_mid_series(series, cap_upper=None):
    lim = series.astype(str).str.extract(r"\(([-\d.]+),\s*([-\d.]+)\]").astype(float)
    if cap_upper is not None:
        lim[1] = lim[1].clip(upper=cap_upper)
    return (lim[0] + lim[1]) / 2.0


def build_application_features(df_raw, tr_idx):
    """Constrói matriz de features da base de aplicação sem vazamento."""
    df = pd.DataFrame(index=df_raw.index)

    # 1) Variáveis contínuas em faixa com limite plausível nas caudas abertas + log1p
    cap_mid = parse_mid_series(df_raw["capital_social"], cap_upper=20_000_000)
    idade_mid = parse_mid_series(df_raw["idade_cnpj"], cap_upper=12_000)
    df["capital_social_log"] = np.log1p(cap_mid)
    df["idade_cnpj_log"] = np.log1p(idade_mid)

    # 2) Serasa (log1p nas contagens assimétricas + flags + razões pela idade do CNPJ)
    neg = df_raw["serasa_contagem_negativacoes"].fillna(0)
    prot = df_raw["serasa_contagem_protestos"].fillna(0)
    socio = df_raw["serasa_socio_tem_negativacao"].fillna(0)
    tot_rest = neg + prot

    df["serasa_negativacoes_log"] = np.log1p(neg)
    df["serasa_protestos_log"] = np.log1p(prot)
    df["total_restricoes_log"] = np.log1p(tot_rest)
    df["tem_restricao"] = (tot_rest > 0).astype(int)
    df["serasa_socio_tem_negativacao"] = socio
    df["ambos_negativados"] = ((tot_rest > 0) & (socio == 1)).astype(int)

    idade_anos = np.maximum(idade_mid / 365.25, 0.25)
    df["neg_por_ano_cnpj"] = np.log1p(neg / idade_anos)
    df["rest_por_ano_cnpj"] = np.log1p(tot_rest / idade_anos)
    df["log_cap_por_idade"] = df["capital_social_log"] - df["idade_cnpj_log"]

    # Interações de domínio (ajudam especialmente modelos lineares)
    df["is_ei"] = df_raw["natureza_juridica"].str.startswith("213-5").astype(int)
    df["ei_x_socio_neg"] = df["is_ei"] * socio
    df["socio_x_idade"] = socio * df["idade_cnpj_log"]
    df["ei_x_idade"] = df["is_ei"] * df["idade_cnpj_log"]

    # 3) Serasa Credores (agrupamento semântico de domínio + top tokens no treino)
    cred_s = df_raw["serasa_credores"]
    df["restricao_sem_credor"] = (cred_s.isna() & (tot_rest > 0)).astype(int)
    df["tem_credor_conhecido"] = cred_s.notnull().astype(int)

    fornecedor_set = {"Alimentos e Bebidas", "Distribuição", "Comércio", "Atacadista"}
    financeiro_set = {"Bancos e Financeiro", "Financeiro", "Seguros e Financeiro"}
    tech_tel_set = {"Tecnologia e Pagamentos", "Tecnologia", "Telecomunicações"}

    q_tot, q_unq, q_forn, q_fin, q_tech = [], [], [], [], []
    for val in cred_s:
        if pd.isna(val):
            q_tot.append(0)
            q_unq.append(0)
            q_forn.append(0)
            q_fin.append(0)
            q_tech.append(0)
        else:
            toks = [t.strip() for t in str(val).split(",")]
            q_tot.append(len(toks))
            q_unq.append(len(set(toks)))
            q_forn.append(sum(t in fornecedor_set for t in toks))
            q_fin.append(sum(t in financeiro_set for t in toks))
            q_tech.append(sum(t in tech_tel_set for t in toks))

    df["qnt_credores"] = q_tot
    df["qnt_credores_unicos"] = q_unq
    df["qnt_cred_fornecedor"] = q_forn
    df["qnt_cred_financeiro"] = q_fin
    df["qnt_cred_tech_tel"] = q_tech
    df["tem_cred_fornecedor"] = (np.array(q_forn) > 0).astype(int)
    df["prop_cred_fornecedor"] = np.array(q_forn) / np.maximum(np.array(q_tot), 1)

    tok_tr = cred_s.iloc[tr_idx].dropna().str.split(",").explode().str.strip().value_counts()
    for tok in tok_tr[tok_tr >= 20].index.tolist():
        col_name = "cred_" + re.sub(r"[^A-Za-z0-9]+", "_", tok)
        df[col_name] = cred_s.fillna("").apply(
            lambda s: sum(t.strip() == tok for t in s.split(",")) if s else 0
        )

    # 4) Presença digital (iFood + Google Maps — mediana imputada APENAS no treino)
    df["flag_possui_ifood"] = df_raw["ifood_faixa_preco"].notnull().astype(int)
    df["ifood_faixa_preco"] = (
        df_raw["ifood_faixa_preco"]
        .fillna("Nao Cadastrado")
        .map({k: i for i, k in enumerate(ORDEM_IFOOD_PRECO)})
        .fillna(0)
    )
    df["ifood_aval_log"] = np.log1p(parse_mid_series(df_raw["ifood_contagem_avaliacoes"]).fillna(0))
    df["ifood_sem_aval"] = (
        df_raw["ifood_faixa_preco"].notnull() & df_raw["ifood_contagem_avaliacoes"].isnull()
    ).astype(int)

    df["flag_possui_gmaps"] = (
        df_raw["google_maps_contagem_avaliacoes"].notnull()
        | df_raw["google_maps_avaliacao"].notnull()
    ).astype(int)
    df["gmaps_aval_log"] = np.log1p(parse_mid_series(df_raw["google_maps_contagem_avaliacoes"]).fillna(0))
    gmaps_nota = parse_mid_series(df_raw["google_maps_avaliacao"])
    med_gmaps_tr = gmaps_nota.iloc[tr_idx].median()
    df["gmaps_tem_nota"] = gmaps_nota.notnull().astype(int)
    df["google_maps_avaliacao"] = gmaps_nota.fillna(med_gmaps_tr)
    df["presenca_digital"] = df["flag_possui_ifood"] + df["flag_possui_gmaps"]

    # 5) Geografia (frequência só no treino + Capital / RMF / Interior do Ceará)
    freq_mun = df_raw["municipio"].iloc[tr_idx].value_counts(normalize=True)
    df["pct_cidade"] = df_raw["municipio"].map(freq_mun).fillna(0)
    reg = np.where(
        df_raw["municipio"] == "FORTALEZA",
        "Capital",
        np.where(df_raw["municipio"].isin(RMF_MUNICIPIOS), "RMF", "Interior"),
    )
    df["regiao_capital"] = (reg == "Capital").astype(int)
    df["regiao_rmf"] = (reg == "RMF").astype(int)
    df["regiao_interior"] = (reg == "Interior").astype(int)

    # 6) Categóricas com agrupamento de categorias raras ajustado APENAS no treino
    cat_df = pd.DataFrame(index=df_raw.index)
    cat_df["segmento"] = df_raw["segmento_cliente"].astype(str)
    cat_df["natureza"] = df_raw["natureza_juridica"].astype(str)
    cat_df["fonte"] = df_raw["fonte_cliente"].astype(str)
    cat_df["cnae_div"] = df_raw["cnae_codigo"].str[:2]
    cat_df["cnae_grp"] = df_raw["cnae_codigo"].str[:5]
    cat_df["nat_fonte"] = df["is_ei"].astype(str) + "_" + df_raw["fonte_cliente"].astype(str)

    for col in cat_df.columns:
        vc = cat_df[col].iloc[tr_idx].value_counts()
        keep = set(vc[vc >= 20].index)
        cat_df[col] = cat_df[col].where(cat_df[col].isin(keep), "Outros")

    ohe = pd.get_dummies(cat_df, dtype=int)
    df = pd.concat([df, ohe], axis=1)
    df.columns = [re.sub(r"[^A-Za-z0-9_]+", "_", str(c)) for c in df.columns]

    # Remove colunas constantes no treino
    non_const = [c for c in df.columns if df[c].iloc[tr_idx].nunique() > 1]
    return df[non_const]


def build_behavioral_features(df_app, df_comp):
    """
    Constrói variáveis comportamentais agregadas por cliente preservando a contagem
    real de pedidos (sem descartar a linha inteira quando apenas 1 campo é nulo)
    e explorando recência, tendência e cadência via data_entrega.
    """
    dc = df_comp.copy()
    dc["data_entrega"] = pd.to_datetime(dc["data_entrega"], errors="coerce")
    dc["atraso_ord"] = dc["atraso"].map(ATRASO_ORD_MAP)
    dc["atraso_clean"] = dc["atraso"].replace({"(-100, 0]": "[0, 0]", "(60, 10000000]": "(60, 360]"})
    dc["valor_clean"] = dc["valor"].replace({"(2000, 10000000]": "(2000, 5000]"})

    def _mid(s):
        if pd.isna(s):
            return np.nan
        a, b = str(s).strip("()[] ").split(",")
        return (float(a) + float(b)) / 2.0

    dc["atraso_num"] = dc["atraso_clean"].apply(_mid)
    dc["atraso_log"] = np.log1p(dc["atraso_num"])
    dc["valor_num"] = dc["valor_clean"].apply(_mid)
    dc = dc.sort_values(["id_cliente", "data_entrega", "id_pedido"])

    rows = []
    for cid, grp in dc.groupby("id_cliente"):
        atr_log = grp["atraso_log"].dropna().values
        atr_ord = grp["atraso_ord"].dropna().values
        val_num = grp["valor_num"].dropna().values
        dts = grp["data_entrega"].dropna().values

        if len(atr_log) == 0 or len(val_num) == 0:
            continue

        n_ord = len(grp)
        w_log = np.arange(1, len(atr_log) + 1, dtype=float)
        w_ord = np.arange(1, len(atr_ord) + 1, dtype=float)
        span_days = float((grp["data_entrega"].max() - grp["data_entrega"].min()).days) if len(dts) > 1 else 0.0
        gaps = np.diff(dts).astype("timedelta64[D]").astype(float) if len(dts) > 1 else np.array([0.0])

        rows.append({
            "id_cliente": cid,
            "qtd_pedidos": n_ord,
            "menos_de_3_pedidos": int(n_ord < 3),
            "qtd_dias_distintos": int(grp["data_entrega"].nunique()),
            "log_span_dias": np.log1p(max(span_days, 0.0)),
            "log_gap_medio": np.log1p(max(float(np.mean(gaps)), 0.0)),
            "log_ultimo_gap": np.log1p(max(float(gaps[-1]), 0.0)),
            # Atraso (nível, recência e ponderação temporal)
            "media_atraso_log": float(np.mean(atr_log)),
            "mediana_atraso_log": float(np.median(atr_log)),
            "max_atraso_log": float(np.max(atr_log)),
            "min_atraso_log": float(np.min(atr_log)),
            "std_atraso_log": float(np.std(atr_log)) if len(atr_log) > 1 else 0.0,
            "ultimo_atraso_log": float(atr_log[-1]),
            "atraso_ponderado_log": float(np.average(atr_log, weights=w_log)),
            "atraso_ponderado_ord": float(np.average(atr_ord, weights=w_ord)),
            "ultimo_atraso_ord": float(atr_ord[-1]),
            # Tendência e severidade
            "tendencia_atraso_ord": float(atr_ord[-1] - atr_ord[0]),
            "diff_ultimo_media_log": float(atr_log[-1] - np.mean(atr_log)),
            "pct_atraso_gt0": float(np.mean(atr_ord > 0)),
            "pct_atraso_gt2": float(np.mean(atr_ord >= 2)),
            "pct_atraso_gt4": float(np.mean(atr_ord >= 3)),
            "qtd_em_dia": int(np.sum(atr_ord == 0)),
            "ultimo_em_dia": int(atr_ord[-1] == 0),
            # Valor dos pedidos
            "log_valor_total": float(np.log1p(np.sum(val_num))),
            "log_valor_medio": float(np.log1p(np.mean(val_num))),
            "log_valor_min": float(np.log1p(np.min(val_num))),
            "log_valor_max": float(np.log1p(np.max(val_num))),
            "log_valor_ultimo": float(np.log1p(val_num[-1])),
            "ratio_ultimo_valor_medio": float(val_num[-1] / (np.mean(val_num) + 1.0)),
        })

    comp_agg = pd.DataFrame(rows)
    merged = df_app[["id_cliente"]].merge(comp_agg, on="id_cliente", how="left")
    merged["flag_sem_historico"] = merged["qtd_pedidos"].isna().astype(int)
    cols_hist = [c for c in merged.columns if c not in ("id_cliente", "flag_sem_historico")]
    merged[cols_hist] = merged[cols_hist].fillna(0)
    return merged.drop(columns=["id_cliente"])


# =============================================================================
# 3. BENCHMARK DE MODELOS (COM GRADES DEDICADAS E SEM CONFLITO DE THREADS)
# =============================================================================
def get_model_grids(y_tr, small_sample=False):
    peso = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

    pipe_lr = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(solver="saga", max_iter=2000, random_state=42)),
    ])

    if not small_sample:
        return {
            "Regressão Logística": (
                pipe_lr,
                {
                    "lr__C": [0.005, 0.01, 0.03, 0.05, 0.1],
                    "lr__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
                    "lr__class_weight": [None, "balanced"],
                },
            ),
            "Random Forest": (
                RandomForestClassifier(random_state=42, n_jobs=1),
                {
                    "n_estimators": [300, 500],
                    "max_depth": [6, 8, 10],
                    "min_samples_leaf": [10, 20],
                    "max_features": ["sqrt", 0.4],
                    "class_weight": [None, "balanced"],
                },
            ),
            "LightGBM": (
                LGBMClassifier(random_state=42, verbose=-1, n_jobs=1),
                {
                    "n_estimators": [150, 250],
                    "learning_rate": [0.03, 0.05],
                    "max_depth": [3, 5],
                    "num_leaves": [7, 15],
                    "min_child_samples": [25, 40],
                    "reg_lambda": [1.0, 5.0],
                    "class_weight": [None, "balanced"],
                },
            ),
            "XGBoost": (
                XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=4),
                {
                    "n_estimators": [150, 250],
                    "learning_rate": [0.03, 0.05],
                    "max_depth": [3, 4],
                    "min_child_weight": [5, 10],
                    "subsample": [0.8],
                    "colsample_bytree": [0.7, 0.8],
                    "reg_lambda": [1.0, 5.0],
                    "scale_pos_weight": [1.0, peso],
                },
            ),
            "CatBoost": (
                CatBoostClassifier(random_seed=42, verbose=0, allow_writing_files=False, thread_count=4),
                {
                    "iterations": [250, 400],
                    "learning_rate": [0.03, 0.05],
                    "depth": [4, 6],
                    "l2_leaf_reg": [3, 10],
                    "scale_pos_weight": [1.0, peso],
                },
            ),
        }

    # Grade fortemente regularizada para o Modelo Comportamental (n=465)
    return {
        "Regressão Logística": (
            pipe_lr,
            {
                "lr__C": [0.005, 0.01, 0.02, 0.05, 0.1],
                "lr__l1_ratio": [0.0, 0.25, 0.5, 1.0],
                "lr__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42, n_jobs=1),
            {
                "n_estimators": [300, 500],
                "max_depth": [3, 4, 5],
                "min_samples_leaf": [10, 15, 25],
                "max_features": ["sqrt", 0.5],
                "class_weight": [None, "balanced"],
            },
        ),
        "LightGBM": (
            LGBMClassifier(random_state=42, verbose=-1, n_jobs=1),
            {
                "n_estimators": [80, 150],
                "learning_rate": [0.02, 0.03],
                "max_depth": [2, 3],
                "num_leaves": [4, 7],
                "min_child_samples": [20, 35],
                "reg_lambda": [5.0, 15.0],
                "class_weight": [None, "balanced"],
            },
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=4),
            {
                "n_estimators": [80, 150],
                "learning_rate": [0.02, 0.03],
                "max_depth": [2, 3],
                "min_child_weight": [10, 20],
                "subsample": [0.8],
                "colsample_bytree": [0.6, 0.8],
                "reg_lambda": [5.0, 15.0],
                "scale_pos_weight": [1.0, peso],
            },
        ),
        "CatBoost": (
            CatBoostClassifier(random_seed=42, verbose=0, allow_writing_files=False, thread_count=4),
            {
                "iterations": [150, 300],
                "learning_rate": [0.02, 0.03],
                "depth": [3, 4],
                "l2_leaf_reg": [10, 25],
                "scale_pos_weight": [1.0, peso],
            },
        ),
    }


def run_benchmark(X_tr, y_tr, X_va, y_va, cv, small_sample=False):
    grids = get_model_grids(y_tr, small_sample=small_sample)
    rows = []
    best_models = {}

    for nome, (modelo, grid) in grids.items():
        # n_jobs=1 no GridSearchCV para XGBoost/CatBoost evita access violation no Windows
        gs_jobs = 1 if nome in ("XGBoost", "CatBoost") else -1
        search = GridSearchCV(
            estimator=modelo,
            param_grid=grid,
            scoring="roc_auc",
            cv=cv,
            return_train_score=True,
            n_jobs=gs_jobs,
            error_score="raise",
        )
        search.fit(X_tr, y_tr)
        best = search.best_estimator_
        best_models[nome] = best

        idx = search.best_index_
        tr_cv = float(search.cv_results_["mean_train_score"][idx])
        va_cv = float(search.cv_results_["mean_test_score"][idx])
        va_std = float(search.cv_results_["std_test_score"][idx])
        p_va = best.predict_proba(X_va)[:, 1]

        rows.append({
            "Modelo": nome,
            "Treino_CV": round(tr_cv, 4),
            "Val_CV": round(va_cv, 4),
            "Std_CV": round(va_std, 4),
            "Gap": round(tr_cv - va_cv, 4),
            "Holdout_AUC": round(float(roc_auc_score(y_va, p_va)), 4),
            "Holdout_KS": round(calcular_ks(y_va, p_va), 4),
            "Holdout_PR": round(float(average_precision_score(y_va, p_va)), 4),
            "Melhores_Params": search.best_params_,
        })

    df_res = pd.DataFrame(rows).sort_values("Val_CV", ascending=False).set_index("Modelo")
    return df_res, best_models


def compute_nested_app_logodds(app_estimator, X_tr_app, y_tr, rec_tr_mask, X_va_rec_app, X_te_rec_app, cv):
    """
    Gera o score de aplicação (em log-odds) para os clientes recorrentes usando
    validação cruzada fora-da-amostra no treino (sem vazamento) e modelo ajustado
    em todo o treino para validação e teste.
    """
    X_nonrec = X_tr_app[~rec_tr_mask]
    y_nonrec = y_tr[~rec_tr_mask]
    X_rec = X_tr_app[rec_tr_mask].reset_index(drop=True)
    y_rec = y_tr[rec_tr_mask].reset_index(drop=True)

    oof_probs = np.zeros(len(X_rec))
    for ti, vi in cv.split(X_rec, y_rec):
        m = clone(app_estimator)
        X_fit = pd.concat([X_nonrec, X_rec.iloc[ti]], axis=0)
        y_fit = pd.concat([y_nonrec, y_rec.iloc[ti]], axis=0)
        m.fit(X_fit, y_fit)
        oof_probs[vi] = m.predict_proba(X_rec.iloc[vi])[:, 1]

    m_full = clone(app_estimator)
    m_full.fit(X_tr_app, y_tr)
    p_va = m_full.predict_proba(X_va_rec_app)[:, 1]
    p_te = m_full.predict_proba(X_te_rec_app)[:, 1]

    def _to_logodds(p):
        p_clip = np.clip(p, 1e-4, 1.0 - 1e-4)
        return np.log(p_clip / (1.0 - p_clip))

    return _to_logodds(oof_probs), _to_logodds(p_va), _to_logodds(p_te)


def save_shap_plot(model, X_sample, title, out_path, max_display=15):
    """Salva gráfico SHAP summary beeswarm em alta resolução para o relatório."""
    if isinstance(model, Pipeline):
        X_mat = model[:-1].transform(X_sample)
        explainer = shap.LinearExplainer(model.named_steps["lr"], X_mat)
        sv = explainer.shap_values(X_mat)
        X_plot = pd.DataFrame(X_mat, columns=X_sample.columns)
    else:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_sample)
        if isinstance(sv, list):
            sv = sv[1]
        elif sv.ndim == 3:
            sv = sv[:, :, 1]
        X_plot = X_sample

    plt.figure(figsize=(8.8, 5.6), dpi=300)
    shap.summary_plot(sv, X_plot, max_display=max_display, show=False)
    plt.title(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()


# =============================================================================
# 4. EXECUÇÃO PRINCIPAL
# =============================================================================
def main():
    df_app_raw = pd.read_csv("credito_aplicacao_clientes_final.csv")
    df_comp_raw = pd.read_csv("credito_comportamental_pedidos_final.csv")

    # Divisão estratificada idêntica ao relatório (70 / 15 / 15 por y + histórico)
    has_hist_ids = set(df_comp_raw["id_cliente"].unique())
    flag_sem_hist = (~df_app_raw["id_cliente"].isin(has_hist_ids)).astype(int)
    y_all = df_app_raw["inadimplente"].astype(int)
    estrato = df_app_raw["inadimplente"].astype(str) + "_" + flag_sem_hist.astype(str)

    idx_all = np.arange(len(df_app_raw))
    idx_tr, idx_temp, _, est_temp = train_test_split(
        idx_all, estrato, test_size=0.30, random_state=42, stratify=estrato
    )
    idx_va, idx_te = train_test_split(
        idx_temp, test_size=0.50, random_state=42, stratify=est_temp
    )

    X_app = build_application_features(df_app_raw, idx_tr)
    X_comp = build_behavioral_features(df_app_raw, df_comp_raw)
    X_full = pd.concat([X_app, X_comp], axis=1)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    out_lines = []

    def log(msg=""):
        print(msg)
        out_lines.append(str(msg))

    log(f"Shapes -> Aplicacao: {X_app.shape} | Comportamental (so hist): {X_comp.shape} | Unico: {X_full.shape}")

    # -------------------------------------------------------------------------
    # A. MODELO DE APLICAÇÃO (clientes novos — n_tr=2100)
    # -------------------------------------------------------------------------
    X_tr_a, X_va_a, X_te_a = X_app.iloc[idx_tr], X_app.iloc[idx_va], X_app.iloc[idx_te]
    y_tr, y_va, y_te = y_all.iloc[idx_tr], y_all.iloc[idx_va], y_all.iloc[idx_te]

    log("\n=== 1. MODELO DE APLICACAO ===")
    res_app, mod_app = run_benchmark(X_tr_a, y_tr, X_va_a, y_va, cv, small_sample=False)
    log(res_app.drop(columns=["Melhores_Params"]).to_string())
    for m_name, row in res_app.iterrows():
        log(f"  Params [{m_name}]: {row['Melhores_Params']}")

    champ_app_name = res_app.index[0]
    champ_app = mod_app[champ_app_name]

    # -------------------------------------------------------------------------
    # B. MODELO COMPORTAMENTAL (com transferência OOF do score de aplicação!)
    # -------------------------------------------------------------------------
    rec_tr = (X_comp.iloc[idx_tr]["flag_sem_historico"] == 0).values
    rec_va = (X_comp.iloc[idx_va]["flag_sem_historico"] == 0).values
    rec_te = (X_comp.iloc[idx_te]["flag_sem_historico"] == 0).values

    X_tr_c = X_comp.iloc[idx_tr][rec_tr].drop(columns=["flag_sem_historico"]).reset_index(drop=True)
    X_va_c = X_comp.iloc[idx_va][rec_va].drop(columns=["flag_sem_historico"]).reset_index(drop=True)
    X_te_c = X_comp.iloc[idx_te][rec_te].drop(columns=["flag_sem_historico"]).reset_index(drop=True)
    y_tr_c = y_tr[rec_tr].reset_index(drop=True)
    y_va_c = y_va[rec_va].reset_index(drop=True)
    y_te_c = y_te[rec_te].reset_index(drop=True)

    app_lo_tr, app_lo_va, app_lo_te = compute_nested_app_logodds(
        champ_app, X_tr_a, y_tr, rec_tr, X_va_a[rec_va], X_te_a[rec_te], cv
    )
    X_tr_c["score_aplicacao_logodds"] = app_lo_tr
    X_va_c["score_aplicacao_logodds"] = app_lo_va
    X_te_c["score_aplicacao_logodds"] = app_lo_te

    log("\n=== 2. MODELO COMPORTAMENTAL (TRANSFERENCIA OOF + FEATURES TEMPORAIS) ===")
    res_comp, mod_comp = run_benchmark(X_tr_c, y_tr_c, X_va_c, y_va_c, cv, small_sample=True)
    log(res_comp.drop(columns=["Melhores_Params"]).to_string())
    for m_name, row in res_comp.iterrows():
        log(f"  Params [{m_name}]: {row['Melhores_Params']}")

    champ_comp_name = res_comp.index[0]
    champ_comp = mod_comp[champ_comp_name]

    # -------------------------------------------------------------------------
    # C. MODELO ÚNICO (referência — todos os clientes e todas as variáveis)
    # -------------------------------------------------------------------------
    X_tr_u, X_va_u, X_te_u = X_full.iloc[idx_tr], X_full.iloc[idx_va], X_full.iloc[idx_te]

    log("\n=== 3. MODELO UNICO (REFERENCIA) ===")
    res_uni, mod_uni = run_benchmark(X_tr_u, y_tr, X_va_u, y_va, cv, small_sample=False)
    log(res_uni.drop(columns=["Melhores_Params"]).to_string())
    for m_name, row in res_uni.iterrows():
        log(f"  Params [{m_name}]: {row['Melhores_Params']}")

    champ_uni_name = res_uni.index[0]
    champ_uni = mod_uni[champ_uni_name]

    # -------------------------------------------------------------------------
    # D. AVALIAÇÃO FINAL NO TESTE + BOOTSTRAP IC 95% + TESTE DE DELONG
    # -------------------------------------------------------------------------
    log("\n" + "=" * 72)
    log("SECAO IV.D — DESEMPENHO FINAL NO TESTE + IC 95% (BOOTSTRAP) + DELONG")
    log("=" * 72)

    p_te_app = champ_app.predict_proba(X_te_a)[:, 1]
    p_te_app_lr = mod_app["Regressão Logística"].predict_proba(X_te_a)[:, 1]
    p_te_comp = champ_comp.predict_proba(X_te_c)[:, 1]
    p_te_uni = champ_uni.predict_proba(X_te_u)[:, 1]

    for label, yt, yp in [
        (f"Aplicacao ({champ_app_name})", y_te, p_te_app),
        (f"Comportamental ({champ_comp_name})", y_te_c, p_te_comp),
        (f"Unico ({champ_uni_name})", y_te, p_te_uni),
    ]:
        auc, lo_a, hi_a = bootstrap_ci_metric(yt, yp, roc_auc_score)
        ks, lo_k, hi_k = bootstrap_ci_metric(yt, yp, calcular_ks)
        log(f"{label:36s} | n={len(yt):3d} | AUC={auc:.4f} [IC95%: {lo_a:.4f}, {hi_a:.4f}] | KS={ks:.4f} [IC95%: {lo_k:.4f}, {hi_k:.4f}]")

    # Testes pareados de DeLong no conjunto de teste (n=450)
    d1, z1, pv1 = delong_roc_test(y_te, p_te_uni, p_te_app)
    log(f"\nDeLong (Unico vs Aplicacao, n=450): diff={d1:+.4f}, z={z1:.3f}, p={pv1:.4f}")

    d2, z2, pv2 = delong_roc_test(y_te, p_te_app, p_te_app_lr)
    log(f"DeLong (Aplicacao {champ_app_name} vs Reg. Logistica, n=450): diff={d2:+.4f}, z={z2:.3f}, p={pv2:.4f}")

    # -------------------------------------------------------------------------
    # E. CALIBRAÇÃO DE PROBABILIDADES E ESCOLHA AUTOMÁTICA DE CORTE (VALIDAÇÃO)
    # -------------------------------------------------------------------------
    cal_uni = CalibratedClassifierCV(clone(champ_uni), method="sigmoid", cv=5)
    cal_uni.fit(X_tr_u, y_tr)
    p_va_raw = champ_uni.predict_proba(X_va_u)[:, 1]
    p_va_cal = cal_uni.predict_proba(X_va_u)[:, 1]
    log("\n=== CALIBRACAO (VALIDACAO — MODELO UNICO) ===")
    log(f"Brier Score antes da calibracao:  {brier_score_loss(y_va, p_va_raw):.4f}")
    log(f"Brier Score depois da calibracao: {brier_score_loss(y_va, p_va_cal):.4f}")

    custo_fn, custo_fp = 3, 1
    cortes = np.linspace(0.05, 0.95, 91)
    y_va_np = np.asarray(y_va)
    custos = [
        ((p_va_cal < c) & (y_va_np == 1)).sum() * custo_fn
        + ((p_va_cal >= c) & (y_va_np == 0)).sum() * custo_fp
        for c in cortes
    ]
    corte_otimo = float(cortes[int(np.argmin(custos))])
    log(f"Corte otimo automatico (custo FN={custo_fn}, FP={custo_fp}, prob. calibrada): {corte_otimo:.2f} (custo={min(custos)})")

    # -------------------------------------------------------------------------
    # F. SEÇÃO IV.F — GRÁFICOS SHAP EM ALTA RESOLUÇÃO
    # -------------------------------------------------------------------------
    save_shap_plot(
        champ_app,
        X_va_a,
        f"SHAP — Modelo de Aplicação ({champ_app_name})",
        os.path.join(OUT_DIR, "fig_shap_aplicacao.png"),
    )
    save_shap_plot(
        champ_comp,
        X_va_c,
        f"SHAP — Modelo Comportamental ({champ_comp_name})",
        os.path.join(OUT_DIR, "fig_shap_comportamental.png"),
    )
    save_shap_plot(
        champ_uni,
        X_va_u,
        f"SHAP — Modelo Único ({champ_uni_name})",
        os.path.join(OUT_DIR, "fig_shap_unico.png"),
    )

    with open("resultados_pipeline_melhorado.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines))

    print("\nConcluido! Resultados salvos em 'resultados_pipeline_melhorado.txt' e figuras SHAP em 'figuras_relatorio/'.")


if __name__ == "__main__":
    main()
