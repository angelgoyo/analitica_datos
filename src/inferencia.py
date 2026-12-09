"""Inferencia estadística y explicabilidad del objetivo específico 4 (ACA 3).

El cuaderno `04_objetivo4_inferencia_explicabilidad.ipynb` invoca estas funciones.
Todo lo que sale de aquí se calcula con los resultados del cuaderno 02
(`results/tables/metricas_por_particion.csv`, hiperparámetros de Optuna) y con el
mismo protocolo de partición (70/30 estratificada, semilla 42; validación repetida 5×2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import SelectPercentile, mutual_info_classif
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from functools import partial

from src import modelado as M

SEED = M.SEED


# --------------------------------------------------------------------------
# 1. Comparación estadística de modelos sobre las particiones de validación
# --------------------------------------------------------------------------
def rangos_por_particion(df, valor="f1_anomalia", modelos=None):
    """Matriz particiones × modelos y rangos (1 = mejor; los empates reciben el rango promedio)."""
    ancho = df.pivot(index="particion", columns="modelo", values=valor)
    if modelos is not None:
        ancho = ancho[list(modelos)]
    rangos = ancho.rank(axis=1, ascending=False, method="average")
    return ancho, rangos


def friedman_nemenyi(df, valor="f1_anomalia", modelos=None, alfa=0.05):
    """Prueba de Friedman, post hoc de Nemenyi y diferencia crítica (Demšar, 2006).

    Devuelve (resumen, rangos_medios, matriz de valores p de Nemenyi, diferencia crítica).
    """
    ancho, rangos = rangos_por_particion(df, valor, modelos)
    n, k = ancho.shape
    chi2, p = stats.friedmanchisquare(*[ancho[c].to_numpy() for c in ancho.columns])
    # Iman y Davenport (1980): estadístico F, menos conservador que la chi cuadrada
    f_id = (n - 1) * chi2 / (n * (k - 1) - chi2)
    p_id = float(stats.f.sf(f_id, k - 1, (k - 1) * (n - 1)))
    se = np.sqrt(k * (k + 1) / (12.0 * n))
    q_alfa = float(stats.studentized_range.ppf(1 - alfa, k, np.inf))
    cd = q_alfa * se
    medios = rangos.mean().sort_values()
    pm = pd.DataFrame(index=medios.index, columns=medios.index, dtype=float)
    for a in medios.index:
        for b in medios.index:
            if a == b:
                pm.loc[a, b] = 1.0
            else:
                q = abs(medios[a] - medios[b]) / se
                pm.loc[a, b] = float(stats.studentized_range.sf(q, k, np.inf))
    resumen = {"n_particiones": int(n), "n_modelos": int(k), "chi2_friedman": float(chi2), "gl": int(k - 1),
               "valor_p_friedman": float(p), "F_iman_davenport": float(f_id), "valor_p_iman_davenport": p_id,
               "q_critico": q_alfa, "diferencia_critica": float(cd), "alfa": alfa}
    return resumen, medios, pm, cd


def grupos_cd(medios, cd):
    """Conjuntos máximos de modelos cuyos rangos medios difieren menos que la diferencia crítica."""
    v = medios.sort_values()
    nombres, r = list(v.index), v.to_numpy()
    grupos, i = [], 0
    for i in range(len(r)):
        j = i
        while j + 1 < len(r) and r[j + 1] - r[i] < cd:
            j += 1
        if j > i and not any(a <= i and b >= j for a, b in grupos):
            grupos.append((i, j))
    return [[nombres[t] for t in range(a, b + 1)] for a, b in grupos]


def wilcoxon_holm(df, pares, valor="f1_anomalia", etiquetas=None):
    """Prueba de Wilcoxon de dos colas para pares de modelos con corrección de Holm."""
    ancho = df.pivot(index="particion", columns="modelo", values=valor)
    filas = []
    for a, b in pares:
        d = ancho[a] - ancho[b]
        st = stats.wilcoxon(ancho[a], ancho[b], zero_method="zsplit") if not np.allclose(d, 0) else None
        filas.append({"modelo_a": a, "modelo_b": b, "diferencia_mediana": float(d.median()),
                      "estadistico": float(st.statistic) if st else np.nan, "valor_p": float(st.pvalue) if st else 1.0,
                      "particiones_a_mayor": int((d > 0).sum()), "particiones": int(len(d))})
    out = pd.DataFrame(filas)
    # Holm (1979): valores p ordenados, multiplicados por (m - posición) y con máximo acumulado
    p = out["valor_p"].to_numpy()
    orden = np.argsort(p)
    aj = np.empty(len(p))
    previo = 0.0
    for pos, i in enumerate(orden):
        previo = max(previo, min(1.0, (len(p) - pos) * p[i]))
        aj[i] = previo
    out["valor_p_holm"], out["significativa_holm"] = aj, aj < 0.05
    if etiquetas:
        out.insert(0, "comparacion", [f"{etiquetas[a]} frente a {etiquetas[b]}" for a, b in pares])
    return out


# --------------------------------------------------------------------------
# 2. Intervalos de confianza
# --------------------------------------------------------------------------
def ic_t(valores, nivel=0.95):
    """Media e intervalo t de Student de una métrica medida en las particiones de validación."""
    v = np.asarray(valores, dtype=float)
    m, s, n = v.mean(), v.std(ddof=1), len(v)
    h = stats.t.ppf(0.5 + nivel / 2, n - 1) * s / np.sqrt(n)
    return float(m), float(m - h), float(m + h), float(s)


def bootstrap_metricas(y, preds, scores=None, n=2000, semilla=SEED, nivel=0.95, referencia=None):
    """Intervalos percentil por bootstrap pareado (mismos remuestreos para todos los modelos).

    `preds`: dict modelo → predicción 0/1 sobre la prueba. Si se da `referencia`, también se
    calcula el intervalo de la diferencia de F1 de cada modelo con esa referencia.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(semilla)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n)]
    a = (1 - nivel) / 2
    pts, dif = [], []
    f1s = {k: np.array([f1_score(y[i], p[i], zero_division=0) for i in idx]) for k, p in preds.items()}
    for k, p in preds.items():
        pr = np.array([precision_score(y[i], p[i], zero_division=0) for i in idx])
        rc = np.array([recall_score(y[i], p[i], zero_division=0) for i in idx])
        fila = {"modelo": k, "n_prueba": int(len(y)),
                "f1": f1_score(y, p, zero_division=0), "f1_inf": np.quantile(f1s[k], a), "f1_sup": np.quantile(f1s[k], 1 - a),
                "precision": precision_score(y, p, zero_division=0), "precision_inf": np.quantile(pr, a), "precision_sup": np.quantile(pr, 1 - a),
                "recall": recall_score(y, p, zero_division=0), "recall_inf": np.quantile(rc, a), "recall_sup": np.quantile(rc, 1 - a)}
        if scores is not None and k in scores:
            ap = np.array([average_precision_score(y[i], scores[k][i]) for i in idx[:500]])   # 500 remuestreos: es más lento
            fila.update({"auc_pr": average_precision_score(y, scores[k]), "auc_pr_inf": np.quantile(ap, a), "auc_pr_sup": np.quantile(ap, 1 - a)})
        pts.append(fila)
        if referencia and k != referencia:
            d = f1s[k] - f1s[referencia]
            dif.append({"modelo": k, "referencia": referencia, "diferencia_f1": f1_score(y, p, zero_division=0) - f1_score(y, preds[referencia], zero_division=0),
                        "inf": np.quantile(d, a), "sup": np.quantile(d, 1 - a), "prop_remuestreos_a_favor": float((d > 0).mean())})
    return pd.DataFrame(pts), pd.DataFrame(dif)


# --------------------------------------------------------------------------
# 3. Ablación
# --------------------------------------------------------------------------
def pipeline_ablacion(nombre, params, fe=True, seleccion=70):
    """Pipeline de un modelo con las decisiones de diseño como opciones (para la ablación)."""
    spec = M.MODELOS[nombre]
    if spec["tipo"] == "nosup":
        return Pipeline([("prep", M.construir_preprocesador(fe, categoricas=False)), ("modelo", spec["build"](params))])
    pasos = [("prep", M.construir_preprocesador(fe, categoricas=True))]
    if seleccion:
        pasos.append(("sel", SelectPercentile(partial(mutual_info_classif, random_state=SEED), percentile=seleccion)))
    pasos.append(("modelo", spec["build"](params)))
    return Pipeline(pasos)


def validar_variante(nombre, params, datos, y, idx_tr, fe=True, seleccion=70, n_splits=5, n_repeats=2, semilla=SEED):
    """Validación repetida 5×2 sobre el ENTRENAMIENTO (el mismo esquema del protocolo)."""
    X = datos[M.columnas_entrada(fe)].iloc[idx_tr].reset_index(drop=True)
    yt = y[idx_tr]
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=semilla)
    filas = []
    for i, (tr, va) in enumerate(rskf.split(X, yt)):
        pipe = pipeline_ablacion(nombre, params, fe, seleccion)
        if M.MODELOS[nombre]["tipo"] == "nosup":
            pipe.fit(X.iloc[tr])
        else:
            pipe.fit(X.iloc[tr], yt[tr])
        pred, s = M._salidas(pipe, X.iloc[va])
        m = M.metricas(yt[va], pred, s)
        m["particion"] = i + 1
        filas.append(m)
    return pd.DataFrame(filas)


def tabla_ablacion(variantes, datos, y, idx_tr, completo):
    """`variantes`: lista de (modelo, clave, descripción, params, fe, selección). `completo`: clave de cada modelo completo."""
    filas, crudo = [], {}
    for nombre, clave, desc, params, fe, sel in variantes:
        r = validar_variante(nombre, params, datos, y, idx_tr, fe, sel)
        crudo[(nombre, clave)] = r
    for nombre, clave, desc, params, fe, sel in variantes:
        r, ref = crudo[(nombre, clave)], crudo[(nombre, completo[nombre])]
        m, lo, hi, sd = ic_t(r["f1_anomalia"])
        d = r["f1_anomalia"].to_numpy() - ref["f1_anomalia"].to_numpy()
        p = 1.0 if (clave == completo[nombre] or np.allclose(d, 0)) else float(stats.wilcoxon(r["f1_anomalia"].to_numpy(), ref["f1_anomalia"].to_numpy(), zero_method="zsplit").pvalue)
        m_ap, lo_ap, hi_ap, _ = ic_t(r["auc_pr"])
        filas.append({"modelo": nombre, "variante": clave, "descripcion": desc, "f1_anomalia_media": m, "ic95_inf": lo, "ic95_sup": hi, "desviacion": sd,
                      "diferencia_vs_completo": m - ic_t(ref["f1_anomalia"])[0], "valor_p_wilcoxon_vs_completo": p,
                      "auc_pr_media": m_ap, "auc_pr_ic95_inf": lo_ap, "auc_pr_ic95_sup": hi_ap, "particiones": int(len(r))})
    return pd.DataFrame(filas), crudo


# --------------------------------------------------------------------------
# 4. Importancia de variables: SHAP y permutación
# --------------------------------------------------------------------------
def importancia_permutacion(puntuar, Xt, y, n_repeticiones=5, semilla=SEED, metrica=average_precision_score):
    """Caída media de la métrica (AUC-PR) al barajar cada columna de la matriz transformada de prueba.

    `puntuar(Xt)` devuelve el puntaje de anomalía (mayor = más anómalo).
    """
    rng = np.random.default_rng(semilla)
    base = metrica(y, puntuar(Xt))
    caidas, sds = [], []
    for j in range(Xt.shape[1]):
        c = []
        for _ in range(n_repeticiones):
            Xp = Xt.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            c.append(base - metrica(y, puntuar(Xp)))
        caidas.append(float(np.mean(c)))
        sds.append(float(np.std(c, ddof=1)))
    return base, np.array(caidas), np.array(sds)


def rango_shap_vs_permutacion(imp_shap, imp_perm):
    """Correlación de Spearman entre dos importancias y coincidencia de las 5 y 10 primeras variables."""
    rho = stats.spearmanr(imp_shap, imp_perm)
    s, p = pd.Series(imp_shap).rank(ascending=False), pd.Series(imp_perm).rank(ascending=False)
    top = lambda r, k: set(r[r <= k].index)
    return {"spearman": float(rho.statistic), "valor_p": float(rho.pvalue),
            "coinciden_top5": len(top(s, 5) & top(p, 5)), "coinciden_top10": len(top(s, 10) & top(p, 10))}


# --------------------------------------------------------------------------
# 5. Diagrama de diferencia crítica (Demšar, 2006)
# --------------------------------------------------------------------------
def diagrama_cd(medios, cd, etiquetas, grupos, titulo=None, ancho=6.6, color="#2a78d6", color_barra="#eb6834", tinta="#222222"):
    """Dibuja el diagrama de diferencia crítica: rango 1 (mejor) a la izquierda; las barras unen modelos sin diferencia significativa."""
    import matplotlib.pyplot as plt
    r = medios.sort_values()
    k = len(r)
    mitad = (k + 1) // 2
    izq, der = list(r.index[:mitad]), list(r.index[mitad:])[::-1]
    filas = max(len(izq), len(der))
    alto = 1.2 + 0.30 * filas + 0.18 * len(grupos)
    fig, ax = plt.subplots(figsize=(ancho, alto))
    lo, hi = 1, k
    pad = 0.35 * (hi - lo) + 1.0
    # eje
    ax.plot([lo, hi], [0, 0], color=tinta, lw=1.0)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [0, 0.12], color=tinta, lw=0.9)
        ax.text(t, 0.24, str(t), ha="center", va="bottom", fontsize=7, color=tinta)
    # barra de diferencia crítica
    ax.plot([lo, lo + cd], [0.85 + 0.18 * len(grupos), 0.85 + 0.18 * len(grupos)], color=tinta, lw=1.6)
    ax.text(lo + cd / 2, 0.93 + 0.18 * len(grupos), f"Diferencia crítica = {cd:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=7, color=tinta)
    # barras de grupos (sin diferencia significativa)
    posiciones = {n: float(r[n]) for n in r.index}
    for j, g in enumerate(grupos):
        y = 0.62 + 0.18 * j
        xs = [posiciones[n] for n in g]
        ax.plot([min(xs) - 0.05, max(xs) + 0.05], [y, y], color=color_barra, lw=2.6, solid_capstyle="round")
    # etiquetas
    for i, n in enumerate(izq):
        y = -0.55 - 0.45 * i
        ax.plot([posiciones[n], posiciones[n], lo - 0.2], [0, y, y], color=tinta, lw=0.7)
        ax.text(lo - 0.3, y, f"{etiquetas[n]} ({posiciones[n]:.2f})".replace(".", ","), ha="right", va="center", fontsize=7, color=tinta)
    for i, n in enumerate(der):
        y = -0.55 - 0.45 * i
        ax.plot([posiciones[n], posiciones[n], hi + 0.2], [0, y, y], color=tinta, lw=0.7)
        ax.text(hi + 0.3, y, f"({posiciones[n]:.2f}) {etiquetas[n]}".replace(".", ","), ha="left", va="center", fontsize=7, color=tinta)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(-0.55 - 0.45 * filas, 1.35 + 0.18 * len(grupos))
    ax.axis("off")
    if titulo:
        ax.set_title(titulo)
    return fig
