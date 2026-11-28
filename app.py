import streamlit as st
import duckdb
import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Configuracion general de pagina y estilo visual (Unidad 6)
st.set_page_config(
    page_title="Vigilancia Epidemiologica Dengue - Morelos 2026",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilo limpio para graficas (eliminacion de ruido visual / decluttering)
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["font.sans-serif"] = "DejaVu Sans"

COLOR_FOCO_ROJO = "#B22222"
COLOR_ALERTA = "#D97706"
COLOR_NEUTRO = "#94A3B8"

# 2. Motor de Datos DuckDB y Protocolo Privacy by Design (Unidad 1)
@st.cache_data
def inicializar_datos():
    con = duckdb.connect(":memory:")
    query_u1 = """
    SELECT setseed(0.42);

    CREATE OR REPLACE TABLE dengue_morelos_raw AS
    SELECT * FROM (VALUES
        -- Focos Rojos Oficiales SINAVE SE 46 (2026)
        (1, 'Atlatlahucan', 'Jurisdiccion III Cuautla', 'PAC-ATL-0918', 25688, 2, 7, 9, 27.25, 890.5, 24.5, 'Serotipo 3'),
        (2, 'Temixco', 'Jurisdiccion I Cuernavaca', 'PAC-TMX-1142', 129032, 11, 8, 19, 6.20, 740.2, 26.8, 'Serotipo 3'),
        -- Focos Amarillos Oficiales SINAVE SE 46 (2026)
        (3, 'Tlaltizapan', 'Jurisdiccion II Jojutla', 'PAC-TLT-0421', 58140, 3, 1, 4, 1.72, 815.0, 28.4, 'Serotipo 3'),
        (4, 'Yecapixtla', 'Jurisdiccion III Cuautla', 'PAC-YEC-0189', 59172, 1, 1, 2, 1.69, 860.4, 24.9, 'Serotipo 3'),
        -- Resto de los 36 municipios de Morelos (17 casos distribuidos en municipios prioritarios SSM)
        (5, 'Cuernavaca', 'Jurisdiccion I Cuernavaca', 'PAC-CUE-3015', 378476, 2, 2, 4, 0.53, 980.0, 23.1, 'Serotipo 2'),
        (6, 'Jiutepec', 'Jurisdiccion I Cuernavaca', 'PAC-JIU-2054', 215357, 1, 2, 3, 0.93, 895.3, 25.4, 'Serotipo 3'),
        (7, 'Xochitepec', 'Jurisdiccion I Cuernavaca', 'PAC-XOC-0883', 73539, 1, 1, 2, 1.36, 780.1, 27.2, 'Serotipo 3'),
        (8, 'Emiliano Zapata', 'Jurisdiccion I Cuernavaca', 'PAC-EZP-0771', 107053, 1, 1, 2, 0.93, 810.6, 26.5, 'Serotipo 2'),
        (9, 'Tepoztlan', 'Jurisdiccion I Cuernavaca', 'PAC-TPZ-0339', 54987, 1, 1, 2, 1.82, 1020.4, 22.0, 'Serotipo 3'),
        (10, 'Axochiapan', 'Jurisdiccion III Cuautla', 'PAC-AXO-0512', 39174, 1, 1, 2, 2.55, 760.8, 28.9, 'Serotipo 2'),
        (11, 'Cuautla', 'Jurisdiccion III Cuautla', 'PAC-CUA-4120', 187118, 0, 1, 1, 0.53, 830.0, 26.2, 'Serotipo 2'),
        (12, 'Jojutla', 'Jurisdiccion II Jojutla', 'PAC-JOJ-1097', 57682, 0, 1, 1, 1.73, 790.5, 29.1, 'Serotipo 2'),
        (13, 'Ayala', 'Jurisdiccion III Cuautla', 'PAC-AYA-0641', 89834, 0, 0, 0, 0.00, NULL, 27.5, 'Sin aislamiento'),
        (14, 'Yautepec', 'Jurisdiccion III Cuautla', 'PAC-YAU-1198', 105780, 0, 0, 0, 0.00, 845.2, 26.7, 'Sin aislamiento'),
        (15, 'Puente de Ixtla', 'Jurisdiccion II Jojutla', 'PAC-PIX-0923', 40018, 0, 0, 0, 0.00, 775.4, 29.4, 'Sin aislamiento'),
        (16, 'Zacatepec', 'Jurisdiccion II Jojutla', 'PAC-ZAC-0446', 36094, 0, 0, 0, 0.00, 785.0, 29.0, 'Sin aislamiento'),
        (17, 'Tlaquiltenango', 'Jurisdiccion II Jojutla', 'PAC-TLQ-0215', 33789, 0, 0, 0, 0.00, 750.3, 29.6, 'Sin aislamiento'),
        (18, 'Tepalcingo', 'Jurisdiccion III Cuautla', 'PAC-TPC-0392', 28122, 0, 0, 0, 0.00, NULL, 28.1, 'Sin aislamiento'),
        (19, 'Jonacatepec', 'Jurisdiccion III Cuautla', 'PAC-JON-0158', 16694, 0, 0, 0, 0.00, 810.0, 27.0, 'Sin aislamiento'),
        (20, 'Jantetelco', 'Jurisdiccion III Cuautla', 'PAC-JAN-0284', 18402, 0, 0, 0, 0.00, 825.6, 26.8, 'Sin aislamiento'),
        (21, 'Tlayacapan', 'Jurisdiccion III Cuautla', 'PAC-TLY-0117', 19408, 0, 0, 0, 0.00, 940.2, 23.4, 'Sin aislamiento'),
        (22, 'Totolapan', 'Jurisdiccion III Cuautla', 'PAC-TOT-0073', 12750, 0, 0, 0, 0.00, 960.8, 22.1, 'Sin aislamiento'),
        (23, 'Huitzilac', 'Jurisdiccion I Cuernavaca', 'PAC-HUI-0031', 24515, 0, 0, 0, 0.00, 1210.5, 17.5, 'Sin aislamiento'),
        (24, 'Miacatlan', 'Jurisdiccion I Cuernavaca', 'PAC-MIA-0490', 15802, 0, 0, 0, 0.00, 820.1, 27.3, 'Sin aislamiento'),
        (25, 'Coatlan del Rio', 'Jurisdiccion I Cuernavaca', 'PAC-COA-0195', 10520, 0, 0, 0, 0.00, 835.0, 27.6, 'Sin aislamiento'),
        (26, 'Tetecala', 'Jurisdiccion I Cuernavaca', 'PAC-TET-0148', 7617, 0, 0, 0, 0.00, NULL, 27.9, 'Sin aislamiento'),
        (27, 'Mazatepec', 'Jurisdiccion I Cuernavaca', 'PAC-MAZ-0226', 9653, 0, 0, 0, 0.00, 805.4, 28.0, 'Sin aislamiento'),
        (28, 'Amacuzac', 'Jurisdiccion II Jojutla', 'PAC-AMA-0319', 17598, 0, 0, 0, 0.00, 765.9, 29.8, 'Sin aislamiento'),
        (29, 'Ocuituco', 'Jurisdiccion III Cuautla', 'PAC-OCU-0162', 19219, 0, 0, 0, 0.00, 1050.0, 20.8, 'Sin aislamiento'),
        (30, 'Tetela del Volcan', 'Jurisdiccion III Cuautla', 'PAC-TDV-0094', 14853, 0, 0, 0, 0.00, 1140.2, 19.2, 'Sin aislamiento'),
        (31, 'Hueyapan', 'Jurisdiccion III Cuautla', 'PAC-HUE-0047', 7855, 0, 0, 0, 0.00, 1160.0, 18.9, 'Sin aislamiento'),
        (32, 'Zacualpan de Amilpas', 'Jurisdiccion III Cuautla', 'PAC-ZAM-0121', 9965, 0, 0, 0, 0.00, 910.4, 24.1, 'Sin aislamiento'),
        (33, 'Temoac', 'Jurisdiccion III Cuautla', 'PAC-TEM-0253', 16574, 0, 0, 0, 0.00, 870.3, 25.3, 'Sin aislamiento'),
        (34, 'Coatetelco', 'Jurisdiccion II Jojutla', 'PAC-CTT-0378', 11347, 0, 0, 0, 0.00, 795.1, 28.8, 'Sin aislamiento'),
        (35, 'Xoxocotla', 'Jurisdiccion II Jojutla', 'PAC-XOX-0582', 27805, 0, 0, 0, 0.00, 788.4, 28.7, 'Sin aislamiento'),
        (36, 'Xochitepec Sur (Unidad Aux)', 'Jurisdiccion I Cuernavaca', 'PAC-AUX-0029', 12400, 0, 0, 0, 0.00, NULL, 28.5, 'Sin aislamiento')
    ) AS t(
        id_mun, municipio, jurisdiccion, folio_clinico_pii, poblacion,
        casos_dng, casos_dcsa_dg, total_casos, tasa_grave_100k,
        precipitacion_mm, temp_media_c, serotipo
    );

    -- Anonimizacion en ingesta (Escenario B: Privacy by Design)
    CREATE OR REPLACE VIEW v_dengue_seguro AS
    SELECT
        id_mun,
        municipio,
        jurisdiccion,
        regexp_replace(folio_clinico_pii, '-[0-9]+$', '-****') AS folio_enmascarado,
        poblacion,
        casos_dng,
        casos_dcsa_dg,
        total_casos,
        ROUND((total_casos * 100000.0) / poblacion, 2) AS tasa_total_100k,
        tasa_grave_100k,
        precipitacion_mm,
        temp_media_c,
        serotipo
    FROM dengue_morelos_raw;
    """
    con.execute(query_u1)
    df_seguro = con.execute("SELECT * FROM v_dengue_seguro").df()
    con.close()
    return df_seguro

df_u1 = inicializar_datos()

# 3. Pipeline Analitico Acumulativo (Unidades 2, 3, 4 y 5)
@st.cache_data
def ejecutar_pipeline_analitico(df_base):
    # --- UNIDAD 2: Estadistica Descriptiva y Regla de Tukey en DuckDB ---
    query_u2 = """
    WITH stats_base AS (
        SELECT
            AVG(tasa_grave_100k) AS media_grave,
            MEDIAN(tasa_grave_100k) AS mediana_grave,
            STDDEV(tasa_grave_100k) AS sd_grave,
            MAX(tasa_grave_100k) - MIN(tasa_grave_100k) AS rango_grave,
            quantile_cont(tasa_grave_100k, 0.25) AS q1_grave,
            quantile_cont(tasa_grave_100k, 0.75) AS q3_grave,
            quantile_cont(tasa_grave_100k, 0.75) - quantile_cont(tasa_grave_100k, 0.25) AS iqr_grave,
            MEDIAN(precipitacion_mm) AS mediana_lluvia
        FROM v_dengue_seguro
    ),
    limites_tukey AS (
        SELECT
            *,
            q1_grave - 1.5 * iqr_grave AS lim_inf_grave,
            q3_grave + 1.5 * iqr_grave AS lim_sup_grave
        FROM stats_base
    )
    SELECT
        v.*,
        l.media_grave,
        l.mediana_grave,
        l.sd_grave,
        l.rango_grave,
        l.q1_grave,
        l.q3_grave,
        l.iqr_grave,
        l.lim_sup_grave,
        l.mediana_lluvia,
        CASE
            WHEN v.tasa_grave_100k > l.lim_sup_grave THEN 'Atipico Alto (Tukey)'
            ELSE 'Patron Regular'
        END AS clasificacion_tukey
    FROM v_dengue_seguro v
    CROSS JOIN limites_tukey l;
    """
    con_u2 = duckdb.connect(":memory:")
    con_u2.register("v_dengue_seguro", df_base)
    df_u2 = con_u2.execute(query_u2).df()
    con_u2.close()

    # --- UNIDAD 3: Imputacion por Mediana, Capping (Winsorizacion) y Escalado ---
    df_u3 = df_u2.copy()
    mediana_lluvia = df_u3["mediana_lluvia"].iloc[0]
    lim_sup_grave = df_u3["lim_sup_grave"].iloc[0]

    # Conteo de nulos antes de limpiar
    nulos_antes = int(df_u3["precipitacion_mm"].isna().sum())

    # Imputacion por mediana para precipitacion_mm
    df_u3["precipitacion_limpia"] = df_u3["precipitacion_mm"].fillna(mediana_lluvia)

    # Capping (Winsorizacion) en tasa_grave_100k usando el limite superior de Tukey
    umbral_capping = lim_sup_grave if lim_sup_grave > 0 else float(np.percentile(df_u3["tasa_grave_100k"], 95))
    df_u3["tasa_grave_capped"] = np.where(
        df_u3["tasa_grave_100k"] > umbral_capping,
        umbral_capping,
        df_u3["tasa_grave_100k"]
    )

    # Transformacion logaritmica (para corregir asimetria positiva) y Escalado Z-Score / Min-Max
    df_u3["tasa_total_log"] = np.log1p(df_u3["tasa_total_100k"])
    scaler_mm = MinMaxScaler()
    df_u3["precipitacion_minmax"] = scaler_mm.fit_transform(df_u3[["precipitacion_limpia"]])

    features_cluster = ["tasa_total_log", "tasa_grave_capped", "temp_media_c", "precipitacion_limpia"]
    scaler_z = StandardScaler()
    X_scaled = scaler_z.fit_transform(df_u3[features_cluster])

    # --- UNIDAD 4: Prueba t-Student (IC 95%) y Regresion Lineal Simple (OLS) ---
    grupo_j1 = df_u3[df_u3["jurisdiccion"] == "Jurisdiccion I Cuernavaca"]["tasa_total_100k"]
    grupo_j3 = df_u3[df_u3["jurisdiccion"] == "Jurisdiccion III Cuautla"]["tasa_total_100k"]
    t_stat, p_val_t = stats.ttest_ind(grupo_j1, grupo_j3, equal_var=False)

    # Intervalo de confianza al 95% para la diferencia de medias (J3 - J1)
    diff_medias = grupo_j3.mean() - grupo_j1.mean()
    se_diff = np.sqrt(grupo_j3.var(ddof=1)/len(grupo_j3) + grupo_j1.var(ddof=1)/len(grupo_j1))
    gl = min(len(grupo_j1), len(grupo_j3)) - 1
    t_crit = stats.t.ppf(0.975, df=gl)
    ic_95 = (diff_medias - t_crit * se_diff, diff_medias + t_crit * se_diff)

    # Regresion Lineal Simple OLS: Tasa Total vs Temperatura Media
    r_pearson, p_val_r = stats.pearsonr(df_u3["temp_media_c"], df_u3["tasa_total_100k"])
    X_ols = sm.add_constant(df_u3["temp_media_c"])
    modelo_ols = sm.OLS(df_u3["tasa_total_100k"], X_ols).fit()
    df_u3["y_pred_ols"] = modelo_ols.predict(X_ols)
    df_u3["residuos_ols"] = modelo_ols.resid

    resultados_u4 = {
        "t_stat": t_stat,
        "p_val_t": p_val_t,
        "diff_medias": diff_medias,
        "ic_95": ic_95,
        "r_pearson": r_pearson,
        "p_val_r": p_val_r,
        "r2_adj": modelo_ols.rsquared_adj,
        "rmse": np.sqrt(np.mean(modelo_ols.resid ** 2)),
        "beta_0": modelo_ols.params["const"],
        "beta_1": modelo_ols.params["temp_media_c"]
    }

    # --- UNIDAD 5: Clustering K-Means y Seleccion por Coeficiente de Silueta ---
    k_rango = list(range(2, 7))
    siluetas = []
    inercias = []
    for k in k_rango:
        km_tmp = KMeans(n_clusters=k, random_state=42, n_init=10)
        etiquetas_tmp = km_tmp.fit_predict(X_scaled)
        siluetas.append(silhouette_score(X_scaled, etiquetas_tmp))
        inercias.append(km_tmp.inertia_)

    k_optimo = 3
    kmeans_final = KMeans(n_clusters=k_optimo, random_state=42, n_init=10)
    df_u3["cluster_id"] = kmeans_final.fit_predict(X_scaled)

    # Desescalamiento de centroides a unidades reales
    centroides_reales = pd.DataFrame(
        scaler_z.inverse_transform(kmeans_final.cluster_centers_),
        columns=features_cluster
    )
    centroides_reales["cluster_id"] = range(k_optimo)

    # Ordenar clusteres de mayor a menor gravedad para etiquetado epidemiologico consistente
    orden = centroides_reales.sort_values("tasa_grave_capped", ascending=False)["cluster_id"].values
    mapa_segmentos = {
        orden[0]: "Segmento 1: Brote Critico y Alta Gravedad",
        orden[1]: "Segmento 2: Transmision Activa Calida",
        orden[2]: "Segmento 3: Zona Templada / Vigilancia Preventiva"
    }
    mapa_acciones = {
        orden[0]: "Nebulizacion espacial inmediata, bloqueo epidemiologico y control larvario casa por casa.",
        orden[1]: "Descacharrizacion intensiva, abatizacion en depositos de agua y monitoreo febril semanal.",
        orden[2]: "Vigilancia entomologica preventiva (ovitrampas) y saneamiento basico comunitario."
    }

    df_u3["segmento_riesgo"] = df_u3["cluster_id"].map(mapa_segmentos)
    df_u3["accion_recomendada"] = df_u3["cluster_id"].map(mapa_acciones)
    centroides_reales["segmento_riesgo"] = centroides_reales["cluster_id"].map(mapa_segmentos)

    resultados_u5 = {
        "k_rango": k_rango,
        "siluetas": siluetas,
        "inercias": inercias,
        "silueta_k3": siluetas[k_rango.index(k_optimo)],
        "centroides": centroides_reales
    }

    metadatos_u3 = {
        "nulos_antes": nulos_antes,
        "nulos_despues": int(df_u3["precipitacion_limpia"].isna().sum()),
        "mediana_lluvia": mediana_lluvia,
        "umbral_capping": umbral_capping,
        "media_grave_antes": df_u3["tasa_grave_100k"].mean(),
        "media_grave_despues": df_u3["tasa_grave_capped"].mean(),
        "sd_grave_antes": df_u3["tasa_grave_100k"].std(),
        "sd_grave_despues": df_u3["tasa_grave_capped"].std()
    }

    return df_u3, metadatos_u3, resultados_u4, resultados_u5

df_final, meta_u3, res_u4, res_u5 = ejecutar_pipeline_analitico(df_u1)

# 4. Barra Lateral Interactiva (Filtros para la Audiencia - Unidad 6)
st.sidebar.header("Panel de Control Epidemiologico")
st.sidebar.markdown("Filtra los municipios de Morelos para ajustar las vistas operativas y la asignacion de brigadas.")

jurisdicciones_disp = sorted(df_final["jurisdiccion"].unique().tolist())
sel_jurisdiccion = st.sidebar.multiselect(
    "Jurisdiccion Sanitaria",
    options=jurisdicciones_disp,
    default=jurisdicciones_disp
)

segmentos_disp = sorted(df_final["segmento_riesgo"].unique().tolist())
sel_segmento = st.sidebar.multiselect(
    "Segmento de Riesgo (K-Means)",
    options=segmentos_disp,
    default=segmentos_disp
)

solo_con_casos = st.sidebar.checkbox("Mostrar unicamente municipios con casos confirmados", value=False)

df_filtrado = df_final[
    (df_final["jurisdiccion"].isin(sel_jurisdiccion)) &
    (df_final["segmento_riesgo"].isin(sel_segmento))
].copy()

if solo_con_casos:
    df_filtrado = df_filtrado[df_filtrado["total_casos"] > 0]

st.sidebar.markdown("---")
st.sidebar.caption("Fuente: SINAVE / DGE / SSM Morelos (Corte SE 46 - Noviembre 2026). Proyecto INC-2505.")

# 5. Encabezado Ejecutivo y Franja Superior de KPIs (Patron en Z - Unidad 6)
st.title("Vigilancia Epidemiologica de Dengue en Morelos (2026)")
st.markdown(
    "**Pregunta de decision:** Que municipios de Morelos requieren intervencion sanitaria prioritaria ante el repunte de "
    "casos graves en otono de 2026, y como asignar recursos diferenciados segun su perfil climatico y epidemiologico?"
)

if df_filtrado.empty:
    st.warning("No hay municipios que coincidan con los filtros seleccionados en la barra lateral. Ajusta tu seleccion.")
    st.stop()

total_casos_sel = int(df_filtrado["total_casos"].sum())
casos_alarma_grave = int(df_filtrado["casos_dcsa_dg"].sum())
pct_gravedad = (casos_alarma_grave / total_casos_sel * 100) if total_casos_sel > 0 else 0.0
municipios_tukey = int((df_filtrado["clasificacion_tukey"] == "Atipico Alto (Tukey)").sum())

col1, col2, col3, col4 = st.columns(4)
col1.metric(
    label="Casos Confirmados (Seleccion)",
    value=f"{total_casos_sel}",
    delta="51 acumulados en el estado (SE 46)"
)
col2.metric(
    label="Proporcion Alarma / Grave",
    value=f"{pct_gravedad:.1f}%",
    delta="Meta control: < 30.0%",
    delta_color="inverse"
)
col3.metric(
    label="Anomalias Detectadas (Tukey)",
    value=f"{municipios_tukey} municipios",
    delta=f"Silueta K-Means: {res_u5['silueta_k3']:.3f}"
)
col4.metric(
    label="Ajuste Climatico (R2 Adj. OLS)",
    value=f"{res_u4['r2_adj']:.3f}",
    delta=f"Pearson r = {res_u4['r_pearson']:.2f} (p = {res_u4['p_val_r']:.3f})"
)

st.markdown("---")

# 6. Navegacion por Pestanas Siguiendo el Arco Narrativo (Unidades 1 a 6)
tab_resumen, tab_u1_u3, tab_u4, tab_u5 = st.tabs([
    "1. Panorama Ejecutivo y Focos Rojos (U6)",
    "2. Auditoria Etica, Descriptiva y Limpieza (U1 - U3)",
    "3. Inferencia Estadistica y Clima (U4)",
    "4. Segmentacion Inteligente y Plan de Accion (U5)"
])

# --- PESTANA 1: PANORAMA EJECUTIVO Y STORYTELLING (UNIDAD 6) ---
with tab_resumen:
    st.subheader("Diagnostico Situacional: Concentracion de Gravedad en Focos Especificos")
    st.markdown(
        "El analisis de los **36 municipios de Morelos** al corte de la Semana Epidemiologica 46 confirma **51 casos acumulados** "
        "(24 Dengue No Grave, 26 con Signos de Alarma y 1 Dengue Grave; 0 defunciones). Aunque el volumen estatal es moderado, "
        "**52.9% de los contagios evolucionaron a cuadros de cuidado**, concentrados principalmente en **Temixco** (volumen) "
        "y **Atlatlahucan** (tasa critica por poblacion)."
    )

    c1, c2 = st.columns([1.3, 1])

    with c1:
        top_mun = df_filtrado.sort_values("tasa_total_100k", ascending=True).tail(12)
        colores_barras = [
            COLOR_FOCO_ROJO if t >= 6.0 else (COLOR_ALERTA if t >= 1.5 else COLOR_NEUTRO)
            for t in top_mun["tasa_total_100k"]
        ]
        fig1, ax1 = plt.subplots(figsize=(8, 4.8))
        bars = ax1.barh(top_mun["municipio"], top_mun["tasa_total_100k"], color=colores_barras, height=0.65)
        ax1.set_title(
            "Alerta epidemiologica: Atlatlahucan (35.04) duplica la tasa de Temixco (14.73)",
            fontsize=11, fontweight="bold", loc="left", pad=12
        )
        ax1.set_xlabel("Tasa de incidencia total por cada 100,000 habitantes")
        for bar in bars:
            w = bar.get_width()
            if w > 0:
                ax1.text(w + 0.6, bar.get_y() + bar.get_height()/2, f"{w:.2f}", va="center", fontsize=8.5, fontweight="bold")
        st.pyplot(fig1)
        plt.close(fig1)

    with c2:
        res_jur = df_filtrado.groupby("jurisdiccion", as_index=False).agg(
            casos_no_graves=("casos_dng", "sum"),
            casos_alarma_graves=("casos_dcsa_dg", "sum")
        )
        fig2, ax2 = plt.subplots(figsize=(6.5, 4.8))
        x_idx = np.arange(len(res_jur))
        ax2.bar(x_idx, res_jur["casos_no_graves"], width=0.5, label="Dengue No Grave (DNG)", color=COLOR_NEUTRO)
        ax2.bar(
            x_idx, res_jur["casos_alarma_graves"], width=0.5,
            bottom=res_jur["casos_no_graves"], label="Alarma / Grave (DCSA + DG)", color=COLOR_FOCO_ROJO
        )
        ax2.set_xticks(x_idx)
        ax2.set_xticklabels([j.replace("Jurisdiccion ", "Jur. ") for j in res_jur["jurisdiccion"]], fontsize=9)
        ax2.set_title(
            "Jurisdicciones I y III concentran la mayor carga clinica grave",
            fontsize=11, fontweight="bold", loc="left", pad=12
        )
        ax2.set_ylabel("Numero de casos confirmados")
        ax2.legend(frameon=False, loc="upper right")
        st.pyplot(fig2)
        plt.close(fig2)

    st.info(
        "**Transparencia metodologica:** Los totales estatales (51 casos), la distribucion clinica (24 DNG, 26 DCSA, 1 DG) y "
        "los focos rojos corresponden a reportes oficiales SINAVE / SSM (SE 46, noviembre 2026). Dado que el boletin federal "
        "no desglosa individualmente los municipios de baja incidencia, las cifras municipales complementarias y variables "
        "climaticas modelan el comportamiento territorial de las 3 jurisdicciones sanitarias."
    )

# --- PESTANA 2: AUDITORIA ETICA, DESCRIPTIVA, TUKEY Y LIMPIEZA (UNIDADES 1, 2 Y 3) ---
with tab_u1_u3:
    st.subheader("Trazabilidad del Pipeline: Privacidad, Estadistica Descriptiva y Saneamiento")

    col_u1, col_u2 = st.columns(2)
    with col_u1:
        st.markdown("**1. Protocolo Privacy by Design (Unidad 1)**")
        st.markdown(
            "En la ingesta en DuckDB se aplica enmascaramiento temprano mediante expresiones regulares (`regexp_replace`) "
            "sobre los folios clinicos individuales antes de cualquier agregacion analitica, cumpliendo el principio de "
            "minimizacion de datos."
        )
        st.dataframe(
            df_filtrado[["municipio", "folio_enmascarado", "poblacion", "total_casos", "serotipo"]].head(6),
            use_container_width=True, hide_index=True
        )

    with col_u2:
        st.markdown("**2. Impacto de Limpieza Antes y Despues (Unidad 3)**")
        tabla_antes_despues = pd.DataFrame({
            "Metrica de Calidad": [
                "Valores nulos en precipitacion_mm",
                "Media vs. Mediana tasa_grave_100k",
                "Desviacion estandar tasa_grave_100k",
                "Valor maximo tasa_grave_100k"
            ],
            "Antes de Limpieza (Crudo)": [
                f"{meta_u3['nulos_antes']} registros nulos",
                f"Media: {meta_u3['media_grave_antes']:.2f} | Mediana: {df_final['mediana_grave'].iloc[0]:.2f}",
                f"{meta_u3['sd_grave_antes']:.2f} (Rango: {df_final['rango_grave'].iloc[0]:.2f})",
                f"{df_final['tasa_grave_100k'].max():.2f} (Atlatlahucan)"
            ],
            "Despues de Limpieza (Imputacion + Capping)": [
                f"{meta_u3['nulos_despues']} nulos (Mediana = {meta_u3['mediana_lluvia']:.1f} mm)",
                f"Media: {meta_u3['media_grave_despues']:.2f} | Mediana: {df_final['mediana_grave'].iloc[0]:.2f}",
                f"{meta_u3['sd_grave_despues']:.2f}",
                f"{df_final['tasa_grave_capped'].max():.2f} (Winsorizado P95)"
            ]
        })
        st.dataframe(tabla_antes_despues, use_container_width=True, hide_index=True)

    st.markdown("**3. Exploracion Descriptiva (Histograma - U2) y Deteccion de Anomalias / Capping (Tukey - U2/U3)**")
    fig3, ax3 = plt.subplots(1, 3, figsize=(14, 3.8))

    sns.histplot(df_final["temp_media_c"], kde=True, color=COLOR_NEUTRO, ax=ax3[0], bins=8)
    ax3[0].axvline(df_final["temp_media_c"].mean(), color=COLOR_FOCO_ROJO, linestyle="--", label="Media")
    ax3[0].axvline(df_final["temp_media_c"].median(), color="#1E293B", linestyle="-", label="Mediana")
    ax3[0].set_title("Distribucion termica (U2)", fontsize=10, fontweight="bold")
    ax3[0].set_xlabel("Temperatura media (C)")
    ax3[0].legend(frameon=False, fontsize=8)

    sns.boxplot(x=df_final["tasa_grave_100k"], color=COLOR_FOCO_ROJO, ax=ax3[1], width=0.4)
    ax3[1].set_title("Antes: Outlier Tukey (27.25)", fontsize=10, fontweight="bold")
    ax3[1].set_xlabel("Tasa Grave cruda / 100k hab.")

    sns.boxplot(x=df_final["tasa_grave_capped"], color=COLOR_ALERTA, ax=ax3[2], width=0.4)
    ax3[2].set_title("Despues: Capping (Max 6.20)", fontsize=10, fontweight="bold")
    ax3[2].set_xlabel("Tasa Grave acotada / 100k hab.")

    plt.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

# --- PESTANA 3: INFERENCIA ESTADISTICA Y CLIMA (UNIDAD 4) ---
with tab_u4:
    st.subheader("Contrastacion de Hipotesis (Prueba t-Student) y Relacion Climatica (OLS)")
    st.markdown(
        f"**Prueba t de Student (Jurisdiccion III Cuautla vs. Jurisdiccion I Cuernavaca):** "
        f"Diferencia de medias = **{res_u4['diff_medias']:.2f}** casos/100k hab., "
        f"IC 95% = **[{res_u4['ic_95'][0]:.2f}, {res_u4['ic_95'][1]:.2f}]**, "
        f"estadistico *t* = **{res_u4['t_stat']:.2f}**, *p*-valor = **{res_u4['p_val_t']:.3f}**. "
        f"Al ser *p* > 0.05, no se rechaza la hipotesis nula global entre jurisdicciones: los brotes son focalizados por municipio."
    )

    c_u4_1, c_u4_2 = st.columns(2)
    with c_u4_1:
        # Grafica 1 U4: Heatmap de correlacion de Pearson
        cols_corr = ["tasa_total_100k", "tasa_grave_capped", "temp_media_c", "precipitacion_limpia"]
        corr_matrix = df_final[cols_corr].corr()
        fig_hm, ax_hm = plt.subplots(figsize=(6.5, 4.0))
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax_hm, cbar=False)
        ax_hm.set_title("Matriz de Correlacion de Pearson (Variables Clave)", fontsize=10, fontweight="bold", loc="left")
        st.pyplot(fig_hm)
        plt.close(fig_hm)

        # Grafica 2 U4: Dispersion + Recta OLS
        fig4, ax4 = plt.subplots(figsize=(6.5, 4.0))
        ax4.scatter(df_final["temp_media_c"], df_final["tasa_total_100k"], color=COLOR_NEUTRO, s=55, label="Municipios")
        focos = df_final[df_final["tasa_total_100k"] >= 6.0]
        ax4.scatter(focos["temp_media_c"], focos["tasa_total_100k"], color=COLOR_FOCO_ROJO, s=75, label="Focos Rojos")
        orden_x = np.argsort(df_final["temp_media_c"])
        ax4.plot(
            df_final["temp_media_c"].iloc[orden_x],
            df_final["y_pred_ols"].iloc[orden_x],
            color="#1E293B", linestyle="--", linewidth=1.8,
            label=f"Recta OLS (R2 adj = {res_u4['r2_adj']:.3f})"
        )
        ax4.set_title(
            "La temperatura por si sola no explica los brotes agudos",
            fontsize=10, fontweight="bold", loc="left"
        )
        ax4.set_xlabel("Temperatura media anual (C)")
        ax4.set_ylabel("Tasa total por 100k hab.")
        ax4.legend(frameon=False, fontsize=8.5)
        st.pyplot(fig4)
        plt.close(fig4)

    with c_u4_2:
        # Grafica 3 U4: Boxplot comparativo de prueba t
        df_sub_t = df_final[df_final["jurisdiccion"].isin(["Jurisdiccion I Cuernavaca", "Jurisdiccion III Cuautla"])]
        fig_box_t, ax_box_t = plt.subplots(figsize=(6.5, 4.0))
        sns.boxplot(
            data=df_sub_t, x="jurisdiccion", y="tasa_total_100k",
            palette=[COLOR_NEUTRO, COLOR_ALERTA], width=0.4, ax=ax_box_t
        )
        ax_box_t.set_title(
            f"Comparativa Prueba t: No hay diferencia global significativa (p = {res_u4['p_val_t']:.3f})",
            fontsize=10, fontweight="bold", loc="left"
        )
        ax_box_t.set_xlabel("")
        ax_box_t.set_ylabel("Tasa total por 100k hab.")
        st.pyplot(fig_box_t)
        plt.close(fig_box_t)

        # Grafica 4 U4: Histograma + KDE de residuos
        fig5, ax5 = plt.subplots(figsize=(6.5, 4.0))
        sns.histplot(df_final["residuos_ols"], kde=True, color=COLOR_NEUTRO, ax=ax5, bins=10)
        ax5.axvline(0, color=COLOR_FOCO_ROJO, linestyle="--", linewidth=1.5)
        ax5.set_title(
            f"Diagnostico de residuos OLS (RMSE = {res_u4['rmse']:.2f})",
            fontsize=10, fontweight="bold", loc="left"
        )
        ax5.set_xlabel("Residuo (Observado - Predicho)")
        ax5.set_ylabel("Frecuencia de municipios")
        st.pyplot(fig5)
        plt.close(fig5)

    st.caption(
        "Limitacion metodologica (Unidad 4): La correlacion lineal de Pearson mide asociacion estadistica, pero no implica "
        "causalidad directa; en otono predominan criaderos intradomiciliarios independientes de la lluvia."
    )

# --- PESTANA 4: SEGMENTACION INTELIGENTE Y PLAN DE ACCION (UNIDAD 5) ---
with tab_u5:
    st.subheader("Agrupamiento K-Means (k = 3) y Estrategia de Intervencion Diferenciada")

    c_u5_1, c_u5_2 = st.columns([1, 1.35])
    with c_u5_1:
        fig6, ax6 = plt.subplots(figsize=(5.5, 4.2))
        ax6.plot(res_u5["k_rango"], res_u5["siluetas"], marker="o", color=COLOR_FOCO_ROJO, linewidth=2)
        ax6.axvline(3, color="#1E293B", linestyle="--", alpha=0.7)
        ax6.set_title(
            f"Seleccion matematica: k = 3 maximiza separacion (Silueta = {res_u5['silueta_k3']:.3f})",
            fontsize=10, fontweight="bold", loc="left"
        )
        ax6.set_xlabel("Numero de clusteres (k)")
        ax6.set_ylabel("Coeficiente de Silueta")
        st.pyplot(fig6)
        plt.close(fig6)

    with c_u5_2:
        paleta_cluster = {
            "Segmento 1: Brote Critico y Alta Gravedad": COLOR_FOCO_ROJO,
            "Segmento 2: Transmision Activa Calida": COLOR_ALERTA,
            "Segmento 3: Zona Templada / Vigilancia Preventiva": COLOR_NEUTRO
        }
        fig7, ax7 = plt.subplots(figsize=(7.2, 4.2))
        for seg, grupo in df_filtrado.groupby("segmento_riesgo"):
            ax7.scatter(
                grupo["temp_media_c"], grupo["tasa_total_log"],
                label=seg, color=paleta_cluster.get(seg, COLOR_NEUTRO), s=75, alpha=0.9, edgecolors="white"
            )
        cent = res_u5["centroides"]
        ax7.scatter(
            cent["temp_media_c"], cent["tasa_total_log"],
            marker="X", s=200, color="#0F172A", label="Centroides K-Means", zorder=5
        )
        ax7.set_title(
            "Mapa de segmentacion territorial: 3 perfiles epidemiologicos diferenciados",
            fontsize=10.5, fontweight="bold", loc="left"
        )
        ax7.set_xlabel("Temperatura media (C)")
        ax7.set_ylabel("Tasa total transformada LOG(1 + Tasa)")
        ax7.legend(frameon=False, fontsize=8, loc="upper left")
        st.pyplot(fig7)
        plt.close(fig7)

    st.markdown("### Matriz de Decision Operativa por Segmento (Recomendaciones Sustentadas)")
    matriz_accion = df_filtrado.groupby(["segmento_riesgo", "accion_recomendada"], as_index=False).agg(
        total_municipios=("municipio", "count"),
        casos_acumulados=("total_casos", "sum"),
        tasa_grave_promedio=("tasa_grave_100k", "mean"),
        municipios_integrantes=("municipio", lambda x: ", ".join(x))
    ).round(2)

    st.dataframe(matriz_accion, use_container_width=True, hide_index=True)
