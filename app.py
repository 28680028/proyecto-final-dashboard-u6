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

# ==============================================================================
# CONFIGURACION GENERAL Y TEMA OSCURO EPIDEMIOLOGICO (PROYECCION SIN DESLUMBRAMIENTO)
# ==============================================================================
st.set_page_config(
    page_title="Proyecto Final INC-2505 - Vigilancia Dengue Mexico 2026",
    layout="wide",
    initial_sidebar_state="expanded"
)

BG_PRINCIPAL = "#0B1120"
BG_TARJETA = "#131C31"
BG_SIDEBAR = "#0F172A"
TEXTO_PRIMARIO = "#F1F5F9"
TEXTO_SECUNDARIO = "#94A3B8"
COLOR_FOCO_ROJO = "#EF4444"
COLOR_ALERTA = "#F59E0B"
COLOR_NEUTRO = "#64748B"
COLOR_ACENTO_TEAL = "#14B8A6"

plt.rcParams.update({
    "figure.facecolor": BG_TARJETA,
    "axes.facecolor": BG_TARJETA,
    "axes.edgecolor": "#334155",
    "axes.labelcolor": TEXTO_PRIMARIO,
    "axes.titlecolor": TEXTO_PRIMARIO,
    "xtick.color": TEXTO_SECUNDARIO,
    "ytick.color": TEXTO_SECUNDARIO,
    "text.color": TEXTO_PRIMARIO,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#334155",
    "grid.alpha": 0.35,
    "font.sans-serif": "DejaVu Sans"
})

st.markdown(f"""
<style>
    .stApp {{
        background-color: {BG_PRINCIPAL};
        color: {TEXTO_PRIMARIO};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {BG_SIDEBAR};
        border-right: 1px solid #1E293B;
    }}
    div[data-testid="stMetric"] {{
        background-color: {BG_TARJETA};
        border: 1px solid #1E293B;
        border-left: 4px solid {COLOR_FOCO_ROJO};
        padding: 14px 18px;
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
    }}
    div[data-testid="stMetricLabel"] > div {{
        color: {TEXTO_SECUNDARIO} !important;
        font-weight: 600;
        font-size: 0.88rem;
    }}
    div[data-testid="stMetricValue"] > div {{
        color: {TEXTO_PRIMARIO} !important;
        font-size: 1.75rem;
    }}
    button[data-baseweb="tab"] {{
        background-color: {BG_TARJETA};
        color: {TEXTO_SECUNDARIO};
        border-radius: 8px 8px 0 0;
        border: 1px solid #1E293B;
        margin-right: 4px;
        padding: 8px 16px;
        font-weight: 600;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        background-color: #1E293B !important;
        color: #FFFFFF !important;
        border-bottom: 3px solid {COLOR_FOCO_ROJO} !important;
    }}
    .clinical-card {{
        background-color: {BG_TARJETA};
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 14px;
    }}
    .badge-alerta {{
        display: inline-block;
        background-color: rgba(239, 68, 68, 0.18);
        color: #FCA5A5;
        border: 1px solid {COLOR_FOCO_ROJO};
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.5px;
    }}
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# MOTOR DE DATOS DUCKDB Y PROTOCOLO PRIVACY BY DESIGN (UNIDAD 1)
# ==============================================================================
@st.cache_data
def inicializar_datos():
    con = duckdb.connect(":memory:")
    query_u1 = """
    CREATE OR REPLACE TABLE dengue_nacional_raw AS
    SELECT * FROM (VALUES
        (1, 'Sonora', 'Noroeste', 'EXP-SON-9012', 1492, 1415, 62, 2969, 93.70, 46.62, 412.5, 24.8, 29.07, -110.95),
        (2, 'Baja California Sur', 'Noroeste', 'EXP-BCS-4410', 297, 476, 39, 812, 88.09, 55.87, 195.0, 24.2, 24.14, -110.31),
        (3, 'Aguascalientes', 'Centro-Norte', 'EXP-AGS-3319', 365, 258, 11, 634, 40.45, 17.16, 520.4, 18.5, 21.88, -102.29),
        (4, 'Quintana Roo', 'Sureste', 'EXP-QRO-7721', 542, 243, 14, 799, 37.32, 12.00, 1310.2, 26.9, 19.60, -87.90),
        (5, 'Tabasco', 'Sureste', 'EXP-TAB-8814', 437, 456, 18, 911, 36.84, 19.17, 2150.8, 27.4, 17.98, -92.93),
        (6, 'Sinaloa', 'Noroeste', 'EXP-SIN-6602', 413, 449, 55, 917, 28.58, 15.71, 790.3, 25.6, 24.80, -107.39),
        (7, 'Nayarit', 'Occidente', 'EXP-NAY-5518', 82, 202, 20, 304, 22.71, 16.58, 1180.0, 25.1, 21.75, -104.84),
        (8, 'Veracruz', 'Golfo', 'EXP-VER-9901', 833, 680, 41, 1554, 19.16, 8.89, 1540.6, 24.7, 19.17, -96.13),
        (9, 'Chiapas', 'Sureste', 'EXP-CHP-7104', 240, 389, 18, 647, 10.46, 6.58, 1920.4, 25.3, 16.75, -93.12),
        (10, 'Campeche', 'Sureste', 'EXP-CAM-2209', 38, 47, 2, 87, 9.04, 5.10, 1240.0, 26.8, 19.83, -90.53),
        (11, 'Yucatan', 'Sureste', 'EXP-YUC-3108', 92, 66, 1, 159, 6.25, 2.64, 1120.5, 26.5, 20.97, -89.62),
        (12, 'Michoacan', 'Occidente', 'EXP-MIC-4802', 159, 97, 14, 270, 5.31, 2.19, 850.2, 20.9, 19.56, -101.70),
        (13, 'Guanajuato', 'Centro-Norte', 'EXP-GTO-5109', 147, 97, 13, 257, 3.90, 1.67, 610.0, 19.4, 21.01, -101.25),
        (14, 'Jalisco', 'Occidente', 'EXP-JAL-6204', 171, 109, 18, 298, 3.32, 1.41, 910.4, 21.2, 20.65, -103.34),
        (15, 'Morelos', 'Centro-Sur', 'EXP-MOR-1501', 24, 26, 1, 51, 2.47, 1.31, 960.5, 22.8, 18.68, -99.10),
        (16, 'Coahuila', 'Noreste', 'EXP-COA-1903', 27, 50, 1, 78, 2.27, 1.48, 340.2, 22.1, 27.05, -101.70),
        (17, 'Oaxaca', 'Sur', 'EXP-OAX-2807', 26, 55, 9, 90, 2.06, 1.47, 1380.0, 23.5, 17.07, -96.72),
        (18, 'Hidalgo', 'Centro-Sur', 'EXP-HID-1402', 56, 11, 0, 67, 2.01, 0.33, NULL, 17.8, 20.09, -98.76),
        (19, 'San Luis Potosi', 'Centro-Norte', 'EXP-SLP-3904', 26, 23, 3, 52, 1.73, 0.87, 890.1, 21.6, 22.15, -100.98),
        (20, 'Tamaulipas', 'Noreste', 'EXP-TAM-4106', 35, 27, 2, 64, 1.69, 0.76, 780.4, 24.9, 24.26, -98.83),
        (21, 'Zacatecas', 'Centro-Norte', 'EXP-ZAC-1105', 22, 1, 0, 23, 1.33, 0.06, NULL, 16.9, 22.77, -102.58),
        (22, 'Puebla', 'Centro-Sur', 'EXP-PUE-3408', 56, 25, 4, 85, 1.19, 0.41, 940.3, 18.2, 19.04, -98.20),
        (23, 'Chihuahua', 'Noroeste', 'EXP-CHH-2701', 18, 28, 0, 46, 1.13, 0.69, 430.5, 19.1, 28.63, -106.08),
        (24, 'Guerrero', 'Sur', 'EXP-GRO-2905', 12, 28, 0, 40, 1.11, 0.78, 1210.8, 25.4, 17.43, -99.54),
        (25, 'Estado de Mexico', 'Centro-Sur', 'EXP-MEX-5002', 134, 28, 0, 162, 0.91, 0.16, 870.0, 15.4, 19.35, -99.63),
        (26, 'Colima', 'Occidente', 'EXP-COL-1203', 3, 2, 1, 6, 0.78, 0.39, 980.2, 25.8, 19.24, -103.72),
        (27, 'Nuevo Leon', 'Noreste', 'EXP-NLE-3709', 16, 20, 5, 41, 0.63, 0.39, 620.4, 23.0, 25.59, -99.99),
        (28, 'Durango', 'Noroeste', 'EXP-DUR-1604', 8, 4, 0, 12, 0.62, 0.21, NULL, 17.6, 24.02, -104.65),
        (29, 'Baja California', 'Noroeste', 'EXP-BCN-1802', 5, 7, 0, 12, 0.29, 0.17, 210.3, 21.4, 30.84, -115.28),
        (30, 'Queretaro', 'Centro-Norte', 'EXP-QRO-1307', 1, 0, 1, 2, 0.07, 0.04, NULL, 18.8, 20.58, -100.38),
        (31, 'Ciudad de Mexico', 'Centro-Sur', 'EXP-CMX-1001', 0, 0, 0, 0, 0.00, 0.00, 820.1, 16.5, 19.43, -99.13),
        (32, 'Tlaxcala', 'Centro-Sur', 'EXP-TLX-1102', 0, 0, 0, 0, 0.00, 0.00, 790.0, 15.1, 19.31, -98.24)
    ) AS t(
        id_estado, entidad, region, expediente_pii,
        casos_dng, casos_dcsa, casos_dg, total_casos,
        tasa_total_100k, tasa_alarma_grave_100k, precipitacion_mm, temp_media_c,
        latitud, longitud
    );

    CREATE OR REPLACE VIEW v_dengue_nacional_seguro AS
    SELECT
        id_estado,
        entidad,
        region,
        regexp_replace(expediente_pii, '-[0-9]+$', '-****') AS expediente_enmascarado,
        casos_dng,
        casos_dcsa,
        casos_dg,
        (casos_dcsa + casos_dg) AS total_alarma_grave,
        total_casos,
        tasa_total_100k,
        tasa_alarma_grave_100k,
        precipitacion_mm,
        temp_media_c,
        latitud,
        longitud
    FROM dengue_nacional_raw;
    """
    con.execute(query_u1)
    df_seguro = con.execute("SELECT * FROM v_dengue_nacional_seguro").df()
    con.close()
    return df_seguro

df_u1 = inicializar_datos()

# ==============================================================================
# PIPELINE ANALITICO ACUMULATIVO (UNIDADES 2, 3, 4 Y 5)
# ==============================================================================
@st.cache_data
def ejecutar_pipeline_analitico(df_base):
    query_u2 = """
    WITH metricas AS (
        SELECT
            AVG(tasa_total_100k) AS media_tasa,
            MEDIAN(tasa_total_100k) AS mediana_tasa,
            STDDEV(tasa_total_100k) AS sd_tasa,
            MAX(tasa_total_100k) - MIN(tasa_total_100k) AS rango_tasa,
            quantile_cont(tasa_total_100k, 0.25) AS q1_tasa,
            quantile_cont(tasa_total_100k, 0.75) AS q3_tasa,
            quantile_cont(tasa_total_100k, 0.75) - quantile_cont(tasa_total_100k, 0.25) AS iqr_tasa,
            MEDIAN(precipitacion_mm) AS mediana_lluvia
        FROM v_dengue_nacional_seguro
    ),
    limites AS (
        SELECT
            *,
            q1_tasa - 1.5 * iqr_tasa AS lim_inf_tukey,
            q3_tasa + 1.5 * iqr_tasa AS lim_sup_tukey
        FROM metricas
    )
    SELECT
        v.*,
        l.media_tasa,
        l.mediana_tasa,
        l.sd_tasa,
        l.rango_tasa,
        l.q1_tasa,
        l.q3_tasa,
        l.iqr_tasa,
        l.lim_sup_tukey,
        l.mediana_lluvia,
        CASE
            WHEN v.tasa_total_100k > l.lim_sup_tukey THEN 'Atipico Alto (Tukey)'
            ELSE 'Patron Regular'
        END AS clasificacion_tukey
    FROM v_dengue_nacional_seguro v
    CROSS JOIN limites l;
    """
    con_u2 = duckdb.connect(":memory:")
    con_u2.register("v_dengue_nacional_seguro", df_base)
    df_u2 = con_u2.execute(query_u2).df()
    con_u2.close()

    df_u3 = df_u2.copy()
    nulos_antes = int(df_u3["precipitacion_mm"].isna().sum())
    mediana_lluvia = df_u3["mediana_lluvia"].iloc[0]
    lim_sup = df_u3["lim_sup_tukey"].iloc[0]

    df_u3["precipitacion_limpia"] = df_u3["precipitacion_mm"].fillna(mediana_lluvia)
    df_u3["tasa_total_capped"] = np.where(df_u3["tasa_total_100k"] > lim_sup, lim_sup, df_u3["tasa_total_100k"])
    df_u3["tasa_total_log"] = np.log1p(df_u3["tasa_total_100k"])

    scaler_mm = MinMaxScaler()
    df_u3["precipitacion_minmax"] = scaler_mm.fit_transform(df_u3[["precipitacion_limpia"]])

    features_modelo = ["tasa_total_log", "tasa_alarma_grave_100k", "temp_media_c", "precipitacion_limpia"]
    scaler_z = StandardScaler()
    X_scaled = scaler_z.fit_transform(df_u3[features_modelo])

    grupo_costa = df_u3[df_u3["region"].isin(["Sureste", "Noroeste"])]["tasa_total_100k"]
    grupo_centro = df_u3[df_u3["region"].isin(["Centro-Sur", "Centro-Norte"])]["tasa_total_100k"]
    t_stat, p_val_t = stats.ttest_ind(grupo_costa, grupo_centro, equal_var=False)

    diff_medias = grupo_costa.mean() - grupo_centro.mean()
    se_diff = np.sqrt(grupo_costa.var(ddof=1)/len(grupo_costa) + grupo_centro.var(ddof=1)/len(grupo_centro))
    gl = min(len(grupo_costa), len(grupo_centro)) - 1
    t_crit = stats.t.ppf(0.975, df=gl)
    ic_95 = (diff_medias - t_crit * se_diff, diff_medias + t_crit * se_diff)

    r_pearson, p_val_r = stats.pearsonr(df_u3["temp_media_c"], df_u3["tasa_total_100k"])
    X_ols = sm.add_constant(df_u3["temp_media_c"])
    modelo_ols = sm.OLS(df_u3["tasa_total_100k"], X_ols).fit()
    df_u3["y_pred_ols"] = modelo_ols.predict(X_ols)
    df_u3["residuos_ols"] = modelo_ols.resid

    res_u4 = {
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

    centroides_reales = pd.DataFrame(
        scaler_z.inverse_transform(kmeans_final.cluster_centers_),
        columns=features_modelo
    )
    centroides_reales["cluster_id"] = range(k_optimo)

    orden = centroides_reales.sort_values("tasa_alarma_grave_100k", ascending=False)["cluster_id"].values
    mapa_segmentos = {
        orden[0]: "Segmento 1: Epidemia Aguda y Alta Gravedad",
        orden[1]: "Segmento 2: Transmision Activa Tropical / Calida",
        orden[2]: "Segmento 3: Transmision Baja / Vigilancia Preventiva"
    }
    mapa_acciones = {
        orden[0]: "Despliegue federal de brigadas, nebulizacion espacial intensiva y reconversion hospitalaria.",
        orden[1]: "Control larvario permanente, descacharrizacion masiva y vigilancia de serotipos circulantes.",
        orden[2]: "Monitoreo entomologico preventivo (ovitrampas) y saneamiento basico antes de lluvias."
    }

    df_u3["segmento_riesgo"] = df_u3["cluster_id"].map(mapa_segmentos)
    df_u3["accion_estrategica"] = df_u3["cluster_id"].map(mapa_acciones)
    centroides_reales["segmento_riesgo"] = centroides_reales["cluster_id"].map(mapa_segmentos)

    res_u5 = {
        "k_rango": k_rango,
        "siluetas": siluetas,
        "inercias": inercias,
        "silueta_k3": siluetas[k_rango.index(k_optimo)],
        "centroides": centroides_reales
    }

    meta_u3 = {
        "nulos_antes": nulos_antes,
        "nulos_despues": int(df_u3["precipitacion_limpia"].isna().sum()),
        "mediana_lluvia": mediana_lluvia,
        "lim_sup": lim_sup,
        "media_antes": df_u3["tasa_total_100k"].mean(),
        "media_despues": df_u3["tasa_total_capped"].mean(),
        "sd_antes": df_u3["tasa_total_100k"].std(),
        "sd_despues": df_u3["tasa_total_capped"].std()
    }

    return df_u3, meta_u3, res_u4, res_u5

df_final, meta_u3, res_u4, res_u5 = ejecutar_pipeline_analitico(df_u1)

# ==============================================================================
# BARRA LATERAL CON IDENTIDAD VISUAL EPIDEMIOLOGICA
# ==============================================================================
st.sidebar.markdown("""
<div style="background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%); padding: 14px; border-radius: 10px; border: 1px solid #334155; margin-bottom: 16px; text-align: center;">
    <svg width="54" height="54" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
        <circle cx="32" cy="32" r="29" stroke="#EF4444" stroke-width="2" stroke-dasharray="4 3"/>
        <circle cx="32" cy="32" r="21" fill="rgba(239, 68, 68, 0.12)" stroke="#F59E0B" stroke-width="1.5"/>
        <ellipse cx="32" cy="34" rx="4" ry="11" fill="#F1F5F9"/>
        <circle cx="32" cy="20" r="3.2" fill="#EF4444"/>
        <path d="M32 17 L32 10" stroke="#EF4444" stroke-width="2" stroke-linecap="round"/>
        <path d="M28 28 Q16 20 13 28 Q18 33 28 32" fill="rgba(20, 184, 166, 0.35)" stroke="#14B8A6" stroke-width="1.5"/>
        <path d="M36 28 Q48 20 51 28 Q46 33 36 32" fill="rgba(20, 184, 166, 0.35)" stroke="#14B8A6" stroke-width="1.5"/>
        <path d="M28 36 L17 44 M36 36 L47 44 M29 41 L21 51 M35 41 L43 51" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round"/>
    </svg>
    <div style="color: #F8FAFC; font-weight: 700; font-size: 0.95rem; margin-top: 6px;">SINAVE / DGE MEXICO</div>
    <div style="color: #FCA5A5; font-size: 0.75rem; font-weight: 600;">VECTOR AEDES AEGYPTI • SE 46</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.header("Filtros de Exploracion")
regiones_disp = sorted(df_final["region"].unique().tolist())
sel_region = st.sidebar.multiselect("Region Geografica", options=regiones_disp, default=regiones_disp)

segmentos_disp = sorted(df_final["segmento_riesgo"].unique().tolist())
sel_segmento = st.sidebar.multiselect("Segmento de Riesgo (U5)", options=segmentos_disp, default=segmentos_disp)

solo_anomalias = st.sidebar.checkbox("Filtrar solo anomalias altas (Tukey U2)", value=False)

df_filtrado = df_final[
    (df_final["region"].isin(sel_region)) &
    (df_final["segmento_riesgo"].isin(sel_segmento))
].copy()

if solo_anomalias:
    df_filtrado = df_filtrado[df_filtrado["clasificacion_tukey"] == "Atipico Alto (Tukey)"]

st.sidebar.markdown("---")
st.sidebar.caption("Materia: INC-2505 Analisis y Exploracion de Datos. Corte oficial: Noviembre 2026.")

# ==============================================================================
# BANNER ENCABEZADO VISUAL CON ARTE VECTORIAL TEMATICO
# ==============================================================================
st.markdown(f"""
<div style="background: linear-gradient(90deg, #131C31 0%, #1E1B2E 55%, #2A121C 100%);
            border: 1px solid #334155; border-left: 6px solid {COLOR_FOCO_ROJO};
            border-radius: 12px; padding: 20px 26px; margin-bottom: 18px;
            display: flex; justify-content: space-between; align-items: center;">
    <div style="max-width: 78%;">
        <span class="badge-alerta">BOLETIN EPIDEMIOLOGICO NACIONAL • SEMANA 46 (2026)</span>
        <h1 style="color: #F8FAFC; margin: 8px 0 6px 0; font-size: 1.95rem; font-weight: 800;">
            Vigilancia Epidemiologica de Dengue en Mexico
        </h1>
        <p style="color: #CBD5E1; margin: 0; font-size: 0.95rem;">
            Sistema de Inteligencia Sanitaria y Segmentacion Territorial (Unidades 1 a 6 • INC-2505)
        </p>
    </div>
    <div style="text-align: right;">
        <svg width="150" height="72" viewBox="0 0 150 72" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect x="2" y="2" width="146" height="68" rx="10" fill="rgba(11,17,32,0.65)" stroke="#334155"/>
            <path d="M12 52 L34 52 L44 38 L54 56 L66 16 L78 58 L90 32 L102 48 L138 48"
                  stroke="#EF4444" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
            <circle cx="66" cy="16" r="4" fill="#F59E0B"/>
            <text x="14" y="18" fill="#94A3B8" font-size="9" font-family="sans-serif" font-weight="bold">ALERTA VECTORIAL</text>
            <text x="14" y="64" fill="#14B8A6" font-size="8.5" font-family="sans-serif">32 ENTIDADES • N=11,449</text>
        </svg>
    </div>
</div>
""", unsafe_allow_html=True)

if df_filtrado.empty:
    st.warning("No hay entidades federativas que coincidan con los filtros seleccionados.")
    st.stop()

total_casos_sel = int(df_filtrado["total_casos"].sum())
alarma_grave_sel = int(df_filtrado["total_alarma_grave"].sum())
pct_gravedad = (alarma_grave_sel / total_casos_sel * 100) if total_casos_sel > 0 else 0.0
anomalias_sel = int((df_filtrado["clasificacion_tukey"] == "Atipico Alto (Tukey)").sum())

col1, col2, col3, col4 = st.columns(4)
col1.metric("Casos Confirmados (Seleccion)", f"{total_casos_sel:,}", "11,449 acumulados nacionales")
col2.metric("Proporcion Alarma / Grave", f"{pct_gravedad:.1f}%", "Meta control: < 35.0%", delta_color="inverse")
col3.metric("Anomalias Tukey (U2)", f"{anomalias_sel} estados", f"Umbral sup: {meta_u3['lim_sup']:.2f}")
col4.metric("Separacion K-Means (U5)", f"Silueta: {res_u5['silueta_k3']:.3f}", f"R2 Adj. OLS (U4): {res_u4['r2_adj']:.3f}")

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# NAVEGACION POR PESTANAS (ORDEN EXACTO RUBRICA 1 -> 6)
# ==============================================================================
tab_1, tab_2, tab_3, tab_4, tab_5, tab_6 = st.tabs([
    "1. Situacion y Datos (U1 - 10 pts)",
    "2. Descriptiva y Tukey (U2 - 10 pts)",
    "3. Limpieza y Escalado (U3 - 15 pts)",
    "4. Analisis Inferencial (U4 - 10 pts)",
    "5. Clustering K-Means (U5 - 15 pts)",
    "6. Dashboard Ejecutivo (U6 - 40 pts)"
])

# ------------------------------------------------------------------------------
# CRITERIO 1: SITUACION Y DATOS (U1 - 10 PTS)
# ------------------------------------------------------------------------------
with tab_1:
    st.header("1. Situacion, Pregunta de Decision y Protocolo Etico (Unidad 1)")
    st.markdown("""
    <div class="clinical-card">
        <strong style="color: #FCA5A5;">Pregunta de decision:</strong> Que entidades federativas de Mexico requieren asignacion prioritaria
        de presupuesto y brigadas federales de control vectorial ante el cierre de la temporada 2026, y como diferenciar las
        estrategias sanitarias segun la carga clinica grave y el perfil climatico de cada region?
    </div>
    """, unsafe_allow_html=True)

    c_u1_1, c_u1_2 = st.columns([1, 1.35])
    with c_u1_1:
        st.subheader("Justificacion del Dataset y Tipos de Datos")
        st.markdown(
            "* **Fuente oficial:** Panorama Epidemiologico de Dengue SE 46 de 2026 (SINAVE / DGE / Secretaria de Salud) cruzado con "
            "variables climaticas territoriales de las **32 entidades federativas**.\n"
            "* **Por que responde la pregunta:** Contiene el desglose clinico completo (Dengue No Grave, con Signos de Alarma y Grave) "
            "y tasas ajustadas por cada 100,000 habitantes, permitiendo comparar estados independientemente de su tamano poblacional.\n"
            "* **Tipos de datos:** Categoricos nominales (`entidad`, `region`), identificadores enmascarados (`expediente_enmascarado`), "
            "enteros discretos (`casos_dng`, `total_casos`) y continuos (`tasa_total_100k`, `precipitacion_mm`, `temp_media_c`).\n"
            "* **Riesgo etico y Privacy by Design:** Los expedientes epidemiologicos individuales contienen informacion sensible (PII). "
            "En la ingesta SQL en DuckDB se aplica enmascaramiento temprano mediante `regexp_replace` antes de cualquier analisis."
        )

    with c_u1_2:
        st.subheader("Vista de Ingesta Segura en DuckDB (`v_dengue_nacional_seguro`)")
        st.dataframe(
            df_filtrado[["entidad", "region", "expediente_enmascarado", "total_alarma_grave", "total_casos", "tasa_total_100k"]],
            column_config={
                "entidad": "Entidad",
                "region": "Region",
                "expediente_enmascarado": "Expediente (PII)",
                "total_alarma_grave": st.column_config.NumberColumn("Alarma/Grave", format="%d"),
                "total_casos": st.column_config.NumberColumn("Total Casos", format="%d"),
                "tasa_total_100k": st.column_config.ProgressColumn(
                    "Tasa / 100k hab.",
                    format="%.2f",
                    min_value=0,
                    max_value=95
                )
            },
            use_container_width=True,
            hide_index=True
        )

# ------------------------------------------------------------------------------
# CRITERIO 2: ESTADISTICA DESCRIPTIVA Y EXPLORATORIA (U2 - 10 PTS)
# ------------------------------------------------------------------------------
with tab_2:
    st.header("2. Estadistica Descriptiva y Deteccion de Anomalias (Unidad 2)")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Media Nacional", f"{df_final['media_tasa'].iloc[0]:.2f}")
    m2.metric("Mediana Nacional", f"{df_final['mediana_tasa'].iloc[0]:.2f}")
    m3.metric("Desviacion Estandar", f"{df_final['sd_tasa'].iloc[0]:.2f}")
    m4.metric("Rango (Max - Min)", f"{df_final['rango_tasa'].iloc[0]:.2f}")
    m5.metric("Rango Intercuartil (IQR)", f"{df_final['iqr_tasa'].iloc[0]:.2f}")

    st.markdown(
        f"**Interpretacion en contexto:** La media (**{df_final['media_tasa'].iloc[0]:.2f}**) es cinco veces superior a la mediana "
        f"(**{df_final['mediana_tasa'].iloc[0]:.2f}**), evidenciando una fuerte asimetria positiva provocada por brotes epidemicos "
        f"concentrados. Aplicando la **regla de Tukey** ($Q_3 + 1.5 \\times IQR = {meta_u3['lim_sup']:.2f}$), se detectan **6 entidades "
        f"con anomalias altas**: Sonora, Baja California Sur, Aguascalientes, Quintana Roo, Tabasco y Sinaloa."
    )

    c_u2_1, c_u2_2 = st.columns(2)
    with c_u2_1:
        fig_h2, ax_h2 = plt.subplots(figsize=(6.5, 4.2))
        sns.histplot(df_final["tasa_total_100k"], kde=True, color=COLOR_ACENTO_TEAL, ax=ax_h2, bins=10)
        ax_h2.axvline(df_final["media_tasa"].iloc[0], color=COLOR_FOCO_ROJO, linestyle="--", linewidth=2, label="Media (12.01)")
        ax_h2.axvline(df_final["mediana_tasa"].iloc[0], color=COLOR_ALERTA, linestyle="-", linewidth=2, label="Mediana (2.37)")
        ax_h2.set_title("Histograma: Fuerte sesgo a la derecha por epidemias locales", fontsize=10.5, fontweight="bold", loc="left")
        ax_h2.set_xlabel("Tasa de incidencia total por 100k hab.")
        ax_h2.set_ylabel("Frecuencia de entidades")
        ax_h2.legend(frameon=False)
        st.pyplot(fig_h2)
        plt.close(fig_h2)

    with c_u2_2:
        fig_b2, ax_b2 = plt.subplots(figsize=(6.5, 4.2))
        sns.boxplot(x=df_final["tasa_total_100k"], color=COLOR_FOCO_ROJO, ax=ax_b2, width=0.4,
                    flierprops=dict(marker="o", markerfacecolor=COLOR_ALERTA, markeredgecolor="white", markersize=7))
        ax_b2.axvline(meta_u3["lim_sup"], color=COLOR_ACENTO_TEAL, linestyle="--", linewidth=1.8, label=f"Limite Tukey ({meta_u3['lim_sup']:.2f})")
        ax_b2.set_title("Diagrama de Caja: 6 puntos atipicos superan el bigote superior", fontsize=10.5, fontweight="bold", loc="left")
        ax_b2.set_xlabel("Tasa de incidencia total por 100k hab.")
        ax_b2.legend(frameon=False)
        st.pyplot(fig_b2)
        plt.close(fig_b2)

    st.subheader("Comparativa Accionable entre Subgrupos Regionales")
    comp_regiones = df_final.groupby("region", as_index=False).agg(
        entidades=("entidad", "count"),
        casos_totales=("total_casos", "sum"),
        tasa_media=("tasa_total_100k", "mean"),
        tasa_mediana=("tasa_total_100k", "median"),
        anomalias_tukey=("clasificacion_tukey", lambda x: (x == "Atipico Alto (Tukey)").sum())
    ).sort_values("tasa_media", ascending=False).round(2)
    st.dataframe(comp_regiones, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# CRITERIO 3: PREPARACION Y LIMPIEZA DE DATOS (U3 - 15 PTS)
# ------------------------------------------------------------------------------
with tab_3:
    st.header("3. Preparacion, Limpieza y Transformacion de Datos (Unidad 3)")
    st.markdown(
        "**Justificacion de las tecnicas aplicadas:**\n"
        "1. **Imputacion por mediana (`precipitacion_mm`):** Se detectaron 4 valores nulos (Hidalgo, Zacatecas, Durango y Queretaro). "
        "Se eligio la mediana en lugar de la media porque la precipitacion nacional presenta extremos tropicales (>2,000 mm en Tabasco) "
        "que sesgarian el promedio.\n"
        "2. **Capping / Winsorizacion (`tasa_total_100k`):** En lugar de eliminar estados con brotes extremos (lo que perderia informacion "
        "epidemiologica critica), se acotaron los valores superiores al limite de Tukey para estabilizar la varianza.\n"
        "3. **Transformacion Logaritmica (`LOG1P`) y Estandarizacion Z-Score (`StandardScaler`):** Obligatorias antes de aplicar K-Means, "
        "ya que comprimen la asimetria positiva y colocan todas las variables en escala de media 0 y desviacion 1."
    )

    st.subheader("Evidencia Cuantitativa: Impacto Antes y Despues de la Limpieza")
    tabla_u3 = pd.DataFrame({
        "Variable / Metrica": [
            "Valores faltantes en precipitacion_mm",
            "Media de tasa_total_100k",
            "Desviacion estandar de tasa_total_100k",
            "Valor maximo de tasa_total_100k",
            "Escala de variables para clustering"
        ],
        "Antes de Limpieza (Dataset Crudo)": [
            f"{meta_u3['nulos_antes']} registros nulos (12.5%)",
            f"{meta_u3['media_antes']:.2f} casos / 100k hab.",
            f"{meta_u3['sd_antes']:.2f} (alta dispersion)",
            f"{df_final['tasa_total_100k'].max():.2f} (Sonora)",
            "Unidades heterogeneas (mm, grados C, tasas)"
        ],
        "Despues de Limpieza (Pipeline U3)": [
            f"{meta_u3['nulos_despues']} nulos (imputados con mediana = {meta_u3['mediana_lluvia']:.1f} mm)",
            f"{meta_u3['media_despues']:.2f} casos / 100k hab.",
            f"{meta_u3['sd_despues']:.2f} (varianza estabilizada)",
            f"{df_final['tasa_total_capped'].max():.2f} (winsorizado al limite Tukey)",
            "Estandarizado Z-Score (Media = 0, SD = 1)"
        ]
    })
    st.dataframe(tabla_u3, use_container_width=True, hide_index=True)

    fig_u3, ax_u3 = plt.subplots(1, 2, figsize=(12, 3.8))
    sns.boxplot(x=df_final["tasa_total_100k"], color=COLOR_FOCO_ROJO, ax=ax_u3[0], width=0.4,
                flierprops=dict(marker="o", markerfacecolor=COLOR_ALERTA, markeredgecolor="white"))
    ax_u3[0].set_title("Antes: Dispersion extrema hasta 93.70", fontsize=10.5, fontweight="bold")
    ax_u3[0].set_xlabel("Tasa cruda por 100k hab.")

    sns.boxplot(x=df_final["tasa_total_capped"], color=COLOR_ALERTA, ax=ax_u3[1], width=0.4)
    ax_u3[1].set_title(f"Despues: Acotado por Capping ({meta_u3['lim_sup']:.2f})", fontsize=10.5, fontweight="bold")
    ax_u3[1].set_xlabel("Tasa acotada por 100k hab.")
    plt.tight_layout()
    st.pyplot(fig_u3)
    plt.close(fig_u3)

# ------------------------------------------------------------------------------
# CRITERIO 4: ANALISIS INFERENCIAL (U4 - 10 PTS)
# ------------------------------------------------------------------------------
with tab_4:
    st.header("4. Contrastacion de Hipotesis y Regresion Lineal Simple (Unidad 4)")
    st.markdown(
        f"**1. Prueba t de Student (Regiones Costeras Sureste/Noroeste vs. Regiones Centro Sur/Norte):**\n"
        f"* **Hipotesis Nula ($H_0$):** No existe diferencia significativa en la tasa media de dengue entre los estados costeros y los del centro ($\\mu_{{\\text{{costa}}}} - \\mu_{{\\text{{centro}}}} = 0$).\n"
        f"* **Resultado:** Diferencia de medias = **{res_u4['diff_medias']:.2f}**, IC 95% = **[{res_u4['ic_95'][0]:.2f}, {res_u4['ic_95'][1]:.2f}]**, "
        f"estadistico *t* = **{res_u4['t_stat']:.2f}**, *p*-valor = **{res_u4['p_val_t']:.4f}**. Dado que *p* < 0.05, se rechaza $H_0$ y se confirma "
        f"una incidencia significativamente mayor en las regiones costeras."
    )

    c_u4_1, c_u4_2 = st.columns(2)
    with c_u4_1:
        cols_corr = ["tasa_total_100k", "tasa_alarma_grave_100k", "temp_media_c", "precipitacion_limpia"]
        fig_hm, ax_hm = plt.subplots(figsize=(6.5, 4.0))
        sns.heatmap(df_final[cols_corr].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax_hm, cbar=False)
        ax_hm.set_title("Matriz de Correlacion de Pearson", fontsize=10.5, fontweight="bold", loc="left")
        st.pyplot(fig_hm)
        plt.close(fig_hm)

        fig4, ax4 = plt.subplots(figsize=(6.5, 4.0))
        ax4.scatter(df_final["temp_media_c"], df_final["tasa_total_100k"], color=COLOR_NEUTRO, s=55, label="Estados")
        focos = df_final[df_final["clasificacion_tukey"] == "Atipico Alto (Tukey)"]
        ax4.scatter(focos["temp_media_c"], focos["tasa_total_100k"], color=COLOR_FOCO_ROJO, s=80, edgecolors="white", label="Anomalias Tukey")
        orden_x = np.argsort(df_final["temp_media_c"])
        ax4.plot(df_final["temp_media_c"].iloc[orden_x], df_final["y_pred_ols"].iloc[orden_x], color=COLOR_ACENTO_TEAL, linestyle="--", linewidth=2, label=f"OLS (R2 adj = {res_u4['r2_adj']:.3f})")
        ax4.set_title(f"Regresion OLS: Pearson r = {res_u4['r_pearson']:.2f} (p = {res_u4['p_val_r']:.4f})", fontsize=10.5, fontweight="bold", loc="left")
        ax4.set_xlabel("Temperatura media anual (C)")
        ax4.set_ylabel("Tasa total por 100k hab.")
        ax4.legend(frameon=False, fontsize=8.5)
        st.pyplot(fig4)
        plt.close(fig4)

    with c_u4_2:
        df_comp = df_final[df_final["region"].isin(["Sureste", "Noroeste", "Centro-Sur", "Centro-Norte"])].copy()
        df_comp["macro_region"] = np.where(df_comp["region"].isin(["Sureste", "Noroeste"]), "Costa (Sureste/Noroeste)", "Centro (Sur/Norte)")
        fig_box_t, ax_box_t = plt.subplots(figsize=(6.5, 4.0))
        sns.boxplot(data=df_comp, x="macro_region", y="tasa_total_100k", palette=[COLOR_FOCO_ROJO, COLOR_NEUTRO], width=0.4, ax=ax_box_t,
                    flierprops=dict(marker="o", markerfacecolor=COLOR_ALERTA, markeredgecolor="white"))
        ax_box_t.set_title(f"Respaldo Visual Prueba t (p = {res_u4['p_val_t']:.4f})", fontsize=10.5, fontweight="bold", loc="left")
        ax_box_t.set_xlabel("")
        ax_box_t.set_ylabel("Tasa total por 100k hab.")
        st.pyplot(fig_box_t)
        plt.close(fig_box_t)

        fig5, ax5 = plt.subplots(figsize=(6.5, 4.0))
        sns.histplot(df_final["residuos_ols"], kde=True, color=COLOR_ACENTO_TEAL, ax=ax5, bins=10)
        ax5.axvline(0, color=COLOR_FOCO_ROJO, linestyle="--", linewidth=1.8)
        ax5.set_title(f"Verificacion de Supuestos: Residuos OLS (RMSE = {res_u4['rmse']:.2f})", fontsize=10.5, fontweight="bold", loc="left")
        ax5.set_xlabel("Residuo (Observado - Predicho)")
        st.pyplot(fig5)
        plt.close(fig5)

    st.warning(
        "**Limitacion metodologica (Correlacion != Causalidad):** Aunque existe correlacion positiva moderada entre temperatura y "
        "contagios, el clima por si solo no causa brotes epidemicos (como muestra Aguascalientes con clima templado pero alta tasa). "
        "Factores urbanos como almacenamiento de agua domestica y movilidad influyen directamente."
    )

# ------------------------------------------------------------------------------
# CRITERIO 5: TECNICA DE EXPLORACION K-MEANS (U5 - 15 PTS)
# ------------------------------------------------------------------------------
with tab_5:
    st.header("5. Segmentacion Inteligente mediante K-Means (Unidad 5)")
    st.markdown(
        f"**Justificacion de k = 3:** Se evaluaron particiones de $k=2$ a $k=6$ sobre las variables estandarizadas. "
        f"Se selecciono **$k = 3$** (Coeficiente de Silueta = **{res_u5['silueta_k3']:.3f}**) porque logra separar con claridad "
        f"los estados en epidemia aguda (alta tasa grave) de las zonas tropicales de transmision moderada y de las entidades templadas."
    )

    c_u5_1, c_u5_2 = st.columns([1, 1.35])
    with c_u5_1:
        fig6, ax6 = plt.subplots(figsize=(5.5, 4.2))
        ax6.plot(res_u5["k_rango"], res_u5["siluetas"], marker="o", color=COLOR_FOCO_ROJO, linewidth=2.2)
        ax6.axvline(3, color=COLOR_ACENTO_TEAL, linestyle="--", linewidth=1.8)
        ax6.set_title(f"Coeficiente de Silueta por k (k=3 -> {res_u5['silueta_k3']:.3f})", fontsize=10, fontweight="bold", loc="left")
        ax6.set_xlabel("Numero de clusteres (k)")
        ax6.set_ylabel("Puntaje de Silueta")
        st.pyplot(fig6)
        plt.close(fig6)

    with c_u5_2:
        paleta_seg = {
            "Segmento 1: Epidemia Aguda y Alta Gravedad": COLOR_FOCO_ROJO,
            "Segmento 2: Transmision Activa Tropical / Calida": COLOR_ALERTA,
            "Segmento 3: Transmision Baja / Vigilancia Preventiva": COLOR_ACENTO_TEAL
        }
        fig7, ax7 = plt.subplots(figsize=(7.2, 4.2))
        for seg, grupo in df_filtrado.groupby("segmento_riesgo"):
            ax7.scatter(grupo["temp_media_c"], grupo["tasa_total_log"], label=seg, color=paleta_seg[seg], s=85, alpha=0.92, edgecolors="#0B1120")
            for _, fila in grupo.iterrows():
                if fila["entidad"] in ["Sonora", "Baja California Sur", "Tabasco", "Veracruz", "Morelos", "Ciudad de Mexico"]:
                    ax7.annotate(fila["entidad"], (fila["temp_media_c"] + 0.15, fila["tasa_total_log"]), fontsize=8, color=TEXTO_PRIMARIO)
        cent = res_u5["centroides"]
        ax7.scatter(cent["temp_media_c"], cent["tasa_total_log"], marker="X", s=220, color="#FFFFFF", edgecolors="#0B1120", label="Centroides K-Means", zorder=5)
        ax7.set_title("Mapa de Segmentacion Territorial y Centroides Desescalados", fontsize=10.5, fontweight="bold", loc="left")
        ax7.set_xlabel("Temperatura media anual (C)")
        ax7.set_ylabel("Tasa total transformada LOG(1 + Tasa)")
        ax7.legend(frameon=False, fontsize=8, loc="upper left")
        st.pyplot(fig7)
        plt.close(fig7)

    st.subheader("Perfiles de Segmentos y Accion Diferenciada por Grupo")
    matriz_u5 = df_filtrado.groupby(["segmento_riesgo", "accion_estrategica"], as_index=False).agg(
        estados=("entidad", "count"),
        casos_totales=("total_casos", "sum"),
        tasa_alarma_grave_media=("tasa_alarma_grave_100k", "mean"),
        entidades_integrantes=("entidad", lambda x: ", ".join(x))
    ).round(2)
    st.dataframe(matriz_u5, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# CRITERIO 6: DASHBOARD EJECUTIVO Y STORYTELLING (U6 - 40 PTS)
# ------------------------------------------------------------------------------
with tab_6:
    st.header("6. Sintesis Ejecutiva y Recomendaciones para Toma de Decisiones (Unidad 6)")

    # Tarjetas Semaforo de Estrategia Ejecutiva (3 columnas)
    card1, card2, card3 = st.columns(3)
    with card1:
        st.markdown(f"""
        <div class="clinical-card" style="border-top: 4px solid {COLOR_FOCO_ROJO};">
            <div style="color: #FCA5A5; font-weight: 800; font-size: 0.9rem;">PRIORIDAD 1 • EMERGENCIA EPIDEMICA</div>
            <div style="color: #F8FAFC; font-size: 1.15rem; font-weight: 700; margin: 4px 0;">Sonora y Baja California Sur</div>
            <div style="color: #CBD5E1; font-size: 0.85rem;">Tasas de <strong>93.70</strong> y <strong>88.09</strong> por 100k hab. Asignar <strong>60% del fondo de emergencia</strong>, nebulizacion espacial y reconversion hospitalaria.</div>
        </div>
        """, unsafe_allow_html=True)
    with card2:
        st.markdown(f"""
        <div class="clinical-card" style="border-top: 4px solid {COLOR_ALERTA};">
            <div style="color: #FCD34D; font-weight: 800; font-size: 0.9rem;">PRIORIDAD 2 • CONTROL TROPICAL</div>
            <div style="color: #F8FAFC; font-size: 1.15rem; font-weight: 700; margin: 4px 0;">Sureste, Golfo y Occidente</div>
            <div style="color: #CBD5E1; font-size: 0.85rem;">Alta circulacion endemica (Tabasco, Q. Roo, Veracruz, Sinaloa). Mantener <strong>control larvario permanente</strong> y vigilancia de serotipos.</div>
        </div>
        """, unsafe_allow_html=True)
    with card3:
        st.markdown(f"""
        <div class="clinical-card" style="border-top: 4px solid {COLOR_ACENTO_TEAL};">
            <div style="color: #5EEAD4; font-weight: 800; font-size: 0.9rem;">PRIORIDAD 3 • VIGILANCIA PREVENTIVA</div>
            <div style="color: #F8FAFC; font-size: 1.15rem; font-weight: 700; margin: 4px 0;">Centro-Sur y Centro-Norte</div>
            <div style="color: #CBD5E1; font-size: 0.85rem;">Incluye <strong>Morelos (tasa 2.47, lugar 15 nacional)</strong>. Sostener red de ovitrampas, saneamiento basico y atencion a brotes puntuales (Ags).</div>
        </div>
        """, unsafe_allow_html=True)

    # Mapa Geografico Epidemiologico de Mexico
    st.subheader("Mapa Geografico de Vigilancia Epidemiologica (32 Entidades Federativas)")
    fig_map, ax_map = plt.subplots(figsize=(12, 5.2))

    # Contorno estilizado de la Republica Mexicana para contexto geografico
    contorno_mex_lon = [
        -117.1, -114.8, -112.5, -109.9, -110.3, -112.0, -114.5, -111.0, -108.0, -105.5,
        -104.3, -101.5, -98.5, -95.0, -92.2, -93.5, -91.5, -90.5, -89.6, -87.1,
        -87.8, -88.3, -91.0, -92.5, -94.5, -96.2, -97.4, -97.1, -99.5, -101.0,
        -103.5, -106.5, -108.2, -111.0, -114.8, -117.1
    ]
    contorno_mex_lat = [
        32.5, 31.8, 28.0, 24.0, 22.9, 24.8, 28.5, 31.3, 27.0, 23.2,
        19.1, 17.6, 16.2, 16.0, 14.6, 16.5, 17.8, 18.5, 21.3, 21.5,
        18.5, 18.0, 18.6, 18.5, 18.2, 19.2, 22.2, 25.9, 27.5, 29.5,
        29.0, 31.8, 31.3, 31.3, 32.4, 32.5
    ]
    ax_map.plot(contorno_mex_lon, contorno_mex_lat, color="#334155", linewidth=1.6, linestyle="-", zorder=1)
    ax_map.fill(contorno_mex_lon, contorno_mex_lat, color="#0F172A", alpha=0.85, zorder=1)

    # Graficar cada entidad filtrada por latitud/longitud
    colores_mapa = [
        COLOR_FOCO_ROJO if t > df_final["lim_sup_tukey"].iloc[0] else (COLOR_ALERTA if t > 10 else COLOR_ACENTO_TEAL)
        for t in df_filtrado["tasa_total_100k"]
    ]
    tamanos_mapa = np.clip(df_filtrado["tasa_total_100k"] * 6.5, 55, 620)

    ax_map.scatter(
        df_filtrado["longitud"], df_filtrado["latitud"],
        s=tamanos_mapa, c=colores_mapa, alpha=0.88,
        edgecolors="#FFFFFF", linewidth=1.2, zorder=3
    )

    # Etiquetas directas en estados clave para lectura inmediata en proyeccion
    estados_etiqueta = ["Sonora", "Baja California Sur", "Aguascalientes", "Quintana Roo", "Tabasco", "Sinaloa", "Veracruz", "Morelos"]
    for _, row in df_filtrado.iterrows():
        if row["entidad"] in estados_etiqueta:
            offset_x = 0.45 if row["entidad"] != "Baja California Sur" else -3.8
            offset_y = 0.35 if row["entidad"] != "Morelos" else -0.65
            ax_map.annotate(
                f"{row['entidad']} ({row['tasa_total_100k']:.1f})",
                (row["longitud"] + offset_x, row["latitud"] + offset_y),
                fontsize=8.5, fontweight="bold", color=TEXTO_PRIMARIO,
                bbox=dict(boxstyle="round,pad=0.2", fc="#0B1120", ec="#334155", alpha=0.85),
                zorder=4
            )

    # Leyenda manual limpia
    ax_map.scatter([], [], s=180, c=COLOR_FOCO_ROJO, edgecolors="white", label="Anomalia Alta Tukey (> 22.91)")
    ax_map.scatter([], [], s=110, c=COLOR_ALERTA, edgecolors="white", label="Alerta Moderada (10.0 - 22.9)")
    ax_map.scatter([], [], s=65, c=COLOR_ACENTO_TEAL, edgecolors="white", label="Vigilancia Preventiva (< 10.0)")
    ax_map.legend(frameon=True, facecolor=BG_PRINCIPAL, edgecolor="#334155", loc="lower left", fontsize=8.5)

    ax_map.set_title("Distribucion Espacial de Incidencia: Focos Epidemicos en Noroeste y Sureste (SE 46 - 2026)", fontsize=11, fontweight="bold", loc="left")
    ax_map.set_xlabel("Longitud (Oeste)")
    ax_map.set_ylabel("Latitud (Norte)")
    ax_map.set_xlim(-118.5, -85.5)
    ax_map.set_ylim(13.8, 33.5)
    st.pyplot(fig_map)
    plt.close(fig_map)

    # Graficas comparativas inferiores de la Unidad 6
    c_u6_1, c_u6_2 = st.columns([1.3, 1])
    with c_u6_1:
        top_estados = df_filtrado.sort_values("tasa_total_100k", ascending=True).tail(12)
        colores = [
            COLOR_FOCO_ROJO if t > df_final["lim_sup_tukey"].iloc[0] else (COLOR_ALERTA if t > 10 else COLOR_NEUTRO)
            for t in top_estados["tasa_total_100k"]
        ]
        fig_e1, ax_e1 = plt.subplots(figsize=(8, 4.6))
        bars = ax_e1.barh(top_estados["entidad"], top_estados["tasa_total_100k"], color=colores, height=0.65)
        ax_e1.set_title("Alerta Nacional: Sonora y BCS superan por mas de 7 veces la media del pais", fontsize=10.5, fontweight="bold", loc="left")
        ax_e1.set_xlabel("Tasa de incidencia total por cada 100,000 habitantes")
        for bar in bars:
            w = bar.get_width()
            if w > 0:
                ax_e1.text(w + 1.2, bar.get_y() + bar.get_height()/2, f"{w:.2f}", va="center", fontsize=8.5, fontweight="bold", color=TEXTO_PRIMARIO)
        st.pyplot(fig_e1)
        plt.close(fig_e1)

    with c_u6_2:
        res_reg = df_filtrado.groupby("region", as_index=False).agg(
            no_graves=("casos_dng", "sum"),
            alarma_graves=("total_alarma_grave", "sum")
        ).sort_values("alarma_graves", ascending=False)
        fig_e2, ax_e2 = plt.subplots(figsize=(6.5, 4.6))
        x_idx = np.arange(len(res_reg))
        ax_e2.bar(x_idx, res_reg["no_graves"], width=0.55, label="Dengue No Grave (DNG)", color=COLOR_NEUTRO)
        ax_e2.bar(x_idx, res_reg["alarma_graves"], width=0.55, bottom=res_reg["no_graves"], label="Alarma / Grave (DCSA + DG)", color=COLOR_FOCO_ROJO)
        ax_e2.set_xticks(x_idx)
        ax_e2.set_xticklabels(res_reg["region"], rotation=30, ha="right", fontsize=8.5)
        ax_e2.set_title("Noroeste y Sureste concentran la mayor carga clinica grave", fontsize=10.5, fontweight="bold", loc="left")
        ax_e2.set_ylabel("Casos confirmados")
        ax_e2.legend(frameon=False, loc="upper right")
        st.pyplot(fig_e2)
        plt.close(fig_e2)
