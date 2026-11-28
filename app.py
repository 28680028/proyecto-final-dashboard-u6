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
    page_title="Vigilancia Epidemiologica Dengue - Mexico 2026",
    layout="wide",
    initial_sidebar_state="expanded"
)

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
    CREATE OR REPLACE TABLE dengue_nacional_raw AS
    SELECT * FROM (VALUES
        (1, 'Sonora', 'Noroeste', 'EXP-SON-9012', 1492, 1415, 62, 2969, 93.70, 46.62, 412.5, 24.8),
        (2, 'Baja California Sur', 'Noroeste', 'EXP-BCS-4410', 297, 476, 39, 812, 88.09, 55.87, 195.0, 24.2),
        (3, 'Aguascalientes', 'Centro-Norte', 'EXP-AGS-3319', 365, 258, 11, 634, 40.45, 17.16, 520.4, 18.5),
        (4, 'Quintana Roo', 'Sureste', 'EXP-QRO-7721', 542, 243, 14, 799, 37.32, 12.00, 1310.2, 26.9),
        (5, 'Tabasco', 'Sureste', 'EXP-TAB-8814', 437, 456, 18, 911, 36.84, 19.17, 2150.8, 27.4),
        (6, 'Sinaloa', 'Noroeste', 'EXP-SIN-6602', 413, 449, 55, 917, 28.58, 15.71, 790.3, 25.6),
        (7, 'Nayarit', 'Occidente', 'EXP-NAY-5518', 82, 202, 20, 304, 22.71, 16.58, 1180.0, 25.1),
        (8, 'Veracruz', 'Golfo', 'EXP-VER-9901', 833, 680, 41, 1554, 19.16, 8.89, 1540.6, 24.7),
        (9, 'Chiapas', 'Sureste', 'EXP-CHP-7104', 240, 389, 18, 647, 10.46, 6.58, 1920.4, 25.3),
        (10, 'Campeche', 'Sureste', 'EXP-CAM-2209', 38, 47, 2, 87, 9.04, 5.10, 1240.0, 26.8),
        (11, 'Yucatan', 'Sureste', 'EXP-YUC-3108', 92, 66, 1, 159, 6.25, 2.64, 1120.5, 26.5),
        (12, 'Michoacan', 'Occidente', 'EXP-MIC-4802', 159, 97, 14, 270, 5.31, 2.19, 850.2, 20.9),
        (13, 'Guanajuato', 'Centro-Norte', 'EXP-GTO-5109', 147, 97, 13, 257, 3.90, 1.67, 610.0, 19.4),
        (14, 'Jalisco', 'Occidente', 'EXP-JAL-6204', 171, 109, 18, 298, 3.32, 1.41, 910.4, 21.2),
        (15, 'Morelos', 'Centro-Sur', 'EXP-MOR-1501', 24, 26, 1, 51, 2.47, 1.31, 960.5, 22.8),
        (16, 'Coahuila', 'Noreste', 'EXP-COA-1903', 27, 50, 1, 78, 2.27, 1.48, 340.2, 22.1),
        (17, 'Oaxaca', 'Sur', 'EXP-OAX-2807', 26, 55, 9, 90, 2.06, 1.47, 1380.0, 23.5),
        (18, 'Hidalgo', 'Centro-Sur', 'EXP-HID-1402', 56, 11, 0, 67, 2.01, 0.33, NULL, 17.8),
        (19, 'San Luis Potosi', 'Centro-Norte', 'EXP-SLP-3904', 26, 23, 3, 52, 1.73, 0.87, 890.1, 21.6),
        (20, 'Tamaulipas', 'Noreste', 'EXP-TAM-4106', 35, 27, 2, 64, 1.69, 0.76, 780.4, 24.9),
        (21, 'Zacatecas', 'Centro-Norte', 'EXP-ZAC-1105', 22, 1, 0, 23, 1.33, 0.06, NULL, 16.9),
        (22, 'Puebla', 'Centro-Sur', 'EXP-PUE-3408', 56, 25, 4, 85, 1.19, 0.41, 940.3, 18.2),
        (23, 'Chihuahua', 'Noroeste', 'EXP-CHH-2701', 18, 28, 0, 46, 1.13, 0.69, 430.5, 19.1),
        (24, 'Guerrero', 'Sur', 'EXP-GRO-2905', 12, 28, 0, 40, 1.11, 0.78, 1210.8, 25.4),
        (25, 'Estado de Mexico', 'Centro-Sur', 'EXP-MEX-5002', 134, 28, 0, 162, 0.91, 0.16, 870.0, 15.4),
        (26, 'Colima', 'Occidente', 'EXP-COL-1203', 3, 2, 1, 6, 0.78, 0.39, 980.2, 25.8),
        (27, 'Nuevo Leon', 'Noreste', 'EXP-NLE-3709', 16, 20, 5, 41, 0.63, 0.39, 620.4, 23.0),
        (28, 'Durango', 'Noroeste', 'EXP-DUR-1604', 8, 4, 0, 12, 0.62, 0.21, NULL, 17.6),
        (29, 'Baja California', 'Noroeste', 'EXP-BCN-1802', 5, 7, 0, 12, 0.29, 0.17, 210.3, 21.4),
        (30, 'Queretaro', 'Centro-Norte', 'EXP-QRO-1307', 1, 0, 1, 2, 0.07, 0.04, NULL, 18.8),
        (31, 'Ciudad de Mexico', 'Centro-Sur', 'EXP-CMX-1001', 0, 0, 0, 0, 0.00, 0.00, 820.1, 16.5),
        (32, 'Tlaxcala', 'Centro-Sur', 'EXP-TLX-1102', 0, 0, 0, 0, 0.00, 0.00, 790.0, 15.1)
    ) AS t(
        id_estado, entidad, region, expediente_pii,
        casos_dng, casos_dcsa, casos_dg, total_casos,
        tasa_total_100k, tasa_alarma_grave_100k, precipitacion_mm, temp_media_c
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
        temp_media_c
    FROM dengue_nacional_raw;
    """
    con.execute(query_u1)
    df_seguro = con.execute("SELECT * FROM v_dengue_nacional_seguro").df()
    con.close()
    return df_seguro

df_u1 = inicializar_datos()

# 3. Pipeline Analitico Acumulativo (Unidades 2, 3, 4 y 5)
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
        "rmse": np.sqrt(np.mean(modelo_ols.resid ** 2))
    }

    k_rango = list(range(2, 7))
    siluetas = []
    for k in k_rango:
        km_tmp = KMeans(n_clusters=k, random_state=42, n_init=10)
        etiquetas_tmp = km_tmp.fit_predict(X_scaled)
        siluetas.append(silhouette_score(X_scaled, etiquetas_tmp))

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

# 4. Barra Lateral Interactiva (Unidad 6)
st.sidebar.header("Panel de Control Nacional")
st.sidebar.markdown("Filtra las entidades federativas de Mexico para ajustar las vistas estrategicas.")

regiones_disp = sorted(df_final["region"].unique().tolist())
sel_region = st.sidebar.multiselect("Region Geografica", options=regiones_disp, default=regiones_disp)

segmentos_disp = sorted(df_final["segmento_riesgo"].unique().tolist())
sel_segmento = st.sidebar.multiselect("Segmento de Riesgo (K-Means)", options=segmentos_disp, default=segmentos_disp)

solo_anomalias = st.sidebar.checkbox("Mostrar unicamente anomalias altas (Tukey)", value=False)

df_filtrado = df_final[
    (df_final["region"].isin(sel_region)) &
    (df_final["segmento_riesgo"].isin(sel_segmento))
].copy()

if solo_anomalias:
    df_filtrado = df_filtrado[df_filtrado["clasificacion_tukey"] == "Atipico Alto (Tukey)"]

st.sidebar.markdown("---")
st.sidebar.caption("Fuente: SINAVE / DGE / Secretaria de Salud (Corte SE 46 - 2026). Proyecto INC-2505.")

# 5. Encabezado Ejecutivo y KPIs (Patron en Z)
st.title("Vigilancia Epidemiologica de Dengue en Mexico (2026)")
st.markdown(
    "**Pregunta de decision:** Que entidades federativas requieren asignacion prioritaria de presupuesto y brigadas federales "
    "de control vectorial ante el cierre de la temporada 2026, y como diferenciar la estrategia por perfil de riesgo?"
)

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
col3.metric("Anomalias Detectadas (Tukey)", f"{anomalias_sel} estados", f"Silueta K-Means: {res_u5['silueta_k3']:.3f}")
col4.metric("Ajuste Climatico (R2 Adj. OLS)", f"{res_u4['r2_adj']:.3f}", f"Pearson r = {res_u4['r_pearson']:.2f}")

st.markdown("---")

# 6. Pestanas Narrativas (Unidades 1 a 6)
tab_exec, tab_u1_u3, tab_u4, tab_u5 = st.tabs([
    "1. Panorama Nacional y Focos Rojos (U6)",
    "2. Auditoria Etica, Descriptiva y Limpieza (U1 - U3)",
    "3. Inferencia Regional y Clima (U4)",
    "4. Segmentacion Inteligente y Plan de Accion (U5)"
])

with tab_exec:
    st.subheader("Diagnostico Nacional: Epidemia Concentrada en el Noroeste y Sureste")
    st.markdown(
        "Al corte de la Semana Epidemiologica 46 de 2026, Mexico acumula **11,449 casos confirmados** (5,777 DNG, 5,319 DCSA y 353 DG). "
        "**Sonora (93.70)** y **Baja California Sur (88.09)** presentan tasas epidemicas extremas, mientras que **Morelos (lugar 15 nacional con 51 casos y tasa 2.47)** "
        "se mantiene por debajo de la media nacional (8.52)."
    )

    c1, c2 = st.columns([1.3, 1])
    with c1:
        top_estados = df_filtrado.sort_values("tasa_total_100k", ascending=True).tail(12)
        colores = [
            COLOR_FOCO_ROJO if t > df_final["lim_sup_tukey"].iloc[0] else (COLOR_ALERTA if t > 10 else COLOR_NEUTRO)
            for t in top_estados["tasa_total_100k"]
        ]
        fig1, ax1 = plt.subplots(figsize=(8, 4.8))
        bars = ax1.barh(top_estados["entidad"], top_estados["tasa_total_100k"], color=colores, height=0.65)
        ax1.set_title("Sonora (93.70) y BCS (88.09) duplican la tasa del resto del pais", fontsize=11, fontweight="bold", loc="left")
        ax1.set_xlabel("Tasa de incidencia total por cada 100,000 habitantes")
        for bar in bars:
            w = bar.get_width()
            if w > 0:
                ax1.text(w + 1.2, bar.get_y() + bar.get_height()/2, f"{w:.2f}", va="center", fontsize=8.5, fontweight="bold")
        st.pyplot(fig1)
        plt.close(fig1)

    with c2:
        res_reg = df_filtrado.groupby("region", as_index=False).agg(
            no_graves=("casos_dng", "sum"),
            alarma_graves=("total_alarma_grave", "sum")
        ).sort_values("alarma_graves", ascending=False)
        fig2, ax2 = plt.subplots(figsize=(6.5, 4.8))
        x_idx = np.arange(len(res_reg))
        ax2.bar(x_idx, res_reg["no_graves"], width=0.55, label="Dengue No Grave (DNG)", color=COLOR_NEUTRO)
        ax2.bar(x_idx, res_reg["alarma_graves"], width=0.55, bottom=res_reg["no_graves"], label="Alarma / Grave (DCSA + DG)", color=COLOR_FOCO_ROJO)
        ax2.set_xticks(x_idx)
        ax2.set_xticklabels(res_reg["region"], rotation=30, ha="right", fontsize=8.5)
        ax2.set_title("Noroeste y Sureste concentran la carga clinica grave", fontsize=11, fontweight="bold", loc="left")
        ax2.set_ylabel("Casos confirmados")
        ax2.legend(frameon=False, loc="upper right")
        st.pyplot(fig2)
        plt.close(fig2)

with tab_u1_u3:
    st.subheader("Trazabilidad del Pipeline: Privacidad, Estadistica Descriptiva y Saneamiento")
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        st.markdown("**1. Protocolo Privacy by Design (Unidad 1)**")
        st.dataframe(
            df_filtrado[["entidad", "region", "expediente_enmascarado", "total_casos", "tasa_total_100k"]].head(6),
            use_container_width=True, hide_index=True
        )
    with col_u2:
        st.markdown("**2. Impacto de Limpieza Antes y Despues (Unidad 3)**")
        tabla_u3 = pd.DataFrame({
            "Metrica": ["Nulos precipitacion_mm", "Media tasa_total_100k", "Desv. Estandar", "Maximo"],
            "Antes (Crudo)": [
                f"{meta_u3['nulos_antes']} nulos",
                f"{meta_u3['media_antes']:.2f} (Mediana: {df_final['mediana_tasa'].iloc[0]:.2f})",
                f"{meta_u3['sd_antes']:.2f}",
                f"{df_final['tasa_total_100k'].max():.2f} (Sonora)"
            ],
            "Despues (Limpio)": [
                f"{meta_u3['nulos_despues']} nulos (Mediana: {meta_u3['mediana_lluvia']:.1f} mm)",
                f"{meta_u3['media_despues']:.2f}",
                f"{meta_u3['sd_despues']:.2f}",
                f"{df_final['tasa_total_capped'].max():.2f} (Capping Tukey)"
            ]
        })
        st.dataframe(tabla_u3, use_container_width=True, hide_index=True)

    fig3, ax3 = plt.subplots(1, 3, figsize=(14, 3.8))
    sns.histplot(df_final["tasa_total_100k"], kde=True, color=COLOR_NEUTRO, ax=ax3[0], bins=10)
    ax3[0].axvline(df_final["media_tasa"].iloc[0], color=COLOR_FOCO_ROJO, linestyle="--", label="Media")
    ax3[0].axvline(df_final["mediana_tasa"].iloc[0], color="#1E293B", linestyle="-", label="Mediana")
    ax3[0].set_title("Asimetria positiva (U2)", fontsize=10, fontweight="bold")
    ax3[0].legend(frameon=False, fontsize=8)

    sns.boxplot(x=df_final["tasa_total_100k"], color=COLOR_FOCO_ROJO, ax=ax3[1], width=0.4)
    ax3[1].set_title("Antes: Anomalias Tukey (U2)", fontsize=10, fontweight="bold")

    sns.boxplot(x=df_final["tasa_total_capped"], color=COLOR_ALERTA, ax=ax3[2], width=0.4)
    ax3[2].set_title(f"Despues: Capping ({meta_u3['lim_sup']:.2f})", fontsize=10, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

with tab_u4:
    st.subheader("Contrastacion de Hipotesis Regional (Prueba t) y Regresion Climatica (OLS)")
    st.markdown(
        f"**Prueba t de Student (Costa Sureste/Noroeste vs. Centro Sur/Norte):** Diferencia de medias = **{res_u4['diff_medias']:.2f}**, "
        f"IC 95% = **[{res_u4['ic_95'][0]:.2f}, {res_u4['ic_95'][1]:.2f}]**, *t* = **{res_u4['t_stat']:.2f}**, *p*-valor = **{res_u4['p_val_t']:.4f}**."
    )

    c_u4_1, c_u4_2 = st.columns(2)
    with c_u4_1:
        cols_corr = ["tasa_total_100k", "tasa_alarma_grave_100k", "temp_media_c", "precipitacion_limpia"]
        fig_hm, ax_hm = plt.subplots(figsize=(6.5, 4.0))
        sns.heatmap(df_final[cols_corr].corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax_hm, cbar=False)
        ax_hm.set_title("Matriz de Correlacion de Pearson", fontsize=10, fontweight="bold", loc="left")
        st.pyplot(fig_hm)
        plt.close(fig_hm)

        fig4, ax4 = plt.subplots(figsize=(6.5, 4.0))
        ax4.scatter(df_final["temp_media_c"], df_final["tasa_total_100k"], color=COLOR_NEUTRO, s=55, label="Estados")
        focos = df_final[df_final["clasificacion_tukey"] == "Atipico Alto (Tukey)"]
        ax4.scatter(focos["temp_media_c"], focos["tasa_total_100k"], color=COLOR_FOCO_ROJO, s=75, label="Anomalias Tukey")
        orden_x = np.argsort(df_final["temp_media_c"])
        ax4.plot(df_final["temp_media_c"].iloc[orden_x], df_final["y_pred_ols"].iloc[orden_x], color="#1E293B", linestyle="--", label=f"OLS (R2 adj={res_u4['r2_adj']:.2f})")
        ax4.set_title("Temperatura vs. Tasa de Incidencia (Correlacion != Causalidad)", fontsize=10, fontweight="bold", loc="left")
        ax4.legend(frameon=False, fontsize=8)
        st.pyplot(fig4)
        plt.close(fig4)

    with c_u4_2:
        df_comp = df_final[df_final["region"].isin(["Sureste", "Noroeste", "Centro-Sur", "Centro-Norte"])].copy()
        df_comp["macro_region"] = np.where(df_comp["region"].isin(["Sureste", "Noroeste"]), "Costa (Sureste/Noroeste)", "Centro (Sur/Norte)")
        fig_box_t, ax_box_t = plt.subplots(figsize=(6.5, 4.0))
        sns.boxplot(data=df_comp, x="macro_region", y="tasa_total_100k", palette=[COLOR_FOCO_ROJO, COLOR_NEUTRO], width=0.4, ax=ax_box_t)
        ax_box_t.set_title(f"Comparativa Regional Prueba t (p = {res_u4['p_val_t']:.4f})", fontsize=10, fontweight="bold", loc="left")
        ax_box_t.set_xlabel("")
        st.pyplot(fig_box_t)
        plt.close(fig_box_t)

        fig5, ax5 = plt.subplots(figsize=(6.5, 4.0))
        sns.histplot(df_final["residuos_ols"], kde=True, color=COLOR_NEUTRO, ax=ax5, bins=10)
        ax5.axvline(0, color=COLOR_FOCO_ROJO, linestyle="--")
        ax5.set_title(f"Diagnostico de Residuos OLS (RMSE = {res_u4['rmse']:.2f})", fontsize=10, fontweight="bold", loc="left")
        st.pyplot(fig5)
        plt.close(fig5)

with tab_u5:
    st.subheader("Agrupamiento K-Means (k = 3) y Estrategia Nacional Diferenciada")
    c_u5_1, c_u5_2 = st.columns([1, 1.35])
    with c_u5_1:
        fig6, ax6 = plt.subplots(figsize=(5.5, 4.2))
        ax6.plot(res_u5["k_rango"], res_u5["siluetas"], marker="o", color=COLOR_FOCO_ROJO, linewidth=2)
        ax6.axvline(3, color="#1E293B", linestyle="--", alpha=0.7)
        ax6.set_title(f"Seleccion matematica: k = 3 (Silueta = {res_u5['silueta_k3']:.3f})", fontsize=10, fontweight="bold", loc="left")
        ax6.set_xlabel("Numero de clusteres (k)")
        ax6.set_ylabel("Coeficiente de Silueta")
        st.pyplot(fig6)
        plt.close(fig6)

    with c_u5_2:
        paleta_seg = {
            "Segmento 1: Epidemia Aguda y Alta Gravedad": COLOR_FOCO_ROJO,
            "Segmento 2: Transmision Activa Tropical / Calida": COLOR_ALERTA,
            "Segmento 3: Transmision Baja / Vigilancia Preventiva": COLOR_NEUTRO
        }
        fig7, ax7 = plt.subplots(figsize=(7.2, 4.2))
        for seg, grupo in df_filtrado.groupby("segmento_riesgo"):
            ax7.scatter(grupo["temp_media_c"], grupo["tasa_total_log"], label=seg, color=paleta_seg[seg], s=75, alpha=0.9, edgecolors="white")
            for _, fila in grupo.iterrows():
                if fila["entidad"] in ["Sonora", "Baja California Sur", "Tabasco", "Veracruz", "Morelos", "Ciudad de Mexico"]:
                    ax7.annotate(fila["entidad"], (fila["temp_media_c"] + 0.15, fila["tasa_total_log"]), fontsize=8)
        cent = res_u5["centroides"]
        ax7.scatter(cent["temp_media_c"], cent["tasa_total_log"], marker="X", s=200, color="#0F172A", label="Centroides K-Means", zorder=5)
        ax7.set_title("Segmentacion Nacional: Morelos en Zona de Vigilancia Preventiva", fontsize=10.5, fontweight="bold", loc="left")
        ax7.set_xlabel("Temperatura media anual (C)")
        ax7.set_ylabel("Tasa total transformada LOG(1 + Tasa)")
        ax7.legend(frameon=False, fontsize=8, loc="upper left")
        st.pyplot(fig7)
        plt.close(fig7)

    st.markdown("### Matriz de Decision Operativa por Segmento")
    matriz_accion = df_filtrado.groupby(["segmento_riesgo", "accion_estrategica"], as_index=False).agg(
        total_estados=("entidad", "count"),
        casos_acumulados=("total_casos", "sum"),
        tasa_promedio=("tasa_total_100k", "mean"),
        entidades=("entidad", lambda x: ", ".join(x))
    ).round(2)
    st.dataframe(matriz_accion, use_container_width=True, hide_index=True)
