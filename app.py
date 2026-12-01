import streamlit as st
import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA (UNIDAD 6: DASHBOARD EJECUTIVO)
# ==============================================================================
st.set_page_config(
    page_title="Observatorio de Albinismo en México | Proyecto Final",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

plt.style.use('seaborn-v0_8-whitegrid')

# ==============================================================================
# UNIDAD 1 & UNIDAD 3: INGESTA, PRIVACY BY DESIGN Y PIPELINE DE LIMPIEZA
# ==============================================================================
@st.cache_data
def ejecutar_pipeline_datos():
    con = duckdb.connect(database=':memory:')
    con.execute("SELECT setseed(0.42);")

    # 1. Generación de dataset crudo con PII simulada + imperfecciones (N=200)
    con.execute("""
        CREATE TABLE censo_albinismo_raw AS
        -- Grupo 1: Zona Sur/Costera (Alta radiación UV, baja atención) - 70 registros
        SELECT
            'MX-ALB-' || LPAD(CAST(i AS VARCHAR), 4, '0') AS id_interno,
            'CURP900101HMCSRR' || LPAD(CAST(i % 99 AS VARCHAR), 2, '0') AS curp_paciente,
            '55-' || LPAD(CAST(1000 + i AS VARCHAR), 4, '0') || '-' || LPAD(CAST(2000 + i AS VARCHAR), 4, '0') AS telefono_contacto,
            'Sur-Sureste' AS region,
            CASE WHEN random() < 0.08 THEN NULL
                 WHEN random() < 0.04 THEN 68.5 -- Outlier de captura
                 ELSE ROUND(18.0 + (random() * 14.0), 1)
            END AS horas_exposicion_solar_sem,
            ROUND(0.0 + (random() * 2.0), 1) AS consultas_medicas_anuales,
            CASE WHEN i % 2 = 0 THEN 'Programa_Integral_B' ELSE 'Atencion_Tradicional_A' END AS programa_apoyo,
            CASE WHEN i % 2 = 0
                 THEN ROUND(38.0 + (random() * 18.0), 1)
                 ELSE ROUND(62.0 + (random() * 22.0), 1)
            END AS indice_riesgo_dermatologico
        FROM range(1, 71) t(i)

        UNION ALL

        -- Grupo 2: Zona Centro/Metropolitana (Precaución alta, seguimiento constante) - 65 registros
        SELECT
            'MX-ALB-' || LPAD(CAST(i AS VARCHAR), 4, '0') AS id_interno,
            'CURP880512MDFRRL' || LPAD(CAST(i % 99 AS VARCHAR), 2, '0') AS curp_paciente,
            '55-' || LPAD(CAST(3000 + i AS VARCHAR), 4, '0') || '-' || LPAD(CAST(4000 + i AS VARCHAR), 4, '0') AS telefono_contacto,
            'Centro' AS region,
            CASE WHEN random() < 0.06 THEN NULL
                 ELSE ROUND(2.0 + (random() * 5.5), 1)
            END AS horas_exposicion_solar_sem,
            ROUND(6.0 + (random() * 4.0), 1) AS consultas_medicas_anuales,
            CASE WHEN i % 2 = 0 THEN 'Programa_Integral_B' ELSE 'Atencion_Tradicional_A' END AS programa_apoyo,
            CASE WHEN i % 2 = 0
                 THEN ROUND(15.0 + (random() * 12.0), 1)
                 ELSE ROUND(28.0 + (random() * 15.0), 1)
            END AS indice_riesgo_dermatologico
        FROM range(71, 136) t(i)

        UNION ALL

        -- Grupo 3: Zona Norte/Bajío (Exposición moderada, atención esporádica) - 65 registros
        SELECT
            'MX-ALB-' || LPAD(CAST(i AS VARCHAR), 4, '0') AS id_interno,
            'CURP951120HNLGTR' || LPAD(CAST(i % 99 AS VARCHAR), 2, '0') AS curp_paciente,
            '81-' || LPAD(CAST(5000 + i AS VARCHAR), 4, '0') || '-' || LPAD(CAST(6000 + i AS VARCHAR), 4, '0') AS telefono_contacto,
            'Norte-Bajio' AS region,
            ROUND(8.5 + (random() * 6.5), 1) AS horas_exposicion_solar_sem,
            ROUND(2.5 + (random() * 2.5), 1) AS consultas_medicas_anuales,
            CASE WHEN i % 2 = 0 THEN 'Programa_Integral_B' ELSE 'Atencion_Tradicional_A' END AS programa_apoyo,
            CASE WHEN i % 2 = 0
                 THEN ROUND(26.0 + (random() * 14.0), 1)
                 ELSE ROUND(44.0 + (random() * 18.0), 1)
            END AS indice_riesgo_dermatologico
        FROM range(136, 201) t(i);
    """)

    # 1.5 Estrategia Privacy by Design: Enmascaramiento RE2 + Seudonimización Hash (Unidad 1)
    con.execute("""
        CREATE VIEW v_censo_albinismo_seguro AS
        SELECT
            'PAC-' || UPPER(SUBSTR(MD5(id_interno), 1, 8)) AS id_paciente,
            regexp_replace(curp_paciente, '^(.{4}).*(.{2})$', '\\1**********\\2') AS curp_enmascarada,
            regexp_replace(telefono_contacto, '.*(.{4})$', '***-***-\\1') AS telefono_protegido,
            region,
            horas_exposicion_solar_sem,
            consultas_medicas_anuales,
            programa_apoyo,
            indice_riesgo_dermatologico
        FROM censo_albinismo_raw;
    """)

    df_raw_pii = con.execute("SELECT * FROM censo_albinismo_raw").df()

    # 2. Estadísticas descriptivas y detección de anomalías (Unidad 2)
    stats_u2 = con.execute("""
        SELECT
            COUNT(*) AS total_registros,
            COUNT(*) - COUNT(horas_exposicion_solar_sem) AS nulos_detectados,
            ROUND(AVG(horas_exposicion_solar_sem), 2) AS media_cruda,
            ROUND(MEDIAN(horas_exposicion_solar_sem), 2) AS mediana_cruda,
            ROUND(STDDEV(horas_exposicion_solar_sem), 2) AS desv_estandar,
            ROUND(quantile_cont(horas_exposicion_solar_sem, 0.25), 2) AS Q1,
            ROUND(quantile_cont(horas_exposicion_solar_sem, 0.75), 2) AS Q3,
            ROUND(quantile_cont(horas_exposicion_solar_sem, 0.75) - quantile_cont(horas_exposicion_solar_sem, 0.25), 2) AS IQR
        FROM v_censo_albinismo_seguro;
    """).df().iloc[0]

    # 3. Limpieza en DuckDB: Imputación por Mediana + Winsorización (Unidad 3)
    con.execute("""
        CREATE TABLE censo_albinismo_limpio AS
        WITH metricas AS (
            SELECT
                MEDIAN(horas_exposicion_solar_sem) AS med_exp,
                quantile_cont(horas_exposicion_solar_sem, 0.25) AS q1,
                quantile_cont(horas_exposicion_solar_sem, 0.75) AS q3
            FROM v_censo_albinismo_seguro
        ),
        limites AS (
            SELECT
                med_exp,
                (q1 - 1.5 * (q3 - q1)) AS li,
                (q3 + 1.5 * (q3 - q1)) AS ls
            FROM metricas
        ),
        imputado AS (
            SELECT
                r.id_paciente,
                r.curp_enmascarada,
                r.telefono_protegido,
                r.region,
                COALESCE(r.horas_exposicion_solar_sem, l.med_exp) AS exp_imp,
                r.consultas_medicas_anuales,
                r.programa_apoyo,
                r.indice_riesgo_dermatologico,
                l.li,
                l.ls
            FROM v_censo_albinismo_seguro r, limites l
        )
        SELECT
            id_paciente,
            curp_enmascarada,
            telefono_protegido,
            region,
            CASE WHEN region = 'Sur-Sureste' THEN 1 ELSE 0 END AS reg_sur,
            CASE WHEN region = 'Centro' THEN 1 ELSE 0 END AS reg_centro,
            CASE WHEN region = 'Norte-Bajio' THEN 1 ELSE 0 END AS reg_norte,
            ROUND(CASE
                WHEN exp_imp > ls THEN ls
                WHEN exp_imp < li THEN li
                ELSE exp_imp
            END, 2) AS horas_exposicion_limpia,
            consultas_medicas_anuales,
            programa_apoyo,
            indice_riesgo_dermatologico
        FROM imputado;
    """)

    df_clean = con.execute("SELECT * FROM censo_albinismo_limpio").df()
    return df_raw_pii, df_clean, stats_u2

df_raw_pii, df_clean, stats_u2 = ejecutar_pipeline_datos()

# ==============================================================================
# UNIDAD 5: MODELADO NO SUPERVISADO (K-MEANS + COEFICIENTE DE SILUETA)
# ==============================================================================
features = ['horas_exposicion_limpia', 'consultas_medicas_anuales']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clean[features])

k_range = range(2, 7)
silhouettes = []
inertias = []
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    lbls = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_scaled, lbls))

best_k = k_range[int(np.argmax(silhouettes))]
best_sil = max(silhouettes)

kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df_clean['cluster'] = kmeans_final.fit_predict(X_scaled)

resumen_k = df_clean.groupby('cluster').agg(
    pacientes=('id_paciente', 'count'),
    exp_media=('horas_exposicion_limpia', 'mean'),
    cons_media=('consultas_medicas_anuales', 'mean'),
    riesgo_medio=('indice_riesgo_dermatologico', 'mean')
).round(2).reset_index()

def etiquetar_segmento(row):
    if row['exp_media'] >= 17.0:
        return ('Perfil A: Riesgo Crítico UV', 'Brigadas dermatológicas móviles + Bloqueador FPS 50+ gratuito')
    elif row['cons_media'] >= 5.5:
        return ('Perfil B: Prevención Óptima', 'Seguimiento preventivo rutinario y control óptico anual')
    else:
        return ('Perfil C: Vulnerabilidad Intermedia', 'Subsidio de lentes fotocromáticos y telemedicina')

etiquetas = resumen_k.apply(etiquetar_segmento, axis=1)
resumen_k['perfil'] = [e[0] for e in etiquetas]
resumen_k['politica_publica'] = [e[1] for e in etiquetas]

df_clean['perfil'] = df_clean['cluster'].map(dict(zip(resumen_k['cluster'], resumen_k['perfil'])))
df_clean['politica_publica'] = df_clean['cluster'].map(dict(zip(resumen_k['cluster'], resumen_k['politica_publica'])))

centroides_reales = pd.DataFrame(
    scaler.inverse_transform(kmeans_final.cluster_centers_),
    columns=features
)
centroides_reales['cluster'] = range(best_k)
centroides_reales['perfil'] = centroides_reales['cluster'].map(dict(zip(resumen_k['cluster'], resumen_k['perfil'])))

# ==============================================================================
# BARRA LATERAL DE FILTROS INTERACTIVOS (UNIDAD 6)
# ==============================================================================
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/f/fc/Flag_of_Mexico.svg/320px-Flag_of_Mexico.svg.png", width=70)
st.sidebar.title("Filtros de Exploración")
st.sidebar.markdown("Filtra la cohorte epidemiológica en tiempo real:")

regiones_sel = st.sidebar.multiselect(
    "Región Geográfica:",
    options=df_clean['region'].unique(),
    default=list(df_clean['region'].unique())
)

perfiles_sel = st.sidebar.multiselect(
    "Segmento K-Means:",
    options=df_clean['perfil'].unique(),
    default=list(df_clean['perfil'].unique())
)

df_filtrado = df_clean[
    (df_clean['region'].isin(regiones_sel)) &
    (df_clean['perfil'].isin(perfiles_sel))
]

st.sidebar.markdown("---")
st.sidebar.info(
    "**Proyecto Final Integrador (U1–U6)**\n\n"
    "Ing. en Sistemas Computacionales\n"
    "Instituto Tecnológico de Cuautla"
)

# ==============================================================================
# ENCABEZADO Y TARJETAS KPI EJECUTIVAS
# ==============================================================================
st.title("🧬 Observatorio Epidemiológico del Albinismo en México")
st.markdown(
    "**Pipeline Integral de Ciencia de Datos (Unidades 1 a 6):** Ingesta & Privacidad en DuckDB, "
    "Estadística Descriptiva, Limpieza de Datos, Inferencia Clínica y Segmentación K-Means."
)

if df_filtrado.empty:
    st.warning("Selecciona al menos una región y un perfil en la barra lateral para visualizar métricas.")
    st.stop()

# Cálculo de prueba t-Student (Unidad 4) sobre el subconjunto filtrado
grupo_trad = df_filtrado[df_filtrado['programa_apoyo'] == 'Atencion_Tradicional_A']['indice_riesgo_dermatologico']
grupo_prog = df_filtrado[df_filtrado['programa_apoyo'] == 'Programa_Integral_B']['indice_riesgo_dermatologico']

if len(grupo_trad) > 2 and len(grupo_prog) > 2:
    t_stat, p_val = stats.ttest_ind(grupo_trad, grupo_prog, alternative='greater')
    reduccion_riesgo = grupo_trad.mean() - grupo_prog.mean()
    se_diff = np.sqrt((grupo_trad.var(ddof=1)/len(grupo_trad)) + (grupo_prog.var(ddof=1)/len(grupo_prog)))
    ic_low, ic_high = stats.t.interval(0.95, df=len(grupo_trad)+len(grupo_prog)-2, loc=reduccion_riesgo, scale=se_diff)
else:
    t_stat, p_val, reduccion_riesgo, ic_low, ic_high = 0.0, 1.0, 0.0, 0.0, 0.0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Pacientes Analizados", f"{len(df_filtrado)} / {len(df_clean)}", "PII Anonimizada")
col2.metric("Exposición Solar Media", f"{df_filtrado['horas_exposicion_limpia'].mean():.1f} hrs/sem", f"Mediana: {df_filtrado['horas_exposicion_limpia'].median():.1f} hrs")
col3.metric("Calidad Clúster (Silueta)", f"{best_sil:.4f}", f"Óptimo k = {best_k} grupos")
col4.metric("Reducción Riesgo (U4)", f"-{reduccion_riesgo:.1f} pts", f"p-valor: {p_val:.2e}")

st.markdown("---")

# ==============================================================================
# PESTAÑAS ESTRUCTURADAS PARA LA EXPOSICIÓN (UNIDADES 1 A 6)
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 1. Dashboard Ejecutivo & K-Means (U5–U6)",
    "🧪 2. Inferencia Clínica t-Student (U4)",
    "🧹 3. Estadística Descriptiva y Limpieza (U2–U3)",
    "🔒 4. Contexto, Privacidad y DuckDB (U1)"
])

paleta_perfiles = {
    'Perfil A: Riesgo Crítico UV': '#e53935',
    'Perfil B: Prevención Óptima': '#43a047',
    'Perfil C: Vulnerabilidad Intermedia': '#fb8c00'
}

# --- TAB 1: DASHBOARD Y CLUSTERING K-MEANS ---
with tab1:
    st.subheader("Segmentación Inteligente de Políticas Públicas mediante K-Means (Unidad 5)")
    
    c_left, c_right = st.columns([1.4, 1])
    with c_left:
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        for perfil, color in paleta_perfiles.items():
            sub = df_filtrado[df_filtrado['perfil'] == perfil]
            if not sub.empty:
                ax1.scatter(
                    sub['horas_exposicion_limpia'],
                    sub['consultas_medicas_anuales'],
                    label=perfil, color=color, alpha=0.8, edgecolors='k', s=65
                )
        ax1.scatter(
            centroides_reales['horas_exposicion_limpia'],
            centroides_reales['consultas_medicas_anuales'],
            color='#1a237e', marker='X', s=240, edgecolors='white', linewidth=1.5,
            label='Centroides (Paciente Promedio)', zorder=5
        )
        ax1.set_title("Mapa de Clústeres y Centroides en Unidades Reales", fontweight='bold')
        ax1.set_xlabel("Exposición Solar Semanal (Horas)")
        ax1.set_ylabel("Consultas Médicas Especializadas / Año")
        ax1.legend(loc='upper right', fontsize=8.5)
        st.pyplot(fig1)

    with c_right:
        fig2, (ax_codo, ax_sil) = plt.subplots(2, 1, figsize=(6, 5))
        ax_codo.plot(list(k_range), inertias, marker='o', color='#00897b', linewidth=2)
        ax_codo.set_title("Método del Codo (Inercia)", fontsize=10, fontweight='bold')
        ax_codo.set_ylabel("Inercia")

        ax_sil.plot(list(k_range), silhouettes, marker='s', color='#d81b60', linewidth=2)
        ax_sil.axvline(best_k, color='gray', linestyle='--', label=f'Óptimo k={best_k}')
        ax_sil.set_title("Validación por Coeficiente de Silueta", fontsize=10, fontweight='bold')
        ax_sil.set_xlabel("Número de Clústeres (k)")
        ax_sil.set_ylabel("Silueta")
        ax_sil.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig2)

    st.markdown("### Tabla Ejecutiva de Asignación de Políticas Públicas")
    st.dataframe(
        resumen_k[['cluster', 'perfil', 'pacientes', 'exp_media', 'cons_media', 'riesgo_medio', 'politica_publica']],
        use_container_width=True,
        hide_index=True
    )

# --- TAB 2: ANÁLISIS INFERENCIAL (UNIDAD 4) ---
with tab2:
    st.subheader("Evaluación Experimental del Programa Integral de Fotoprotección (Unidad 4)")
    st.markdown(
        "Contraste de hipótesis unilateral para muestras independientes ($\\alpha = 0.05$) comparando el "
        "**Índice de Riesgo Dermatológico** entre pacientes bajo **Atención Tradicional (A)** vs. **Programa Integral (B)**:\n"
        "- $H_0: \\mu_A - \\mu_B \\le 0$ (El programa integral no reduce el riesgo dermatológico)\n"
        "- $H_1: \\mu_A - \\mu_B > 0$ (El programa integral reduce significativamente el riesgo)"
    )

    col_inf1, col_inf2 = st.columns([1.2, 1])
    with col_inf1:
        fig3, ax3 = plt.subplots(figsize=(7, 4.5))
        sns.boxplot(
            data=df_filtrado,
            x='programa_apoyo',
            y='indice_riesgo_dermatologico',
            palette={'Atencion_Tradicional_A': '#ef5350', 'Programa_Integral_B': '#26a69a'},
            ax=ax3
        )
        ax3.set_title("Distribución del Índice de Riesgo por Tipo de Programa", fontweight='bold')
        ax3.set_xlabel("Modalidad de Atención")
        ax3.set_ylabel("Índice de Riesgo Dermatológico (0–100)")
        st.pyplot(fig3)

    with col_inf2:
        st.markdown("#### Resultados del Contraste Estadístico")
        st.write(f"- **Media Atención Tradicional (A):** `{grupo_trad.mean():.2f}` pts")
        st.write(f"- **Media Programa Integral (B):** `{grupo_prog.mean():.2f}` pts")
        st.write(f"- **Reducción neta promedio:** `{reduccion_riesgo:.2f}` pts")
        st.write(f"- **Estadístico t-Student:** `{t_stat:.4f}`")
        st.write(f"- **Valor-p unilateral:** `{p_val:.4e}`")
        st.write(f"- **IC 95% de reducción:** `[{ic_low:.2f}, {ic_high:.2f}]` pts")

        if p_val < 0.05:
            st.success(
                "**Veredicto Estadístico:** Dado que $p < 0.05$, se rechaza $H_0$. Existe evidencia "
                "estadísticamente significativa para escalar el Programa Integral a nivel nacional."
            )
        else:
            st.warning("No se cuenta con evidencia suficiente para rechazar $H_0$ en este filtro.")

# --- TAB 3: ESTADÍSTICA DESCRIPTIVA Y LIMPIEZA (UNIDADES 2 Y 3) ---
with tab3:
    st.subheader("Auditoría de Calidad de Datos: Antes vs. Después de Limpieza (Unidades 2 y 3)")
    
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Valores Nulos Imputados", int(stats_u2['nulos_detectados']), "Imputación por Mediana")
    m2.metric("Media Cruda vs. Mediana", f"{stats_u2['media_cruda']} hrs", f"Mediana: {stats_u2['mediana_cruda']} hrs")
    m3.metric("Rango Intercuartílico (IQR)", f"{stats_u2['IQR']} hrs", f"Q1={stats_u2['Q1']} | Q3={stats_u2['Q3']}")
    m4.metric("Límite Superior Tukey", f"{stats_u2['Q3'] + 1.5*stats_u2['IQR']:.2f} hrs", "Winsorización aplicada")

    fig4, (ax_raw, ax_clean) = plt.subplots(1, 2, figsize=(12, 4))
    sns.boxplot(x=df_raw_pii['horas_exposicion_solar_sem'].dropna(), color='#ffa726', ax=ax_raw)
    ax_raw.set_title("Antes (U2): Datos Crudos con Outliers", fontweight='bold')
    ax_raw.set_xlabel("Exposición Solar Semanal (Horas)")

    sns.boxplot(x=df_clean['horas_exposicion_limpia'], color='#42a5f5', ax=ax_clean)
    ax_clean.set_title("Después (U3): Datos Limpios (Winsorizados)", fontweight='bold')
    ax_clean.set_xlabel("Exposición Solar Limpia (Horas)")
    plt.tight_layout()
    st.pyplot(fig4)

# --- TAB 4: SITUACIÓN, PRIVACIDAD Y DUCKDB (UNIDAD 1) ---
with tab4:
    st.subheader("Contexto Epidemiológico y Estrategia Privacy by Design (Unidad 1)")
    st.markdown("""
    * **Situación en México:** Los censos de población del INEGI no desagregan de manera aislada el albinismo, integrándolo dentro de discapacidad visual general. La prevalencia estimada es de **1 caso por cada 17,000 a 20,000 habitantes**, con mayor vulnerabilidad dermatológica y visual en zonas de alta radiación UV (Sur-Sureste).
    * **Estrategia de Privacidad de Datos (LFPDPPP / GDPR):** Al tratarse de datos clínicos sensibles, se implementó *Privacy by Design* en la ingesta mediante **DuckDB**:
      1. **Seudonimización criptográfica:** Transformación del identificador interno mediante hash `MD5` (`PAC-XXXXXXXX`).
      2. **Enmascaramiento destructivo (RE2):** Uso de expresiones regulares (`regexp_replace`) para ocultar caracteres centrales de la **CURP** (`CURP**********01`) y el **teléfono** (`***-***-2001`) antes de exponer los datos al análisis.
    """)

    st.markdown("#### Auditoría de Anonimización (Muestra de 5 Registros: Crudo vs. Protegido)")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.caption("🔴 Tabla Cruda Interna (Acceso Restringido - PII Expuesta)")
        st.dataframe(df_raw_pii[['id_interno', 'curp_paciente', 'telefono_contacto', 'region']].head(5), use_container_width=True, hide_index=True)
    with col_p2:
        st.caption("🟢 Vista Analítica Segura (Privacy by Design - Enmascarada)")
        st.dataframe(df_clean[['id_paciente', 'curp_enmascarada', 'telefono_protegido', 'region']].head(5), use_container_width=True, hide_index=True)

    st.markdown("#### Dataset Final Procesado y Anonimizado")
    st.dataframe(df_filtrado, use_container_width=True)
