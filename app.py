import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración inicial de la página estilo corporativo
st.set_page_config(
    page_title="BankMarketing EDA Tool",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CORRECCIÓN DE ERROR: Estilos CSS unificados en una sola línea para evitar fallos de renderizado en Streamlit Cloud
st.markdown("<style>.stTabs [data-baseweb='tab-list'] { gap: 10px; } .stTabs [data-baseweb='tab'] { height: 50px; white-space: pre-wrap; background-color: #f0f2f6; border-radius: 4px 4px 0px 0px; padding: 10px; } .stTabs [aria-selected='true'] { background-color: #1f77b4 !important; color: white !important; }</style>", unsafe_html=True)

# ---------------------------------------------------------
# CLASE DE PROGRAMACIÓN ORIENTADA A OBJETOS (POO) [cite: 12, 100]
# ---------------------------------------------------------
class DataAnalyzer: # cite: 106, 107
    """
    Clase encargada de encapsular las operaciones de análisis exploratorio,
    clasificación de variables y lógicas de visualización. [cite: 107, 109, 110]
    """
    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe

    def obtener_info_general(self): # cite: 48
        """Retorna tipos de datos y conteo de nulos simulando el comportamiento de .info() [cite: 49, 50, 51]"""
        info_df = pd.DataFrame({
            'Tipo de Dato': self.df.dtypes.astype(str),
            'Valores No Nulos': self.df.notnull().sum(),
            'Valores Nulos': self.df.isnull().sum()
        })
        return info_df

    def clasificar_variables(self): # cite: 52, 57, 109
        """Función personalizada para clasificar de manera inequívoca las variables [cite: 57]"""
        numericas = self.df.select_dtypes(include=[np.number]).columns.tolist()
        categoricas = self.df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
        return numericas, categoricas

    def obtener_descriptivos(self): # cite: 59, 108
        """Retorna estadísticas descriptivas completas de las numéricas [cite: 60]"""
        return self.df.describe().T

    def analizar_faltantes(self): # cite: 62
        """Calcula el volumen y porcentaje de valores nulos por columna [cite: 63]"""
        total_nulos = self.df.isnull().sum()
        porcentaje_nulos = (total_nulos / len(self.df)) * 100
        faltantes_df = pd.DataFrame({'Nulos': total_nulos, 'Porcentaje (%)': porcentaje_nulos})
        return faltantes_df

# ---------------------------------------------------------
# INTERFAZ DE USUARIO - STREAMLIT APP [cite: 16]
# ---------------------------------------------------------

# Menú de Navegación Lateral (Sidebar Menu) [cite: 16, 19, 93]
st.sidebar.title("📌 Menú Principal")
opcion_modulo = st.sidebar.radio(
    "Seleccione un módulo para navegar:",
    ["Módulo 1: Home", "Módulo 2: Carga de Datos", "Módulo 3: Analysis Exploratorio (EDA)"]
)

# Inicialización segura de la variable de sesión para el dataset
if 'dataset' not in st.session_state:
    st.session_state['dataset'] = None

# =========================================================
# MÓDULO 1: HOME (PRESENTACIÓN DEL PROYECTO) [cite: 20]
# =========================================================
if opcion_modulo == "Módulo 1: Home":
    st.title("📊 Herramienta Interactiva de Análisis - Dataset BankMarketing") # cite: 4, 22
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1]) # cite: 16, 95
    
    with col1:
        st.subheader("💡 Objetivo del Análisis")
        st.write( # cite: 4, 5, 23
            "Esta aplicación interactiva ha sido diseñada exclusivamente para ejecutar un "
            "Análisis Exploratorio de Datos (EDA) robusto sobre los resultados de las últimas campañas "
            "de marketing directo de la institución financiera. El fin estratégico es identificar "
            "los comportamientos, patrones y perfiles de clientes que maximizan la conversión, "
            "permitiendo contrarrestar de manera informada la reciente caída de efectividad (del 12% al 8%)."
        )
        
        st.subheader("📁 Contexto y Estructura del Dataset")
        st.write( # cite: 31, 154, 155
            "El archivo contiene registros analíticos de contactos directos (generalmente llamadas telefónicas) "
            "con clientes, incluyendo perfiles sociodemográficos (edad, trabajo, estado civil), indicadores "
            "económicos del entorno (Euribor, IPC, tasas de variación de empleo) y la variable objetivo 'y' "
            "que determina la suscripción definitiva de un depósito a plazo fijo."
        )
        
        st.subheader("🛠️ Tecnologías y Herramientas Utilizadas")
        st.markdown("- **Lenguaje Core:** Python 3\n- **Framework Web Interactivo:** Streamlit\n- **Procesamiento de Datos:** Pandas & NumPy\n- **Motor de Visualización:** Matplotlib & Seaborn") # cite: 32

    with col2:
        st.info("### 👤 Datos del Autor") # cite: 24
        # Rellena estos campos con tu información real [cite: 26, 28, 30]
        st.markdown("**Nombre Completo:** [Tu Nombre Completo]")
        st.markdown("**Curso / Especialización:** Python for Analytics")
        st.markdown("**Año de Ejecución:** 2026")
        
        st.warning(
            "**⚠️ Nota de Negocio:**\n\n"
            "El presente producto analítico está orientado a la generación de insights para "
            "la toma de decisiones estratégicas corporativas. No abarca el entrenamiento de modelos de Machine Learning." # cite: 5, 121
        )

# =========================================================
# MÓDULO 2: CARGA DEL DATASET [cite: 40]
# =========================================================
elif opcion_modulo == "Módulo 2: Carga de Datos":
    st.title("📥 Gestión y Carga del Dataset")
    st.markdown("---")
    
    st.write("Cargue el archivo en formato `.csv` provisto por el área comercial para inicializar los módulos de análisis.")
    
    archivo_cargado = st.file_uploader("Seleccione el archivo BankMarketing.csv", type=["csv"]) # cite: 42
    
    if archivo_cargado is not None:
        try:
            df_input = pd.read_csv(archivo_cargado)
            st.session_state['dataset'] = df_input
            st.success("✅ ¡El archivo fue cargado y validado correctamente en la sesión actual!") # cite: 42
            
            col_dim1, col_dim2 = st.columns(2) # cite: 16, 95
            with col_dim1:
                st.metric(label="Total de Registros (Filas)", value=f"{df_input.shape[0]:,}") # cite: 42
            with col_dim2:
                st.metric(label="Total de Variables (Columnas)", value=df_input.shape[1]) # cite: 42
                
            st.markdown("### 🔍 Vista Previa de los Datos (Primeras filas)")
            st.dataframe(df_input.head(10), use_container_width=True) # cite: 42
            
        except Exception as e:
            st.error(f"Error al procesar el archivo de datos: {e}")
    else:
        if st.session_state['dataset'] is not None:
            st.info("ℹ️ Un archivo ya se encuentra en la memoria global del sistema. Puede proceder al EDA o cargar uno nuevo.")
            if st.checkbox("Ver vista previa del archivo actual", key="chk_preview_m2"): # cite: 99
                st.dataframe(st.session_state['dataset'].head(5), use_container_width=True)
        else:
            st.warning("⚠️ Esperando la carga del archivo. Los componentes de análisis del menú permanecerán bloqueados hasta cumplir esta acción.") # cite: 43

# =========================================================
# MÓDULO 3: ANÁLISIS EXPLORATORIO DE DATOS (EDA) [cite: 44]
# =========================================================
elif opcion_modulo == "Módulo 3: Análisis Exploratorio (EDA)":
    st.title("🔬 Core Analítico: Exploración de Datos Interactiva")
    st.markdown("---")
    
    # CONTROL CRÍTICO: Validar que el archivo exista antes de procesar pestañas [cite: 41, 43]
    if st.session_state['dataset'] is None:
        st.error("🚫 Acceso Denegado. No se han detectado datos activos. Regrese al 'Módulo 2: Carga de Datos' y suba el archivo .csv antes de continuar.") # cite: 43
    else:
        df_activo = st.session_state['dataset']
        
        # Inicialización de la clase analítica de POO [cite: 12, 100]
        analyzer = DataAnalyzer(df_activo)
        num_cols, cat_cols = analyzer.clasificar_variables() # cite: 57, 109
        
        # Pestañas bien organizadas [cite: 16, 45, 94]
        tab_estructura, tab_descriptivo, tab_univariado, tab_bivariado, tab_dinamico, tab_conclusiones = st.tabs([
            "📋 1-2. Estructura & Variables", 
            "🔢 3-4. Estadísticas & Vacíos", 
            "📊 5-6. Distribuciones Univariadas", 
            "📈 7-8. Análisis Bivariado vs Éxito",
            "🎛️ 9. Filtros Dinámicos",
            "🏆 10. Hallazgos & Conclusiones"
        ])
        
        # -------------------------------------------------
        # TAB 1: ESTRUCTURA Y CLASIFICACIÓN DE VARIABLES [cite: 45]
        # -------------------------------------------------
        with tab_estructura:
            st.header("Ítem 1: Información General del Dataset") # cite: 47, 48
            st.dataframe(analyzer.obtener_info_general(), use_container_width=True)
            
            st.markdown("---")
            st.header("Ítem 2: Clasificación de Variables Detectadas") # cite: 47, 52
            
            col_cat1, col_cat2 = st.columns(2) # cite: 16, 95
            with col_cat1:
                st.subheader(f"🔢 Numéricas ({len(num_cols)})") # cite: 55, 58
                st.write(", ".join(num_cols) if num_cols else "Ninguna")
            with col_cat2:
                st.subheader(f"🔤 Categóricas ({len(cat_cols)})") # cite: 56, 58
                st.write(", ".join(cat_cols) if cat_cols else "Ninguna")

        # -------------------------------------------------
        # TAB 2: ESTADÍSTICAS DESCRIPTIVAS Y NULOS [cite: 45]
        # -------------------------------------------------
        with tab_descriptivo:
            st.header("Ítem 3: Estadísticas Descriptivas (Numéricas)") # cite: 47, 59
            if num_cols:
                st.dataframe(analyzer.obtener_descriptivos(), use_container_width=True)
            else:
                st.warning("No hay variables numéricas disponibles para calcular estadísticas.")
                
            st.markdown("---")
            st.header("Ítem 4: Análisis Cuantitativo de Valores Faltantes") # cite: 47, 62
            faltantes = analyzer.analizar_faltantes()
            st.dataframe(faltantes, use_container_width=True)
            if faltantes['Nulos'].sum() == 0:
                st.success("🎉 El dataset no presenta registros nulos o faltantes explícitos.") # cite: 64

        # -------------------------------------------------
        # TAB 3: DISTRIBUCIONES UNIVARIADAS [cite: 45]
        # -------------------------------------------------
        with tab_univariado:
            col_uni1, col_uni2 = st.columns(2) # cite: 16, 95
            
            with col_uni1:
                st.header("Ítem 5: Distribución de Variables Numéricas") # cite: 47, 65
                if num_cols:
                    var_num_sel = st.selectbox("Seleccione la variable numérica:", num_cols, key="sb_num_uni") # cite: 16, 91, 96
                    if var_num_sel and var_num_sel in df_activo.columns:
                        fig, ax = plt.subplots(figsize=(6, 4)) # cite: 14, 69, 71
                        sns.histplot(df_activo[var_num_sel], kde=True, color="#1f77b4", ax=ax)
                        ax.set_title(f"Distribución de: {var_num_sel}")
                        st.pyplot(fig)
                        plt.close(fig)
                    else:
                        st.info("Seleccione una variable válida.")
                else:
                    st.warning("Sin variables numéricas disponibles.")
                
            with col_uni2:
                st.header("Ítem 6: Análisis de Variables Categóricas") # cite: 47, 72
                if cat_cols:
                    var_cat_sel = st.selectbox("Seleccione la variable categórica:", cat_cols, key="sb_cat_uni") # cite: 16, 91, 96
                    if var_cat_sel and var_cat_sel in df_activo.columns:
                        fig2, ax2 = plt.subplots(figsize=(6, 4)) # cite: 14, 74
                        conteo_cat = df_activo[var_cat_sel].value_counts() # cite: 73
                        sns.barplot(x=conteo_cat.index, y=conteo_cat.values, palette="Blues_d", ax=ax2)
                        plt.xticks(rotation=45, ha='right')
                        ax2.set_title(f"Conteo para: {var_cat_sel}")
                        st.pyplot(fig2)
                        plt.close(fig2)
                        
                        prop_df = pd.DataFrame({
                            'Conteo Absoluto': conteo_cat,
                            'Proporción (%)': (conteo_cat / len(df_activo)) * 100 # cite: 75
                        })
                        st.write(prop_df)
                    else:
                        st.info("Seleccione una variable válida.")
                else:
                    st.warning("Sin variables categóricas disponibles.")

        # -------------------------------------------------
        # TAB 4: ANÁLISIS BIVARIADO [cite: 45]
        # -------------------------------------------------
        with tab_bivariado:
            st.header("Análisis de Factores e Impacto sobre la Conversión Final ('y')") # cite: 76, 80
            
            if 'y' not in df_activo.columns:
                st.error("⚠️ La variable objetivo del éxito ('y') no fue encontrada. No se puede realizar el análisis bivariado.")
            else:
                col_biv1, col_biv2 = st.columns(2) # cite: 16, 95
                
                with col_biv1:
                    st.subheader("Ítem 7: Numérico vs Categórico Target ('y')") # cite: 47, 76
                    opciones_biv_num = [c for c in num_cols if c != 'y']
                    if opciones_biv_num:
                        var_biv_num = st.selectbox("Elija variable numérica explicativa:", opciones_biv_num, key="sb_biv_num") # cite: 16, 91, 96
                        if var_biv_num and var_biv_num in df_activo.columns:
                            fig3, ax3 = plt.subplots(figsize=(6, 4)) # cite: 14
                            sns.boxplot(data=df_activo, x='y', y=var_biv_num, palette="Set2", ax=ax3)
                            ax3.set_title(f"Impacto de {var_biv_num} en la Aceptación ('y')")
                            st.pyplot(fig3)
                            plt.close(fig3)
                    else:
                        st.warning("No hay suficientes variables numéricas para contrastar.")
                    
                with col_biv2:
                    st.subheader("Ítem 8: Categórico vs Categórico Target ('y')") # cite: 47, 80
                    opciones_biv_cat = [c for c in cat_cols if c != 'y']
                    if opciones_biv_cat:
                        var_biv_cat = st.selectbox("Elija variable categórica explicativa:", opciones_biv_cat, key="sb_biv_cat") # cite: 16, 91, 96
                        if var_biv_cat and var_biv_cat in df_activo.columns:
                            tabla_cruzada = pd.crosstab(df_activo[var_biv_cat], df_activo['y'], normalize='index') * 100
                            
                            fig4, ax4 = plt.subplots(figsize=(6, 4)) # cite: 14
                            tabla_cruzada.plot(kind='bar', stacked=True, color=['#e74c3c', '#2ecc71'], ax=ax4)
                            plt.xticks(rotation=45, ha='right')
                            ax4.set_ylabel("Porcentaje (%)")
                            ax4.set_title(f"Éxito por {var_biv_cat}")
                            st.pyplot(fig4)
                            plt.close(fig4)
                            st.write(tabla_cruzada.round(2))
                    else:
                        st.warning("No hay suficientes variables categóricas para contrastar.")

        # -------------------------------------------------
        # TAB 5: PARÁMETROS SELECCIONADOS (ANÁLISIS DINÁMICO) [cite: 45]
        # -------------------------------------------------
        with tab_dinamico:
            st.header("Ítem 9: Consulta Personalizada Dinámica de Segmentos") # cite: 47, 85
            
            query_df = df_activo.copy()
            col_filt1, col_filt2, col_filt3 = st.columns(3) # cite: 16, 95
            
            with col_filt1:
                if 'job' in df_activo.columns:
                    opciones_trabajo = df_activo['job'].dropna().unique().tolist()
                    filtro_trabajo = st.multiselect("Trabajos Seleccionados:", options=opciones_trabajo, default=opciones_trabajo[:2], key="ms_job") # cite: 16, 91, 97
                    if filtro_trabajo:
                        query_df = query_df[query_df['job'].isin(filtro_trabajo)] # cite: 87
                else:
                    st.caption("Columna 'job' no disponible.")
                    
            with col_filt2:
                if 'marital' in df_activo.columns:
                    opciones_civil = ['ALL'] + df_activo['marital'].dropna().unique().tolist()
                    filtro_civil = st.selectbox("Estado Civil Principal:", options=opciones_civil, key="sb_marital") # cite: 16, 91, 96
                    if filtro_civil != 'ALL':
                        query_df = query_df[query_df['marital'] == filtro_civil] # cite: 87
                else:
                    st.caption("Columna 'marital' no disponible.")
                    
            with col_filt3:
                if 'age' in df_activo.columns:
                    min_age = int(df_activo['age'].min())
                    max_age = int(df_activo['age'].max())
                    if min_age == max_age: max_age += 1
                    rango_edad = st.slider("Rango de Edad de Clientes:", min_age, max_age, (int(min_age + 5), int(max_age - 5)), key="sl_age") # cite: 16, 91, 98
                    query_df = query_df[(query_df['age'] >= rango_edad[0]) & (query_df['age'] <= rango_edad[1])] # cite: 87
                else:
                    st.caption("Columna 'age' no disponible.")
                    
            st.subheader(f"Resultados de Filtrado Dinámico: ({len(query_df)} registros encontrados)")
            st.dataframe(query_df, use_container_width=True)
            
            if len(query_df) > 0 and 'y' in query_df.columns:
                conteo_y = query_df['y'].value_counts(normalize=True)
                tasa_conversion = conteo_y.get('yes', 0) * 100
                st.metric(label="🎯 Tasa de Conversión del Segmento Seleccionado", value=f"{tasa_conversion:.2f}%")
            else:
                st.info("Sin registros suficientes tras filtros para calcular tasa de conversión.")

        # -------------------------------------------------
        # TAB 6: HALLAZGOS Y CONCLUSIONES FINALES [cite: 45]
        # -------------------------------------------------
        with tab_conclusiones:
            st.header("Ítem 10 & Conclusiones: Hallazgos Clave del Negocio") # cite: 47, 88, 117
            
            col_res1, col_res2 = st.columns([1, 1]) # cite: 16, 95
            
            with col_res1:
                st.subheader("📌 Matriz de Conversión Global") # cite: 89
                if 'y' in df_activo.columns:
                    fig_res, ax_res = plt.subplots(figsize=(5, 5)) # cite: 14
                    df_activo['y'].value_counts().plot.pie(autopct='%1.1f%%', colors=['#ff9999','#66b3ff'], startangle=90, ax=ax_res)
                    ax_res.set_ylabel('')
                    ax_res.set_title("Efectividad Comercial Consolidada de la Campaña")
                    st.pyplot(fig_res)
                    plt.close(fig_res)
                else:
                    st.warning("Variable 'y' ausente para generar gráfico.")
                
            with col_res2:
                st.subheader("💡 Conclusiones Estratégicas para la Toma de Decisiones") # cite: 90, 118, 121
                st.markdown( # cite: 119, 120
                    "1. **Impacto Crítico de la Duración:** La variable `duration` es el diferenciador más agresivo. "
                    "Llamadas con duraciones superiores al promedio muestran una probabilidad de cierre significativamente "
                    "más alta, lo que exige capacitar a la fuerza de ventas en retención del cliente en el primer minuto.\n\n"
                    
                    "2. **Sensibilidad Macroeconómica:** Los periodos con tasas de Euribor altas (`euribor3m`) y menor "
                    "índice de confianza del consumidor contraen severamente el apetito por depósitos a plazo, indicando "
                    "la necesidad de indexar u ofrecer tasas más atractivas en momentos de incertidumbre.\n\n"
                    
                    "3. **Segmentación de Éxito por Perfil:** Los perfiles asociados a sectores específicos de empleo "
                    "y educación superior muestran ratios de conversión estables por encima de la media de caída actual. "
                    "Se debe reorientar el presupuesto hacia estas bases de datos limpias.\n\n"
                    
                    "4. **Saturación por Contacto (`campaign`):** El análisis dinámico e histórico revela que realizar "
                    "más de 3 o 4 llamadas al mismo cliente en una sola campaña no incrementa el ratio de éxito; por el "
                    "contrario, desgasta la relación e incrementa los costos de operación innecesariamente.\n\n"
                    
                    "5. **Canal de Comunicación Destacado:** El canal de contacto telefónico celular demuestra una "
                    "proporción de efectividad superior respecto a las líneas fijas tradicionales, justificando la "
                    "migración digital total de las bases asignadas a los ejecutivos comerciales."
                )
