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

# Estilos CSS para mejorar la presentación de tablas y advertencias
st.markdown("""
    <style>
    .stTabs [data-baseweb="tab-list"] { gap: 10px; }
    .stTabs [data-baseweb="tab"] { height: 50px; white-space: pre-wrap; background-color: #f0f2f6; border-radius: 4px 4px 0px 0px; padding: 10px; }
    .stTabs [aria-selected="true"] { background-color: #1f77b4 !important; color: white !important; }
    </style>
""", unsafe_html=True)

# ---------------------------------------------------------
# CLASE DE PROGRAMACIÓN ORIENTADA A OBJETOS (POO)
# ---------------------------------------------------------
class DataAnalyzer:
    """
    Clase encargada de encapsular las operaciones de análisis exploratorio,
    clasificación de variables y lógicas de visualización.
    """
    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe

    def obtener_info_general(self):
        """Retorna tipos de datos y conteo de nulos simulando el comportamiento de .info()"""
        info_df = pd.DataFrame({
            'Tipo de Dato': self.df.dtypes.astype(str),
            'Valores No Nulos': self.df.notnull().sum(),
            'Valores Nulos': self.df.isnull().sum()
        })
        return info_df

    def clasificar_variables(self):
        """Función personalizada para clasificar de manera inequívoca las variables"""
        numericas = self.df.select_dtypes(include=[np.number]).columns.tolist()
        categoricas = self.df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
        return numericas, categoricas

    def obtener_descriptivos(self):
        """Retorna estadísticas descriptivas completas de las numéricas"""
        return self.df.describe().T

    def analizar_faltantes(self):
        """Calcula el volumen y porcentaje de valores nulos por columna"""
        total_nulos = self.df.isnull().sum()
        porcentaje_nulos = (total_nulos / len(self.df)) * 100
        faltantes_df = pd.DataFrame({'Nulos': total_nulos, 'Porcentaje (%)': porcentaje_nulos})
        return faltantes_df

# ---------------------------------------------------------
# INTERFAZ DE USUARIO - STREAMLIT APP
# ---------------------------------------------------------

# Menú de Navegación Lateral (Sidebar Menu)
st.sidebar.title("📌 Menú Principal")
opcion_modulo = st.sidebar.radio(
    "Seleccione un módulo para navegar:",
    ["Módulo 1: Home", "Módulo 2: Carga de Datos", "Módulo 3: Análisis Exploratorio (EDA)"]
)

# Inicialización segura de la variable de sesión para el dataset
if 'dataset' not in st.session_state:
    st.session_state['dataset'] = None

# =========================================================
# MÓDULO 1: HOME (PRESENTACIÓN DEL PROYECTO)
# =========================================================
if opcion_modulo == "Módulo 1: Home":
    st.title("📊 Herramienta Interactiva de Análisis - Dataset BankMarketing")
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("💡 Objetivo del Análisis")
        st.write(
            "Esta aplicación interactiva ha sido diseñada exclusivamente para ejecutar un "
            "Análisis Exploratorio de Datos (EDA) robusto sobre los resultados de las últimas campañas "
            "de marketing directo de la institución financiera. El fin estratégico es identificar "
            "los comportamientos, patrones y perfiles de clientes que maximizan la conversión, "
            "permitiendo contrarrestar de manera informada la reciente caída de efectividad (del 12% al 8%)."
        )
        
        st.subheader("📁 Contexto y Estructura del Dataset")
        st.write(
            "El archivo contiene registros analíticos de contactos directos (generalmente llamadas telefónicas) "
            "con clientes, incluyendo perfiles sociodemográficos (edad, trabajo, estado civil), indicadores "
            "económicos del entorno (Euribor, IPC, tasas de variación de empleo) y la variable objetivo 'y' "
            "que determina la suscripción definitiva de un depósito a plazo fijo."
        )
        
        st.subheader("🛠️ Tecnologías y Herramientas Utilizadas")
        st.markdown("- **Lenguaje Core:** Python 3\\n- **Framework Web Interactivo:** Streamlit\\n- **Procesamiento de Datos:** Pandas & NumPy\\n- **Motor de Visualización:** Matplotlib & Seaborn")

    with col2:
        st.info("### 👤 Datos del Autor")
        st.markdown("**Nombre Completo:** [Tu Nombre Completo]")
        st.markdown("**Curso / Especialización:** Python for Analytics")
        st.markdown("**Año de Ejecución:** 2026")
        
        st.warning(
            "**⚠️ Nota de Negocio:**\\n\\n"
            "El presente producto analítico está orientado a la generación de insights para "
            "la toma de decisiones estratégicas corporativas. No abarca el entrenamiento de modelos de Machine Learning."
        )

# =========================================================
# MÓDULO 2: CARGA DEL DATASET
# =========================================================
elif opcion_modulo == "Módulo 2: Carga de Datos":
    st.title("📥 Gestión y Carga del Dataset")
    st.markdown("---")
    
    st.write("Cargue el archivo en formato `.csv` provisto por el área comercial para inicializar los módulos de análisis.")
    
    archivo_cargado = st.file_uploader("Seleccione el archivo BankMarketing.csv", type=["csv"])
    
    if archivo_cargado is not None:
        try:
            df_input = pd.read_csv(archivo_cargado)
            st.session_state['dataset'] = df_input
            st.success("✅ ¡El archivo fue cargado y validado correctamente en la sesión actual!")
            
            col_dim1, col_dim2 = st.columns(2)
            with col_dim1:
                st.metric(label="Total de Registros (Filas)", value=f"{df_input.shape[0]:,}")
            with col_dim2:
                st.metric(label="Total de Variables (Columnas)", value=df_input.shape[1])
                
            st.markdown("### 🔍 Vista Previa de los Datos (Primeras filas)")
            st.dataframe(df_input.head(10), use_container_width=True)
            
        except Exception as e:
            st.error(f"Error al procesar el archivo de datos: {e}")
    else:
        if st.session_state['dataset'] is not None:
            st.info("ℹ️ Un archivo ya se encuentra en la memoria global del sistema. Puede proceder al EDA o cargar uno nuevo.")
            if st.checkbox("Ver vista previa del archivo actual"):
                st.dataframe(st.session_state['dataset'].head(5), use_container_width=True)
        else:
            st.warning("⚠️ Esperando la carga del archivo. Los componentes de análisis del menú permanecerán bloqueados hasta cumplir esta acción.")

# =========================================================
# MÓDULO 3: ANÁLISIS EXPLORATORIO DE DATOS (EDA)
# =========================================================
elif opcion_modulo == "Módulo 3: Análisis Exploratorio (EDA)":
    st.title("🔬 Core Analítico: Exploración de Datos Interactiva")
    st.markdown("---")
    
    # CONTROL CRÍTICO: Validar que el archivo exista en la sesión antes de hacer nada
    if st.session_state['dataset'] is None:
        st.error("🚫 Acceso Denegado. No se han detectado datos activos. Regrese al 'Módulo 2: Carga de Datos' y suba el archivo .csv antes de continuar.")
    else:
        df_activo = st.session_state['dataset']
        
        # Inicialización de la clase analítica de POO
        analyzer = DataAnalyzer(df_activo)
        num_cols, cat_cols = analyzer.clasificar_variables()
        
        # Pestañas del EDA bien estructuradas
        tab_estructura, tab_descriptivo, tab_univariado, tab_bivariado, tab_dinamico, tab_conclusiones = st.tabs([
            "📋 1-2. Estructura & Variables", 
            "🔢 3-4. Estadísticas & Vacíos", 
            "📊 5-6. Distribuciones Univariadas", 
            "📈 7-8. Análisis Bivariado vs Éxito",
            "🎛️ 9. Filtros Dinámicos",
            "🏆 10. Hallazgos & Conclusiones"
        ])
        
        # -------------------------------------------------
        # TAB 1: ESTRUCTURA Y CLASIFICACIÓN DE VARIABLES
        # -------------------------------------------------
        with tab_estructura:
            st.header("Ítem 1: Información General del Dataset")
            st.dataframe(analyzer.obtener_info_general(), use_container_width=True)
            
            st.markdown("---")
            st.header("Ítem 2: Clasificación de Variables Detectadas")
            
            col_cat1, col_cat2 = st.columns(2)
            with col_cat1:
                st.subheader(f"🔢 Numéricas ({len(num_cols)})")
                st.write(", ".join(num_cols) if num_cols else "Ninguna")
            with col_cat2:
                st.subheader(f"🔤 Categóricas ({len(cat_cols)})")
                st.write(", ".join(cat_cols) if cat_cols else "Ninguna")

        # -------------------------------------------------
        # TAB
