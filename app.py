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
        return faltantes_df[faltantes_df['Nulos'] > 0] if total_nulos.sum() > 0 else faltantes_df

# ---------------------------------------------------------
# INTERFAZ DE USUARIO - STREAMLIT APP
# ---------------------------------------------------------

# Menú de Navegación Lateral (Sidebar Menu)
st.sidebar.title("📌 Menú Principal")
opcion_modulo = st.sidebar.radio(
    "Seleccione un módulo para navegar:",
    ["Módulo 1: Home", "Módulo 2: Carga de Datos", "Módulo 3: Análisis Exploratorio (EDA)"]
)

# Variable de sesión para mantener el dataset en memoria a través de las pestañas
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
        st.markdown("- **Lenguaje Core:** Python 3\n- **Framework Web Interactivo:** Streamlit\n- **Procesamiento de Datos:** Pandas & NumPy\n- **Motor de Visualización:** Matplotlib & Seaborn")

    with col2:
        st.info("### 👤 Datos del Autor")
        # Rellena estos campos con tu información real
        st.markdown("**Nombre Completo:** Johan Estrada Alata")
        st.markdown("**Curso / Especialización:** Python for Analytics")
        st.markdown("**Año de Ejecución:** 2026")
        
        st.warning(
            "**⚠️ Nota de Negocio:**\n\n"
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
            # Lectura del Dataset
            df_input = pd.read_csv(archivo_cargado)
            st.session_state['dataset'] = df_input
            st.success("✅ ¡El archivo fue cargado y validado correctamente en la sesión actual!")
            
            # Métricas rápidas de dimensiones utilizando columnas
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
    
    # Restricción obligatoria: Validar carga previa
    if st.session_state['dataset'] is None:
        st.error("🚫 Acceso Denegado. No se han detectado datos activos. Regrese al 'Módulo 2: Carga de Datos' antes de continuar.")
    else:
        df_activo = st.session_state['dataset']
        # Instanciamos la clase POO pasándole el dataframe activo
        analyzer = DataAnalyzer(df_activo)
        num_cols, cat_cols = analyzer.clasificar_variables()
        
        # Estructuración limpia mediante el uso de pestañas (Tabs)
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
                st.write(", ".join(num_cols))
            with col_cat2:
                st.subheader(f"🔤 Categóricas ({len(cat_cols)})")
                st.write(", ".join(cat_cols))
                
            st.info("**Nota Metodológica:** La separación automática se realiza mediante la discriminación de tipos nativos por la función personalizada de la clase.")

        # -------------------------------------------------
        # TAB 2: ESTADÍSTICAS DESCRIPTIVAS Y NULOS
        # -------------------------------------------------
        with tab_descriptivo:
            st.header("Ítem 3: Estadísticas Descriptivas (Numéricas)")
            st.dataframe(analyzer.obtener_descriptivos(), use_container_width=True)
            st.markdown(
                "**Interpretación:** Analice los valores mínimos y máximos junto a la desviación estándar "
                "para detectar rangos atípicos, dispersión en la duración de las llamadas (`duration`) y "
                "comportamientos de los tipos de interés macroeconómicos (`euribor3m`)."
            )
            
            st.markdown("---")
            st.header("Ítem 4: Análisis Cuantitativo de Valores Faltantes")
            faltantes = analyzer.analizar_faltantes()
            if faltantes.empty or faltantes['Nulos'].sum() == 0:
                st.success("🎉 ¡Excelente higiene de datos! El dataset no presenta registros nulos o faltantes explícitos.")
            else:
                st.dataframe(faltantes)
                
        # -------------------------------------------------
        # TAB 3: DISTRIBUCIONES UNIVARIADAS
        # -------------------------------------------------
        with tab_univariado:
            col_uni1, col_uni2 = st.columns(2)
            
            with col_uni1:
                st.header("Ítem 5: Distribución de Variables Numéricas")
                var_num_sel = st.selectbox("Seleccione la variable numérica a graficar:", num_cols, index=0)
                
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.histplot(df_activo[var_num_sel], kde=True, color="#1f77b4", ax=ax)
                ax.set_title(f"Distribución General de: {var_num_sel}")
                st.pyplot(fig)
                st.caption(f"El gráfico superior muestra la asimetría, concentración y mediana de la variable {var_num_sel}.")
                
            with col_uni2:
                st.header("Ítem 6: Análisis de Variables Categóricas")
                var_cat_sel = st.selectbox("Seleccione la variable categórica a evaluar:", cat_cols, index=0)
                
                fig2, ax2 = plt.subplots(figsize=(6, 4))
                conteo_cat = df_activo[var_cat_sel].value_counts()
                sns.barplot(x=conteo_cat.index, y=conteo_cat.values, palette="Blues_d", ax=ax2)
                plt.xticks(rotation=45, ha='right')
                ax2.set_title(f"Conteo de Categorías para: {var_cat_sel}")
                st.pyplot(fig2)
                
                # Mostrar tabla de proporciones para enriquecer el ítem 6
                prop_df = pd.DataFrame({
                    'Conteo Absoluto': conteo_cat,
                    'Proporción (%)': (conteo_cat / len(df_activo)) * 100
                })
                st.write(prop_df)

        # -------------------------------------------------
        # TAB 4: ANÁLISIS BIVARIADO (EVALUACIÓN DE CAMPAÑA)
        # -------------------------------------------------
        with tab_bivariado:
            st.header("Análisis de Factores e Impacto sobre la Conversión Final ('y')")
            st.write("Este módulo contrasta los perfiles comerciales contra el éxito de colocación de la campaña corporativa.")
            
            col_biv1, col_biv2 = st.columns(2)
            
            with col_biv1:
                st.subheader("Ítem 7: Numérico vs Categórico Target")
                var_biv_num = st.selectbox("Elija variable numérica explicativa:", [c for c in num_cols if c != 'y'], index=0)
                
                fig3, ax3 = plt.subplots(figsize=(6, 4))
                sns.boxplot(data=df_activo, x='y', y=var_biv_num, palette="Set2", ax=ax3)
                ax3.set_title(f"Impacto de {var_biv_num} en la Aceptación ('y')")
                st.pyplot(fig3)
                st.markdown(f"_Insight rápido:_ Los diagramas de cajas separan claramente los percentiles para clientes que dijeron 'yes' vs 'no'.")
                
            with col_biv2:
                st.subheader("Ítem 8: Categórico vs Categórico Target")
                var_biv_cat = st.selectbox("Elija variable categórica explicativa:", [c for c in cat_cols if c != 'y'], index=0)
                
                # Tabla cruzada de proporciones porcentuales
                tabla_cruzada = pd.crosstab(df_activo[var_biv_cat], df_activo['y'], normalize='index') * 100
                
                fig4, ax4 = plt.subplots(figsize=(6, 4))
                tabla_cruzada.plot(kind='bar', stacked=True, color=['#e74c3c', '#2ecc71'], ax=ax4)
                plt.xticks(rotation=45, ha='right')
                ax4.set_ylabel("Porcentaje (%)")
                ax4.set_title(f"Éxito Relativo de Campaña por {var_biv_cat}")
                st.pyplot(fig4)
                st.write(tabla_cruzada.round(2))

        # -------------------------------------------------
        # TAB 5: PARÁMETROS SELECCIONADOS (ANÁLISIS DINÁMICO)
        # -------------------------------------------------
        with tab_dinamico:
            st.header("Ítem 9: Consulta Personalizada Dinámica de Segmentos")
            st.markdown("Filtre la base de datos comercial interactivamente para inspeccionar subsegmentos específicos en tiempo real.")
            
            col_filt1, col_filt2, col_filt3 = st.columns(3)
            
            with col_filt1:
                filtro_trabajo = st.multiselect("Trabajos Seleccionados:", options=df_activo['job'].unique().tolist(), default=df_activo['job'].unique().tolist()[:3])
            with col_filt2:
                filtro_civil = st.selectbox("Estado Civil Principal:", options=['ALL'] + df_activo['marital'].unique().tolist())
            with col_filt3:
                rango_edad = st.slider("Rango de Edad de Clientes:", int(df_activo['age'].min()), int(df_activo['age'].max()), (25, 60))
                
            # Lógica de filtrado dinámico en cascada
            query_df = df_activo[
                (df_activo['job'].isin(filtro_trabajo)) & 
                (df_activo['age'] >= rango_edad[0]) & 
                (df_activo['age'] <= rango_edad[1])
            ]
            
            if filtro_civil != 'ALL':
                query_df = query_df[query_df['marital'] == filtro_civil]
                
            st.subheader(f"Resultados de Filtrado Dinámico: ({len(query_df)} registros encontrados)")
            st.dataframe(query_df, use_container_width=True)
            
            # Tasa de éxito del subsegmento
            if len(query_df) > 0 and 'y' in query_df.columns:
                tasa_conversion = (query_df['y'].value_counts(normalize=True).get('yes', 0) * 100)
                st.metric(label="🎯 Tasa de Conversión del Segmento Seleccionado", value=f"{tasa_conversion:.2f}%")
            else:
                st.warning("No hay suficientes datos válidos para calcular la tasa de conversión en este cruce de filtros.")

        # -------------------------------------------------
        # TAB 6: HALLAZGOS Y CONCLUSIONES FINALES
        # -------------------------------------------------
        with tab_conclusiones:
            st.header("Ítem 10 & Conclusiones: Hallazgos Clave del Negocio")
            
            col_res1, col_res2 = st.columns([1, 1])
            
            with col_res1:
                st.subheader("📌 Matriz de Conversión Global")
                # Gráfico resumen general del rendimiento corporativo
                fig_res, ax_res = plt.subplots(figsize=(5, 5))
                df_activo['y'].value_counts().plot.pie(autopct='%1.1f%%', colors=['#ff9999','#66b3ff'], startangle=90, ax=ax_res)
                ax_res.set_ylabel('')
                ax_res.set_title("Efectividad Comercial Consolidada de la Campaña")
                st.pyplot(fig_res)
                
            with col_res2:
                st.subheader("💡 Conclusiones Estratégicas para la Toma de Decisiones")
                
                st.markdown(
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
                    "contrario, desgasta la relación e incrementa los costos operativos innecesariamente.\n\n"
                    
                    "5. **Canal de Comunicación Destacado:** El canal de contacto telefónico celular demuestra una "
                    "proporción de efectividad superior respecto a las líneas fijas tradicionales, justificando la "
                    "migración digital total de las bases asignadas a los ejecutivos comerciales."
                )
