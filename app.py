import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
import plotly.express as px

# --- Configuración de la Página ---
# Usamos 'wide' para que los dashboards y tablas tengan más espacio
st.set_page_config(
    page_title="Dashboard de Desempeño HR",
    page_icon="🌳",
    layout="wide"
)

# --- Constantes (Definidas por ti) ---
COLUMNA_Y = "PerfScoreID"
COLUMNAS_X = [
    "DaysLateLast30", 
    "EmpSatisfaction", 
    "EngagementSurvey",
    "Salary",
    "Absences",
    "SpecialProjectsCount",
    "FromDiversityJobFairID",
    "Termd",
    "MarriedID",
    "MaritalStatusID",
    "GenderID",
    "DeptID",
    "PositionID",
    "EmpStatusID"
]
# Columnas extra que queremos mostrar en la app (no usadas en el modelo)
# 'Department' es común en este dataset, lo usamos si existe
COLUMNAS_DISPLAY = ['Employee_Name', 'Department'] 


# --- Carga y Entrenamiento del Modelo (Cacheado) ---
# Usamos st.cache_data para cargar el CSV solo una vez
@st.cache_data
def cargar_datos(nombre_archivo):
    """Carga los datos desde un archivo CSV."""
    try:
        datos = pd.read_csv(nombre_archivo)
        return datos
    except FileNotFoundError:
        st.error(f"Error: No se pudo encontrar el archivo '{nombre_archivo}'.")
        st.info("Asegúrate de que 'HRDataset_v14.csv' esté en la misma carpeta que el script.")
        return None

# Usamos st.cache_resource para entrenar el modelo solo una vez
@st.cache_resource
def preparar_y_entrenar(datos_raw):
    """Limpia los datos, entrena el modelo y prepara el DF para la app."""
    
    # 1. Determinar qué columnas usar para mostrar
    cols_display_final = []
    col_departamento = 'DeptID' # Usamos DeptID por defecto
    
    for col in COLUMNAS_DISPLAY:
        if col in datos_raw.columns:
            cols_display_final.append(col)
            if col == 'Department':
                col_departamento = 'Department' # Si existe 'Department', lo preferimos

    # 2. Definir todas las columnas necesarias
    columnas_necesarias = list(set(COLUMNAS_X + [COLUMNA_Y] + cols_display_final))
    
    # 3. Limpieza de NaN (como en tu script)
    df_para_limpiar = datos_raw[columnas_necesarias]
    # Eliminamos CUALQUIER fila que tenga un NaN en las features (X) o el target (Y)
    df_limpio = df_para_limpiar.dropna(subset=COLUMNAS_X + [COLUMNA_Y]).copy()

    # 4. Definir 'x' e 'y'
    x = df_limpio[COLUMNAS_X]
    y = df_limpio[COLUMNA_Y]

    # 5. Entrenar el modelo
    tree_regressor = DecisionTreeRegressor(random_state=42)
    tree_regressor.fit(x, y)

    # 6. Generar predicciones para el dataframe limpio
    df_limpio['Prediccion_Valor'] = tree_regressor.predict(x)
    # Redondeamos la predicción, ya que PerfScoreID son enteros
    df_limpio['Prediccion_ID'] = df_limpio['Prediccion_Valor'].round(0).astype(int)

    return tree_regressor, df_limpio, col_departamento

# --- Definiciones de las Páginas ---

def mostrar_vision_compania(df_completo):
    """Página 1: Visión General de la Compañía."""
    st.title("Visión General (Compañía) 🌳")
    st.markdown("Análisis de las puntuaciones de desempeño (PerfScoreID) reales vs. predichas para toda la organización.")

    col1, col2 = st.columns(2)
    
    # Métricas clave
    with col1:
        st.metric(
            label="Puntuación Real (Promedio)",
            value=f"{df_completo[COLUMNA_Y].mean():.2f}"
        )
    with col2:
        st.metric(
            label="Puntuación Predicha (Promedio)",
            value=f"{df_completo['Prediccion_Valor'].mean():.2f}"
        )

    st.markdown("---")
    
    # Gráficos de distribución
    st.subheader("Distribución de Puntuaciones de Desempeño")
    
    # Datos para el gráfico
    df_real = df_completo[COLUMNA_Y].value_counts().reset_index(name='Conteo')
    df_real['Tipo'] = 'Real'
    df_pred = df_completo['Prediccion_ID'].value_counts().reset_index(name='Conteo')
    df_pred['Tipo'] = 'Predicho'
    df_plot = pd.concat([df_real, df_pred]).rename(columns={'index': 'PerfScoreID'})

    # Gráfico de barras
    fig = px.bar(
        df_plot,
        x='PerfScoreID',
        y='Conteo',
        color='Tipo',
        barmode='group',
        title='Distribución de Puntuaciones Reales vs. Predichas'
    )
    st.plotly_chart(fig, use_container_width=True)

    # Tabla de datos
    st.subheader("Datos de Empleados con Predicciones")
    columnas_a_mostrar = ['Employee_Name', COLUMNA_Y, 'Prediccion_ID', 'Prediccion_Valor']
    if 'Department' in df_completo.columns:
        columnas_a_mostrar.insert(1, 'Department')
        
    st.dataframe(df_completo[columnas_a_mostrar].sort_values(by=COLUMNA_Y, ascending=False))


def mostrar_vision_area(df_completo, col_departamento):
    """Página 2: Visión por Área (Departamento)."""
    st.title("Visión por Área 📊")
    st.markdown("Filtra los resultados de desempeño por área o departamento.")

    # Selector de Departamento
    lista_deptos = ['Todos'] + sorted(list(df_completo[col_departamento].unique()))
    
    depto_seleccionado = st.selectbox(
        f"Selecciona un {col_departamento}:",
        lista_deptos
    )

    # Filtrar datos
    if depto_seleccionado == 'Todos':
        df_filtrado = df_completo
        st.subheader("Resultados para: Todos los Departamentos")
    else:
        df_filtrado = df_completo[df_completo[col_departamento] == depto_seleccionado]
        st.subheader(f"Resultados para: {depto_seleccionado}")

    if df_filtrado.empty:
        st.warning("No hay datos disponibles para esta selección.")
        return

    # Métricas
    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            label="Puntuación Real (Promedio)",
            value=f"{df_filtrado[COLUMNA_Y].mean():.2f}"
        )
    with col2:
        st.metric(
            label="Puntuación Predicha (Promedio)",
            value=f"{df_filtrado['Prediccion_Valor'].mean():.2f}"
        )
    
    st.markdown("---")

    # Tabla de datos filtrados
    st.dataframe(
        df_filtrado[['Employee_Name', COLUMNA_Y, 'Prediccion_ID', 'Prediccion_Valor']],
        use_container_width=True
    )


def mostrar_vision_individual(df_completo, col_departamento):
    """Página 3: Visión Individual."""
    st.title("Visión Individual 🧑‍💻")
    st.markdown("Selecciona un empleado para ver su perfil y predicción de desempeño.")

    # Selector de Empleado
    lista_empleados = sorted(list(df_completo['Employee_Name'].unique()))
    
    empleado_seleccionado = st.selectbox(
        "Selecciona un Empleado:",
        lista_empleados
    )

    # Obtener datos del empleado
    datos_empleado = df_completo[df_completo['Employee_Name'] == empleado_seleccionado].iloc[0]

    st.subheader(f"Perfil de: {empleado_seleccionado}")

    # Métricas
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            label=col_departamento.capitalize(),
            value=datos_empleado[col_departamento]
        )
    with col2:
        st.metric(
            label="Puntuación Real",
            value=f"{datos_empleado[COLUMNA_Y]}"
        )
    with col3:
        st.metric(
            label="Puntuación Predicha",
            value=f"{datos_empleado['Prediccion_ID']}",
            help=f"Valor exacto del regresor: {datos_empleado['Prediccion_Valor']:.4f}"
        )
    
    st.markdown("---")

    # Mostrar las features usadas para la predicción
    st.subheader("Factores Utilizados para la Predicción")
    st.dataframe(datos_empleado[COLUMNAS_X].to_frame(name="Valor").T)


# --- Aplicación Principal ---

def main():
    st.sidebar.title("Navegación")
    pagina = st.sidebar.radio(
        "Selecciona una vista:",
        ("Visión General (Compañía)", "Visión por Área", "Visión Individual")
    )

    # Cargar y entrenar el modelo (usará el caché después de la primera vez)
    datos_raw = cargar_datos('HRDataset_v14.csv')
    
    if datos_raw is not None:
        # Esta función solo se ejecuta la primera vez gracias a st.cache_resource
        modelo, df_limpio, col_depto = preparar_y_entrenar(datos_raw)
        
        # Mostrar la página seleccionada
        if pagina == "Visión General (Compañía)":
            mostrar_vision_compania(df_limpio)
        
        elif pagina == "Visión por Área":
            mostrar_vision_area(df_limpio, col_depto)
            
        elif pagina == "Visión Individual":
            mostrar_vision_individual(df_limpio, col_depto)

if __name__ == "__main__":
    main()