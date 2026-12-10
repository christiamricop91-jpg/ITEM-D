# 📊 ¿Por qué se van los empleados? — Dashboard de rotación de personal

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://TU-APP.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)

**🔗 Dashboard publicado:** https://TU-APP.streamlit.app

---

## Descripción del proyecto

Este proyecto es un **dashboard interactivo** que comunica los resultados del análisis exploratorio de datos (EDA)
realizado en la Tarea 3 del curso *Programación para el análisis de datos* de la UNAD. No es un análisis nuevo:
presenta los mismos datos y las mismas conclusiones, ahora en un formato que puede leer y explorar un
**gerente o directivo de talento humano sin formación en estadística**.

Se usó el dataset **[IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)**
(Kaggle): 1.470 empleados y 35 características, entre ellas edad, salario, cargo, departamento, antigüedad,
horas extra y si la persona dejó o no la empresa (*Attrition*). Se eligió porque la **rotación de personal** es uno
de los costos ocultos más altos de una organización, ya que cada salida implica reclutar, capacitar y perder
conocimiento. Entender qué características acompañan a quienes se van permite **anticipar** las renuncias en lugar
de solo reaccionar a ellas.

El tablero permite filtrar por departamento, cargo, horas extra, edad e ingreso. Con esos filtros recalcula
métricas, seis gráficos interactivos (Plotly) y dos pruebas estadísticas (t de Welch y chi-cuadrado), y cierra con una narrativa de
hallazgos y recomendaciones escrita en lenguaje cotidiano.

## Captura de pantalla

![Dashboard funcionando](docs/captura_dashboard.png)

## Hallazgos principales del EDA

1. **Se fue 1 de cada 6 empleados** (16,1 %, 237 de 1.470).
2. **Las horas extra son la señal más clara:** rota el 30,5 % de quienes las hacen, frente al 10,4 % de quienes no
   (χ² = 87,6; p < 0,001). La brecha se mantiene en todos los niveles de salario y llega al 58,5 % entre quienes
   ganan menos y hacen horas extra.
3. **Quienes se van ganan en promedio un 30 % menos** (4.787 frente a 6.833 USD; t de Welch = −7,48; p < 0,001),
   aunque el efecto es moderado (d de Cohen = −0,44) y está ligado al cargo y la edad.
4. **Los jóvenes y los recién llegados rotan más:** 27,9 % entre los menores de 30 años y más del 34 % durante el
   primer año en la empresa.
5. **Dos cargos concentran el problema:** Representante de ventas (39,8 %) y Técnico de laboratorio (23,9 %).

> Todos los resultados son **asociaciones, no causas**. Los datos son ficticios (creados por IBM) y corresponden
> a un solo momento en el tiempo.

## Secciones del dashboard

| Pestaña | Contenido |
|---|---|
| 📋 Exploración de datos | Métricas (conteo, media, desviación estándar, mediana) con comparación contra la empresa, tabla filtrable y descarga en CSV |
| 📈 Visualizaciones | Seis gráficos interactivos de la Tarea 3 (valores al pasar el mouse, zoom, leyenda clicable) que se actualizan con los filtros, cada uno con una guía de lectura |
| 🧪 Validación estadística | Prueba t de Welch (ingreso) y chi-cuadrado (horas extra), interpretadas sin jerga y con detalles técnicos opcionales |
| 💡 Hallazgos y recomendaciones | Narrativa para audiencia no técnica: ¿Qué analicé? ¿Qué encontré? ¿Qué significa? ¿Qué se recomendaría? |
| 📘 Acerca del análisis | Fuente, método, limitaciones, glosario y autoría |

## Estructura del repositorio

```
├── app.py                                   # Código principal del dashboard
├── WA_Fn-UseC_-HR-Employee-Attrition.csv    # Dataset (IBM HR Analytics, ~225 KB)
├── requirements.txt                         # Librerías necesarias (streamlit, pandas, numpy, scipy, plotly)
├── .streamlit/config.toml                   # Tema visual de la app
├── docs/captura_dashboard.png               # Captura de pantalla
└── README.md
```

## Instalación y ejecución local

Requisitos: **Python 3.11 o superior** y **Git**.

```bash
# 1. Clonar el repositorio
git clone https://github.com/TU-USUARIO/dashboard-rotacion-ibm-hr.git
cd dashboard-rotacion-ibm-hr

# 2. (Opcional) Crear y activar un entorno virtual
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar el dashboard
streamlit run app.py
```

El dashboard se abre en el navegador en **http://localhost:8501**.

> Si el archivo CSV no está en la carpeta, descárgalo desde
> [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) y guárdalo junto a
> `app.py` con el nombre `WA_Fn-UseC_-HR-Employee-Attrition.csv`.

## Tecnologías

Python · Streamlit · pandas · NumPy · Plotly · SciPy

## Autor

| | |
|---|---|
| **Estudiante** | Cristian Camilo Rico Parroquiano |
| **Curso** | Programación para el análisis de datos (203008069) — Grupo 38 |
| **Tutor** | Gerardo Avendaño Prieto |
| **Universidad** | Universidad Nacional Abierta y a Distancia — UNAD |
| **Fecha** | Diciembre de 2026 |
