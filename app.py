"""
¿Por qué se van los empleados? — Dashboard de rotación de personal
=================================================================
Extensión comunicativa del EDA de la Tarea 3 (dataset D: IBM HR Analytics
Employee Attrition & Performance).

Autor:  Cristian Camilo Rico Parroquiano
Curso:  Programación para el análisis de datos (203008069) — UNAD
Fecha:  diciembre de 2026

Ejecución local:  streamlit run app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

st.set_page_config(
    page_title="¿Por qué se van los empleados? | Dashboard de rotación",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

RUTA_DATOS = Path(__file__).parent / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
URL_DATASET = "https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset"
ALPHA = 0.05
N_MINIMO = 30

ESTADOS = ["Se quedó", "Se fue"]
COLOR_QUEDA, COLOR_SE_VA, GRIS = "#257de0", "#e0602a", "#8c8c8c"
PALETA = {"Se quedó": COLOR_QUEDA, "Se fue": COLOR_SE_VA}

DEPARTAMENTOS = {"Research & Development": "Investigación y Desarrollo",
                 "Sales": "Ventas", "Human Resources": "Recursos Humanos"}
CARGOS = {"Sales Executive": "Ejecutivo de ventas", "Research Scientist": "Científico investigador",
          "Laboratory Technician": "Técnico de laboratorio", "Manufacturing Director": "Director de manufactura",
          "Healthcare Representative": "Representante de salud", "Manager": "Gerente",
          "Sales Representative": "Representante de ventas", "Research Director": "Director de investigación",
          "Human Resources": "Analista de RR. HH."}
VARIABLES_NUMERICAS = {"Ingreso mensual (USD)": "MonthlyIncome", "Edad (años)": "Age",
                       "Años de experiencia laboral": "TotalWorkingYears",
                       "Años en la empresa": "YearsAtCompany", "Distancia de la casa al trabajo": "DistanceFromHome"}
RANGOS_EDAD = ["18–29", "30–39", "40–49", "50–60"]
NIVELES_INGRESO = ["Bajo", "Medio-bajo", "Medio-alto", "Alto"]

FUENTE = "Source Sans Pro, Arial, sans-serif"
CONFIG_PLOTLY = {"displaylogo": False,
                 "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
                 "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "grafico_rotacion"}}


def num(x: float, decimales: int = 0) -> str:
    """Formato numérico en español: 6.833 / 16,1."""
    return f"{x:,.{decimales}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def pct(x: float, decimales: int = 1) -> str:
    """Proporción (0-1) como porcentaje en español: 0.161 -> '16,1 %'."""
    return f"{num(x * 100, decimales)} %"


def estilo(fig, titulo: str, subtitulo: str | None = None, alto: int = 430, leyenda: bool = True):
    """Aplica el mismo diseño a todos los gráficos: título a la izquierda, fondo limpio, números en español."""
    texto = f"<b>{titulo}</b>"
    if subtitulo:
        texto += f"<br><span style='font-size:12px;color:#6b7280'>{subtitulo}</span>"
    fig.update_layout(
        title=dict(text=texto, x=0, xanchor="left", y=0.98, yanchor="top", font=dict(size=16, color="#1f2933")),
        height=alto, margin=dict(l=10, r=20, t=86 if subtitulo else 62, b=10),
        font=dict(family=FUENTE, size=13, color="#374151"),
        separators=",.",
        plot_bgcolor="white", paper_bgcolor="white", showlegend=leyenda,
        hoverlabel=dict(bgcolor="white", bordercolor="#d1d5db", font=dict(family=FUENTE, size=13)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=dict(text=""),
                    bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#d1d5db", zeroline=False)
    fig.update_yaxes(gridcolor="#eef0f3", linecolor="#d1d5db", zeroline=False)
    return fig


def mostrar(fig, clave: str) -> None:
    """Muestra un gráfico interactivo de Plotly ocupando todo el ancho disponible."""
    st.plotly_chart(fig, key=clave, config=CONFIG_PLOTLY)


def probabilidad_en_palabras(p: float) -> str:
    """Traduce un p-value a una frase sin jerga."""
    if p < 1e-6:
        return "prácticamente nula (menos de 1 en un millón)"
    if p < 0.001:
        return "muy baja (menos de 1 en mil)"
    if p < ALPHA:
        return f"baja (cerca de {num(p * 100, 1)} en cien)"
    return f"alta (cerca de {num(p * 100, 0)} en cien)"


@st.cache_data(show_spinner="Cargando datos…")
def cargar_datos(ruta: str) -> pd.DataFrame:
    df = pd.read_csv(ruta)
    df = df.drop(columns=[c for c in ["EmployeeCount", "Over18", "StandardHours"] if c in df.columns])
    df["Estado"] = pd.Categorical(df["Attrition"].map({"No": "Se quedó", "Yes": "Se fue"}), categories=ESTADOS)
    df["Se_fue"] = (df["Attrition"] == "Yes").astype(int)
    df["Departamento"] = df["Department"].map(DEPARTAMENTOS).fillna(df["Department"])
    df["Cargo"] = df["JobRole"].map(CARGOS).fillna(df["JobRole"])
    df["Horas_extra"] = df["OverTime"].map({"Yes": "Sí", "No": "No"})
    df["Rango_edad"] = pd.cut(df["Age"], bins=[17, 29, 39, 49, 60], labels=RANGOS_EDAD)
    df["Nivel_ingreso"] = pd.qcut(df["MonthlyIncome"], q=4, labels=NIVELES_INGRESO)
    return df


@st.cache_data
def cifras_empresa(df: pd.DataFrame) -> dict:
    """Cifras de toda la empresa que alimentan la narrativa (no cambian con los filtros)."""
    tasa = lambda col: df.groupby(col, observed=True)["Se_fue"].mean()
    por_cargo = tasa("Cargo").sort_values(ascending=False)
    ingreso = df.groupby("Estado", observed=True)["MonthlyIncome"].mean()
    cruce = df.groupby(["Nivel_ingreso", "Horas_extra"], observed=True)["Se_fue"].mean()
    return {
        "n": len(df), "tasa": df["Se_fue"].mean(), "salidas": int(df["Se_fue"].sum()),
        "ot_si": tasa("Horas_extra")["Sí"], "ot_no": tasa("Horas_extra")["No"],
        "ing_fue": ingreso["Se fue"], "ing_queda": ingreso["Se quedó"],
        "edad_joven": tasa("Rango_edad")["18–29"], "edad_40": tasa("Rango_edad")["40–49"],
        "ing_bajo": tasa("Nivel_ingreso")["Bajo"], "ing_alto": tasa("Nivel_ingreso")["Alto"],
        "bajo_ot": cruce[("Bajo", "Sí")], "alto_ot": cruce[("Alto", "Sí")], "alto_sin_ot": cruce[("Alto", "No")],
        "cargo_1": por_cargo.index[0], "cargo_1_tasa": por_cargo.iloc[0],
        "cargo_2": por_cargo.index[1], "cargo_2_tasa": por_cargo.iloc[1],
        "ant_0_2": df.loc[df["YearsAtCompany"] <= 1, "Se_fue"].mean(),
    }


def prueba_ingreso(df: pd.DataFrame) -> dict | None:
    """Prueba t de Welch (Tarea 3, Parte 1): ¿difiere el ingreso de quienes se van y quienes se quedan?"""
    fue = df.loc[df["Estado"] == "Se fue", "MonthlyIncome"]
    queda = df.loc[df["Estado"] == "Se quedó", "MonthlyIncome"]
    if len(fue) < 5 or len(queda) < 5:
        return None
    t, p = stats.ttest_ind(fue, queda, equal_var=False)
    n1, n2 = len(fue), len(queda)
    sd = np.sqrt(((n1 - 1) * fue.var() + (n2 - 1) * queda.var()) / (n1 + n2 - 2))
    _, p_mw = stats.mannwhitneyu(fue, queda, alternative="two-sided")
    return {"t": t, "p": p, "d": (fue.mean() - queda.mean()) / sd, "p_mw": p_mw,
            "media_fue": fue.mean(), "media_queda": queda.mean(), "n_fue": n1, "n_queda": n2}


def prueba_horas_extra(df: pd.DataFrame) -> dict | None:
    """Chi-cuadrado de independencia (Tarea 3, Parte 1): horas extra × rotación."""
    tabla = pd.crosstab(df["Horas_extra"], df["Estado"])
    if tabla.shape != (2, 2):
        return None
    chi2, p, gl, esperadas = stats.chi2_contingency(tabla)
    tasas = tabla["Se fue"] / tabla.sum(axis=1)
    return {"chi2": chi2, "p": p, "gl": gl, "esperadas_ok": esperadas.min() >= 5,
            "v": np.sqrt(chi2 / tabla.to_numpy().sum()), "tasa_si": tasas["Sí"], "tasa_no": tasas["No"],
            "n_si": int(tabla.loc["Sí"].sum()), "n_no": int(tabla.loc["No"].sum())}


def grafico_proporcion(df):
    """Dona: proporción de empleados que se fueron (Tarea 3, gráfico 3.3)."""
    conteo = df["Estado"].value_counts().reindex(ESTADOS, fill_value=0)
    total = int(conteo.sum())
    fig = go.Figure(go.Pie(
        labels=ESTADOS, values=conteo.values, hole=0.62, sort=False, direction="clockwise",
        marker=dict(colors=[PALETA[e] for e in ESTADOS], line=dict(color="white", width=3)),
        texttemplate="%{percent:.1%}", textfont=dict(size=14, color="white"),
        hovertemplate="<b>%{label}</b><br>%{value:,} empleados<br>%{percent:.1%} del grupo<extra></extra>"))
    fig.add_annotation(text=f"<b>{pct(conteo['Se fue'] / total)}</b><br>se fue", x=0.5, y=0.5,
                       xref="paper", yref="paper", showarrow=False, font=dict(size=22, color=COLOR_SE_VA))
    estilo(fig, "¿Cuántos empleados se fueron?", f"{num(total)} empleados en la selección")
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5))
    return fig


def grafico_rotacion_por_cargo(df, tasa_empresa):
    """Barras horizontales: % que se fue por cargo (Tarea 3, gráficos 3.1 y 4B)."""
    r = (df.groupby("Cargo", observed=True)["Se_fue"].agg(tasa="mean", n="count", salidas="sum")
           .sort_values("tasa").reset_index())
    colores = [COLOR_SE_VA if n >= N_MINIMO else "#f4b494" for n in r["n"]]
    fig = go.Figure(go.Bar(
        x=r["tasa"], y=r["Cargo"], orientation="h", marker_color=colores, cliponaxis=False,
        text=[f"{pct(t)}  ·  {n} pers." for t, n in zip(r["tasa"], r["n"])], textposition="outside",
        customdata=np.stack([r["salidas"], r["n"]], axis=-1),
        hovertemplate="<b>%{y}</b><br>Se fue el %{x:.1%}<br>%{customdata[0]} de %{customdata[1]} personas"
                      "<extra></extra>"))
    fig.add_vline(x=tasa_empresa, line_dash="dash", line_color=GRIS, line_width=1.5,
                  annotation_text=f"Promedio empresa {pct(tasa_empresa)}", annotation_position="top",
                  annotation_font=dict(size=11, color="#6b7280"))
    estilo(fig, "¿En qué cargos se van más personas?", "Barras claras: cargos con pocas personas en la selección",
           alto=110 + 42 * len(r), leyenda=False)
    fig.update_xaxes(tickformat=".0%", range=[0, max(r["tasa"].max() * 1.45, 0.05)],
                     title_text="% de empleados del cargo que se fueron", showgrid=True, gridcolor="#eef0f3")
    fig.update_yaxes(title_text="", showgrid=False)
    return fig


def grafico_ingreso_boxplot(df):
    """Cajas: ingreso de quienes se van frente a quienes se quedan (Tarea 3, gráfico 3.2)."""
    fig = go.Figure()
    for e in ESTADOS:
        s = df.loc[df["Estado"] == e, "MonthlyIncome"]
        fig.add_trace(go.Box(
            y=s, name=e, marker_color=PALETA[e], line=dict(width=1.5), boxmean=True, boxpoints="outliers",
            width=0.5, hoveron="points", hovertemplate="Ingreso: $%{y:,.0f}<extra>%{fullData.name}</extra>"))
        if len(s):
            fig.add_annotation(x=e, y=s.median(), text=f"Mediana<br><b>${num(s.median())}</b>", showarrow=False,
                               xshift=78, font=dict(size=12, color="#374151"), align="left")
    estilo(fig, "¿Cuánto ganan quienes se van frente a quienes se quedan?",
           "La línea punteada de cada caja marca el promedio", leyenda=False)
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", title_text="Ingreso mensual")
    return fig


def grafico_ingreso_por_edad(df):
    """Violín dividido: ingreso por rango de edad y rotación (Tarea 3, gráfico 3.5)."""
    fig = go.Figure()
    for e, lado in zip(ESTADOS, ["negative", "positive"]):
        sub = df[df["Estado"] == e]
        fig.add_trace(go.Violin(
            x=sub["Rango_edad"].astype(str), y=sub["MonthlyIncome"], name=e, legendgroup=e, side=lado,
            line_color=PALETA[e], fillcolor=PALETA[e], opacity=0.8, points=False, spanmode="hard",
            meanline=dict(visible=True, color="white", width=2), hoverinfo="skip"))
    estilo(fig, "Ingreso según la edad", "Izquierda: se quedó · Derecha: se fue · Línea blanca: promedio")
    fig.update_layout(violinmode="overlay", violingap=0.15)
    fig.update_xaxes(categoryorder="array", categoryarray=RANGOS_EDAD, title_text="Edad (años)")
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", title_text="Ingreso mensual")
    return fig


def grafico_ingreso_por_departamento(df):
    """Barras con intervalo de confianza del 95 %: ingreso medio por departamento (Tarea 3, gráfico 3.7)."""
    g = (df.groupby(["Departamento", "Estado"], observed=True)["MonthlyIncome"]
           .agg(media="mean", sd="std", n="count").reset_index())
    gl = (g["n"] - 1).clip(lower=1)
    g["margen"] = (stats.t.ppf(0.975, gl) * g["sd"] / np.sqrt(g["n"])).fillna(0)
    g["Estado"] = g["Estado"].astype(str)
    fig = px.bar(g, x="Departamento", y="media", color="Estado", barmode="group", error_y="margen",
                 color_discrete_map=PALETA, category_orders={"Estado": ESTADOS}, custom_data=["n", "margen"])
    fig.update_traces(
        error_y=dict(color="#4b5563", thickness=1.2, width=6),
        hovertemplate="<b>%{x}</b><br>Promedio: $%{y:,.0f}<br>Margen de error (95 %): ± $%{customdata[1]:,.0f}"
                      "<br>Empleados: %{customdata[0]}<extra>%{fullData.name}</extra>")
    estilo(fig, "Ingreso promedio por departamento", "La línea sobre cada barra es el margen de error")
    fig.update_layout(bargap=0.25, bargroupgap=0.08)
    fig.update_xaxes(title_text="")
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", title_text="Ingreso mensual promedio")
    return fig


def grafico_experiencia_ingreso(df):
    """Dispersión: experiencia frente a ingreso; cada punto es una persona (Tarea 3, gráfico 3.8)."""
    d = df.assign(Estado=df["Estado"].astype(str))
    fig = px.scatter(d, x="TotalWorkingYears", y="MonthlyIncome", color="Estado", color_discrete_map=PALETA,
                     category_orders={"Estado": ESTADOS}, opacity=0.6,
                     custom_data=["Cargo", "Departamento", "Age", "YearsAtCompany"])
    fig.update_traces(
        marker=dict(size=8, line=dict(width=0.6, color="white")),
        hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>Edad: %{customdata[2]} años"
                      "<br>Experiencia: %{x} años · En la empresa: %{customdata[3]} años"
                      "<br>Ingreso: $%{y:,.0f}<extra>%{fullData.name}</extra>")
    estilo(fig, "Experiencia e ingreso", "Pasa el mouse sobre un punto para ver a esa persona")
    fig.update_xaxes(title_text="Años de experiencia laboral", showgrid=True, gridcolor="#eef0f3")
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", title_text="Ingreso mensual")
    return fig


def grafico_distribucion(df, var, etiqueta):
    """Histograma superpuesto de la característica elegida en la pestaña Exploración."""
    d = df.assign(Estado=df["Estado"].astype(str))
    fig = px.histogram(d, x=var, color="Estado", barmode="overlay", opacity=0.7, nbins=30,
                       color_discrete_map=PALETA, category_orders={"Estado": ESTADOS})
    fig.update_traces(hovertemplate="Rango: %{x}<br>Empleados: %{y}<extra>%{fullData.name}</extra>")
    estilo(fig, f"¿Cómo se reparte «{etiqueta}»?", "Compara la forma de las dos distribuciones", alto=360)
    fig.update_layout(bargap=0.05)
    fig.update_xaxes(title_text=etiqueta)
    fig.update_yaxes(title_text="Número de empleados")
    if var == "MonthlyIncome":
        fig.update_xaxes(tickprefix="$", tickformat=",.0f")
    return fig


def grafico_horas_extra(df):
    """Barras: % que se fue con y sin horas extra (narrativa de Hallazgos)."""
    t = df.groupby("Horas_extra")["Se_fue"].agg(["mean", "sum", "count"]).reindex(["No", "Sí"])
    fig = go.Figure(go.Bar(
        x=["Sin horas extra", "Con horas extra"], y=t["mean"], marker_color=[COLOR_QUEDA, COLOR_SE_VA], width=0.55,
        text=[pct(v) for v in t["mean"]], textposition="outside", textfont=dict(size=16, color="#1f2933"),
        cliponaxis=False, customdata=np.stack([t["sum"], t["count"]], axis=-1),
        hovertemplate="<b>%{x}</b><br>Se fue el %{y:.1%}<br>%{customdata[0]} de %{customdata[1]} personas"
                      "<extra></extra>"))
    estilo(fig, f"Quienes hacen horas extra se van {num(t.loc['Sí', 'mean'] / t.loc['No', 'mean'], 1)} veces más",
           "% de empleados que dejaron la empresa", leyenda=False)
    fig.update_yaxes(tickformat=".0%", range=[0, t["mean"].max() * 1.28], title_text="")
    return fig


def grafico_horas_extra_por_ingreso(df):
    """Barras agrupadas: horas extra × nivel de salario (Tarea 3, Parte 4A)."""
    t = (df.groupby(["Nivel_ingreso", "Horas_extra"], observed=True)["Se_fue"]
           .agg(tasa="mean", n="count").reset_index())
    t["Nivel_ingreso"] = t["Nivel_ingreso"].astype(str)
    t["Grupo"] = t["Horas_extra"].map({"No": "Sin horas extra", "Sí": "Con horas extra"})
    t["Etiqueta"] = [pct(v, 0) for v in t["tasa"]]
    fig = px.bar(t, x="Nivel_ingreso", y="tasa", color="Grupo", barmode="group", text="Etiqueta",
                 color_discrete_map={"Sin horas extra": COLOR_QUEDA, "Con horas extra": COLOR_SE_VA},
                 category_orders={"Nivel_ingreso": NIVELES_INGRESO, "Grupo": ["Sin horas extra", "Con horas extra"]},
                 custom_data=["n"])
    fig.update_traces(textposition="outside", cliponaxis=False,
                      hovertemplate="<b>Salario %{x}</b><br>Se fue el %{y:.1%}<br>Grupo de %{customdata[0]} "
                                    "personas<extra>%{fullData.name}</extra>")
    estilo(fig, "En todos los niveles de salario, las horas extra acompañan más salidas",
           "% que se fue · cada nivel de salario es una cuarta parte de la empresa")
    fig.update_xaxes(title_text="Nivel de salario")
    fig.update_yaxes(tickformat=".0%", range=[0, t["tasa"].max() * 1.25], title_text="")
    return fig


if not RUTA_DATOS.exists():
    st.error(f"No se encontró el archivo de datos **{RUTA_DATOS.name}**. Descárgalo de "
             f"[Kaggle]({URL_DATASET}) y guárdalo en la misma carpeta que `app.py`.")
    st.stop()

df = cargar_datos(str(RUTA_DATOS))
empresa = cifras_empresa(df)

EDAD_MIN, EDAD_MAX = int(df["Age"].min()), int(df["Age"].max())
ING_MIN = int(df["MonthlyIncome"].min() // 500 * 500)
ING_MAX = int(-(-df["MonthlyIncome"].max() // 500) * 500)
FILTROS_INICIALES = {"f_deptos": sorted(df["Departamento"].unique()), "f_cargos": [], "f_horas": "Todos",
                     "f_edad": (EDAD_MIN, EDAD_MAX), "f_ingreso": (ING_MIN, ING_MAX)}
for clave, valor in FILTROS_INICIALES.items():
    st.session_state.setdefault(clave, valor)


def restablecer_filtros() -> None:
    for clave, valor in FILTROS_INICIALES.items():
        st.session_state[clave] = valor


with st.sidebar:
    st.header("🔎 Filtros")
    st.caption("Elige el grupo de empleados que quieres ver. Todo el tablero se actualiza al instante.")
    deptos = st.multiselect("Departamento", sorted(df["Departamento"].unique()), key="f_deptos")
    cargos = st.multiselect("Cargo (vacío = todos)", sorted(df["Cargo"].unique()), key="f_cargos",
                            placeholder="Todos los cargos")
    horas = st.radio("¿Hace horas extra?", ["Todos", "Sí", "No"], key="f_horas", horizontal=True)
    edad = st.slider("Edad (años)", EDAD_MIN, EDAD_MAX, key="f_edad")
    ingreso = st.slider("Ingreso mensual (USD)", ING_MIN, ING_MAX, step=500, key="f_ingreso", format="$%d")
    st.button("↺ Restablecer filtros", on_click=restablecer_filtros)

mascara = (df["Departamento"].isin(deptos)
           & df["Age"].between(*edad)
           & df["MonthlyIncome"].between(*ingreso))
if cargos:
    mascara &= df["Cargo"].isin(cargos)
if horas != "Todos":
    mascara &= df["Horas_extra"] == horas
df_f = df[mascara]

with st.sidebar:
    st.divider()
    st.metric("Empleados en la selección", f"{num(len(df_f))} de {num(len(df))}")
    st.caption(f"Datos: [IBM HR Analytics (Kaggle)]({URL_DATASET}) · Tarea 4 — UNAD 2026")

st.title("¿Por qué se van los empleados?")
st.markdown("Tablero de **rotación de personal** construido con los datos de IBM HR Analytics "
            f"({num(len(df))} empleados). Muestra **quiénes** se van, **dónde** se concentran las salidas "
            "y **qué características** las acompañan.")

with st.expander("ℹ️ ¿Cómo usar este tablero? (30 segundos)"):
    st.markdown("""
- **Filtra** en el panel izquierdo: departamento, cargo, horas extra, edad o ingreso.
- Las pestañas **Exploración**, **Visualizaciones** y **Validación** se recalculan con tu selección.
- La pestaña **Hallazgos** resume las conclusiones para **toda la empresa** y no cambia con los filtros.
- Las flechas pequeñas bajo cada cifra comparan tu selección contra el total de la empresa.
""")

if df_f.empty:
    st.warning("Ningún empleado cumple todos los filtros. Amplía la selección o pulsa **↺ Restablecer filtros**.")
    st.stop()

tasa_f = df_f["Se_fue"].mean()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Empleados", num(len(df_f)), help="Número de empleados que cumplen los filtros.")
k2.metric("Se fueron", pct(tasa_f), delta=f"{num((tasa_f - empresa['tasa']) * 100, 1)} p.p. vs. empresa",
          delta_color="inverse", help="Porcentaje de empleados de la selección que dejaron la empresa.")
k3.metric("Ingreso mensual promedio", f"${num(df_f['MonthlyIncome'].mean())}",
          delta=f"{num(df_f['MonthlyIncome'].mean() - df['MonthlyIncome'].mean())} vs. empresa")
k4.metric("Años promedio en la empresa", num(df_f["YearsAtCompany"].mean(), 1),
          delta=f"{num(df_f['YearsAtCompany'].mean() - df['YearsAtCompany'].mean(), 1)} vs. empresa")

if len(df_f) < N_MINIMO:
    st.info(f"⚠️ La selección tiene solo {len(df_f)} personas: los porcentajes pueden cambiar mucho con "
            "una o dos salidas. Tómalos como orientativos.")

tab_exp, tab_vis, tab_val, tab_hal, tab_acerca = st.tabs(
    ["📋 Exploración de datos", "📈 Visualizaciones", "🧪 Validación estadística",
     "💡 Hallazgos y recomendaciones", "📘 Acerca del análisis"])

with tab_exp:
    st.subheader("Exploración de datos")
    st.caption("Escoge una característica para ver su resumen en el grupo filtrado.")
    etiqueta = st.selectbox("Característica a resumir", list(VARIABLES_NUMERICAS), key="f_variable")
    var = VARIABLES_NUMERICAS[etiqueta]
    dec = 0 if var == "MonthlyIncome" else 1

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Registros", num(len(df_f)), help="Conteo de empleados según los filtros activos.")
    m2.metric("Promedio (media)", num(df_f[var].mean(), dec),
              delta=f"{num(df_f[var].mean() - df[var].mean(), dec)} vs. empresa", delta_color="off")
    m3.metric("Desviación estándar", num(df_f[var].std(), dec) if len(df_f) > 1 else "—",
              help="Qué tanto se alejan los valores del promedio. Más alta = grupo más diverso.")
    m4.metric("Valor del medio (mediana)", num(df_f[var].median(), dec),
              help="La mitad del grupo está por debajo de este valor y la otra mitad por encima.")

    try:
        mostrar(grafico_distribucion(df_f, var, etiqueta), clave="exploracion_histograma")
    except Exception as error:
        st.info(f"No se pudo dibujar el histograma con la selección actual ({type(error).__name__}).")

    st.markdown(f"**{etiqueta}: quienes se quedaron frente a quienes se fueron**")
    resumen = (df_f.groupby("Estado", observed=False)[var]
                   .agg(Empleados="count", Promedio="mean", Mediana="median", **{"Desv. estándar": "std"})
                   .reindex(ESTADOS))
    st.dataframe(resumen.apply(lambda col: col.map(lambda v: num(v, dec) if pd.notna(v) else "—")))

    st.markdown("**Tabla de empleados filtrados**")
    tabla = (df_f[["Estado", "Departamento", "Cargo", "Age", "MonthlyIncome", "Horas_extra",
                   "YearsAtCompany", "TotalWorkingYears", "JobLevel", "JobSatisfaction", "DistanceFromHome"]]
             .rename(columns={"Age": "Edad", "MonthlyIncome": "Ingreso mensual", "Horas_extra": "Horas extra",
                              "YearsAtCompany": "Años en la empresa", "TotalWorkingYears": "Años de experiencia",
                              "JobLevel": "Nivel del cargo (1-5)", "JobSatisfaction": "Satisfacción (1-4)",
                              "DistanceFromHome": "Distancia a casa"}))
    st.dataframe(tabla, hide_index=True, height=320,
                 column_config={"Ingreso mensual": st.column_config.NumberColumn(format="$%d")})
    st.download_button("⬇️ Descargar selección (CSV)", tabla.to_csv(index=False).encode("utf-8"),
                       file_name="empleados_filtrados.csv", mime="text/csv")

with tab_vis:
    st.subheader("Visualizaciones")
    st.caption("Los seis gráficos usan solo los empleados de tu selección. Azul = se quedó · Naranja = se fue.")
    st.markdown("🖱️ **Son interactivos:** pasa el mouse para ver el detalle · arrastra para hacer zoom · "
                "doble clic para volver · clic en la leyenda para ocultar un grupo · 📷 para descargar la imagen.")

    graficos = [
        (grafico_proporcion, "En la empresa completa se fue 1 de cada 6 empleados. Compara esa proporción "
                             "con la de tu selección."),
        (lambda d: grafico_rotacion_por_cargo(d, empresa["tasa"]),
         "Cada barra es el % de personas del cargo que se fueron; la línea punteada es el promedio de la empresa. "
         f"Las barras claras son cargos con menos de {N_MINIMO} personas: interprétalas con cuidado."),
        (grafico_ingreso_boxplot, "La caja contiene a la mitad central del grupo. Si la caja naranja está más "
                                  "abajo, quienes se van ganan menos. Los puntos sueltos son salarios inusuales."),
        (grafico_ingreso_por_edad, "Cada figura muestra cómo se reparten los salarios en un grupo de edad: "
                                   "donde es más ancha, hay más personas con ese salario."),
        (grafico_ingreso_por_departamento, "Si las líneas de margen de error de dos barras no se tocan, la "
                                           "diferencia entre ellas es confiable."),
        (grafico_experiencia_ingreso, "Cada punto es una persona. Más experiencia suele venir con más salario; "
                                      "las salidas (naranja) abundan entre quienes tienen poca experiencia y "
                                      "salarios bajos."),
    ]
    for i in range(0, len(graficos), 2):
        columnas = st.columns(2, gap="large")
        for k, (col, (funcion, lectura)) in enumerate(zip(columnas, graficos[i:i + 2])):
            with col:
                try:
                    mostrar(funcion(df_f), clave=f"visualizacion_{i + k}")
                    st.caption(f"📖 **Cómo leerlo:** {lectura}")
                except Exception as error:
                    st.info(f"No se pudo dibujar este gráfico con la selección actual ({type(error).__name__}).")

with tab_val:
    st.subheader("Validación estadística: ¿las diferencias son reales o casualidad?")
    st.markdown("Una diferencia entre dos grupos puede aparecer solo por azar. Estas dos pruebas, las mismas "
                "de la Tarea 3, indican si las diferencias observadas son **lo bastante grandes y consistentes** "
                "como para descartar la casualidad. Se recalculan con tu selección.")

    col_t, col_chi = st.columns(2, gap="large")

    with col_t:
        with st.container(border=True):
            st.markdown("#### 1 · ¿Quienes se van ganan menos?")
            r = prueba_ingreso(df_f)
            if r is None:
                st.warning("No se puede comparar: la selección necesita al menos 5 personas que se fueron y 5 "
                           "que se quedaron.")
            else:
                brecha = r["media_queda"] - r["media_fue"]
                st.markdown(f"Quienes se fueron ganaban en promedio **\\${num(r['media_fue'])}** al mes; quienes "
                            f"se quedaron, **\\${num(r['media_queda'])}**: una diferencia de "
                            f"**\\${num(abs(brecha))}**.")
                if r["p"] < ALPHA:
                    tam = "moderada" if abs(r["d"]) >= 0.5 else "pequeña a moderada" if abs(r["d"]) >= 0.2 else "pequeña"
                    st.success(f"✅ **La diferencia es real, no casualidad.** La probabilidad de ver una brecha "
                               f"así por puro azar es {probabilidad_en_palabras(r['p'])}.")
                    st.markdown(f"Ojo: la diferencia es **{tam}**. Hay muchas personas con salarios bajos que se "
                                "quedan, así que **el salario por sí solo no explica quién se va**. Además, el "
                                "salario sube con el cargo y la edad, por lo que no podemos saber cuál de los "
                                "tres pesa más.")
                else:
                    st.info(f"➖ **Con esta selección no hay evidencia suficiente de una diferencia real.** "
                            f"La probabilidad de que la brecha sea casualidad es {probabilidad_en_palabras(r['p'])}.")
                with st.expander("Detalles técnicos (para analistas)"):
                    st.markdown(f"""
- Prueba **t de Welch** (varianzas desiguales), bilateral, α = {num(ALPHA, 2)}
- t = {num(r['t'], 3)} · p-value = {r['p']:.3g}
- Tamaño del efecto: **d de Cohen** = {num(r['d'], 2)}
- Contraste no paramétrico **Mann-Whitney U**: p = {r['p_mw']:.3g}
- n (se fue) = {r['n_fue']} · n (se quedó) = {r['n_queda']}
- Resultado con toda la empresa (Tarea 3): t = −7,48; p ≈ 4,4 × 10⁻¹³; d = −0,44
""")

    with col_chi:
        with st.container(border=True):
            st.markdown("#### 2 · ¿Las horas extra se relacionan con las salidas?")
            r = prueba_horas_extra(df_f)
            if r is None:
                st.warning("No se puede comparar: la selección debe incluir personas **con y sin** horas extra, "
                           "y personas que se fueron y que se quedaron. Si filtraste por horas extra, "
                           "vuelve a elegir **Todos**.")
            else:
                st.markdown(f"Se fue el **{pct(r['tasa_si'])}** de quienes hacen horas extra, frente al "
                            f"**{pct(r['tasa_no'])}** de quienes no las hacen.")
                if r["p"] < ALPHA:
                    veces = r["tasa_si"] / r["tasa_no"] if r["tasa_no"] > 0 else np.nan
                    st.success(f"✅ **La relación es real, no casualidad.** La probabilidad de verla por puro azar "
                               f"es {probabilidad_en_palabras(r['p'])}.")
                    if pd.notna(veces) and veces > 1:
                        st.markdown(f"En este grupo, quien hace horas extra tiene **{num(veces, 1)} veces** más "
                                    "probabilidad de estar entre los que se fueron. Esto muestra que ambas cosas "
                                    "van juntas, **no** que las horas extra sean por sí solas la causa.")
                else:
                    st.info(f"➖ **Con esta selección no hay evidencia suficiente de una relación.** "
                            f"La probabilidad de que sea casualidad es {probabilidad_en_palabras(r['p'])}.")
                if not r["esperadas_ok"]:
                    st.caption("⚠️ Algunos subgrupos son muy pequeños; el resultado es solo orientativo.")
                with st.expander("Detalles técnicos (para analistas)"):
                    st.markdown(f"""
- Prueba **χ² de independencia** (tabla 2×2), α = {num(ALPHA, 2)}
- χ² = {num(r['chi2'], 2)} · gl = {r['gl']} · p-value = {r['p']:.3g}
- Tamaño del efecto: **V de Cramér** = {num(r['v'], 3)}
- Supuesto de frecuencias esperadas ≥ 5: {'se cumple' if r['esperadas_ok'] else 'NO se cumple'}
- n (con horas extra) = {r['n_si']} · n (sin horas extra) = {r['n_no']}
- Resultado con toda la empresa (Tarea 3): χ² = 87,56; p ≈ 8,2 × 10⁻²¹; V = 0,244
""")

with tab_hal:
    e = empresa
    st.subheader("Hallazgos y recomendaciones")
    st.caption(f"Esta sección resume el análisis de **los {num(e['n'])} empleados** y no cambia con los filtros.")

    st.info(f"""
**En pocas palabras.** Hacer horas extra es la característica que más se repite entre las personas que dejan
la empresa: se fue el {pct(e['ot_si'])} de quienes trabajan horas extra, frente al {pct(e['ot_no'])} de quienes
no lo hacen, casi 3 de cada 10 contra 1 de cada 10. Esto no prueba que las horas extra *provoquen* las renuncias,
porque también pueden influir el cargo, el salario o la edad, pero sí convierte a las horas extra en la
**señal de alerta temprana** que la empresa ya registra y puede vigilar cada mes.
""")

    st.markdown(f"""
### ¿Qué se analizó?
La información de **{num(e['n'])} empleados** de una empresa ficticia creada por IBM para practicar análisis de
personal: edad, salario, cargo, departamento, años en la empresa, si hacen horas extra y, lo más importante,
**si dejaron o no la empresa**. La pregunta guía fue: *¿qué tienen en común las personas que se van?*

### ¿Qué se encontró?
- **Se fue 1 de cada 6 empleados** ({pct(e['tasa'])}, {num(e['salidas'])} personas).
- **Las horas extra son la señal más clara.** Se fue el {pct(e['ot_si'])} de quienes las hacen, frente al
  {pct(e['ot_no'])} de quienes no. Y esto pasa en **todos** los niveles de salario: entre quienes menos ganan y
  además hacen horas extra, se fue el **{pct(e['bajo_ot'], 0)}**.
- **Quienes se van ganan menos:** \\${num(e['ing_fue'])} al mes en promedio, frente a \\${num(e['ing_queda'])}
  de quienes se quedan. En el grupo de salarios más bajos se fue el {pct(e['ing_bajo'])}; en el más alto, el
  {pct(e['ing_alto'])}.
- **Los jóvenes y los recién llegados se van más.** Entre los menores de 30 años se fue el
  {pct(e['edad_joven'])}, y entre quienes llevaban hasta un año en la empresa, el {pct(e['ant_0_2'])}.
- **Dos cargos concentran el problema:** {e['cargo_1']} ({pct(e['cargo_1_tasa'])}) y {e['cargo_2']}
  ({pct(e['cargo_2_tasa'])}).

### ¿Qué significa?
- Las horas extra pueden servir como **termómetro**: es un dato que la empresa ya tiene y que avisa del riesgo
  antes de que llegue la carta de renuncia.
- El salario importa, pero **no lo explica todo**: muchas personas con sueldos bajos se quedan. Subir salarios
  sin más no garantiza que la gente se quede.
- Los **primeros años** son la etapa más frágil: es cuando la empresa más invierte en formar a alguien y cuando
  más fácil es perderlo.
- Como el salario, el cargo y la edad van de la mano, **ninguno de estos datos prueba una causa**; muestran
  dónde mirar primero.

### Recomendaciones
1. **Vigilar las horas extra cada mes** por equipo y encender una alerta cuando una persona acumule varios meses
   seguidos haciéndolas.
2. **Revisar la carga de trabajo y el salario** de {e['cargo_1']} y {e['cargo_2']}, empezando por quienes ganan
   menos y hacen horas extra, que es el grupo de mayor riesgo.
3. **Acompañar a los nuevos durante sus dos primeros años:** mentoría, conversaciones periódicas sobre su
   continuidad y un plan de carrera visible.
4. **Probar primero en un área piloto** y comparar sus salidas con las de otra área similar durante 6 a 12
   meses. Así se sabrá si la medida realmente ayuda.
""")

    g1, g2 = st.columns(2, gap="large")
    with g1:
        mostrar(grafico_horas_extra(df), clave="hallazgos_horas_extra")
    with g2:
        mostrar(grafico_horas_extra_por_ingreso(df), clave="hallazgos_ingreso")
    st.caption(f"Ambos gráficos usan los {num(len(df))} empleados. Cada barra es el porcentaje de personas del "
               "grupo que dejó la empresa.")

with tab_acerca:
    st.subheader("Acerca del análisis")
    st.markdown(f"""
### Datos
Se usó el conjunto [IBM HR Analytics Employee Attrition & Performance]({URL_DATASET}), publicado en Kaggle, con
{num(len(df))} empleados y 35 variables originales. Son datos **ficticios**, creados por científicos de datos de
IBM con fines educativos. Como el conjunto no indica la moneda, los montos se interpretan en dólares
estadounidenses (USD).

### Método
Este tablero presenta los resultados del análisis exploratorio de datos (EDA) de la Tarea 3; no incluye análisis
nuevos. Contiene estadísticas descriptivas, correlaciones, comparaciones entre grupos y dos pruebas de hipótesis
(t de Welch y chi-cuadrado) con un nivel de confianza del 95 %.

### Limitaciones
- Los datos son de **un solo momento** (corte transversal), así que no muestran cómo cambian las cosas con el
  tiempo.
- Los resultados muestran **asociaciones, no relaciones de causa y efecto**.
- Los datos no distinguen entre salidas voluntarias (renuncias) e involuntarias (despidos).
- Algunos grupos son pequeños, como Recursos Humanos con 63 personas, así que sus cifras son menos confiables.
""")

st.divider()
st.caption("Dashboard construido con Python, Streamlit, pandas, Plotly y SciPy · "
           "Tarea 4 — Comunicación de resultados mediante dashboard interactivo · UNAD 2026")