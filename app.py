"""
Radar de Posgrado SECIHTI
-------------------------
Dashboard para coordinaciones de posgrado y universidades.
Predice si el perfil de una beca SECIHTI corresponde a Maestría o Doctorado
(área, entidad, institución y fecha de inicio) y genera recomendaciones con Groq.

Dataset: Personas Beneficiarias de Becas S190, 2do. semestre 2025 (SECIHTI) · datos.gob.mx
"""
import json

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from groq import Groq

# ============================================================
# Configuración general
# ============================================================
st.set_page_config(page_title="Radar de Posgrado SECIHTI", page_icon="🎓", layout="wide")

MESES = {1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril", 5: "Mayo", 6: "Junio", 7: "Julio",
         8: "Agosto", 9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre"}
COLORES = {"Maestria": "#60a5fa", "Doctorado": "#8b5cf6"}
NOMBRES_VARIABLES = {"area_conocimiento": "Área de conocimiento", "entidad": "Entidad federativa",
                     "institucion": "Institución", "anio_inicio": "Año de inicio", "mes_inicio": "Mes de inicio"}


# ============================================================
# Carga de modelo y datos (se guardan en caché)
# ============================================================
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo.pkl")


@st.cache_data
def cargar_datos():
    df = pd.read_csv("becas_limpio.csv")
    with open("metricas.json", encoding="utf-8") as f:
        metricas = json.load(f)
    return df, metricas


@st.cache_data(ttl=3600)
def detectar_modelo_groq(api_key: str) -> str:
    """Detecta un modelo de chat activo en Groq (la lista cambia con el tiempo)."""
    preferidos = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
    activos = [m.id for m in Groq(api_key=api_key).models.list().data]
    for p in preferidos:
        if p in activos:
            return p
    excluir = ("whisper", "guard", "tts", "playai", "orpheus")
    return [m for m in activos if not any(x in m.lower() for x in excluir)][0]


def pct_doctorado(datos: pd.DataFrame) -> float:
    return float((datos["nivel_estudios"] == "Doctorado").mean() * 100) if len(datos) else 0.0


modelo = cargar_modelo()
df, metricas = cargar_datos()

# ============================================================
# Barra lateral: perfil a evaluar
# ============================================================
st.sidebar.title("🎓 Perfil a evaluar")
area = st.sidebar.selectbox("Área de conocimiento", sorted(df["area_conocimiento"].unique()))
entidad = st.sidebar.selectbox("Entidad federativa", sorted(df["entidad"].unique()),
                               index=sorted(df["entidad"].unique()).index("Sinaloa")
                               if "Sinaloa" in df["entidad"].unique() else 0)
instituciones = df.loc[df["entidad"] == entidad, "institucion"].value_counts().index.tolist()
institucion = st.sidebar.selectbox("Institución", instituciones)
anio = st.sidebar.slider("Año de inicio de la beca", 2021, 2025, 2025)
mes = st.sidebar.selectbox("Mes de inicio", list(MESES), index=8, format_func=lambda m: MESES[m])
st.sidebar.caption("Fuente: Becas S190, 2do. semestre 2025 · SECIHTI · datos.gob.mx")

entrada = pd.DataFrame([{"area_conocimiento": area, "entidad": entidad, "institucion": institucion,
                         "anio_inicio": anio, "mes_inicio": mes}])
proba = modelo.predict_proba(entrada)[0]
p_doc = float(proba[1])
grado = "Doctorado" if p_doc >= 0.5 else "Maestría"

df_inst = df[df["institucion"] == institucion]
df_ent = df[df["entidad"] == entidad]
df_area = df[df["area_conocimiento"] == area]

# ============================================================
# Encabezado y tarjetas generales
# ============================================================
st.title("🎓 Radar de Posgrado SECIHTI")
st.write("Herramienta para **coordinaciones de posgrado y universidades**: muestra cómo se reparten las becas "
         "SECIHTI entre Maestría y Doctorado, predice el perfil de una beca y genera recomendaciones con IA "
         "para fortalecer la oferta de posgrado.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Becas analizadas", f"{metricas['registros']:,}")
c2.metric("Becas de Doctorado", f"{metricas['pct_doctorado'] * 100:.1f}%")
c3.metric("Precisión del modelo", f"{metricas['accuracy'] * 100:.1f}%",
          delta=f"+{(metricas['accuracy'] - metricas['linea_base']) * 100:.1f} pts vs. adivinar")
c4.metric("Instituciones", f"{df['institucion'].nunique():,}")

tab_pred, tab_datos, tab_modelo, tab_ia = st.tabs(
    ["🔮 Predicción", "📊 Explorar datos", "🧠 Cómo funciona el modelo", "🤖 Recomendaciones IA"]
)

# ============================================================
# Pestaña 1: Predicción
# ============================================================
with tab_pred:
    st.subheader("Resultado para el perfil seleccionado")
    r1, r2, r3 = st.columns(3)
    r1.metric("Grado más probable", grado)
    r2.metric("Probabilidad de Doctorado", f"{p_doc * 100:.1f}%")
    r3.metric("Probabilidad de Maestría", f"{proba[0] * 100:.1f}%")

    g1, g2 = st.columns(2)
    with g1:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=p_doc * 100, number={"suffix": "%"},
            title={"text": "Inclinación hacia Doctorado"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": COLORES["Doctorado"]},
                   "steps": [{"range": [0, 50], "color": "rgba(96,165,250,0.25)"},
                             {"range": [50, 100], "color": "rgba(139,92,246,0.25)"}],
                   "threshold": {"line": {"color": "white", "width": 3}, "value": 50}},
        ))
        gauge.update_layout(height=300, margin=dict(t=60, b=10, l=30, r=30))
        st.plotly_chart(gauge)

    with g2:
        comparacion = pd.DataFrame({
            "Nivel": ["Nacional", f"Área: {area[:25]}", f"Entidad: {entidad}", "Su institución"],
            "% Doctorado": [pct_doctorado(df), pct_doctorado(df_area), pct_doctorado(df_ent), pct_doctorado(df_inst)],
        })
        fig = px.bar(comparacion, x="% Doctorado", y="Nivel", orientation="h", text_auto=".1f",
                     title="% de becas de Doctorado: su institución vs. el resto")
        fig.update_traces(marker_color=COLORES["Doctorado"])
        fig.update_layout(height=300, margin=dict(t=60, b=10), yaxis_title=None)
        st.plotly_chart(fig)

    # Escenario: cómo cambia la probabilidad según el año de inicio
    escenarios = pd.concat([entrada.assign(anio_inicio=a) for a in range(2021, 2026)], ignore_index=True)
    escenarios["Probabilidad de Doctorado (%)"] = modelo.predict_proba(escenarios)[:, 1] * 100
    fig = px.line(escenarios, x="anio_inicio", y="Probabilidad de Doctorado (%)", markers=True,
                  title="Escenario: probabilidad de Doctorado según el año de inicio (mismo perfil)")
    fig.update_traces(line_color=COLORES["Doctorado"])
    fig.update_layout(xaxis_title="Año de inicio", yaxis_range=[0, 100], height=320)
    st.plotly_chart(fig)
    st.caption("Las becas que iniciaron hace 3 años o más y siguen vigentes casi siempre son de Doctorado, "
               "porque una Maestría dura alrededor de 2 años.")

    st.info(f"**{institucion}** tiene {len(df_inst):,} becas vigentes: "
            f"{pct_doctorado(df_inst):.0f}% de Doctorado y {100 - pct_doctorado(df_inst):.0f}% de Maestría.")

# ============================================================
# Pestaña 2: Explorar datos
# ============================================================
with tab_datos:
    d1, d2 = st.columns(2)
    with d1:
        reparto = df["nivel_estudios"].value_counts().reset_index()
        reparto.columns = ["Nivel", "Becas"]
        fig = px.pie(reparto, names="Nivel", values="Becas", hole=0.5, color="Nivel",
                     color_discrete_map=COLORES, title="Reparto nacional de becas")
        st.plotly_chart(fig)
    with d2:
        por_anio = df.groupby(["anio_inicio", "nivel_estudios"]).size().reset_index(name="Becas")
        fig = px.bar(por_anio, x="anio_inicio", y="Becas", color="nivel_estudios",
                     color_discrete_map=COLORES, barmode="group",
                     title="Becas vigentes según el año en que iniciaron")
        fig.update_layout(xaxis_title="Año de inicio", legend_title=None)
        st.plotly_chart(fig)

    por_area = df.groupby(["area_conocimiento", "nivel_estudios"]).size().reset_index(name="Becas")
    fig = px.bar(por_area, x="Becas", y="area_conocimiento", color="nivel_estudios", orientation="h",
                 color_discrete_map=COLORES, title="Becas por área de conocimiento")
    fig.update_layout(yaxis_title=None, legend_title=None, height=420, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig)

    por_entidad = df.groupby(["entidad", "nivel_estudios"]).size().reset_index(name="Becas")
    fig = px.bar(por_entidad, x="Becas", y="entidad", color="nivel_estudios", orientation="h",
                 color_discrete_map=COLORES, title="Becas por entidad federativa")
    fig.update_layout(yaxis_title=None, legend_title=None, height=800, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig)

    top = df_ent.groupby(["institucion", "nivel_estudios"]).size().reset_index(name="Becas")
    top_nombres = df_ent["institucion"].value_counts().index[:10]
    top = top[top["institucion"].isin(top_nombres)]
    top["institucion"] = top["institucion"].str.slice(0, 60)
    fig = px.bar(top, x="Becas", y="institucion", color="nivel_estudios", orientation="h",
                 color_discrete_map=COLORES, title=f"Top 10 instituciones en {entidad}")
    fig.update_layout(yaxis_title=None, legend_title=None, height=450, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig)

# ============================================================
# Pestaña 3: Cómo funciona el modelo
# ============================================================
with tab_modelo:
    st.markdown(
        "**Pregunta que responde el modelo:** dado el perfil de una beca (área, entidad, institución y fecha "
        "de inicio), ¿es de **Doctorado** o de **Maestría**?\n\n"
        "- **Algoritmo:** Random Forest (100 árboles) dentro de un `Pipeline` con `OneHotEncoder`.\n"
        "- **Entrenamiento:** 80% de los datos para entrenar, 20% para probar (estratificado).\n"
        "- **Variables excluidas a propósito:** nombre del programa, convocatoria, monto y fecha de fin, "
        "porque revelan directamente el grado (fuga de datos)."
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy (prueba)", f"{metricas['accuracy'] * 100:.1f}%")
    m2.metric("Validación cruzada", f"{metricas['cv_media'] * 100:.1f}%",
              help=f"Promedio de 5 particiones, ± {metricas['cv_std'] * 100:.2f} pts")
    m3.metric("Línea base", f"{metricas['linea_base'] * 100:.1f}%", help="Si siempre se adivina Maestría")
    m4.metric("Precisión al decir Doctorado", f"{metricas['reporte']['Doctorado']['precision'] * 100:.1f}%")

    e1, e2 = st.columns(2)
    with e1:
        etiquetas = ["Maestría", "Doctorado"]
        fig = px.imshow(metricas["matriz_confusion"], text_auto=True, color_continuous_scale="Purples",
                        x=[f"Predijo {e}" for e in etiquetas], y=[f"Real {e}" for e in etiquetas],
                        title="Matriz de confusión (datos de prueba)")
        fig.update_layout(coloraxis_showscale=False, height=380)
        st.plotly_chart(fig)
    with e2:
        imp = pd.Series(metricas["importancia"]).rename(index=NOMBRES_VARIABLES).sort_values()
        fig = px.bar(x=imp.values * 100, y=imp.index, orientation="h", text_auto=".1f",
                     title="¿Qué variables pesan más en la decisión? (%)")
        fig.update_traces(marker_color=COLORES["Doctorado"])
        fig.update_layout(xaxis_title="Importancia (%)", yaxis_title=None, height=380)
        st.plotly_chart(fig)

    st.caption("El modelo acierta muy bien las Maestrías (recall "
               f"{metricas['reporte']['Maestría']['recall'] * 100:.0f}%) y cuando dice Doctorado casi siempre "
               f"tiene razón (precisión {metricas['reporte']['Doctorado']['precision'] * 100:.0f}%).")

# ============================================================
# Pestaña 4: Recomendaciones con Groq
# ============================================================
with tab_ia:
    st.write(f"Perfil: **{area}** · **{institucion}** ({entidad}) · inicio {MESES[mes]} {anio} → "
             f"**{grado}** ({p_doc * 100:.1f}% Doctorado)")
    enfoque = st.radio("Enfoque de las recomendaciones",
                       ["Estrategia institucional", "Impacto social y equidad", "Atracción de becas"],
                       horizontal=True)

    if st.button("✨ Generar recomendaciones", type="primary"):
        try:
            api_key = st.secrets["GROQ_API_KEY"]
            modelo_llm = detectar_modelo_groq(api_key)
            prompt = (
                "Eres consultor en política de posgrado en México. Una coordinación de posgrado analiza este perfil "
                "con datos oficiales de becas SECIHTI (programa S190):\n"
                f"- Área: {area}\n- Entidad: {entidad}\n- Institución: {institucion}\n"
                f"- Inicio de beca: {MESES[mes]} {anio}\n"
                f"- Predicción del modelo: {grado} (probabilidad de Doctorado {p_doc * 100:.1f}%)\n"
                f"- % de becas de Doctorado: institución {pct_doctorado(df_inst):.0f}%, entidad "
                f"{pct_doctorado(df_ent):.0f}%, área {pct_doctorado(df_area):.0f}%, nacional {pct_doctorado(df):.0f}%\n"
                f"- Becas vigentes en la institución: {len(df_inst):,}\n\n"
                f"Enfoque solicitado: {enfoque}.\n"
                "Da 4 recomendaciones concretas, breves y accionables para la institución, basadas en estos números. "
                "Cierra con un indicador sugerido para medir el avance. Responde en español con viñetas."
            )
            with st.spinner(f"Consultando Groq ({modelo_llm})..."):
                resp = Groq(api_key=api_key).chat.completions.create(
                    model=modelo_llm, messages=[{"role": "user", "content": prompt}], temperature=0.6,
                )
            st.session_state["recomendacion"] = resp.choices[0].message.content
            st.session_state["modelo_llm"] = modelo_llm
        except KeyError:
            st.error("Falta GROQ_API_KEY en los secrets de Streamlit (.streamlit/secrets.toml).")
        except Exception as e:
            st.error(f"No se pudo consultar Groq: {e}")

    if "recomendacion" in st.session_state:
        st.caption(f"Modelo de Groq detectado: `{st.session_state['modelo_llm']}`")
        st.markdown(st.session_state["recomendacion"])
