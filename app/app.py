"""Dashboard de retención de clientes. Ejecutar con: streamlit run app/app.py"""
# pandas maneja las tablas
import pandas as pd
# plotly.express crea gráficos interactivos con una sola instrucción
import plotly.express as px
# graph_objects permite armar gráficos pieza por pieza
import plotly.graph_objects as go
# streamlit construye la página web
import streamlit as st

# Nuestro archivo churn.py, con los datos y los modelos
import churn

# Título de la pestaña, icono y diseño a todo lo ancho
st.set_page_config(page_title="Retención de clientes", page_icon="📉", layout="wide")

# Cada modelo conserva su color en todos los gráficos
COLOR_MODELO = {"Regresión logística": "#257de0", "Random Forest": "#f47230",
                "Red neuronal (MLP)": "#00b894"}
# Colores para clientes que se quedan y que se van
COLOR_ESTADO = {"Se queda": "#257de0", "Se va": "#f47230"}
# Gris para líneas de referencia y datos secundarios
GRIS = "#9c9c9c"
# Nombres en español de las variables
NOMBRES = {
    "gender": "Género", "SeniorCitizen": "Adulto mayor", "Partner": "Tiene pareja",
    "Dependents": "Tiene dependientes", "tenure": "Antigüedad (meses)",
    "PhoneService": "Teléfono", "MultipleLines": "Varias líneas",
    "InternetService": "Internet", "OnlineSecurity": "Seguridad en línea",
    "OnlineBackup": "Copia de seguridad", "DeviceProtection": "Protección de equipo",
    "TechSupport": "Soporte técnico", "StreamingTV": "TV en streaming",
    "StreamingMovies": "Películas en streaming", "Contract": "Contrato",
    "PaperlessBilling": "Factura electrónica", "PaymentMethod": "Forma de pago",
    "MonthlyCharges": "Cargo mensual (US$)", "TotalCharges": "Total pagado",
    "num_servicios": "Número de servicios", "cargo_promedio": "Cargo promedio",
    "primer_anio": "Está en su primer año", "customerID": "Cliente",
    "prob_abandono": "Riesgo", "costo_descuento": "Costo (US$)",
    "beneficio_esperado": "Beneficio esperado (US$)"}
# Nombres en español de los valores
VALORES = {
    "Yes": "Sí", "No": "No", "Female": "Femenino", "Male": "Masculino",
    "Month-to-month": "Mes a mes", "One year": "Un año", "Two year": "Dos años",
    "Fiber optic": "Fibra óptica", "DSL": "DSL", "Electronic check": "Cheque electrónico",
    "Mailed check": "Cheque por correo", "Bank transfer (automatic)": "Transferencia automática",
    "Credit card (automatic)": "Tarjeta automática", "No internet service": "Sin internet",
    "No phone service": "Sin teléfono", 0: "No", 1: "Sí"}


# Traduce un valor; si no está en la lista, lo deja igual
def traducir(valor):
    return VALORES.get(valor, str(valor))


# Lista desplegable que muestra español y devuelve el valor original del dataset
def elegir(columna, opciones, indice=0):
    return st.selectbox(NOMBRES[columna], opciones, index=indice, format_func=traducir)


# Convierte una tabla a CSV que Excel abre con tildes
def a_csv(tabla):
    return tabla.to_csv(index=False).encode("utf-8-sig")


# Límites del eje con espacio a los lados para que quepan las etiquetas
def limites(valores):
    # El cero siempre queda incluido
    bajo, alto = min(0, valores.min()), max(0, valores.max())
    espacio = 0.25 * (alto - bajo)
    # Solo deja espacio a la izquierda si hay valores negativos
    return [bajo - espacio if bajo < 0 else 0, alto + espacio]


# Guarda el resultado en memoria para no repetir la carga en cada clic
@st.cache_resource(show_spinner="Preparando los 3 modelos...")
def obtener_resultados():
    # Carga los modelos guardados o los entrena
    return churn.cargar_resultados()


# Si el usuario reentrenó con su CSV, se usa ese resultado solo en su sesión
r = st.session_state.get("resultados") or obtener_resultados()
# Tabla de clientes con su riesgo y su estado en español
df = r["df"].assign(Estado=r["df"]["Churn"].map({"Yes": "Se va", "No": "Se queda"}))


# Módulo 1: descargar, subir y reentrenar con un CSV
def modulo_datos():
    st.title("Datos")
    # Dos pestañas: el archivo actual y uno propio
    actual, propio = st.tabs(["Dataset actual", "Subir mi archivo"])

    with actual:
        # Tabla original, sin las columnas que agrega la app
        base = r["df"].drop(columns="prob_abandono")
        # Resumen de calidad de los datos
        c1, c2, c3 = st.columns(3)
        c1.metric("Filas", f"{len(base):,}")
        c2.metric("Columnas", base.shape[1])
        c3.metric("Valores vacíos", int(base.isna().sum().sum()))
        st.dataframe(base.head(100), hide_index=True)
        # Botón que descarga el dataset
        st.download_button("Guardar dataset (CSV)", a_csv(base), "dataset_clientes.csv", "text/csv")
        st.caption("También sirve como plantilla: tu archivo debe tener las mismas columnas.")

    with propio:
        # Botón para olvidar el archivo propio
        if "resultados" in st.session_state and st.button("Volver al dataset original"):
            # Borra los resultados de la sesión y recarga la página
            del st.session_state["resultados"]
            st.rerun()
        # Control para elegir un archivo .csv del computador
        archivo = st.file_uploader("Archivo CSV", type="csv")
        # Si no se ha subido nada, termina aquí
        if archivo is None:
            return
        # Intenta leer el archivo
        try:
            nuevo = churn.leer_csv(archivo)
        # Si falla, muestra el error y termina
        except Exception as error:
            st.error(f"No se pudo leer el archivo: {error}")
            return
        # Revisa que tenga las columnas necesarias para predecir
        problema = churn.validar(nuevo, para_entrenar=False)
        if problema:
            st.error(problema)
            return

        st.subheader("Riesgo de estos clientes")
        # Calcula el riesgo con el mejor modelo y ordena de mayor a menor
        riesgo = nuevo.assign(prob_abandono=churn.predecir(r, nuevo))
        riesgo = riesgo.sort_values("prob_abandono", ascending=False)
        # Muestra los primeros 100
        mostrar_clientes(riesgo[["customerID", "Contract", "tenure", "MonthlyCharges",
                                 "prob_abandono"]].head(100))
        # Botón para guardar las predicciones
        st.download_button("Guardar predicciones (CSV)", a_csv(riesgo),
                           "predicciones.csv", "text/csv")

        st.subheader("Entrenar de nuevo con este archivo")
        # Revisa los requisitos para entrenar
        problema = churn.validar(nuevo)
        if problema:
            st.info(f"No se puede entrenar con este archivo. {problema}")
        # Si cumple, ofrece el botón de entrenamiento
        elif st.button("Entrenar los 3 modelos", type="primary"):
            # Muestra una animación mientras entrena
            with st.spinner("Entrenando y ajustando. Puede tardar varios minutos..."):
                st.session_state["resultados"] = churn.entrenar(nuevo)
            # Recarga para que todos los módulos usen el resultado nuevo
            st.rerun()


# Tabla de clientes con títulos en español y una barra de riesgo
def mostrar_clientes(tabla):
    # Traduce el tipo de contrato
    tabla = tabla.assign(Contract=tabla["Contract"].map(traducir))
    # Riesgo de 0 a 100 para mostrarlo como porcentaje
    tabla["prob_abandono"] = tabla["prob_abandono"] * 100
    # Títulos de todas las columnas
    formato = {c: st.column_config.Column(NOMBRES[c]) for c in tabla.columns}
    # Barra de progreso para el riesgo
    formato["prob_abandono"] = st.column_config.ProgressColumn(
        "Riesgo", format="%.0f%%", min_value=0, max_value=100)
    # Las columnas de dinero llevan dos decimales
    for c in ["MonthlyCharges", "costo_descuento", "beneficio_esperado"]:
        if c in tabla.columns:
            formato[c] = st.column_config.NumberColumn(NOMBRES[c], format="%.2f")
    st.dataframe(tabla, hide_index=True, column_config=formato)


# Módulo 2: cifras principales
def modulo_resumen():
    st.title("¿A qué clientes conviene ofrecer descuento?")
    # Marca quiénes se fueron
    abandono = df["Churn"] == "Yes"
    # Clientes activos cuyo riesgo supera el umbral del mejor modelo
    en_riesgo = ~abandono & (df["prob_abandono"] >= r["umbrales"][r["mejor"]])
    # Cuatro tarjetas con los indicadores
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clientes", f"{len(df):,}")
    c2.metric("Tasa de abandono", f"{abandono.mean():.1%}")
    c3.metric("Ingreso mensual perdido",
              f"US$ {df.loc[abandono, 'MonthlyCharges'].sum():,.0f}")
    c4.metric("Clientes activos en riesgo", f"{en_riesgo.sum():,}")

    # Dos columnas para los gráficos
    a, b = st.columns(2)
    # Tasa de abandono por año de antigüedad
    anios = pd.cut(df["tenure"], [-1, 12, 24, 48, 1000],
                   labels=["Hasta 1 año", "1 a 2 años", "2 a 4 años", "Más de 4 años"])
    a.plotly_chart(barras_abandono(anios, "Tasa de abandono según la antigüedad"))
    # Tasa de abandono por contrato
    contrato = pd.Categorical(df["Contract"].map(traducir), ["Mes a mes", "Un año", "Dos años"])
    b.plotly_chart(barras_abandono(pd.Series(contrato, index=df.index),
                                   "Tasa de abandono según el contrato"))
    st.caption(f"Riesgo calculado con: {r['mejor']}.")


# Barras con el porcentaje de abandono de cada grupo
def barras_abandono(grupos, titulo):
    # Promedio de abandono por grupo
    tasa = (df["Churn"] == "Yes").groupby(grupos.rename("Grupo"), observed=True).mean()
    # Un solo color, porque todas las barras miden lo mismo
    fig = px.bar(x=tasa.index.astype(str), y=tasa.values, text_auto=".0%", title=titulo,
                 labels={"x": "", "y": "Tasa de abandono"},
                 color_discrete_sequence=[COLOR_ESTADO["Se va"]])
    # Eje en porcentaje desde cero y barras delgadas
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_layout(bargap=0.5)
    # Etiquetas por fuera de la barra
    fig.update_traces(textposition="outside", cliponaxis=False,
                      hovertemplate="%{x}: %{y:.1%}<extra></extra>")
    return fig


# Módulo 3: exploración de variables
def modulo_exploracion():
    st.title("Exploración de datos")
    # Filtro por tipo de contrato que afecta a todos los gráficos
    contratos = st.multiselect("Filtrar por contrato", list(df["Contract"].unique()),
                               format_func=traducir, placeholder="Todos")
    # Sin selección se usan todos los clientes
    datos = df[df["Contract"].isin(contratos)] if contratos else df
    st.caption(f"{len(datos):,} clientes")
    # Dos pestañas según el tipo de variable
    categorias, numeros = st.tabs(["Por categoría", "Por valor numérico"])

    with categorias:
        # Lista para escoger la variable
        variable = st.selectbox("Variable", [
            "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity",
            "PaperlessBilling", "SeniorCitizen", "Partner", "Dependents"],
            format_func=NOMBRES.get)
        # Grafica solo los clientes filtrados
        st.plotly_chart(barras_abandono(datos[variable].map(traducir),
                                        f"Tasa de abandono según: {NOMBRES[variable]}"))

    with numeros:
        # Lista para escoger la variable
        variable = st.selectbox("Variable numérica", ["tenure", "MonthlyCharges"],
                                format_func=NOMBRES.get)
        # Histograma con los dos grupos superpuestos, cada uno en porcentaje
        fig = px.histogram(datos, x=variable, color="Estado", histnorm="percent", nbins=30,
                           barmode="overlay", opacity=0.6, color_discrete_map=COLOR_ESTADO,
                           labels=NOMBRES, title=f"Distribución de: {NOMBRES[variable]}")
        # Aclara que cada grupo suma 100 %
        fig.update_yaxes(title="% de cada grupo")
        st.plotly_chart(fig)


# Módulo 4: comparación de los tres modelos
def modulo_modelos():
    st.title("Comparación de los 3 modelos")
    # Una pestaña por pregunta
    t1, t2, t3, t4 = st.tabs(["Métricas", "Aciertos y errores", "¿Son fiables los riesgos?",
                              "Variables influyentes"])

    with t1:
        # Marca el mejor valor de cada métrica; en Brier el mejor es el menor
        tabla = (r["metricas"].style.format("{:.3f}")
                 .highlight_max(subset=[c for c in r["metricas"] if c != "Brier"], color="#cce3fd")
                 .highlight_min(subset=["Brier"], color="#cce3fd"))
        st.dataframe(tabla)
        st.caption("Conjunto de prueba (20 %). En Brier, menos es mejor.")
        # Indica si las diferencias son reales
        st.subheader("¿Hay un ganador claro?")
        st.dataframe(r["intervalos"].style.format("{:.3f}", subset=["PR-AUC mínimo",
                                                                    "PR-AUC máximo"]))
        st.caption(f"Elegido por su PR-AUC en validación: {r['mejor']}. "
                   "“Empate técnico” significa que la diferencia puede deberse al azar.")
        # Configuración ganadora de cada modelo
        with st.expander("Configuración elegida en el ajuste"):
            for nombre, valores in r["configuracion"].items():
                st.write(f"**{nombre}:** " + ", ".join(f"{k} = {v}" for k, v in valores.items()))
        # Gráfico vacío para las curvas ROC
        roc = go.Figure()
        # Diagonal que representa adivinar al azar
        roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Azar",
                        line=dict(dash="dash", color=GRIS, width=1))
        # Dibuja una línea por modelo
        for nombre, (fpr, tpr) in r["curvas"].items():
            roc.add_scatter(x=fpr, y=tpr, mode="lines", name=nombre,
                            line=dict(color=COLOR_MODELO[nombre], width=2))
        roc.update_layout(title="Curvas ROC", xaxis_title="Falsos positivos",
                          yaxis_title="Verdaderos positivos")
        st.plotly_chart(roc)

    with t2:
        # Una matriz de confusión por columna
        for col, (nombre, matriz) in zip(st.columns(3), r["matrices"].items()):
            fig = px.imshow(matriz, text_auto=True, title=nombre, x=["Se queda", "Se va"],
                            y=["Se queda", "Se va"], labels=dict(x="Predicho", y="Real"),
                            color_continuous_scale=["#e8f2fe", "#1b64be"])
            # Quita la escala de color, porque los números ya están escritos
            fig.update_layout(coloraxis_showscale=False)
            col.plotly_chart(fig)
        st.caption("Umbral de cada modelo: " + ", ".join(
            f"{nombre} {umbral:.0%}" for nombre, umbral in r["umbrales"].items()))

    with t3:
        st.write("Si el modelo dice 40 % de riesgo, deberían irse unos 40 de cada 100 clientes. "
                 "Mientras más cerca de la diagonal, más fiable es el riesgo.")
        fig = go.Figure()
        # Diagonal de fiabilidad perfecta
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfecto",
                        line=dict(dash="dash", color=GRIS, width=1))
        # Una línea por modelo
        for nombre, (real, predicho) in r["calibracion"].items():
            fig.add_scatter(x=predicho, y=real, mode="lines+markers", name=nombre,
                            line=dict(color=COLOR_MODELO[nombre], width=2), marker=dict(size=8))
        fig.update_layout(title="Riesgo predicho y abandono real")
        fig.update_xaxes(title="Riesgo predicho", tickformat=".0%")
        fig.update_yaxes(title="Abandono real", tickformat=".0%")
        st.plotly_chart(fig)

    with t4:
        # Las 10 variables más importantes, de abajo hacia arriba
        top = r["importancia"].head(10).iloc[::-1]
        fig = px.bar(x=top.values, y=[NOMBRES[v] for v in top.index], orientation="h",
                     title=f"Cuánto empeora el modelo sin cada variable ({r['mejor']})",
                     labels={"x": "Caída del PR-AUC", "y": ""},
                     color_discrete_sequence=[COLOR_MODELO[r["mejor"]]])
        st.plotly_chart(fig)
        st.caption("Las variables parecidas entre sí se reparten la importancia.")


# Módulo 5: probar un cliente inventado
def modulo_simulador():
    st.title("Simulador de cliente")
    # Opciones de sí o no
    si_no = ["No", "Yes"]
    # Tres columnas para el formulario
    c1, c2, c3 = st.columns(3)
    # Columna 1: contrato y cobro
    with c1:
        contrato = elegir("Contract", ["Month-to-month", "One year", "Two year"])
        antiguedad = st.slider(NOMBRES["tenure"], 0, 72, 6)
        cargo = st.slider(NOMBRES["MonthlyCharges"], 18, 120, 80)
        pago = elegir("PaymentMethod", ["Electronic check", "Mailed check",
                                        "Bank transfer (automatic)", "Credit card (automatic)"])
        factura = elegir("PaperlessBilling", si_no, 1)
    # Columna 2: servicios
    with c2:
        internet = elegir("InternetService", ["Fiber optic", "DSL", "No"])
        # Servicios adicionales contratados; sin internet la lista se desactiva
        extras = st.multiselect("Servicios de internet adicionales", churn.EXTRAS_INTERNET,
                                format_func=NOMBRES.get, disabled=internet == "No",
                                placeholder="Ninguno")
        telefono = elegir("PhoneService", si_no, 1)
        # Sin teléfono no se pregunta por varias líneas
        lineas = elegir("MultipleLines", si_no) if telefono == "Yes" else "No phone service"
    # Columna 3: datos personales
    with c3:
        genero = elegir("gender", ["Female", "Male"])
        mayor = elegir("SeniorCitizen", [0, 1])
        pareja = elegir("Partner", si_no)
        dependientes = elegir("Dependents", si_no)

    # Convierte la lista de servicios al formato del dataset
    servicios = {c: "No internet service" if internet == "No" else
                 ("Yes" if c in extras else "No") for c in churn.EXTRAS_INTERNET}
    # Arma una tabla de una fila con lo elegido
    cliente = pd.DataFrame([{
        "customerID": "SIMULADO", "gender": genero, "SeniorCitizen": mayor, "Partner": pareja,
        "Dependents": dependientes, "tenure": antiguedad, "PhoneService": telefono,
        "MultipleLines": lineas, "InternetService": internet, **servicios,
        "Contract": contrato, "PaperlessBilling": factura, "PaymentMethod": pago,
        "MonthlyCharges": float(cargo), "TotalCharges": float(cargo * antiguedad)}])

    st.subheader("Riesgo de abandono")
    # Muestra el resultado de cada modelo
    for col, nombre in zip(st.columns(3), r["modelos"]):
        # Probabilidad de que este cliente se vaya
        p = churn.predecir(r, cliente, nombre)[0]
        col.metric(nombre, f"{p:.0%}")
        # Semáforo según el umbral del modelo
        col.write("🔴 En riesgo" if p >= r["umbrales"][nombre] else "🟢 Estable")

    # Efecto de cada grupo de variables
    efectos = churn.explicar(r, cliente)
    # Naranja si sube el riesgo y azul si lo baja
    fig = go.Figure(go.Bar(
        x=efectos.values, y=efectos.index, orientation="h",
        marker_color=[COLOR_ESTADO["Se va" if v > 0 else "Se queda"] for v in efectos],
        text=[f"{v * 100:+.0f} puntos" for v in efectos], textposition="outside",
        cliponaxis=False, hoverinfo="skip"))
    fig.update_layout(title=f"¿Por qué? Diferencia frente a los clientes que se quedan "
                            f"({r['mejor']})")
    fig.update_xaxes(title="Cambio en el riesgo", tickformat="+.0%", range=limites(efectos))
    st.plotly_chart(fig)
    st.caption("Son asociaciones aprendidas de los datos: no prueban que cambiar una "
               "característica haga que el cliente se quede.")


# Módulo 6: a quién ofrecer descuento
def modulo_campana():
    st.title("Campaña de descuentos")
    # Tres columnas para los controles
    c1, c2, c3 = st.columns(3)
    # Porcentaje de descuento (se divide entre 100) y su duración
    descuento = c1.slider("Descuento (%)", 5, 50, 20) / 100
    meses = c1.slider("Meses con descuento", 1, 12, 3)
    # Supuesto principal: qué parte de los clientes en fuga acepta quedarse
    exito = c2.slider("Clientes en fuga que se retienen (%)", 5, 80, 30) / 100
    # Meses adicionales que se quedaría
    horizonte = c2.slider("Meses de permanencia ganados", 3, 36, 12)
    # Parte del ingreso que es ganancia
    margen = c3.slider("Margen sobre el ingreso (%)", 10, 90, 50) / 100
    # Límite de gasto; cero significa sin límite
    presupuesto = c3.number_input("Presupuesto en US$ (0 = sin límite)", 0, step=1000)
    # Reúne los parámetros para usarlos en todas las funciones
    supuestos = dict(descuento=descuento, meses_descuento=meses, exito=exito,
                     horizonte=horizonte, margen=margen)

    # Riesgo mínimo que justifica el descuento
    minimo = churn.punto_equilibrio(**supuestos)
    if minimo >= 1:
        st.warning("Con estos supuestos el descuento nunca se paga: cuesta más de lo que retiene.")
    else:
        st.info(f"**Regla de decisión:** ofrecer el descuento a quien tenga un riesgo mayor al "
                f"**{minimo:.0%}**. Por debajo, cuesta más de lo que se espera recuperar.")

    # Tres pestañas: lista, comparación y supuestos
    t1, t2, t3 = st.tabs(["A quién contactar", "¿Sirve usar el modelo?",
                          "¿Y si el supuesto falla?"])

    with t1:
        # Calcula el beneficio esperado de cada cliente activo
        tabla = churn.campana(r["df"], **supuestos, presupuesto=presupuesto or None)
        # Deja solo a quienes conviene contactar
        elegidos = tabla[tabla["ofrecer"]]
        # Tres tarjetas de resultados
        m1, m2, m3 = st.columns(3)
        m1.metric("Clientes a contactar", f"{len(elegidos):,} de {len(tabla):,}")
        m2.metric("Costo en descuentos", f"US$ {elegidos['costo_descuento'].sum():,.0f}")
        m3.metric("Beneficio neto esperado", f"US$ {elegidos['beneficio_esperado'].sum():,.0f}")
        # Columnas de la lista final
        columnas = ["customerID", "Contract", "tenure", "MonthlyCharges",
                    "prob_abandono", "costo_descuento", "beneficio_esperado"]
        # Muestra los 100 primeros
        mostrar_clientes(elegidos[columnas].head(100))
        # Botón para descargar la lista completa
        st.download_button("Descargar lista completa (CSV)", a_csv(elegidos[columnas]),
                           "clientes_a_contactar.csv", "text/csv")

    with t2:
        # Beneficio de cada estrategia según quién se fue de verdad
        estrategias = churn.comparar_estrategias(r, **supuestos).sort_values("Beneficio")
        # Los modelos llevan su color; las reglas simples van en gris
        fig = go.Figure(go.Bar(
            x=estrategias["Beneficio"], y=estrategias.index, orientation="h",
            marker_color=[COLOR_MODELO.get(e, GRIS) for e in estrategias.index],
            text=[f"US$ {v:,.0f}" for v in estrategias["Beneficio"]], textposition="outside",
            cliponaxis=False, customdata=estrategias["Contactados"],
            hovertemplate="%{y}: %{customdata} contactados<extra></extra>"))
        fig.update_layout(title="Beneficio neto de cada estrategia (clientes de prueba)")
        fig.update_xaxes(title="Beneficio neto (US$)", range=limites(estrategias["Beneficio"]))
        st.plotly_chart(fig)
        st.caption(f"Calculado con {len(r['prueba']):,} clientes que los modelos no vieron al "
                   "entrenar y con su abandono real. No hacer nada equivale a US$ 0. "
                   "No aplica el presupuesto.")

    with t3:
        # Repite el cálculo con distintas efectividades
        filas = []
        for e in range(5, 85, 5):
            # Cambia solo la efectividad
            tabla_e = churn.comparar_estrategias(r, **{**supuestos, "exito": e / 100})
            # Guarda la estrategia del modelo y la de contactar a todos
            for nombre in [r["mejor"], "A todos"]:
                filas.append({"Efectividad": e / 100, "Estrategia": nombre,
                              "Beneficio": tabla_e.loc[nombre, "Beneficio"]})
        # Una línea por estrategia
        fig = px.line(pd.DataFrame(filas), x="Efectividad", y="Beneficio", color="Estrategia",
                      color_discrete_map={**COLOR_MODELO, "A todos": GRIS},
                      labels={"Beneficio": "Beneficio neto (US$)"},
                      title="Beneficio según cuántos clientes en fuga se logran retener")
        # Marca el supuesto actual y el nivel de cero ganancia
        fig.add_vline(x=exito, line_dash="dash", line_color=GRIS,
                      annotation_text="Supuesto actual")
        fig.add_hline(y=0, line_color=GRIS, line_width=1)
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(fig)
        st.caption("El dataset no registra cómo responden los clientes a una oferta. La "
                   "efectividad real se debe medir con una prueba piloto y un grupo de control.")


# Relaciona cada opción del menú con su función
MODULOS = {"Resumen": modulo_resumen, "Exploración": modulo_exploracion,
           "Comparación de modelos": modulo_modelos, "Simulador de cliente": modulo_simulador,
           "Campaña de descuentos": modulo_campana, "Datos (CSV)": modulo_datos}

# Título de la barra lateral
st.sidebar.title("📉 Retención")
# Menú para escoger el módulo
modulo = st.sidebar.radio("Módulo", list(MODULOS))
# Aviso cuando se está usando un archivo propio
if "resultados" in st.session_state:
    st.sidebar.success("Usando tu archivo CSV")
# Ejecuta el módulo elegido
MODULOS[modulo]()
