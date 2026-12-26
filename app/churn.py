"""Datos, modelos y decisiones de la campaña de retención (Telco Customer Churn - IBM)."""
# Path permite armar rutas de archivos que funcionan en cualquier sistema
from pathlib import Path

# joblib guarda y carga objetos de Python, como los modelos entrenados
import joblib
# numpy hace operaciones numéricas con arreglos
import numpy as np
# pandas maneja tablas de datos (DataFrames)
import pandas as pd
# calibration_curve compara la probabilidad predicha con lo que ocurrió de verdad
from sklearn.calibration import calibration_curve
# ColumnTransformer aplica un preprocesamiento distinto a cada grupo de columnas
from sklearn.compose import ColumnTransformer
# Modelo de muchos árboles de decisión
from sklearn.ensemble import RandomForestClassifier
# Rellena los valores vacíos
from sklearn.impute import SimpleImputer
# Mide cuánto empeora el modelo al desordenar una variable
from sklearn.inspection import permutation_importance
# Modelo lineal para clasificar en dos clases
from sklearn.linear_model import LogisticRegression
# Funciones para medir la calidad de los modelos
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
# Herramientas para dividir los datos, validar y buscar la mejor configuración
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     train_test_split)
# Red neuronal de capas densas
from sklearn.neural_network import MLPClassifier
# Encadena el preprocesamiento y el modelo en un solo objeto
from sklearn.pipeline import Pipeline
# Convierte categorías en columnas 0/1 y pone los números en la misma escala
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Dirección pública del dataset de IBM
URL_DATOS = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
             "master/data/Telco-Customer-Churn.csv")
# Carpeta principal del proyecto: un nivel arriba de la carpeta app
RAIZ = Path(__file__).resolve().parents[1]
# Lugar donde se guarda el dataset
ARCHIVO_LOCAL = RAIZ / "data" / "Telco-Customer-Churn.csv"
# Lugar donde se guardan los modelos entrenados
ARCHIVO_MODELO = RAIZ / "models" / "modelo_retencion.joblib"
# Número fijo para que los resultados se repitan en cada ejecución
SEMILLA = 42

# Servicios que solo existen si el cliente tiene internet
EXTRAS_INTERNET = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                   "StreamingTV", "StreamingMovies"]
# Todos los servicios que se cuentan por cliente
SERVICIOS = ["PhoneService", "MultipleLines"] + EXTRAS_INTERNET
# Columnas que debe tener cualquier CSV de clientes
COLUMNAS = ["customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
            "PhoneService", "MultipleLines", "InternetService"] + EXTRAS_INTERNET + [
            "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges"]
# Grupos de variables que se cambian juntas al explicar el riesgo de un cliente
FACTORES = {
    "Antigüedad": ["tenure"],
    "Tipo de contrato": ["Contract"],
    "Servicios y cargo mensual": ["InternetService", "MonthlyCharges"] + SERVICIOS,
    "Forma de pago y factura": ["PaymentMethod", "PaperlessBilling"],
    "Datos personales": ["gender", "SeniorCitizen", "Partner", "Dependents"],
}


def leer_csv(origen):
    """Lee un CSV separado por comas o por punto y coma (como lo guarda Excel en español)."""
    # sep=None hace que pandas detecte solo el separador; utf-8-sig quita la marca de Excel
    df = pd.read_csv(origen, sep=None, engine="python", encoding="utf-8-sig")
    # Quita espacios sobrantes en los nombres de las columnas
    df.columns = df.columns.str.strip()
    # Recorre las columnas que deben ser numéricas
    for columna in ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]:
        # Solo si la columna existe en el archivo
        if columna in df.columns:
            # Pasa a texto, quita espacios y cambia la coma decimal por punto
            texto = df[columna].astype(str).str.strip().str.replace(",", ".", regex=False)
            # Convierte a número; lo que no se pueda queda vacío
            df[columna] = pd.to_numeric(texto, errors="coerce")
    # Comprueba que existan las dos columnas
    if {"tenure", "TotalCharges"} <= set(df.columns):
        # TotalCharges está vacío en clientes recién llegados
        df.loc[df["tenure"] == 0, "TotalCharges"] = 0
    # Entrega la tabla limpia
    return df


def validar(df, para_entrenar=True):
    """Devuelve el problema que tiene el archivo, o None si sirve."""
    # Para entrenar también se exige la columna Churn (si el cliente se fue)
    requeridas = COLUMNAS + (["Churn"] if para_entrenar else [])
    # Lista las columnas obligatorias que no están
    faltan = [c for c in requeridas if c not in df.columns]
    # Si falta alguna, lo informa
    if faltan:
        return "Faltan columnas: " + ", ".join(faltan)
    # Un archivo sin filas no sirve
    if df.empty:
        return "El archivo no tiene filas."
    # Un cliente repetido quedaría a la vez en entrenamiento y en prueba
    if df["customerID"].duplicated().any():
        return "Hay clientes repetidos en customerID."
    # Revisa las columnas numéricas indispensables
    for columna in ["SeniorCitizen", "tenure", "MonthlyCharges"]:
        # Si hay algún valor vacío, lo informa
        if df[columna].isna().any():
            return f"La columna {columna} tiene valores vacíos o que no son números."
    # Comprobaciones adicionales para entrenar
    if para_entrenar:
        # Churn solo admite Yes o No
        if not set(df["Churn"].unique()) <= {"Yes", "No"}:
            return "La columna Churn solo puede tener Yes o No."
        # Cuenta cuántos clientes hay de cada tipo
        conteo = df["Churn"].value_counts()
        # Se necesitan suficientes ejemplos de las dos clases
        if len(conteo) < 2 or conteo.min() < 100:
            return "Para entrenar se necesitan al menos 100 filas Yes y 100 filas No."
    # None significa que no hay problemas
    return None


def cargar_datos():
    """Usa el CSV local si existe; si no, lo lee del repositorio público de IBM."""
    # Elige el origen y lo lee
    return leer_csv(ARCHIVO_LOCAL if ARCHIVO_LOCAL.exists() else URL_DATOS)


def crear_variables(df):
    """Ingeniería de características."""
    # Deja solo las variables de entrada: sin identificador, sin respuesta y sin columnas extra
    X = df[COLUMNAS[1:]].copy()
    # Cuenta cuántos servicios tiene contratados cada cliente
    X["num_servicios"] = (X[SERVICIOS] == "Yes").sum(axis=1)
    # Gasto promedio por mes; clip evita dividir entre cero
    X["cargo_promedio"] = X["TotalCharges"] / X["tenure"].clip(lower=1)
    # 1 si el cliente está en su primer año, la etapa con más abandono
    X["primer_anio"] = (X["tenure"] <= 12).astype(int)
    # Entrega las variables de entrada
    return X


def crear_modelos(X):
    """Devuelve, para cada algoritmo, el modelo y las configuraciones que se van a probar."""
    # Nombres de las columnas numéricas
    numericas = X.select_dtypes(include="number").columns.tolist()
    # Las demás columnas son categóricas (texto)
    categoricas = [c for c in X.columns if c not in numericas]

    # Crea un preprocesamiento nuevo para cada modelo
    def preproceso():
        return ColumnTransformer([
            # Numéricas: rellena vacíos con la mediana y estandariza la escala
            ("num", Pipeline([("imputar", SimpleImputer(strategy="median")),
                              ("escalar", StandardScaler())]), numericas),
            # Categóricas: una columna 0/1 por categoría; ignora categorías nuevas
            ("cat", OneHotEncoder(handle_unknown="ignore"), categoricas),
        ])

    # Los tres algoritmos y los valores que se prueban en cada uno
    algoritmos = {
        # C controla la regularización: más pequeño significa un modelo más simple
        "Regresión logística": (
            LogisticRegression(max_iter=3000),
            {"modelo__C": [0.01, 0.1, 1, 10]}),
        # Mínimo de clientes por hoja y parte de las variables que ve cada división
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, random_state=SEMILLA, n_jobs=-1),
            {"modelo__min_samples_leaf": [5, 15, 40],
             "modelo__max_features": ["sqrt", 0.4]}),
        # Tamaño de las capas ocultas y freno al sobreajuste (alpha)
        "Red neuronal (MLP)": (
            MLPClassifier(early_stopping=True, max_iter=300, random_state=SEMILLA),
            {"modelo__hidden_layer_sizes": [(16,), (32, 16), (64, 32)],
             "modelo__alpha": [0.01, 1.0]}),
    }
    # Une el preprocesamiento con cada modelo
    return {nombre: (Pipeline([("pre", preproceso()), ("modelo", modelo)]), opciones)
            for nombre, (modelo, opciones) in algoritmos.items()}


def mejor_umbral(y, p):
    """Umbral de decisión que maximiza F1 (compensa el desbalance de clases)."""
    # Calcula precisión y recall para cada umbral posible
    precision, recall, umbrales = precision_recall_curve(y, p)
    # F1 combina ambas; clip evita dividir entre cero
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    # Devuelve el umbral con el F1 más alto
    return float(umbrales[np.argmax(f1[:-1])])


def comparar_con_mejor(y, probabilidades, mejor, repeticiones=500):
    """Bootstrap: indica si la diferencia de PR-AUC entre modelos es real o es azar."""
    # Generador de números aleatorios con semilla fija
    azar = np.random.default_rng(SEMILLA)
    # Convierte la respuesta a arreglo
    y = np.asarray(y)
    # Una lista de resultados por modelo
    valores = {nombre: [] for nombre in probabilidades}
    # Repite el examen muchas veces con muestras distintas de los mismos clientes
    for _ in range(repeticiones):
        # Elige clientes al azar, con repetición
        muestra = azar.integers(0, len(y), len(y))
        # Mide todos los modelos con la misma muestra
        for nombre, p in probabilidades.items():
            valores[nombre].append(average_precision_score(y[muestra], p[muestra]))
    # Construye la tabla de resultados
    filas = []
    for nombre, lista in valores.items():
        # Intervalo del 95 % del PR-AUC
        bajo, alto = np.percentile(lista, [2.5, 97.5])
        # Intervalo del 95 % de la diferencia frente al modelo elegido
        dif_bajo, dif_alto = np.percentile(
            np.array(lista) - np.array(valores[mejor]), [2.5, 97.5])
        # Si el intervalo de la diferencia incluye el cero, no se distinguen
        if nombre == mejor:
            conclusion = "Modelo elegido"
        elif dif_bajo <= 0 <= dif_alto:
            conclusion = "Empate técnico"
        else:
            conclusion = "Peor" if dif_alto < 0 else "Mejor en prueba"
        filas.append({"Modelo": nombre, "PR-AUC mínimo": bajo, "PR-AUC máximo": alto,
                      "Frente al elegido": conclusion})
    # Entrega la tabla con el modelo como índice
    return pd.DataFrame(filas).set_index("Modelo")


def entrenar(df=None):
    """Entrena con el DataFrame recibido o, si no llega ninguno, con el dataset del proyecto."""
    # Si no se entregan datos, carga los del proyecto
    if df is None:
        df = cargar_datos()
    # Numera las filas desde cero
    df = df.reset_index(drop=True)
    # Variables de entrada
    X = crear_variables(df)
    # Respuesta: 1 si el cliente se fue, 0 si se quedó
    y = (df["Churn"] == "Yes").astype(int)

    # Primero separa el 60 % para entrenar; stratify mantiene la proporción de abandono
    X_ent, X_resto, y_ent, y_resto = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=SEMILLA)
    # Luego divide el resto en dos mitades: 20 % validación y 20 % prueba
    X_val, X_pru, y_val, y_pru = train_test_split(
        X_resto, y_resto, test_size=0.5, stratify=y_resto, random_state=SEMILLA)

    # Cinco partes que conservan la proporción de abandono
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    # Contenedores vacíos para guardar los resultados
    modelos, configuracion, umbrales, pr_val, prob_pru = {}, {}, {}, {}, {}
    metricas, curvas, calibracion, matrices = [], {}, {}, {}
    # Repite los mismos pasos con cada modelo
    for nombre, (modelo, opciones) in crear_modelos(X).items():
        # Prueba cada configuración con validación cruzada y se queda con la mejor
        busqueda = GridSearchCV(modelo, opciones, scoring="average_precision", cv=cv)
        # Entrena solo con el 60 % de entrenamiento
        busqueda.fit(X_ent, y_ent)
        # Guarda el modelo ya ajustado
        modelos[nombre] = busqueda.best_estimator_
        # Guarda la configuración ganadora, sin el prefijo "modelo__"
        configuracion[nombre] = {k.replace("modelo__", ""): v
                                 for k, v in busqueda.best_params_.items()}
        # Probabilidad de abandono en validación
        p_val = modelos[nombre].predict_proba(X_val)[:, 1]
        # Escoge el umbral con validación
        umbrales[nombre] = mejor_umbral(y_val, p_val)
        # Calidad en validación, usada para elegir el mejor modelo
        pr_val[nombre] = average_precision_score(y_val, p_val)

        # Probabilidad de abandono en prueba
        p = modelos[nombre].predict_proba(X_pru)[:, 1]
        prob_pru[nombre] = p
        # Predice 1 si la probabilidad alcanza el umbral
        pred = (p >= umbrales[nombre]).astype(int)
        # Guarda las métricas del modelo
        metricas.append({
            "Modelo": nombre,
            # Porcentaje total de aciertos
            "Exactitud": accuracy_score(y_pru, pred),
            # De los marcados en riesgo, cuántos sí se fueron
            "Precisión": precision_score(y_pru, pred, zero_division=0),
            # De los que se fueron, cuántos se detectaron
            "Recall": recall_score(y_pru, pred),
            # Equilibrio entre precisión y recall
            "F1": f1_score(y_pru, pred),
            # Capacidad de ordenar a los clientes por riesgo
            "ROC-AUC": roc_auc_score(y_pru, p),
            # Resumen de la curva precisión-recall
            "PR-AUC": average_precision_score(y_pru, p),
            # Error de las probabilidades: es la única métrica donde menos es mejor
            "Brier": brier_score_loss(y_pru, p),
        })
        # Puntos de la curva ROC
        fpr, tpr, _ = roc_curve(y_pru, p)
        curvas[nombre] = (fpr, tpr)
        # Riesgo real y riesgo predicho en 8 grupos de igual tamaño
        calibracion[nombre] = calibration_curve(y_pru, p, n_bins=8, strategy="quantile")
        # Tabla de aciertos y errores
        matrices[nombre] = confusion_matrix(y_pru, pred)

    # El mejor modelo se elige con validación; la prueba solo se usa para reportar
    mejor = max(pr_val, key=pr_val.get)

    # Desordena cada variable 5 veces y mide cuánto baja el PR-AUC
    imp = permutation_importance(modelos[mejor], X_pru, y_pru, n_repeats=5,
                                 scoring="average_precision", random_state=SEMILLA)
    # Ordena las variables de más a menos importante
    importancia = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)

    # Probabilidad de cada cliente calculada por un modelo que no lo usó para aprender
    prob = cross_val_predict(modelos[mejor], X, y, cv=cv, method="predict_proba")[:, 1]
    # Añade la probabilidad como una columna nueva
    df = df.assign(prob_abandono=prob)
    # Clientes de prueba con la probabilidad de cada modelo, para comparar estrategias
    prueba = df.loc[X_pru.index, ["MonthlyCharges", "Contract", "Churn"]].assign(**prob_pru)

    # Entrega todo lo que necesitan el notebook y la app
    return {"df": df, "modelos": modelos, "configuracion": configuracion,
            "umbrales": umbrales, "metricas": pd.DataFrame(metricas).set_index("Modelo"),
            "validacion": pd.Series(pr_val),
            "intervalos": comparar_con_mejor(y_pru, prob_pru, mejor), "curvas": curvas,
            "calibracion": calibracion, "matrices": matrices, "mejor": mejor,
            "importancia": importancia, "prueba": prueba}


def guardar_resultados(resultados):
    # Crea la carpeta models si no existe
    ARCHIVO_MODELO.parent.mkdir(exist_ok=True)
    # Guarda los resultados comprimidos en un archivo
    joblib.dump(resultados, ARCHIVO_MODELO, compress=3)


def cargar_resultados():
    """Carga los modelos guardados por el notebook; si no existen, los entrena."""
    # Si ya hay un archivo guardado, lo usa
    if ARCHIVO_MODELO.exists():
        return joblib.load(ARCHIVO_MODELO)
    # Si no, entrena desde cero
    return entrenar()


def predecir(r, clientes, modelo=None):
    """Probabilidad de abandono de una tabla de clientes con el modelo indicado o el mejor."""
    # Prepara las variables y toma la columna de la clase "se va"
    return r["modelos"][modelo or r["mejor"]].predict_proba(crear_variables(clientes))[:, 1]


def explicar(r, cliente, muestra=200):
    """Cuánto sube o baja el riesgo de un cliente por ser distinto a los que se quedan."""
    # Toma al azar un grupo de clientes que se quedaron
    leales = r["df"][r["df"]["Churn"] == "No"]
    leales = leales.sample(min(muestra, len(leales)), random_state=SEMILLA)
    # Riesgo actual del cliente
    actual = predecir(r, cliente)[0]
    # Repite al cliente una vez por cada cliente leal
    copias = cliente.loc[cliente.index.repeat(len(leales))].reset_index(drop=True)
    # Aquí se guarda el efecto de cada factor
    efectos = {}
    # Cambia un grupo de variables a la vez
    for factor, columnas in FACTORES.items():
        # Pone los valores de los clientes leales solo en ese grupo
        cambiado = copias.copy()
        cambiado[columnas] = leales[columnas].to_numpy()
        # Recupera el tipo numérico y mantiene coherente el total pagado
        cambiado = cambiado.astype(cliente.dtypes.to_dict())
        cambiado["TotalCharges"] = cambiado["MonthlyCharges"] * cambiado["tenure"]
        # Diferencia entre su riesgo y el riesgo promedio con esos valores
        efectos[factor] = actual - predecir(r, cambiado).mean()
    # Ordena de menor a mayor efecto
    return pd.Series(efectos).sort_values()

def punto_equilibrio(descuento, meses_descuento, exito, horizonte, margen):
    """Riesgo mínimo a partir del cual el descuento se paga solo."""
    # Costo relativo dividido entre ganancia relativa; el cargo mensual se cancela
    return descuento * meses_descuento / (exito * horizonte * margen)


def campana(df, descuento, meses_descuento, exito, horizonte, margen, presupuesto=None):
    """A quién ofrecer descuento: solo donde el beneficio esperado es positivo.

    descuento, exito y margen van entre 0 y 1. 'exito' es un supuesto: el
    dataset no registra cómo responden los clientes a una oferta.
    """
    # Solo los clientes que siguen activos
    activos = df[df["Churn"] == "No"].copy()
    # Ganancia que se conserva si el cliente se queda
    valor = activos["MonthlyCharges"] * horizonte * margen
    # Dinero que se deja de cobrar por dar el descuento
    activos["costo_descuento"] = activos["MonthlyCharges"] * descuento * meses_descuento
    # Riesgo x efectividad x valor, menos el costo
    activos["beneficio_esperado"] = (activos["prob_abandono"] * exito * valor
                                     - activos["costo_descuento"])
    # Con el mismo descuento para todos, el mayor retorno por peso es el de mayor riesgo
    activos = activos.sort_values("prob_abandono", ascending=False)
    # Se ofrece descuento solo si se espera ganar
    activos["ofrecer"] = activos["beneficio_esperado"] > 0
    # Si hay un presupuesto, se detiene al agotarlo
    if presupuesto is not None:
        activos["ofrecer"] &= activos["costo_descuento"].cumsum() <= presupuesto
    # Entrega la tabla ordenada por riesgo
    return activos


def comparar_estrategias(r, descuento, meses_descuento, exito, horizonte, margen):
    """Beneficio de cada estrategia en clientes de prueba, según quién se fue de verdad."""
    # Clientes que los modelos nunca vieron al entrenar
    p = r["prueba"]
    # Costo de ofrecer el descuento a cada uno
    costo = p["MonthlyCharges"] * descuento * meses_descuento
    # Solo se gana algo con los que de verdad se iban a ir
    ganancia = (p["Churn"] == "Yes") * exito * p["MonthlyCharges"] * horizonte * margen
    # Riesgo mínimo que justifica el descuento
    minimo = punto_equilibrio(descuento, meses_descuento, exito, horizonte, margen)
    # Cada estrategia es una lista de sí o no por cliente
    estrategias = {
        "A todos": pd.Series(True, index=p.index),
        "Solo contrato mensual": p["Contract"] == "Month-to-month",
    }
    # Una estrategia por modelo: contactar a quien supere el riesgo mínimo
    for nombre in r["modelos"]:
        estrategias[nombre] = p[nombre] > minimo
    # Suma el resultado de los clientes contactados
    filas = [{"Estrategia": nombre, "Contactados": int(elegidos.sum()),
              "Beneficio": float((ganancia - costo)[elegidos].sum())}
             for nombre, elegidos in estrategias.items()]
    # Entrega la tabla con la estrategia como índice
    return pd.DataFrame(filas).set_index("Estrategia")
