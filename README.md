# ACA N° 1 — Aprendizaje Automático
## ¿A qué clientes conviene ofrecer descuento para que no se vayan?

**Corporación Unificada Nacional de Educación Superior (CUN)**
**Especialización en Inteligencia Artificial**
**Asignatura:** Aprendizaje Automático
**Docente:** Hamilton Rivera Flor

**Integrantes:**
- _Nombre completo_

## Entregables

| Entregable | Ubicación |
|---|---|
| Notebook | `notebooks/ACA1_Aprendizaje_Automatico.ipynb` |
| Notebook de publicación | `notebooks/ACA1_Publicar_Streamlit.ipynb` |
| Aplicación | `app/` |
| Póster | `poster/` |
| Aplicación pública | _pendiente_ |
| Repositorio | _pendiente_ |
| Video | _pendiente_ |

## Estructura

```
ACA1/
├── .streamlit/config.toml            (colores de la app)
├── app/
│   ├── app.py
│   ├── churn.py
│   └── requirements.txt
├── data/
│   └── Telco-Customer-Churn.csv        (lo crea el notebook)
├── models/
│   └── modelo_retencion.joblib         (lo crea el notebook)
├── notebooks/
│   └── ACA1_Aprendizaje_Automatico.ipynb
├── poster/
│   ├── Poster_Infografia_ACA1.html
│   └── assets/                          (gráficos del notebook)
├── .gitignore
├── requirements.txt
└── README.md
```

## Ejecución

**Notebook:** abrirlo en Google Colab y ejecutar todas las celdas.

**Aplicación:** desde la carpeta `ACA1`:

```bash
python -m streamlit run app/app.py
```

## Modelos

Regresión logística, Random Forest y red neuronal MLP, ajustados con validación cruzada de 5 partes. El modelo se elige por PR-AUC en validación y se reporta en prueba, con intervalos bootstrap para saber si las diferencias son reales.

## Módulos de la app

Resumen, Exploración, Comparación de modelos, Simulador de cliente, Campaña de descuentos y Datos (CSV).

## Datos

Telco Customer Churn (IBM). La efectividad del descuento en la app es un supuesto, no un dato observado.
