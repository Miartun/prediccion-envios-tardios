<div align="center">

# 🚚 Predicción y Monitoreo de Envíos Tardíos
### Cadena de Suministro Inteligente con Machine Learning

**Proyecto Integrador ACA N.° 1 · Aprendizaje Automático & Redes Neuronales**
Especialización en Inteligencia Artificial

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data-150458?logo=pandas&logoColor=white)
![Estado](https://img.shields.io/badge/Estado-Desplegado-2ea44f)

[🌐 **Ver la app en vivo**](https://prediccion-envios-tardios-facqre8rzrfbcze2mnkkke.streamlit.app/) · [📓 **Ver el notebook**](ACA1_Aprendizaje_Automatico.ipynb)

</div>

---

## 📑 Contenido

1. [Integrantes](#-integrantes)
2. [Situación problema](#-situación-problema)
3. [Objetivo](#-objetivo)
4. [Dataset](#-dataset)
5. [Arquitectura de datos](#️-arquitectura-de-datos)
6. [Diagrama de flujo](#-diagrama-de-flujo)
7. [Modelos de Machine Learning](#-modelos-de-machine-learning)
8. [Comparativa de evaluación](#-comparativa-de-evaluación)
9. [Aplicación en Streamlit](#-aplicación-en-streamlit)
10. [Cómo ejecutarlo](#️-cómo-ejecutarlo)
11. [Conclusiones](#-conclusiones)
12. [Enlaces públicos](#-enlaces-públicos)

---

## 👥 Integrantes

| Nombre |
|---|
| Michel Andrea Cuenca Gordillo |
| Daniel Esteban López Bernal |
| Michael Artunduaga Parra |
| Gelbard Guillermo Albarracín |
| Diego Alejandro Flórez Guerrero |

---

## ❗ Situación problema

En la cadena de suministro, **los retrasos en las entregas** generan insatisfacción en los clientes, sobrecostos logísticos y pérdida de confianza en la marca. Hoy el riesgo de retraso solo se conoce **cuando el pedido ya llegó tarde**, sin tiempo para reaccionar.

Se necesita una herramienta que **anticipe ese riesgo en el momento en que se registra el pedido**, para priorizar despachos y cambiar el método de envío a tiempo.

---

## 🎯 Objetivo

Construir y comparar **tres modelos de Machine Learning** que estimen el riesgo de que un pedido llegue tarde, y publicar el mejor en una **aplicación web interactiva**.

La variable objetivo es `Late_delivery_risk`:

| Valor | Significado |
|:---:|---|
| `1` | 🚨 Entrega tardía |
| `0` | ✅ Entrega a tiempo |

---

## 📦 Dataset

**DataCo Smart Supply Chain for Big Data Analysis** ([Kaggle](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis))

| Archivo | Contenido | Tamaño |
|---|---|---|
| `DataCoSupplyChainDataset.csv` | Pedidos, envíos, clientes y productos (ERP) | 180.519 filas × 53 columnas |
| `DescriptionDataCoSupplyChain.csv` | Diccionario de datos | Descripción de cada columna |
| `tokenized_access_logs.csv` | Visitas a la tienda web | 466.728 filas × 8 columnas (sin duplicados) |

> Los archivos CSV no se incluyen en este repositorio. La app solo necesita los modelos ya entrenados (`.joblib`).

---

## 🏗️ Arquitectura de datos

| Paso | Qué se hizo |
|---|---|
| **1. Carga** | Lectura de los 3 archivos desde Google Drive. |
| **2. Deduplicación** | Eliminación de registros repetidos en el ERP y en los registros web. |
| **3. Agregación de visitas web** | Por cada producto se calcularon: número de visitas, IPs únicas, hora promedio de visita y proporción de visitas nocturnas (00:00 a 06:00). |
| **4. Cruce (merge)** | *Left join* entre pedidos y métricas web por producto. Los productos sin visitas se completan con 0. |
| **5. Control de fuga de datos** | Se quitaron las variables que revelan el resultado: `Delivery Status`, `Days for shipping (real)`, `Order Status` y las fechas de pedido y envío. |
| **6. Privacidad** | Se quitaron datos personales: correo, nombre, apellido, contraseña y dirección del cliente. |
| **7. Nulos** | Se descartaron `Order Zipcode` y `Product Description` por tener nulos masivos. El resto se imputa con la **mediana** (numéricas) y la **moda** (categóricas). |
| **8. Transformación** | `StandardScaler` para las numéricas y `OneHotEncoder` para las categóricas (máximo 50 categorías). |
| **9. Partición** | 80 % entrenamiento y 20 % prueba, **estratificada** por la variable objetivo. |

**Resultado:** 180.519 registros conservados y **38 variables predictoras** (29 numéricas y 9 categóricas).

---

## 🔀 Diagrama de flujo

```mermaid
flowchart TD
    A[("📄 DataCo ERP<br/>180.519 pedidos")] --> C
    B[("🌐 Registros web<br/>466.728 visitas")] --> B1["Agregación por producto<br/>visitas · IPs · hora · noche"]
    B1 --> C["🔗 Left join por producto"]
    C --> D["🧹 Deduplicación"]
    D --> E["🛡️ Control de fuga de datos<br/>y datos personales"]
    E --> F["🧩 Imputación<br/>mediana · moda"]
    F --> G["⚙️ ColumnTransformer<br/>StandardScaler + OneHotEncoder"]
    G --> H{"✂️ Partición 80/20<br/>estratificada"}
    H --> I1["📈 Regresión Logística"]
    H --> I2["🌳 Random Forest"]
    H --> I3["🧠 Perceptrón Multicapa"]
    I1 --> J["📊 Evaluación<br/>Accuracy · F1 · ROC-AUC"]
    I2 --> J
    I3 --> J
    J --> K["🏆 Selección: Random Forest"]
    K --> L["💾 Exportación .joblib"]
    L --> M["🚀 App en Streamlit Cloud"]
    M --> N["🚨 Alto riesgo / ✅ Envío seguro"]
```

---

## 🤖 Modelos de Machine Learning

### 📈 Regresión Logística · *modelo base*
Calcula la probabilidad de retraso aplicando una función sigmoide a una combinación lineal de las variables. Es simple, rápida e interpretable, y sirve como punto de comparación.
`max_iter=1000`

### 🌳 Random Forest · *ensamble de árboles*
Entrena muchos árboles de decisión, cada uno con una muestra distinta de los datos y de las variables, y decide por votación. Capta relaciones no lineales y es resistente al sobreajuste.
`n_estimators=150` · `max_depth=14`

### 🧠 Perceptrón Multicapa (MLP) · *red neuronal*
Red neuronal artificial con capas ocultas que aprende patrones complejos ajustando pesos mediante retropropagación.
`hidden_layer_sizes=(64, 32)` · `batch_size=512` · `early_stopping=True`

---

## 📊 Comparativa de evaluación

Resultados sobre el 20 % de prueba (36.104 pedidos), ordenados por ROC-AUC:

| 🏅 | Modelo | Accuracy | F1-score | ROC-AUC |
|:---:|---|:---:|:---:|:---:|
| 🥇 | **Random Forest** | **0,7043** | **0,6793** | **0,7773** |
| 🥈 | Perceptrón Multicapa | 0,6968 | 0,6711 | 0,7452 |
| 🥉 | Regresión Logística | 0,6965 | 0,6658 | 0,7425 |

### 🔍 Variables más influyentes (Random Forest)

| Variable | Importancia |
|---|:---:|
| Días programados de envío | 28,0 % |
| Modo de envío: Standard Class | 20,2 % |
| Modo de envío: First Class | 17,0 % |
| Modo de envío: Second Class | 7,7 % |
| Modo de envío: Same Day | 2,7 % |

> 💡 Los **días programados de envío** y el **modo de envío** concentran cerca del **76 %** de la importancia total. Los días programados también tienen la correlación más fuerte con el retraso (Pearson = −0,37).

---

## 💻 Aplicación en Streamlit

La app permite elegir el modelo y obtener un diagnóstico en tiempo real.

- **Panel lateral:** selección del algoritmo (Random Forest, MLP o Regresión Logística).
- **Formulario:** días programados, precio, cantidad, hora promedio de visitas, modo de envío, segmento del cliente, mercado, método de pago, categoría, estado y región.
- **Resultado:** 🚨 **Alto riesgo de retraso** o ✅ **Envío seguro**, con la probabilidad estimada.

### 📸 Capturas

| Vista general | Alto riesgo | Envío seguro |
|:---:|:---:|:---:|
| ![Vista general](capturas/app_general.png) | ![Alto riesgo](capturas/app_alto_riesgo.png) | ![Envío seguro](capturas/app_seguro.png) |

---

## ⚙️ Cómo ejecutarlo

### Opción 1: en línea
Abre la app publicada: **https://prediccion-envios-tardios-facqre8rzrfbcze2mnkkke.streamlit.app/**

### Opción 2: en tu computador

```bash
git clone https://github.com/Miartun/prediccion-envios-tardios.git
cd prediccion-envios-tardios
pip install -r app_streamlit/requirements.txt
streamlit run app_streamlit/app.py
```

> Usa **Python 3.13** para que los modelos `.joblib` carguen sin problemas con `scikit-learn==1.6.1`.

### 📁 Estructura del repositorio

```
prediccion-envios-tardios/
├── app_streamlit/
│   ├── app.py                          # Aplicación Streamlit
│   ├── requirements.txt                # Dependencias
│   ├── preprocess.joblib               # Preprocesador (ColumnTransformer)
│   ├── modelo_random_forest.joblib     # Mejor modelo
│   ├── modelo_mlp.joblib               # Red neuronal
│   └── modelo_log_reg.joblib           # Regresión logística
├── ACA1_Aprendizaje_Automatico.ipynb   # Notebook de análisis y entrenamiento
├── capturas/                           # Imágenes de la app
└── README.md
```

---

## ✅ Conclusiones

1. **Random Forest fue el mejor modelo** en las tres métricas, con un ROC-AUC de **0,7773**. Superó a la Regresión Logística y al MLP por unos 3 puntos.
2. **El modo de envío y los días programados explican la mayor parte del riesgo.** Esto apunta a una acción concreta: revisar qué modos de envío y qué plazos prometidos generan más retrasos.
3. **El control de fuga de datos fue clave.** Al quitar las variables que se conocen después de la entrega, el modelo solo usa información disponible al registrar el pedido. Por eso las métricas son realistas y útiles para anticipar retrasos.
4. **El cruce con los registros web** agregó señales de tráfico por producto, aunque su aporte al modelo fue bajo.
5. **La app en Streamlit** pone el modelo en manos del equipo logístico, que puede evaluar un pedido en segundos.

### ⚠️ Limitaciones y trabajo futuro
- Algunos identificadores (`Customer Id`, `Order Id`) quedaron entre las variables. Conviene quitarlos y reentrenar.
- Explorar modelos de *boosting* (XGBoost, LightGBM) y ajuste de hiperparámetros con validación cruzada.
- Agregar Precision, Recall y matriz de confusión para analizar mejor los errores.

---

## 🔗 Enlaces públicos

| Recurso | Enlace |
|---|---|
| 🌐 Aplicación web | https://prediccion-envios-tardios-facqre8rzrfbcze2mnkkke.streamlit.app/ |
| 💻 Repositorio | https://github.com/Miartun/prediccion-envios-tardios |
| 📓 Notebook | [ACA1_Aprendizaje_Automatico.ipynb](ACA1_Aprendizaje_Automatico.ipynb) |
| 📦 Dataset | [DataCo Smart Supply Chain (Kaggle)](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis) |

---

<div align="center">

Hecho con 💙 por el equipo del Proyecto Integrador ACA N.° 1

</div>
