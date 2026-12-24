import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Carpeta donde está este archivo: los .joblib se buscan aquí,
# sin importar desde qué carpeta se ejecute la app.
BASE = Path(__file__).parent

# Configuración de la página
st.set_page_config(
    page_title="Predicción de Riesgo en Envíos - Supply Chain",
    page_icon="🚚",
    layout="wide"
)

# Título del Dashboard
st.title("🚚 Monitoreo y Predicción de Entregas Tardías - DataCo")
st.markdown("""
Esta aplicación interactiva de Inteligencia Artificial permite estimar en tiempo real el riesgo de que un pedido sufra retrasos en su entrega (`Late_delivery_risk`), basándose en el análisis de datos de ERP e históricos de tráfico web.
""")


# Carga de recursos. Si falla, lanza el error en vez de devolver None,
# así Streamlit no guarda el fallo en caché.
@st.cache_resource
def cargar_recursos():
    preprocess = joblib.load(BASE / "preprocess.joblib")
    modelos = {
        "Random Forest (Mejor Modelo)": joblib.load(BASE / "modelo_random_forest.joblib"),
        "Red Neuronal MLP": joblib.load(BASE / "modelo_mlp.joblib"),
        "Regresión Logística": joblib.load(BASE / "modelo_log_reg.joblib"),
    }
    return preprocess, modelos


try:
    preprocess, modelos = cargar_recursos()
except Exception as e:
    st.error(f"Error al cargar los modelos o el preprocesador. Detalle: {e}")
    st.stop()


def opciones(columna):
    """Devuelve las categorías que el modelo aprendió para una columna."""
    for nombre, transformador, columnas in preprocess.transformers_:
        if nombre == "cat":
            ohe = transformador.named_steps["ohe"]
            idx = list(columnas).index(columna)
            return sorted(str(c) for c in ohe.categories_[idx])
    return []


def selector(etiqueta, columna, por_defecto):
    """Lista desplegable con las categorías válidas del modelo."""
    valores = opciones(columna)
    indice = valores.index(por_defecto) if por_defecto in valores else 0
    return st.selectbox(etiqueta, valores, index=indice)


# Barra lateral
st.sidebar.header("⚙️ Configuración del Modelo")
modelo_seleccionado = st.sidebar.selectbox(
    "Selecciona el algoritmo de predicción:",
    list(modelos.keys())
)
model = modelos[modelo_seleccionado]

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Desempeño en prueba (ROC-AUC)**
- Random Forest: **0,7773**
- Red Neuronal MLP: 0,7452
- Regresión Logística: 0,7425
""")

st.subheader("📥 Entrada de Datos del Envío y Producto")
st.markdown("Completa los siguientes campos para evaluar el riesgo del despacho:")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🚛 Envío y pedido")
    days_scheduled = st.number_input("Días programados de envío", min_value=0, max_value=10, value=4)
    shipping_mode = selector("Método de envío", "Shipping Mode", "Standard Class")
    product_price = st.number_input("Precio del producto ($)", min_value=0.0, max_value=5000.0, value=100.0)
    order_item_qty = st.number_input("Cantidad de ítems del pedido", min_value=1, max_value=20, value=1)
    type_payment = selector("Método de pago", "Type", "DEBIT")

    st.markdown("**🌐 Tráfico web del producto**")
    log_avg_hour = st.slider("Hora promedio de visitas (0-23 h)", min_value=0.0, max_value=23.0, value=14.0)

with col2:
    st.markdown("### 👤 Cliente y destino")
    customer_segment = selector("Segmento del cliente", "Customer Segment", "Consumer")
    customer_country = selector("País del cliente", "Customer Country", "Puerto Rico")
    customer_state = selector("Estado del cliente", "Customer State", "PR")
    market = selector("Mercado de destino", "Market", "LATAM")
    order_region = selector("Región del pedido", "Order Region", "South America")
    category_name = selector("Categoría del producto", "Category Name", "Sporting Goods")
    department_name = selector("Departamento", "Department Name", "Fitness")

# Identificadores: el modelo los necesita, pero no son relevantes para el usuario
with st.expander("🔧 Opciones avanzadas (identificadores internos)"):
    c1, c2, c3 = st.columns(3)
    category_id = c1.number_input("ID de categoría", value=73)
    department_id = c1.number_input("ID de departamento", value=2)
    customer_id = c2.number_input("ID del cliente", value=1234)
    order_id = c2.number_input("ID de la orden", value=9999)
    product_card_id = c3.number_input("ID de producto", value=1360)

venta = product_price * order_item_qty

# DataFrame de entrada con las 38 columnas que espera el preprocesador
input_data = {
    'Days for shipment (scheduled)': days_scheduled,
    'Benefit per order': 20.0,
    'Sales per customer': venta,
    'Category Id': category_id,
    'Customer Id': customer_id,
    'Customer Zipcode': 999.0,
    'Department Id': department_id,
    'Latitude': 18.0,
    'Longitude': -66.0,
    'Order Customer Id': customer_id,
    'Order Id': order_id,
    'Order Item Cardprod Id': product_card_id,
    'Order Item Discount': 0.0,
    'Order Item Discount Rate': 0.0,
    'Order Item Id': 10000,
    'Order Item Product Price': product_price,
    'Order Item Profit Ratio': 0.1,
    'Order Item Quantity': order_item_qty,
    'Sales': venta,
    'Order Item Total': venta,
    'Order Profit Per Order': 20.0,
    'Product Card Id': product_card_id,
    'Product Category Id': category_id,
    'Product Price': product_price,
    'Product Status': 0,
    'log_access_count': 10.0,
    'log_unique_ips': 5.0,
    'log_avg_hour': log_avg_hour,
    'log_night_ratio': 0.1,
    'Type': type_payment,
    'Category Name': category_name,
    'Customer Country': customer_country,
    'Customer Segment': customer_segment,
    'Customer State': customer_state,
    'Department Name': department_name,
    'Market': market,
    'Order Region': order_region,
    'Shipping Mode': shipping_mode,
}
df_input = pd.DataFrame([input_data])

st.markdown("---")
if st.button("🎯 Realizar Diagnóstico de Envío", type="primary"):
    try:
        features_processed = preprocess.transform(df_input)
        prediction = model.predict(features_processed)[0]
        probabilidad = model.predict_proba(features_processed)[0][1]

        st.subheader("📊 Resultado de la Predicción:")
        st.progress(float(probabilidad), text=f"Probabilidad de retraso: {probabilidad:.2%}")
        if prediction == 1:
            st.error(f"🚨 **ALTO RIESGO DE RETRASO** (Probabilidad: {probabilidad:.2%})")
            st.write("El envío presenta una alta probabilidad de no cumplir con los tiempos establecidos. Se sugiere revisar la prioridad y el método de despacho.")
        else:
            st.success(f"✅ **ENVÍO SEGURO / A TIEMPO** (Probabilidad de retraso: {probabilidad:.2%})")
            st.write("Las condiciones de la orden indican un despacho óptimo con bajo riesgo de demoras.")
        st.caption(f"Modelo utilizado: {modelo_seleccionado}")
    except Exception as err:
        st.error(f"Ocurrió un error al procesar las variables o realizar la predicción: {err}")
