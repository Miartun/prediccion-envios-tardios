import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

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

# Función para cargar los recursos
@st.cache_resource
def cargar_recursos():
    try:
        preprocess = joblib.load("preprocess.joblib")
        modelos = {
            "Random Forest (Mejor Modelo)": joblib.load("modelo_random_forest.joblib"),
            "Red Neuronal MLP": joblib.load("modelo_mlp.joblib"),
            "Regresión Logística": joblib.load("modelo_log_reg.joblib")
        }
        return preprocess, modelos
    except Exception as e:
        st.error(f"Error al cargar los modelos o el preprocesador. Asegúrate de tener los archivos .joblib en el mismo directorio. Detalle: {e}")
        return None, None

preprocess, modelos = cargar_recursos()

if preprocess is not None and modelos is not None:
    # Barra lateral
    st.sidebar.header("⚙️ Configuración del Modelo")
    modelo_seleccionado = st.sidebar.selectbox(
        "Selecciona el algoritmo de predicción:",
        list(modelos.keys())
    )

    model = modelos[modelo_seleccionado]

    st.subheader("📥 Entrada de Datos del Envío y Producto")
    st.markdown("Completa los siguientes campos para evaluar el riesgo del despacho:")

    # Crear dos columnas para el formulario
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Variables Numéricas")
        days_scheduled = st.number_input("Días programados de envío (Scheduled Days)", min_value=0, max_value=10, value=4)
        product_price = st.number_input("Precio del Producto ($)", min_value=0.0, max_value=5000.0, value=100.0)
        order_item_qty = st.number_input("Cantidad de Ítems del Pedido", min_value=1, max_value=20, value=1)

        # Logs/Tráfico Web del producto
        st.markdown("**Métricas de Tráfico Web (Producto)**")
        log_avg_hour = st.slider("Promedio de hora de visitas (0-23 hrs)", min_value=0.0, max_value=23.0, value=14.0)

    with col2:
        st.markdown("### Variables Categóricas")
        shipping_mode = st.selectbox("Método de Envío (Shipping Mode)",
                                     ['Standard Class', 'First Class', 'Second Class', 'Same Day'])
        customer_segment = st.selectbox("Segmento de Cliente",
                                       ['Consumer', 'Corporate', 'Home Office'])
        market = st.selectbox("Mercado de Destino",
                              ['LATAM', 'Europe', 'Pacific Asia', 'USCA', 'Africa'])
        type_payment = st.selectbox("Método de Pago",
                                    ['DEBIT', 'TRANSFER', 'PAYMENT', 'CASH'])
        category_name = st.text_input("Categoría del Producto", value="Sporting Goods")
        customer_state = st.text_input("Estado del Cliente (Acrónimo)", value="PR")
        order_region = st.text_input("Región del Pedido", value="Southeast Asia")

        # Algunos IDs fijos por defecto que requiere la estructura del pipeline
        category_id = st.number_input("ID de Categoría", value=73)
        customer_id = st.number_input("ID del Cliente", value=1234)
        department_id = st.number_input("ID del Departamento", value=2)
        order_id = st.number_input("ID de la Orden", value=9999)
        product_card_id = st.number_input("ID de la Tarjeta de Producto", value=1360)

    # Crear el DataFrame de entrada con valores por defecto para variables no solicitadas de manera interactiva
    input_data = {
        'Days for shipment (scheduled)': days_scheduled,
        'Benefit per order': 20.0, # Añadida para evitar error en pipeline
        'Sales per customer': product_price * order_item_qty, # Añadida para evitar error en pipeline
        'Category Id': category_id,
        'Customer Id': customer_id,
        'Customer Zipcode': 999.0, # Valor genérico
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
        'Sales': product_price * order_item_qty, # Estimado como precio * cantidad
        'Order Item Total': product_price * order_item_qty,
        'Order Profit Per Order': 20.0, # Valor predeterminado de beneficio
        'Product Card Id': product_card_id,
        'Product Category Id': category_id,
        'Product Price': product_price,
        'Product Status': 0,
        'log_access_count': 10.0, # Valor por defecto del tráfico web
        'log_unique_ips': 5.0,
        'log_avg_hour': log_avg_hour,
        'log_night_ratio': 0.1,
        'Type': type_payment,
        'Category Name': category_name,
        'Customer Country': 'Puerto Rico',
        'Customer Segment': customer_segment,
        'Customer State': customer_state,
        'Department Name': 'Fitness',
        'Market': market,
        'Order Region': order_region,
        'Shipping Mode': shipping_mode
    }

    # Ajustamos las columnas esperadas por el preprocesador
    df_input = pd.DataFrame([input_data])

    # Línea divisoria y botón de cálculo
    st.markdown("---")
    if st.button("🎯 Realizar Diagnóstico de Envío", type="primary"):
        try:
            # Aplicar preprocesamiento
            features_processed = preprocess.transform(df_input)

            # Ejecutar modelo
            prediction = model.predict(features_processed)[0]
            probabilidad = model.predict_proba(features_processed)[0][1]

            # Mostrar resultados de manera visual
            st.subheader("📊 Resultado de la Predicción:")
            if prediction == 1:
                st.error(f"🚨 **ALTO RIESGO DE RETRASO** (Probabilidad: {probabilidad:.2%})")
                st.write("El envío presenta una alta probabilidad de no cumplir con los tiempos establecidos. Se sugiere revisar la prioridad y el método de despacho.")
            else:
                st.success(f"✅ **ENVÍO SEGURO / A TIEMPO** (Probabilidad de retraso: {probabilidad:.2%})")
                st.write("Las condiciones de la orden indican un despacho óptimo con bajo riesgo de demoras.")
        except Exception as err:
            st.error(f"Ocurrió un error al procesar las variables o realizar la predicción: {err}")
else:
    st.info("Por favor, asegúrate de compilar y entrenar tus modelos en Colab antes de arrancar esta aplicación.")
