
import streamlit as st
import pandas as pd
import joblib
import sklearn

# Título de la aplicación
st.title('Predicción de Especies de Flores Iris')
st.write('Introduce las características de la flor para predecir su especie.')

# Cargar el modelo y el codificador de etiquetas
@st.cache_resource
def load_model_and_encoder():
    nn_model = joblib.load('nn_model.joblib')
    label_encoder = joblib.load('label_encoder.joblib')
    return nn_model, label_encoder

nn_model, label_encoder = load_model_and_encoder()

# Cuadros de entrada para las características de la flor
sepal_length = st.number_input('Largo del sépalo (cm)', min_value=0.0, max_value=10.0, value=1.0, step=0.1)
sepal_width = st.number_input('Ancho del sépalo (cm)', min_value=0.0, max_value=10.0, value=0.3, step=0.1)
petal_length = st.number_input('Largo del pétalo (cm)', min_value=0.0, max_value=10.0, value=1.5, step=0.1)
petal_width = st.number_input('Ancho del pétalo (cm)', min_value=0.0, max_value=10.0, value=1.0, step=0.1)

# Botón para hacer la predicción
if st.button('Predecir Especie'):
    # Preparar los datos de entrada en el formato esperado por el modelo
    flower_data = pd.DataFrame({
        'sepal length (cm)': [sepal_length],
        'sepal width (cm)': [sepal_width],
        'petal length (cm)': [petal_length],
        'petal width (cm)': [petal_width]
    })

    # Realizar la predicción
    prediction = nn_model.predict(flower_data)

    # Decodificar la predicción numérica a la especie original
    decoded_prediction = label_encoder.inverse_transform(prediction)

    st.success(f'La especie predicha para la flor es: {decoded_prediction[0]}')
