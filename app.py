import streamlit as st
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Iris Classification")

st.title("🌸 Iris Classification")

iris = load_iris()

X = iris.data
y = iris.target

model = RandomForestClassifier()
model.fit(X, y)

st.write("Masukkan nilai fitur bunga iris:")

sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.8)
sepal_width = st.slider("Sepal Width", 2.0, 5.0, 3.0)
petal_length = st.slider("Petal Length", 1.0, 7.0, 4.3)
petal_width = st.slider("Petal Width", 0.1, 3.0, 1.3)

prediction = model.predict(
    [[sepal_length, sepal_width, petal_length, petal_width]]
)

species = iris.target_names[prediction[0]]

st.success(f"Hasil Prediksi: {species}")
