import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model_jantung.pkl")

def pilih(label, opsi):
    return st.selectbox(label, list(opsi), format_func=opsi.get)

st.title("Prediksi Risiko Penyakit Jantung")
st.caption("Proyek akademik, bukan alat diagnosis medis.")

data = {
    "age": st.number_input("Umur (tahun)", 20, 100, 50),
    "sex": pilih("Jenis kelamin", {0: "Perempuan", 1: "Laki-laki"}),
    "cp": pilih("Jenis nyeri dada", {1: "Angina tipikal", 2: "Angina atipikal", 3: "Nyeri non-angina", 4: "Tanpa gejala"}),
    "trestbps": st.number_input("Tekanan darah istirahat (mm Hg)", 80, 220, 130),
    "chol": st.number_input("Kolesterol (mg/dl)", 100, 600, 240),
    "fbs": pilih("Gula darah puasa > 120 mg/dl", {0: "Tidak", 1: "Ya"}),
    "restecg": pilih("Hasil EKG istirahat", {0: "Normal", 1: "Kelainan ST-T", 2: "Hipertrofi ventrikel kiri"}),
    "thalach": st.number_input("Detak jantung maksimum", 60, 220, 150),
    "exang": pilih("Nyeri dada saat olahraga", {0: "Tidak", 1: "Ya"}),
    "oldpeak": st.number_input("Depresi ST (oldpeak)", 0.0, 7.0, 1.0, 0.1),
    "slope": pilih("Kemiringan segmen ST", {1: "Naik", 2: "Datar", 3: "Turun"}),
    "ca": pilih("Jumlah pembuluh utama (ca)", {0: "0", 1: "1", 2: "2", 3: "3"}),
    "thal": pilih("Thal", {3: "Normal", 6: "Cacat tetap", 7: "Cacat reversibel"}),
}

if st.button("Prediksi"):
    X = pd.DataFrame([data])
    prob = model.predict_proba(X)[0, 1]
    if model.predict(X)[0] == 1:
        st.error(f"Berisiko penyakit jantung (probabilitas {prob:.1%})")
    else:
        st.success(f"Tidak berisiko (probabilitas sakit {prob:.1%})")
