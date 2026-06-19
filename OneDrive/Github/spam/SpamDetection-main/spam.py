import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# ==========================
# Konfigurasi Halaman
# ==========================
st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📨",
)

st.title("📨 SMS Spam Detection")
st.write("Masukkan sebuah pesan SMS untuk mengetahui apakah termasuk **Spam** atau **Bukan Spam**.")

# ==========================
# Load Dataset
# ==========================
@st.cache_data
def load_data():
    df = pd.read_csv(
        "SMSSpamCollection.txt",
        sep="\t",
        header=None,
        names=["label", "message"]
    )
    return df


# ==========================
# Training Model
# ==========================
@st.cache_resource
def train_model(df):
    X = df["message"]
    y = df["label"].map({"ham": 0, "spam": 1})

    vectorizer = TfidfVectorizer()

    X_vector = vectorizer.fit_transform(X)

    model = MultinomialNB()
    model.fit(X_vector, y)

    return model, vectorizer


# Load data dan training
df = load_data()
model, vectorizer = train_model(df)

# ==========================
# Input User
# ==========================
user_input = st.text_area(
    "Masukkan pesan SMS",
    height=150,
    placeholder="Contoh: Congratulations! You've won a free iPhone..."
)

# ==========================
# Prediksi
# ==========================
if st.button("Deteksi"):

    if user_input.strip() == "":
        st.warning("Silakan masukkan pesan SMS terlebih dahulu.")

    else:

        input_vector = vectorizer.transform([user_input])

        prediction = model.predict(input_vector)[0]

        probability = model.predict_proba(input_vector)[0]

        if prediction == 1:
            st.error("🚫 Spam")
        else:
            st.success("✅ Bukan Spam")

        st.write(f"Probabilitas Spam : **{probability[1]*100:.2f}%**")
        st.write(f"Probabilitas Ham : **{probability[0]*100:.2f}%**")
