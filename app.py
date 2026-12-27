import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Risiko Kredit", page_icon="🏦", layout="centered"
)


@st.cache_resource
def load_bundle():
    return joblib.load("rf_credit_risk_bundle.joblib")


bundle = load_bundle()
model = bundle["model"]
artefak = bundle["artefak"]
FEATURE_NAMES = bundle["feature_names"]
CAT_COLS = bundle["cat_cols"]
IMPUTE_COLS = bundle["impute_cols"]
LABEL_MAPPING = bundle["label_mapping"]


def preprocess_single_input(
    df_raw: pd.DataFrame, artefak: dict, feature_names: list
) -> pd.DataFrame:
    df_proc = df_raw.copy()[feature_names]
    for col in IMPUTE_COLS:
        df_proc[col] = df_proc[col].fillna(artefak["medians"][col])

    usia = df_proc["Usia"].iloc[0]
    masa_kerja = df_proc["Lama Masa Kerja"].iloc[0]
    if not (18 <= usia <= 100):
        raise ValueError(f"Usia ({usia}) di luar batas valid (18 - 100 tahun).")
    if not (0 <= masa_kerja <= 50):
        raise ValueError(
            f"Lama Masa Kerja ({masa_kerja}) di luar batas valid (0 - 50 tahun)."
        )

    for col in CAT_COLS:
        le = artefak["encoders"][col]
        mode_str = artefak["modes"][col]
        df_proc[col] = (
            df_proc[col]
            .astype(str)
            .apply(lambda v: v if v in set(le.classes_) else mode_str)
        )
        df_proc[col] = le.transform(df_proc[col])

    scaler = artefak["scaler"]
    return pd.DataFrame(
        scaler.transform(df_proc), columns=feature_names, index=df_proc.index
    )

st.title("Sistem Prediksi Risiko Kredit")
st.write(
    "Aplikasi berbasis **Random Forest** untuk memprediksi kelayakan dan risiko gagal bayar pinjaman."
)

with st.form("form_prediksi"):
    col1, col2 = st.columns(2)

    with col1:
        usia = st.number_input(
            "Usia Peminjam (18 - 100 tahun)",
            min_value=18,
            max_value=100,
            value=25,
            step=1,
        )
        pendapatan = st.number_input(
            "Pendapatan Tahunan", min_value=1.0, value=59000.0, step=1000.0
        )
        rumah = st.selectbox(
            "Status Kepemilikan Rumah", ["RENT", "OWN", "MORTGAGE", "OTHER"]
        )
        masa_kerja_kosong = st.checkbox(
            "Masa kerja tidak diketahui",
            help="Jika dicentang, nilai akan diisi otomatis menggunakan imputasi median dari data latih.",
        )
        masa_kerja = st.number_input(
            "Lama Masa Kerja (tahun)",
            min_value=0.0,
            max_value=50.0,
            value=3.0,
            disabled=masa_kerja_kosong,
        )
        tujuan = st.selectbox(
            "Tujuan Pinjaman",
            [
                "PERSONAL",
                "EDUCATION",
                "MEDICAL",
                "VENTURE",
                "HOMEIMPROVEMENT",
                "DEBTCONSOLIDATION",
            ],
        )

    with col2:
        peringkat = st.selectbox(
            "Peringkat Pinjaman", ["A", "B", "C", "D", "E", "F", "G"]
        )
        nominal = st.number_input(
            "Nominal Pinjaman", min_value=1.0, value=10000.0, step=500.0
        )
        suku_bunga_kosong = st.checkbox(
            "Suku bunga tidak diketahui",
            help="Jika dicentang, nilai akan diisi otomatis menggunakan imputasi median dari data latih.",
        )
        suku_bunga = st.number_input(
            "Suku Bunga (%)",
            min_value=0.0,
            value=11.5,
            step=0.1,
            disabled=suku_bunga_kosong,
        )
        riwayat_gb = st.radio(
            "Pernah Gagal Bayar Sebelumnya?", ["N", "Y"], horizontal=True
        )
        histori_kredit = st.number_input(
            "Lama Histori Kredit (tahun)", min_value=0, value=3, step=1
        )

    submitted = st.form_submit_button(
        "🔍 Prediksi Risiko Kredit", use_container_width=True
    )

if submitted:
    rasio_otomatis = round(nominal / pendapatan, 2)
    st.info(
        f"Rasio Pinjaman terhadap Pendapatan: **{rasio_otomatis:.2f}** ({rasio_otomatis * 100:.1f}%)"
    )

    data_baru = pd.DataFrame([{
        "Usia": usia,
        "Pendapatan": pendapatan,
        "Status Kepemilikan Rumah": rumah,
        "Lama Masa Kerja": np.nan if masa_kerja_kosong else masa_kerja,
        "Tujuan Pinjaman": tujuan,
        "Peringkat Pinjaman": peringkat,
        "Nominal Pinjaman": nominal,
        "Suku Bunga": np.nan if suku_bunga_kosong else suku_bunga,
        "Rasio Pinjaman": rasio_otomatis,
        "Riwayat Gagal Bayar": riwayat_gb,
        "Lama Histori Kredit": histori_kredit,
    }])

    try:
        X_input_scaled = preprocess_single_input(
            data_baru, artefak, FEATURE_NAMES
        )
        pred_kelas = int(model.predict(X_input_scaled)[0])
        proba = model.predict_proba(X_input_scaled)[0]

        status_teks = LABEL_MAPPING[pred_kelas]
        prob_lancar = proba[0] * 100
        prob_gagal = proba[1] * 100

        st.divider()
        st.subheader("Hasil Prediksi")

        if pred_kelas == 0:
            st.success(f"**Status Kredit: {status_teks.upper()}** (Kelas 0)")
        else:
            st.error(f"**Status Kredit: {status_teks.upper()}** (Kelas 1)")

        c1, c2 = st.columns(2)
        c1.metric("Probabilitas Lancar", f"{prob_lancar:.2f}%")
        c2.metric("Probabilitas Gagal Bayar", f"{prob_gagal:.2f}%")

        # Progress bar visual
        st.write("Visualisasi Risiko Gagal Bayar:")
        st.progress(int(prob_gagal))

    except ValueError as err:
        st.error(f"Error Validasi: {err}")