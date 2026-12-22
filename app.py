import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Deteksi Dropout — Jaya Jaya Institut",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {padding-top: 1.8rem; padding-bottom: 2.5rem;}
        .hero-box {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
            color: #f8fafc;
            padding: 1.4rem 1.7rem;
            border-radius: 14px;
            margin-bottom: 1.2rem;
            border: 1px solid rgba(255,255,255,0.08);
        }
        .hero-box h1 {margin: 0; font-size: 1.65rem; font-weight: 700;}
        .hero-box p {margin: 0.35rem 0 0; color: #cbd5e1; font-size: 0.92rem;}
        .section-tag {
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #2563eb;
            margin-bottom: 0.35rem;
        }
        .result-card {
            padding: 1.15rem 1.35rem;
            border-radius: 12px;
            border: 1px solid #e2e8f0;
            background: #ffffff;
            color: #0f172a;
            margin-top: 0.8rem;
        }
        .result-high {border-left: 6px solid #dc2626; background: #fef2f2;}
        .result-mid  {border-left: 6px solid #d97706; background: #fffbeb;}
        .result-low  {border-left: 6px solid #16a34a; background: #f0fdf4;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load("model/dropout_model.joblib")


def ya_tidak(v):
    return "Ya" if v == 1 else "Tidak"


bundle = load_model()

with st.sidebar:
    st.markdown("### Jaya Jaya Institut")
    st.caption("Panel Early Warning System")
    st.divider()
    st.markdown("**Ambang Risiko**")
    st.markdown("- 🔴 **Tinggi:** ≥ 60%")
    st.markdown("- 🟡 **Sedang:** 30% – 59%")
    st.markdown("- 🟢 **Rendah:** < 30%")
    st.divider()
    st.caption("Gunakan bersama catatan wali akademik & bagian keuangan.")

st.markdown(
    """
    <div class="hero-box">
        <h1>🎓 Deteksi Dini Risiko Dropout</h1>
        <p>Jaya Jaya Institut · Hasil prediksi hanya alat bantu, bukan keputusan akhir.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_pred, tab_info = st.tabs(["Form Prediksi", "Panduan Singkat"])

with tab_pred:
    with st.form("input"):
        kol1, kol2, kol3 = st.columns(3, gap="large")

        with kol1:
            st.markdown('<div class="section-tag">Identitas</div>', unsafe_allow_html=True)
            st.subheader("Profil")
            age = st.number_input("Usia saat mendaftar", 17, 70, 20)
            gender = st.selectbox(
                "Jenis kelamin",
                [0, 1],
                format_func=lambda v: ["Perempuan", "Laki-laki"][v],
            )
            admission = st.number_input("Nilai masuk (0-200)", 0.0, 200.0, 127.0)

        with kol2:
            st.markdown('<div class="section-tag">Administrasi</div>', unsafe_allow_html=True)
            st.subheader("Keuangan")
            tuition = st.selectbox("Uang kuliah lancar?", [1, 0], format_func=ya_tidak)
            debtor = st.selectbox("Punya tunggakan utang?", [0, 1], format_func=ya_tidak)
            scholarship = st.selectbox("Penerima beasiswa?", [0, 1], format_func=ya_tidak)

        with kol3:
            st.markdown('<div class="section-tag">Perkuliahan</div>', unsafe_allow_html=True)
            st.subheader("Akademik")
            enrolled1 = st.number_input("MK diambil semester 1", 0, 30, 6)
            approved1 = st.number_input("MK lulus semester 1", 0, 30, 5)
            grade1 = st.number_input("Nilai rata-rata semester 1 (0-20)", 0.0, 20.0, 12.0)
            approved2 = st.number_input("MK lulus semester 2", 0, 30, 5)
            grade2 = st.number_input("Nilai rata-rata semester 2 (0-20)", 0.0, 20.0, 12.0)

        st.markdown("")
        submit = st.form_submit_button("Prediksi risiko", type="primary", use_container_width=True)

    if submit:
        if approved1 > enrolled1:
            st.error("MK lulus semester 1 tidak boleh melebihi MK yang diambil.")
            st.stop()

        # urutan harus sama dengan features di notebook
        values = [
            age,
            gender,
            admission,
            tuition,
            debtor,
            scholarship,
            enrolled1,
            approved1,
            grade1,
            approved2,
            grade2,
        ]
        data = pd.DataFrame([values], columns=bundle["features"])
        proba = bundle["model"].predict_proba(data)[0, 1]

        st.divider()
        m1, m2, m3 = st.columns([1.2, 1.2, 1.6])
        m1.metric("Probabilitas dropout", f"{proba:.1%}")
        m2.metric("Rasio lulus sem. 1", f"{(approved1 / enrolled1):.0%}" if enrolled1 else "0%")
        with m3:
            st.caption("Indikator visual probabilitas")
            st.progress(float(proba))

        if proba >= 0.6:
            tier_cls, badge, saran = (
                "result-high",
                "Risiko TINGGI",
                "Jadwalkan bimbingan secepatnya dengan dosen wali dan cek status administrasi.",
            )
        elif proba >= 0.3:
            tier_cls, badge, saran = (
                "result-mid",
                "Risiko SEDANG",
                "Pantau kehadiran dan hubungi dosen wali untuk evaluasi mata kuliah.",
            )
        else:
            tier_cls, badge, saran = (
                "result-low",
                "Risiko RENDAH",
                "Lanjutkan pemantauan rutin sesuai jadwal akademik.",
            )

        st.markdown(
            f"""
            <div class="result-card {tier_cls}">
                <strong>{badge}</strong><br/>
                <span>{saran}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Lihat ringkasan input yang dikirim"):
            st.dataframe(data, use_container_width=True, hide_index=True)

with tab_info:
    st.markdown(
        """
        - **Tujuan:** Membantu tim akademik mengidentifikasi mahasiswa yang perlu perhatian lebih awal.
        - **Validasi dasar:** Sistem mencegah input MK lulus semester 1 melebihi MK yang diambil.
        - **Catatan:** Angka probabilitas sebaiknya dibaca berdampingan dengan konteks mahasiswa.
        """
    )