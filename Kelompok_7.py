import streamlit as st
import pandas as pd
import numpy as np
import sympy as sp
from scipy.sparse import csr_matrix

# Set layout halaman web
st.set_page_config(page_title="Aljabar Matriks", layout="wide")
st.title("Portofolio Aljabar Matriks")
st.caption(
    "Analisis Distribusi Arus Mesh pada Rangkaian Resistor DC "
    "| Penyusun: Nur Solikhin (26032014001), Muhammad Daniswara Firjatullah (26032014061), "
    "Rizqy Naufal Rudiansyah (26032014006) — Kelas 2026B"
)

# Menu navigasi samping (mengikuti struktur dokumen portofolio)
pilihan_menu = st.sidebar.selectbox(
    "Pilih Menu Analisis:",
    [
        "1. Dashboard Solusi SPL & Daya Rangkaian",
        "2. Ruang Kolom, Ruang Null & Norma Terkecil",
        "3. Kuadrat Terkecil Sistem 5×4 & Residual",
        "4. Nilai Eigen, Diagonalisasi & Transformasi Linier",
        "5. Dekomposisi LU, SVD, Pseudoinvers & Sparsitas",
    ],
)

# DATA MODEL RANGKAIAN STUDI KASUS (4 x 4)
MATRIKS_A_DEFAULT = np.array([
    [0.0, 0.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, -1.0],
    [2.0, 1.0, -2.0, 2.0],
])
VEKTOR_B_DEFAULT = np.array([2.0, 3.0, 1.0, 13.0])

NAMA_PERSAMAAN = ["Sumber 2 A", "Sumber 3 A", "Sumber 1 A", "KVL Supermesh"]
NAMA_VARIABEL = ["I₁", "I₂", "I₃", "I₄"]


def format_polinomial_karakteristik(koef):
    suku = []
    derajat = len(koef) - 1
    for i, c in enumerate(koef):
        if abs(c) < 1e-9:
            continue
        p = derajat - i
        tanda = "-" if c < 0 else "+"
        nilai = abs(c)
        str_nilai = "" if (np.isclose(nilai, 1.0) and p > 0) else f"{nilai:g}"
        str_var = "" if p == 0 else ("λ" if p == 1 else f"λ^{p}")
        bagian = f"{str_nilai}{str_var}"
        if not suku:
            suku.append(f"-{bagian}" if tanda == "-" else bagian)
        else:
            suku.append(f" {tanda} {bagian}")
    return "p(λ) = " + "".join(suku) + " = 0"


def format_pecahan_sympy(val):
    val_s = sp.nsimplify(val, rational=True)
    return str(val_s)


def konversi_csv_excel(df):
    return df.to_csv(index=False, sep=";").encode("utf-8-sig")


# MENU 1: DASHBOARD SOLUSI SPL & DAYA RANGKAIAN (B.1)
def hitung_langkah_obe(A_in, b_in):
    M = np.column_stack((A_in.astype(float), b_in.astype(float)))
    langkah = [("Matriks Augmented Awal [A | b]", M.copy())]

    # Langkah 1: R1 <-> R2
    M[[0, 1]] = M[[1, 0]]
    langkah.append(("Langkah 1: R₁ ↔ R₂", M.copy()))

    # Langkah 2: R2 <-> R3
    M[[1, 2]] = M[[2, 1]]
    langkah.append(("Langkah 2: R₂ ↔ R₃", M.copy()))

    # Langkah 3: R1 <- -R1
    M[0] = -1.0 * M[0]
    langkah.append(("Langkah 3: R₁ ← −R₁", M.copy()))

    # Langkah 4: R4 <- R4 - 2*R1
    M[3] = M[3] - 2.0 * M[0]
    langkah.append(("Langkah 4: R₄ ← R₄ − 2R₁", M.copy()))

    # Langkah 5: R1 <- R1 + R2
    M[0] = M[0] + M[1]
    langkah.append(("Langkah 5: R₁ ← R₁ + R₂", M.copy()))

    # Langkah 6: R4 <- R4 - 3*R2
    M[3] = M[3] - 3.0 * M[1]
    langkah.append(("Langkah 6: R₄ ← R₄ − 3R₂", M.copy()))

    # Langkah 7: R4 <- R4 + 2*R3
    M[3] = M[3] + 2.0 * M[2]
    langkah.append(("Langkah 7: R₄ ← R₄ + 2R₃", M.copy()))

    # Langkah 8: R4 <- (1/5)*R4
    M[3] = M[3] / 5.0
    langkah.append(("Langkah 8: R₄ ← (1/5)R₄", M.copy()))

    # Langkah 9: R1 <- R1 + R4 dan R2 <- R2 + R4
    M[0] = M[0] + M[3]
    M[1] = M[1] + M[3]
    langkah.append(("Langkah 9: R₁ ← R₁ + R₄ dan R₂ ← R₂ + R₄ (RREF)", M.copy()))

    return langkah


if pilihan_menu == "1. Dashboard Solusi SPL & Daya Rangkaian":
    st.subheader("Dashboard Solusi SPL (Ax = b) & Analisis Daya Rangkaian")
    st.write(
        "Menampilkan matriks koefisien A dan vektor konstanta b dari studi kasus rangkaian DC empat kalang, "
        "perhitungan Operasi Baris Elementer (OBE / Gauss–Jordan), hasil akhir solusi arus mesh x, "
        "serta tabel dan grafik batang arus mesh dan daya tiap resistor."
    )

    A = MATRIKS_A_DEFAULT.copy()
    b = VEKTOR_B_DEFAULT.copy()

    st.subheader("1. Matriks Koefisien A dan Vektor Konstanta b")
    kol1, kol2 = st.columns([2, 1])
    with kol1:
        st.write("**Matriks Koefisien A (4 × 4)**")
        st.dataframe(pd.DataFrame(A, columns=NAMA_VARIABEL, index=NAMA_PERSAMAAN), use_container_width=True)
    with kol2:
        st.write("**Vektor Konstanta b (4 × 1)**")
        st.dataframe(pd.DataFrame({"b": b}, index=NAMA_PERSAMAAN), use_container_width=True)

    st.subheader("2. Perhitungan Operasi Baris Elementer (OBE — Gauss–Jordan)")
    langkah_obe = hitung_langkah_obe(A, b)
    kolom_aug = NAMA_VARIABEL + ["b"]

    for idx_awal in range(0, len(langkah_obe), 2):
        cols_obe = st.columns(2)
        for offset in range(2):
            if idx_awal + offset < len(langkah_obe):
                judul_langkah, matriks_langkah = langkah_obe[idx_awal + offset]
                with cols_obe[offset]:
                    st.write(f"**{judul_langkah}**")
                    df_step = pd.DataFrame(
                        np.where(np.isclose(matriks_langkah, 0.0), 0.0, np.round(matriks_langkah, 4)),
                        columns=kolom_aug,
                        index=["R₁", "R₂", "R₃", "R₄"],
                    )
                    st.dataframe(df_step, use_container_width=True)

    x_sol = langkah_obe[-1][1][:, -1]

    st.subheader("3. Hasil Akhir Solusi Arus Mesh (x) & Daya Tiap Resistor")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Arus I₁", f"{x_sol[0]:.4f} A")
    m2.metric("Arus I₂", f"{x_sol[1]:.4f} A")
    m3.metric("Arus I₃", f"{x_sol[2]:.4f} A")
    m4.metric("Arus I₄", f"{x_sol[3]:.4f} A")

    st.success(
        f"Hasil akhir penyelesaian SPL menggunakan OBE diperoleh solusi arus mesh: "
        f"x = [{x_sol[0]:.4g}, {x_sol[1]:.4g}, {x_sol[2]:.4g}, {x_sol[3]:.4g}]ᵀ A."
    )

    df_arus = pd.DataFrame({
        "Mesh": ["Mesh 1 (I₁)", "Mesh 2 (I₂)", "Mesh 3 (I₃)", "Mesh 4 (I₄)"],
        "Arus (A)": np.round(x_sol, 4),
    })

    I1, I2, I3, I4 = x_sol
    data_resistor = [
        ("Resistor Kiri Atas", "I₁", I1),
        ("Resistor Tengah Horizontal", "I₁ − I₃", I1 - I3),
        ("Resistor Tengah Vertikal Bawah", "I₄ − I₃", I4 - I3),
        ("Resistor Kanan Atas", "I₂", I2),
        ("Resistor Kanan Bawah", "I₄", I4),
    ]
    df_daya = pd.DataFrame({
        "Resistor (1 Ω)": [r[0] for r in data_resistor],
        "Rumus Arus": [r[1] for r in data_resistor],
        "Arus (A)": [round(r[2], 4) for r in data_resistor],
        "Daya (W)": [round(r[2] ** 2, 4) for r in data_resistor],
    })

    kt1, kt2 = st.columns(2)
    with kt1:
        st.write("**Tabel Hasil Akhir Arus Mesh**")
        st.dataframe(df_arus, hide_index=True, use_container_width=True)
    with kt2:
        st.write("**Tabel Hasil Akhir Arus & Daya Tiap Resistor (P = I²R)**")
        st.dataframe(df_daya, hide_index=True, use_container_width=True)
        st.metric("Total Daya Diserap Resistor", f"{df_daya['Daya (W)'].sum():.4f} W")

    st.subheader("4. Grafik Distribusi Arus Mesh & Daya Tiap Resistor")
    kg1, kg2 = st.columns(2)
    with kg1:
        st.write("**Grafik Batang Arus Mesh (A)**")
        st.bar_chart(df_arus.set_index("Mesh")[["Arus (A)"]], height=260)
    with kg2:
        st.write("**Grafik Batang Daya Tiap Resistor (W)**")
        st.bar_chart(df_daya.set_index("Resistor (1 Ω)")[["Daya (W)"]], height=260)

    st.download_button(
        "Unduh Tabel Daya Resistor (.csv)",
        konversi_csv_excel(df_daya),
        file_name="hasil_daya_resistor_topik3.csv",
        mime="text/csv",
    )


# MENU 2: RUANG KOLOM, RUANG NULL & NORMA TERKECIL (TUGAS 1–3)
elif pilihan_menu == "2. Ruang Kolom, Ruang Null & Norma Terkecil":
    st.subheader("Identifikasi Konsep: Ruang Kolom, Ruang Null & Ortogonalitas")
    st.write(
        "Membuktikan kebebasan linier kolom A, rank dan dimensi ruang fundamental, "
        "konsistensi dan ruang null beserta tafsir fisiknya, "
        "serta ortogonalitas terhadap baris A dan solusi norma terkecil."
    )

    A = MATRIKS_A_DEFAULT.copy()
    b = VEKTOR_B_DEFAULT.copy()
    Ab = np.column_stack((A, b))

    rank_A = int(np.linalg.matrix_rank(A))
    rank_Ab = int(np.linalg.matrix_rank(Ab))
    nullity_A = A.shape[1] - rank_A
    det_A = float(np.linalg.det(A))
    x_sol = np.linalg.solve(A, b)

    st.subheader("1. Dependensi Linier, Rank, Basis Ruang Kolom, dan Dimensi")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("rank(A)", rank_A)
    m2.metric("(Col(A))", rank_A)
    m3.metric("(Row(A))", rank_A)
    m4.metric("det(A)", f"{det_A:.4g}")

    st.dataframe(
        pd.DataFrame(A, columns=["c₁ (Kolom 1)", "c₂ (Kolom 2)", "c₃ (Kolom 3)", "c₄ (Kolom 4)"]),
        hide_index=True,
        use_container_width=True,
    )
    st.success(
        "Keempat kolom matriks A memiliki pivot pada RREF sehingga **bebas linier** "
        "(tidak ada kombinasi linier tak-trivial yang menghasilkan vektor nol) dan membentuk basis Col(A) = ℝ⁴."
    )

    st.subheader("2. Konsistensi Sistem, Basis Ruang Null, Tafsir Fisik, dan Solusi Umum")
    kc1, kc2, kc3 = st.columns(3)
    kc1.metric("rank(A)", rank_A)
    kc2.metric("rank([A | b])", rank_Ab)
    kc3.metric("nullity(A)", nullity_A)

    st.info("Solusi Umum: x = x_p + x_h = [2, 5, 2, 4]ᵀ + [0, 0, 0, 0]ᵀ = [2, 5, 2, 4]ᵀ")
    st.write(
        "**Tafsir Fisik:** Karena rank(A) = rank([A | b]) = 4 dan nullity(A) = 0, maka Null(A) = {0} dengan basis himpunan kosong (∅). "
        "Secara fisik, tidak ada arus sirkulasi bebas dalam jaringan rangkaian; distribusi arus mesh bersifat tunggal dan ditentukan penuh oleh sumber tegangan serta sumber arus."
    )

    st.subheader("3. Ortogonalitas terhadap Baris A dan Solusi Norma Terkecil")
    v_null = np.zeros(4)
    hasil_dot = A @ v_null
    ko1, ko2 = st.columns(2)
    with ko1:
        st.write("**Verifikasi Hasil Kali Titik Baris A dengan v ∈ Null(A)**")
        st.dataframe(
            pd.DataFrame({"Baris ke-": ["R₁", "R₂", "R₃", "R₄"], "rᵢ · v": hasil_dot}),
            hide_index=True,
            use_container_width=True,
        )
    with ko2:
        st.write("**Norma Euclidean Solusi Terkecil**")
        st.metric("Norma Solusi ‖x_min‖₂", f"{np.linalg.norm(x_sol):.4f} A")
        st.metric("Verifikasi Galat ‖Ax − b‖₂", f"{np.linalg.norm(A @ x_sol - b):.2e}")

    st.success(
        "Null(A) = (Row(A))⊥ = {0}. Karena sistem memiliki solusi tunggal, "
        "x = [2, 5, 2, 4]ᵀ secara otomatis menjadi solusi dengan norma Euclidean minimum (‖x‖₂ = √49 = 7 A)."
    )


# MENU 3: KUADRAT TERKECIL SISTEM 5x4 & RESIDUAL (TUGAS 4)
elif pilihan_menu == "3. Kuadrat Terkecil Sistem 5×4 & Residual":
    st.subheader("Data Tidak Konsisten, Solusi Kuadrat Terkecil, dan Residual ")
    st.write(
        "Setelah dilakukan penyesuaian data menjadi sistem persamaan linier berukuran 5 × 4, "
        "dicari solusi pendekatan terbaik melalui persamaan normal AᵀAx̂ = Aᵀb "
        "beserta vektor galat e = b − Ax̂ dan pemeriksaan ortogonalitas residual Aᵀe = 0."
    )

    nilai_tambahan_i2 = st.number_input("Nilai Data Penyesuaian Baris ke-5:", value=6.0, step=0.1)

    A_5x4 = np.vstack([MATRIKS_A_DEFAULT, [0.0, 1.0, 0.0, 0.0]])
    b_5x1 = np.append(VEKTOR_B_DEFAULT, nilai_tambahan_i2)

    # Perhitungan numerik & simbolik (pecahan eksak seperti di dokumen Word)
    rank_A5 = int(np.linalg.matrix_rank(A_5x4))
    rank_Ab5 = int(np.linalg.matrix_rank(np.column_stack((A_5x4, b_5x1))))

    A5_sym = sp.Matrix(A_5x4).applyfunc(lambda v: sp.nsimplify(v, rational=True))
    b5_sym = sp.Matrix(b_5x1).applyfunc(lambda v: sp.nsimplify(v, rational=True))
    x_hat_sym = (A5_sym.T * A5_sym).LUsolve(A5_sym.T * b5_sym)
    e_sym = b5_sym - A5_sym * x_hat_sym
    norm_e_sym = sp.simplify(sp.sqrt((e_sym.T * e_sym)[0]))

    x_hat = np.array(x_hat_sym.tolist(), dtype=float).flatten()
    e_vec = np.array(e_sym.tolist(), dtype=float).flatten()
    norm_e = float(np.linalg.norm(e_vec))
    At_e = A_5x4.T @ e_vec

    st.subheader("1. Sistem Persamaan Linier Modifikasi (5 × 4) & Uji Konsistensi")
    kol1, kol2 = st.columns([2, 1])
    with kol1:
        st.write("**Matriks A (5 × 4)**")
        st.dataframe(
            pd.DataFrame(A_5x4, columns=NAMA_VARIABEL, index=NAMA_PERSAMAAN + ["Penyesuaian Data I₂"]),
            use_container_width=True,
        )
    with kol2:
        st.write("**Vektor b (5 × 1)**")
        st.dataframe(
            pd.DataFrame({"b": b_5x1}, index=NAMA_PERSAMAAN + ["Penyesuaian Data I₂"]),
            use_container_width=True,
        )

    kr1, kr2 = st.columns(2)
    kr1.metric("rank(A)", rank_A5)
    kr2.metric("rank([A | b])", rank_Ab5)
    if rank_A5 != rank_Ab5:
        st.warning("Karena rank(A) = 4 ≠ rank([A | b]) = 5, sistem 5 × 4 terbukti **tidak konsisten**.")
    else:
        st.success("Sistem konsisten dengan galat nol.")

    st.subheader("2. Solusi Kuadrat Terkecil (x̂) & Vektor Galat (b − Ax̂)")
    ks1, ks2 = st.columns(2)
    with ks1:
        st.write("**Solusi Kuadrat Terkecil x̂**")
        df_xhat = pd.DataFrame({
            "Komponen": NAMA_VARIABEL,
            "Nilai Eksak": [format_pecahan_sympy(v) for v in x_hat_sym],
            "Desimal (A)": np.round(x_hat, 4),
        })
        st.dataframe(df_xhat, hide_index=True, use_container_width=True)
    with ks2:
        st.write("**Vektor Galat e = b − Ax̂**")
        tabel_ls = pd.DataFrame({
            "Persamaan": NAMA_PERSAMAAN + ["Penyesuaian Data I₂"],
            "b": np.round(b_5x1, 4),
            "Ax̂": np.round(A_5x4 @ x_hat, 4),
            "Galat Eksak": [format_pecahan_sympy(v) for v in e_sym],
            "Galat Desimal": np.round(e_vec, 4),
        })
        st.dataframe(tabel_ls, hide_index=True, use_container_width=True)

    st.subheader("3. Besar Galat Kuadrat Terkecil & Pemeriksaan Residual")
    km1, km2, km3 = st.columns(3)
    km1.metric("Besar Galat ‖b − Ax̂‖ (Desimal)", f"{norm_e:.4f}")
    km2.metric("Bentuk Eksak ‖b − Ax̂‖", str(norm_e_sym))
    km3.metric("Pemeriksaan ‖Aᵀe‖", f"{np.linalg.norm(At_e):.2e}")

    st.success(
        f"Nilai galat yang tidak nol (≈ {norm_e:.4f}) mengonfirmasi sistem tidak konsisten sehingga x̂ menjadi solusi pendekatan terbaik "
        f"dengan simpangan kuadrat minimum. Hasil pemeriksaan residual menghasilkan Aᵀe = {np.round(At_e, 10)}, "
        "membuktikan vektor residual tegak lurus terhadap ruang kolom matriks A."
    )

    st.download_button(
        "Unduh Hasil Kuadrat Terkecil (.csv)",
        konversi_csv_excel(tabel_ls),
        file_name="hasil_kuadrat_terkecil_topik3.csv",
        mime="text/csv",
    )

# MENU 4: NILAI EIGEN, DIAGONALISASI & TRANSFORMASI LINIER (TUGAS 5–6)
elif pilihan_menu == "4. Nilai Eigen, Diagonalisasi & Transformasi Linier":
    st.subheader("Nilai Eigen, Diagonalisasi & Transformasi Linier ")
    st.write(
        "Menghitung persamaan polinomial karakteristik det(λI − A) = 0, mencari empat nilai eigen dengan bantuan Python (NumPy), "
        "membentuk ruang eigen riil pada ℝ⁴, memeriksa diagonalisasi , "
        "serta menganalisis transformasi linier T(x) = Ax dan Teorema Rank–Nullity ."
    )

    A = MATRIKS_A_DEFAULT.copy()

    st.subheader("1. Nilai Eigen, Vektor Eigen, dan Diagonalisasi Matriks A ")
    koef_poli = np.round(np.poly(A), 6)
    st.info(f"Persamaan Karakteristik: {format_polinomial_karakteristik(koef_poli)}")
    st.write(
        "Pengujian Teorema Akar Rasional terhadap kandidat faktor konstanta (±1 dan ±5) tidak menghasilkan nilai nol, "
        "sehingga pencarian akar dilanjutkan dengan komputasi numerik NumPy:"
    )

    eigvals_raw, eigvecs_raw = np.linalg.eig(A)
    urutan = sorted(
        range(len(eigvals_raw)),
        key=lambda idx: (
            0 if abs(eigvals_raw[idx].imag) < 1e-10 else 1,
            eigvals_raw[idx].real,
            -eigvals_raw[idx].imag,
        ),
    )
    eigvals = eigvals_raw[urutan]
    eigvecs = eigvecs_raw[:, urutan]

    baris_eigen = []
    jumlah_riil = 0
    for i, (val, vec) in enumerate(zip(eigvals, eigvecs.T)):
        is_riil = abs(val.imag) < 1e-10
        if abs(vec[1]) > 1e-10:
            vec = vec / vec[1]
        if is_riil:
            jumlah_riil += 1
            str_val = f"{val.real:.4f}"
            str_jenis = "Bilangan Riil"
            str_ruang = f"E({val.real:.4f}) = {{ x = t [{', '.join(f'{v.real:.4f}' for v in vec)}]ᵀ, t ∈ ℝ }}"
        else:
            str_val = f"{val.real:.4f} {'+' if val.imag >= 0 else '-'} {abs(val.imag):.4f}i"
            str_jenis = "Bilangan Kompleks"
            str_ruang = "Tidak memiliki ruang eigen pada ℝ⁴"
        baris_eigen.append({
            "Nilai Eigen": f"λ{i+1} ≈ {str_val}",
            "Jenis Bilangan": str_jenis,
            "Ruang Eigen pada ℝ⁴": str_ruang,
        })

    st.dataframe(pd.DataFrame(baris_eigen), hide_index=True, use_container_width=True)
    st.warning(
        f"Oleh karena A adalah matriks 4 × 4 sedangkan hanya ada **{jumlah_riil} vektor basis** di dalam kedua ruang eigen tersebut, "
        "maka tidak terdapat matriks P sehingga matriks A **tidak dapat didiagonalisasi**."
    )

    st.subheader("2. Transformasi Linier, Kernel, Range, dan Teorema Rank–Nullity ")
    krn1, krn2, krn3 = st.columns(3)
    krn1.metric("rank(T) = (Range(T))", 4)
    krn2.metric("nullity(T) = (Ker(T))", 0)
    krn3.metric("rank(T) + nullity(T)", "4 + 0 = 4")

    st.write("Uji pemetaan transformasi linier T(x) = Ax dari ℝ⁴ ke ℝ⁴ (Ker(T) = Null(A) = {0}, Range(T) = Col(A) = ℝ⁴):")
    kt1, kt2, kt3, kt4 = st.columns(4)
    tx1 = kt1.number_input("Masukkan I₁ (A)", value=2.0, step=0.5)
    tx2 = kt2.number_input("Masukkan I₂ (A)", value=5.0, step=0.5)
    tx3 = kt3.number_input("Masukkan I₃ (A)", value=2.0, step=0.5)
    tx4 = kt4.number_input("Masukkan I₄ (A)", value=4.0, step=0.5)

    x_uji = np.array([tx1, tx2, tx3, tx4])
    Tx = A @ x_uji

    st.dataframe(
        pd.DataFrame({
            "Persamaan Rangkaian": NAMA_PERSAMAAN,
            "Hasil Pemetaan T(x) = Ax": np.round(Tx, 4),
        }),
        hide_index=True,
        use_container_width=True,
    )

# MENU 5: DEKOMPOSISI LU, SVD, PSEUDOINVERS & SPARSITAS (TUGAS 7)
else:
    st.subheader("Dekomposisi LU, Pivot Nol, Nilai Singular, Pseudoinvers, dan Sparsitas ")
    st.write(
        "Faktorisasi PA = LU dengan permutasi baris karena pivot awal a₁₁ = 0, "
        "dekomposisi nilai singular SVD (A = UΣVᵀ) dan pseudoinvers Moore–Penrose A⁺ = VΣ⁺Uᵀ, "
        "serta analisis sparsitas dan representasi matriks sparse CSR."
    )

    A = MATRIKS_A_DEFAULT.copy()

    st.subheader("1. Dekomposisi LU dengan Permutasi Baris (PA = LU)")
    st.write("Pivot a₁₁ = 0 ditangani dengan penukaran baris urutan (R₄, R₃, R₁, R₂):")
    perm = [3, 2, 0, 1]
    P_mat = np.eye(4)[perm]
    PA = P_mat @ A
    L_mat = np.eye(4)
    U_mat = PA.copy()
    for k in range(3):
        for i in range(k + 1, 4):
            L_mat[i, k] = U_mat[i, k] / U_mat[k, k]
            U_mat[i, :] -= L_mat[i, k] * U_mat[k, :]

    kl1, kl2, kl3 = st.columns(3)
    with kl1:
        st.write("**Matriks Permutasi P**")
        st.dataframe(pd.DataFrame(P_mat.astype(int)), hide_index=True, use_container_width=True)
    with kl2:
        st.write("**Matriks Segitiga Bawah L**")
        st.dataframe(pd.DataFrame(np.round(L_mat, 4)), hide_index=True, use_container_width=True)
    with kl3:
        st.write("**Matriks Segitiga Atas U**")
        st.dataframe(pd.DataFrame(np.round(U_mat, 4)), hide_index=True, use_container_width=True)

    st.success(
        f"Verifikasi galat faktorisasi ‖PA − LU‖₂ = {np.linalg.norm(P_mat @ A - L_mat @ U_mat):.2e}. "
        "Seluruh elemen pivot pada diagonal utama U bernilai tak-nol sehingga A non-singular (det(A) = −5)."
    )

    st.subheader("2. Nilai Singular (SVD) & Pseudoinvers Moore–Penrose (A⁺)")
    ATA = A.T @ A
    eig_ATA = np.linalg.eigvalsh(ATA)[::-1]
    _, S_svd, _ = np.linalg.svd(A)
    A_pinv = np.linalg.pinv(A)

    ks1, ks2 = st.columns(2)
    with ks1:
        st.write("**Nilai Eigen AᵀA & Nilai Singular σᵢ = √λᵢ(AᵀA)**")
        st.dataframe(
            pd.DataFrame({
                "Indeks": ["1", "2", "3", "4"],
                "Nilai Eigen λᵢ(AᵀA)": np.round(eig_ATA, 4),
                "Nilai Singular σᵢ": np.round(S_svd, 4),
            }),
            hide_index=True,
            use_container_width=True,
        )
    with ks2:
        st.write("**Pseudoinvers Moore–Penrose A⁺ = VΣ⁺Uᵀ = A⁻¹**")
        st.dataframe(
            pd.DataFrame(np.round(A_pinv, 4), columns=NAMA_PERSAMAAN, index=NAMA_VARIABEL),
            use_container_width=True,
        )

    st.subheader("3. Analisis Sparsitas & Representasi Matriks Sparse (CSR)")
    total_elemen = A.size
    elemen_nol = int(np.sum(np.isclose(A, 0)))
    elemen_taknol = total_elemen - elemen_nol
    sparsitas = elemen_nol / total_elemen * 100
    densitas = elemen_taknol / total_elemen * 100

    sp1, sp2, sp3, sp4 = st.columns(4)
    sp1.metric("Total Elemen", total_elemen)
    sp2.metric("Nol / Tak-nol", f"{elemen_nol} / {elemen_taknol}")
    sp3.metric("Sparsitas", f"{sparsitas:.2f}%")
    sp4.metric("Densitas", f"{densitas:.2f}%")

    csr = csr_matrix(A)
    st.dataframe(
        pd.DataFrame({
            "Komponen CSR": ["data (nilai tak-nol)", "indices (indeks kolom)", "indptr (pointer baris)"],
            "Isi Array": [str(csr.data.tolist()), str(csr.indices.tolist()), str(csr.indptr.tolist())],
        }),
        hide_index=True,
        use_container_width=True,
    )
