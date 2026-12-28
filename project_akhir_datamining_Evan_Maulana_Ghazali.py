#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PROJECT AKHIR Data Mining Komprehensif 2 - Forecasting
Nama: Evan Maulana Ghazali

Lanjutan Praktikum 8: cleaning, K-Means, asosiasi, prediksi, lalu forecasting.
Jalankan:  python3 project_akhir_datamining_Evan_Maulana_Ghazali.py
Satu folder: perilaku_mahasiswa.csv dan forecasting_mahasiswa.csv
(data_perilaku_mahasiswa.csv dipakai untuk forecasting bila tersedia).
"""
import os
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

SEED = 42
FOLDER = os.path.dirname(os.path.abspath(__file__))
HASIL = os.path.join(FOLDER, "hasil")
os.makedirs(HASIL, exist_ok=True)

# Fitur perilaku. Semester, umur, dan IPK semester lalu bukan perilaku.
PERILAKU = [
    "jam_belajar_per_hari", "jam_sosmed_per_hari", "jam_tidur_mlm",
    "jam_olahraga_minggu", "pct_kehadiran", "jml_tugas_smt",
    "jml_praktikum_smt", "kegiatan_organisasi", "akses_lms_minggu",
    "stress_level",
]
NUMERIK = ["semester", "umur"] + PERILAKU + ["ipk_smt_lalu", "ipk", "lama_studi_tahun"]
KATEGORI = ["gender", "prodi", "status"]
TARGET = ["ipk", "lama_studi_tahun"]

# Rentang yang masih masuk akal; di luar ini dianggap nilai mustahil.
BATAS = {
    "semester": (1, 14), "umur": (16, 60),
    "jam_belajar_per_hari": (0, 18), "jam_sosmed_per_hari": (0, 20),
    "jam_tidur_mlm": (1, 16), "jam_olahraga_minggu": (0, 50),
    "pct_kehadiran": (0, 100), "jml_tugas_smt": (0, 100),
    "jml_praktikum_smt": (0, 50), "kegiatan_organisasi": (0, 20),
    "akses_lms_minggu": (0, 200), "stress_level": (1, 10),
    "ipk_smt_lalu": (0, 4), "ipk": (0, 4), "lama_studi_tahun": (2, 14),
}

# Menyimpan baris yang targetnya asli (bukan hasil imputasi) untuk tahap prediksi.
TARGET_ASLI = {}
RINGKASAN = {}


def simpan(fig, nama):
    """Simpan gambar ke folder hasil, lalu tutup agar memori tidak menumpuk."""
    fig.tight_layout()
    fig.savefig(os.path.join(HASIL, nama), dpi=130, bbox_inches="tight")
    plt.close(fig)


def simpan_csv(tabel, nama, index=False):
    tabel.to_csv(os.path.join(HASIL, nama), index=index)


def kisi(jumlah, kolom=4):
    """Buat kisi subplot dan sembunyikan panel yang tidak terpakai."""
    baris = int(np.ceil(jumlah / kolom))
    fig, ax = plt.subplots(baris, kolom, figsize=(4 * kolom, 3 * baris))
    ax = np.atleast_1d(ax).ravel()
    for a in ax[jumlah:]:
        a.axis("off")
    return fig, ax


def samakan_nama_kolom(df):
    """Cocokkan nama kolom tanpa memedulikan huruf besar, spasi, dan garis bawah."""
    kunci = lambda s: "".join(c for c in s.lower() if c.isalnum())
    baku = {kunci(k): k for k in ["id_mahasiswa"] + NUMERIK + KATEGORI}
    df = df.rename(columns={c: baku.get(kunci(c), c.strip()) for c in df.columns})
    hilang = [k for k in NUMERIK + KATEGORI if k not in df.columns]
    if hilang:
        raise SystemExit(f"Kolom tidak ditemukan: {hilang}\nKolom di CSV: {list(df.columns)}")
    return df


def rapikan_label(df):
    """Satukan variasi penulisan agar satu kategori tidak terhitung berkali-kali."""
    def kunci(seri):
        k = (seri.astype("string").str.lower()
             .str.replace(r"[._\-]+", " ", regex=True)
             .str.replace(r"\s+", " ", regex=True).str.strip())
        return k.replace({"": pd.NA, "?": pd.NA, "nan": pd.NA, "none": pd.NA, "null": pd.NA})

    gender = {"l": "Laki-laki", "lk": "Laki-laki", "laki": "Laki-laki",
              "laki laki": "Laki-laki", "lakilaki": "Laki-laki", "pria": "Laki-laki",
              "male": "Laki-laki", "m": "Laki-laki",
              "p": "Perempuan", "pr": "Perempuan", "perempuan": "Perempuan",
              "wanita": "Perempuan", "female": "Perempuan", "f": "Perempuan"}
    prodi = {"ti": "Teknik Informatika", "teknik info": "Teknik Informatika",
             "tek informatika": "Teknik Informatika", "informatika": "Teknik Informatika",
             "si": "Sistem Informasi", "sistem info": "Sistem Informasi"}
    status = {"tepat waktu": "Tepat Waktu", "tepat": "Tepat Waktu",
              "terlambat": "Terlambat", "telat": "Terlambat"}

    g, p, s = kunci(df["gender"]), kunci(df["prodi"]), kunci(df["status"])
    df["gender"] = g.map(gender)
    df["prodi"] = p.map(prodi).fillna(p.str.title())
    df["status"] = s.map(status).fillna(s.str.title())
    for k in KATEGORI:
        df[k] = df[k].astype(object).where(df[k].notna(), np.nan)
    return df


# ============= TAHAP 1: ADVANCED DATA CLEANING =============
def cleaning(df):
    print("\n=== TAHAP 1: ADVANCED DATA CLEANING ===")
    df = samakan_nama_kolom(df)

    # 4.1 Eksplorasi: mengenali bentuk dan masalah data sebelum diubah
    print("Shape awal:", df.shape)
    print("Kolom:", list(df.columns))
    print(df.dtypes)
    print(df.head(10).to_string())
    fig, ax = kisi(len(NUMERIK))
    for a, k in zip(ax, NUMERIK):
        a.hist(pd.to_numeric(df[k], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna(), bins=30)
        a.set_title(k)
    simpan(fig, "T01_eksplorasi.png")

    # 4.2 Missing: kolom yang hampir seluruhnya kosong tidak memberi informasi
    persen = df.isna().mean() * 100
    print("\nMissing per kolom:")
    print(pd.DataFrame({"jumlah": df.isna().sum(), "persen": persen.round(2)}))
    fig, a = plt.subplots(figsize=(11, 5))
    persen.plot.bar(ax=a)
    a.set(title="Persentase missing per kolom", ylabel="%")
    simpan(fig, "T02_missing.png")
    buang = persen[persen > 90].index.tolist()
    df = df.drop(columns=buang)
    print("Kolom dibuang (>90% kosong):", buang)

    # 4.3 Duplikat: baris ganda membuat pola tertentu terhitung berlebihan
    sebelum = len(df)
    df = df.drop_duplicates().copy()
    print(f"\nDuplikat dihapus: {sebelum - len(df)} (baris {sebelum} -> {len(df)})")

    # 4.4 Label kategorikal
    df = rapikan_label(df)
    jumlah_prodi = df["prodi"].value_counts()
    print("\nDistribusi prodi:\n", jumlah_prodi)
    print("Distribusi gender:\n", df["gender"].value_counts(dropna=False))
    fig, a = plt.subplots(figsize=(9, 5))
    jumlah_prodi.plot.bar(ax=a)
    a.set(title="Distribusi program studi", ylabel="Jumlah")
    simpan(fig, "T03_prodi.png")

    # 4.5 Tipe data: placeholder seperti "?" menjadi NaN
    for k in NUMERIK:
        if not pd.api.types.is_numeric_dtype(df[k]):
            df[k] = df[k].astype("string").str.strip().str.replace(",", ".", regex=False)
        df[k] = pd.to_numeric(df[k], errors="coerce").astype(float)
    df = df.replace([np.inf, -np.inf], np.nan)

    # 4.6 Outlier: IQR untuk mendeteksi, batas logis untuk memutuskan.
    # Nilai ekstrem yang masih mungkin terjadi sengaja dipertahankan.
    q1, q3 = df[NUMERIK].quantile(0.25), df[NUMERIK].quantile(0.75)
    iqr = q3 - q1
    bawah, atas = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    fig, ax = kisi(len(NUMERIK))
    for a, k in zip(ax, NUMERIK):
        a.boxplot(df[k].dropna())
        a.set_title(k)
    simpan(fig, "T04_boxplot.png")
    laporan = []
    for k in NUMERIK:
        lo, hi = BATAS[k]
        luar_iqr = int(((df[k] < bawah[k]) | (df[k] > atas[k])).sum())
        mustahil = (df[k] < lo) | (df[k] > hi)
        laporan.append([k, bawah[k], atas[k], luar_iqr, int(mustahil.sum())])
        df.loc[mustahil, k] = np.nan
    tabel = pd.DataFrame(laporan, columns=["kolom", "batas_bawah_iqr", "batas_atas_iqr",
                                           "di_luar_iqr", "mustahil_jadi_nan"])
    print("\nOutlier:\n", tabel.to_string(index=False))
    simpan_csv(tabel, "T04_outlier.csv")

    # Baris bisa menjadi identik setelah label, tipe, dan nilai dirapikan
    sebelum = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print("Duplikat tambahan setelah perapian:", sebelum - len(df))

    # 4.7 Imputasi: median tahan terhadap outlier, modus untuk kategori
    for t in TARGET + ["status"]:
        TARGET_ASLI[t] = df[t].notna().to_numpy()
    for k in df.columns:
        if k == "id_mahasiswa" or not df[k].isna().any():
            continue
        isi = df[k].median() if k in NUMERIK else df[k].mode().iloc[0]
        df[k] = df[k].fillna(isi)

    # 4.8 Validasi
    kosong, ganda = int(df.isna().sum().sum()), int(df.duplicated().sum())
    print(f"\nShape bersih: {df.shape} | missing: {kosong} | duplikat: {ganda}")
    fig, a = plt.subplots(figsize=(12, 10))
    sns.heatmap(df[NUMERIK].corr(), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=a, annot_kws={"size": 7})
    a.set_title("Korelasi variabel numerik")
    simpan(fig, "T05_korelasi.png")
    simpan_csv(df, "T06_data_bersih.csv")
    RINGKASAN["shape"] = df.shape
    return df


# ============= TAHAP 2: K-MEANS + ELBOW =============
def clustering(df):
    print("\n=== TAHAP 2: K-MEANS ===")
    # Standardisasi agar fitur berskala besar tidak mendominasi jarak
    X = StandardScaler().fit_transform(df[PERILAKU])
    daftar_k, wcss, sil = list(range(2, 11)), [], []
    for k in daftar_k:
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        wcss.append(model.inertia_)
        # Silhouette dihitung dari sampel karena data besar
        sil.append(silhouette_score(X, model.labels_, sample_size=min(5000, len(X)),
                                    random_state=SEED))
        print(f"k={k}  WCSS={model.inertia_:.0f}  silhouette={sil[-1]:.4f}")

    # Titik siku: titik terjauh dari garis yang menghubungkan ujung kurva WCSS
    x = np.linspace(0, 1, len(daftar_k))
    y = (np.array(wcss) - min(wcss)) / (max(wcss) - min(wcss))
    siku = int(np.argmax(np.abs(x + y - 1)))
    # Di sekitar siku (+/- 1), pilih silhouette tertinggi
    kandidat = [i for i in (siku - 1, siku, siku + 1) if 0 <= i < len(daftar_k)]
    k_opt = daftar_k[max(kandidat, key=lambda i: sil[i])]
    print(f"Siku elbow: k={daftar_k[siku]} | k terpilih: {k_opt}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, nilai, judul in zip(ax, [wcss, sil], ["WCSS (Elbow)", "Silhouette"]):
        a.plot(daftar_k, nilai, marker="o")
        a.axvline(k_opt, color="red", ls="--", label=f"k terpilih = {k_opt}")
        a.set(title=judul, xlabel="k")
        a.legend()
    simpan(fig, "T07_elbow.png")

    model = KMeans(n_clusters=k_opt, n_init=10, random_state=SEED)
    df["klaster"] = model.fit_predict(X)

    pca = PCA(n_components=2, random_state=SEED)
    titik = pca.fit_transform(X)
    fig, a = plt.subplots(figsize=(8, 6))
    s = a.scatter(titik[:, 0], titik[:, 1], c=df["klaster"], s=4, alpha=0.4, cmap="tab10")
    a.legend(*s.legend_elements(), title="Klaster")
    total = pca.explained_variance_ratio_.sum() * 100
    a.set(title=f"Sebaran klaster (PCA 2D, {total:.1f}% variansi)", xlabel="PC1", ylabel="PC2")
    simpan(fig, "T08_klaster.png")

    profil = df.groupby("klaster")[PERILAKU + TARGET].mean().round(3)
    profil["jumlah"] = df["klaster"].value_counts().sort_index()
    print("\nProfil klaster:\n", profil.T.to_string())
    simpan_csv(profil, "T09_profil_klaster.csv", index=True)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, t in zip(ax, TARGET):
        sns.boxplot(data=df, x="klaster", y=t, ax=a)
        a.set_title(f"{t} per klaster")
    simpan(fig, "T10_klaster_ipk.png")
    RINGKASAN.update(k=k_opt, silhouette=sil[daftar_k.index(k_opt)], profil=profil)
    return df


# ============= TAHAP 3: APRIORI & FP-GROWTH =============
def diskritisasi(seri):
    """Bagi menjadi tiga tingkat berdasarkan tertil."""
    t1, t2 = seri.quantile([1 / 3, 2 / 3])
    return np.select([seri <= t1, seri <= t2], ["Rendah", "Sedang"], default="Tinggi")


def asosiasi(df):
    print("\n=== TAHAP 3: APRIORI & FP-GROWTH ===")
    nama = {"jam_belajar_per_hari": "belajar", "jam_sosmed_per_hari": "sosmed",
            "jam_tidur_mlm": "tidur", "jam_olahraga_minggu": "olahraga",
            "pct_kehadiran": "hadir", "jml_tugas_smt": "tugas",
            "jml_praktikum_smt": "praktikum", "kegiatan_organisasi": "organisasi",
            "akses_lms_minggu": "lms", "stress_level": "stres",
            "ipk": "ipk", "lama_studi_tahun": "lama"}
    kategori = pd.DataFrame({v: diskritisasi(df[k]) for k, v in nama.items()})
    transaksi = pd.get_dummies(kategori, prefix={c: f"{c}=" for c in kategori},
                               prefix_sep="").astype(bool)

    hasil, jumlah = {}, {}
    for metode, fungsi, opsi in [("apriori", apriori, {"low_memory": True}),
                                 ("fpgrowth", fpgrowth, {})]:
        # max_len=4 membatasi aturan agar ringkas dan hemat waktu serta memori
        itemset = fungsi(transaksi, min_support=0.10, use_colnames=True, max_len=4, **opsi)
        aturan = association_rules(itemset, metric="lift", min_threshold=1.0)
        aturan = aturan[aturan["confidence"] >= 0.55].copy()
        for k in ["antecedents", "consequents"]:
            aturan[k] = aturan[k].apply(lambda s: ", ".join(sorted(s)))
        aturan = aturan.sort_values(["lift", "confidence", "support", "antecedents", "consequents"],
                                    ascending=[False, False, False, True, True])
        hasil[metode], jumlah[metode] = aturan, (len(itemset), len(aturan))
        print(f"{metode}: {len(itemset)} itemset, {len(aturan)} aturan")
        simpan_csv(aturan.head(30), f"T11_rules_{metode}.csv")

    kunci = lambda t: set(zip(t["antecedents"], t["consequents"]))
    sama = (jumlah["apriori"] == jumlah["fpgrowth"]
            and kunci(hasil["apriori"]) == kunci(hasil["fpgrowth"]))
    print("Hasil kedua metode sama?", "Ya" if sama else "Tidak")

    top = hasil["apriori"].head(15)
    if len(top):
        fig, a = plt.subplots(figsize=(11, 7))
        label = top["antecedents"] + "  ->  " + top["consequents"]
        a.barh(label[::-1], top["lift"][::-1])
        a.set(title="15 aturan teratas berdasarkan lift", xlabel="lift")
        simpan(fig, "T12_top_rules.png")

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True, sharey=True)
        for a, (metode, r) in zip(ax, hasil.items()):
            s = a.scatter(r["support"], r["confidence"], c=r["lift"], s=14, cmap="viridis")
            a.set(title=metode, xlabel="support", ylabel="confidence")
            fig.colorbar(s, ax=a, label="lift")
        simpan(fig, "T13_support_conf.png")
    else:
        print("Tidak ada aturan yang lolos ambang; grafik T12 dan T13 tidak dibuat.")
    RINGKASAN.update(jumlah=jumlah, sama=sama, aturan=hasil["apriori"])


# ============= TAHAP 4: PREDIKSI =============
def prediksi(df):
    print("\n=== TAHAP 4: PREDIKSI ===")
    model, metrik, penting = {}, {}, {}
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a, t in zip(ax, TARGET):
        # Target hasil imputasi tidak dipakai agar evaluasi tidak bias
        data = df[TARGET_ASLI[t]]
        Xl, Xu, yl, yu = train_test_split(data[PERILAKU], data[t], test_size=0.30,
                                          random_state=SEED)
        m = RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                                  random_state=SEED, n_jobs=-1).fit(Xl, yl)
        p = m.predict(Xu)
        metrik[t] = (mean_absolute_error(yu, p), np.sqrt(mean_squared_error(yu, p)),
                     r2_score(yu, p))
        model[t], penting[t] = m, m.feature_importances_
        print(f"{t}: MAE={metrik[t][0]:.4f} RMSE={metrik[t][1]:.4f} R2={metrik[t][2]:.4f}")
        a.scatter(yu, p, s=4, alpha=0.3)
        batas = [min(yu.min(), p.min()), max(yu.max(), p.max())]
        a.plot(batas, batas, "r--")
        a.set(title=f"{t} (R2={metrik[t][2]:.3f})", xlabel="Aktual", ylabel="Prediksi")
    simpan(fig, "T14_prediksi.png")

    imp = pd.DataFrame(penting, index=PERILAKU).sort_values("ipk", ascending=False)
    imp.index.name = "fitur"
    simpan_csv(imp, "T16_importance.csv", index=True)
    fig, a = plt.subplots(figsize=(10, 6))
    imp.iloc[::-1].plot.barh(ax=a)
    a.set_title("Feature importance Random Forest")
    simpan(fig, "T15_feature_importance.png")
    RINGKASAN.update(metrik=metrik, importance=imp)
    return model


# ============= BONUS: SKENARIO PERILAKU =============
def skenario(df, model):
    print("\n=== BONUS: PREDIKSI SKENARIO ===")
    umum = df[PERILAKU].median().to_dict()   # fitur yang tidak disebut memakai median
    profil = {
        "Disiplin": dict(umum, jam_belajar_per_hari=8, jam_sosmed_per_hari=1,
                         jam_tidur_mlm=7, pct_kehadiran=98, stress_level=4),
        "Candu sosmed": dict(umum, jam_belajar_per_hari=2, jam_sosmed_per_hari=9,
                             jam_tidur_mlm=5, pct_kehadiran=62, stress_level=8),
        "Rata-rata": umum,
    }
    X = pd.DataFrame(profil).T[PERILAKU]
    hasil = pd.DataFrame({t: model[t].predict(X) for t in TARGET}, index=X.index).round(2)
    hasil.index.name = "profil"
    print(hasil)
    simpan_csv(hasil, "T17_skenario.csv", index=True)
    RINGKASAN["skenario"] = hasil


# ============= TAHAP 5: KESIMPULAN =============
def laporan():
    r = RINGKASAN
    teks = ["LAPORAN KESIMPULAN - PRAKTIKUM 8 DATA MINING", "",
            f"1. Data bersih: {r['shape'][0]} baris, {r['shape'][1]} kolom.",
            f"2. Jumlah klaster K-Means: {r['k']} (silhouette {r['silhouette']:.3f})."]
    if r["silhouette"] < 0.25:
        teks.append("   Silhouette rendah: klaster saling tumpang tindih, tafsirkan dengan hati-hati.")
    for i, b in r["profil"].iterrows():
        teks.append(f"   Klaster {i}: {int(b['jumlah'])} mahasiswa, IPK {b['ipk']:.2f}, "
                    f"lama studi {b['lama_studi_tahun']:.2f} th, belajar {b['jam_belajar_per_hari']:.1f} jam, "
                    f"sosmed {b['jam_sosmed_per_hari']:.1f} jam, hadir {b['pct_kehadiran']:.0f}%.")
    teks += ["", "3. Perbandingan asosiasi:"]
    teks += [f"   {m}: {j[0]} itemset, {j[1]} aturan." for m, j in r["jumlah"].items()]
    teks.append("   Hasilnya sama, karena keduanya mencari frequent itemset dengan ambang yang "
                "sama; bedanya hanya pada cara pencarian." if r["sama"] else
                "   Hasilnya berbeda; periksa parameter kedua metode.")
    teks += ["", "4. Tiga aturan asosiasi terkuat:"]
    for _, a in r["aturan"].head(3).iterrows():
        teks.append(f"   {a['antecedents']} -> {a['consequents']} (lift {a['lift']:.2f}, "
                    f"confidence {a['confidence']:.2f}, support {a['support']:.2f})")
    teks += ["", "5. Akurasi model (data uji 30%):"]
    for t, (mae, rmse, r2) in r["metrik"].items():
        teks.append(f"   {t}: MAE {mae:.3f}, RMSE {rmse:.3f}, R2 {r2:.3f} "
                    f"(model menjelaskan sekitar {max(r2, 0) * 100:.0f}% variasi).")
    teks += ["", "6. Fitur paling berpengaruh:"]
    for t in TARGET:
        tiga = r["importance"][t].nlargest(3)
        teks.append(f"   {t}: " + ", ".join(f"{f} ({v:.2f})" for f, v in tiga.items()))
    teks.append("   Nilai importance menunjukkan seberapa sering fitur membantu prediksi, "
                "bukan arah pengaruh atau sebab-akibat.")

    teks += ["", "7. Perilaku yang berkaitan dengan IPK tinggi / lulus cepat:"]
    korelasi = r["korelasi"]
    for t, judul, tanda in [("ipk", "IPK tinggi", 1), ("lama_studi_tahun", "lulus cepat", -1)]:
        nilai = (korelasi.loc[PERILAKU, t] * tanda).sort_values(ascending=False)
        naik = [f"{f} lebih tinggi" for f, v in nilai.items() if v > 0.1][:4]
        turun = [f"{f} lebih rendah" for f, v in nilai[::-1].items() if v < -0.1][:4]
        teks.append(f"   {judul}: " + (", ".join(naik + turun) or
                    "tidak ada fitur dengan korelasi linear yang berarti (|r| <= 0,1)") + ".")
    teks += ["", "Rekomendasi: pantau perilaku pada poin 7 sebagai tanda dini, dan dampingi "
             "mahasiswa di klaster dengan IPK terendah. Temuan ini berupa asosiasi pada data "
             "simulasi, bukan bukti sebab-akibat.", "", "Prediksi skenario (bonus):",
             r["skenario"].to_string()]
    with open(os.path.join(FOLDER, "laporan_kesimpulan.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(teks) + "\n")
    print("\nlaporan_kesimpulan.txt tersimpan.")


# ============= TAHAP 6: FORECASTING (PROJECT AKHIR) =============
TARGET_F = ["ipk", "lama_studi_semester", "lulus_tepat_waktu"]


def cari_file(*nama):
    for n in nama:
        jalur = os.path.join(FOLDER, n)
        if os.path.exists(jalur):
            return jalur
    return None


def baca_csv(jalur):
    data = pd.read_csv(jalur, low_memory=False)
    data.columns = data.columns.str.strip().str.lower()
    return data


def seragamkan(data):
    """Samakan penulisan gender dan prodi di data latih dan data forecasting."""
    data = data.copy()
    if "gender" in data:
        g = data["gender"].astype(str).str.strip().str.lower().str[0]
        data["gender"] = g.map({"l": "L", "m": "L", "p": "P", "w": "P", "f": "P"}).fillna("?")
    if "prodi" in data:
        p = data["prodi"].astype(str).str.lower().str.replace(r"^s1\s+", "", regex=True).str.strip()
        data["prodi"] = p.replace({"ti": "teknik informatika", "informatika": "teknik informatika",
                                   "si": "sistem informasi"})
    return data


def dari_praktikum8(df):
    """Ubah data bersih Praktikum 8 ke nama dan satuan kolom forecasting."""
    asli = TARGET_ASLI["ipk"] & TARGET_ASLI["lama_studi_tahun"] & TARGET_ASLI["status"]
    d = df[asli]
    return pd.DataFrame({
        "gender": d["gender"], "prodi": d["prodi"], "semester": d["semester"],
        "studi_jam_per_minggu": d["jam_belajar_per_hari"] * 7,   # asumsi 7 hari
        "tingkat_kehadiran_persen": d["pct_kehadiran"],
        "ipk": d["ipk"],
        "lama_studi_semester": d["lama_studi_tahun"] * 2,        # 1 tahun = 2 semester
        "lulus_tepat_waktu": (d["status"] == "Tepat Waktu").astype(int),
    })


def forecasting(df):
    print("\n=== TAHAP 6: FORECASTING ===")
    jalur = cari_file("forecasting_mahasiswa.csv", "forcasting_mahasiswa.csv")
    if jalur is None:
        raise SystemExit("Letakkan forecasting_mahasiswa.csv di folder yang sama dengan skrip.")
    baru = baca_csv(jalur)

    latih, sumber = None, ""
    jalur_latih = cari_file("data_perilaku_mahasiswa.csv")
    if jalur_latih:
        calon = baca_csv(jalur_latih)
        if set(TARGET_F) <= set(calon.columns):
            latih, sumber = calon.drop_duplicates().dropna(subset=TARGET_F), "data_perilaku_mahasiswa.csv"
    if latih is None:
        latih, sumber = dari_praktikum8(df), "data bersih Praktikum 8 (kolom dipetakan)"

    fitur = [c for c in latih.columns if c in baru.columns and c not in TARGET_F + ["nim"]]
    X, Xb = seragamkan(latih[fitur]), seragamkan(baru[fitur])
    for k in fitur:
        if k in ("gender", "prodi"):
            continue
        X[k] = pd.to_numeric(X[k], errors="coerce")
        Xb[k] = pd.to_numeric(Xb[k], errors="coerce")
        isi = X[k].median()
        X[k], Xb[k] = X[k].fillna(isi), Xb[k].fillna(isi)
    gabung = pd.get_dummies(pd.concat([X, Xb], ignore_index=True),
                            columns=[k for k in ("gender", "prodi") if k in fitur])
    X, Xb = gabung.iloc[:len(latih)], gabung.iloc[len(latih):]
    print("Data latih:", sumber, f"({len(latih)} baris)")
    print("Fitur dipakai:", fitur)

    hasil = pd.DataFrame({"nim": baru["nim"]})
    catatan = ["", "8. Forecasting (project akhir):", f"   Data latih: {sumber}.",
               f"   Fitur: {', '.join(fitur)}."]
    for t in TARGET_F:
        kelas = t == "lulus_tepat_waktu"
        y = latih[t]
        Xl, Xu, yl, yu = train_test_split(X, y, test_size=0.30, random_state=SEED)
        Model = RandomForestClassifier if kelas else RandomForestRegressor
        m = Model(n_estimators=100, min_samples_leaf=5, random_state=SEED, n_jobs=-1)
        p = m.fit(Xl, yl).predict(Xu)
        if kelas:
            dasar = (yu == yl.mode().iloc[0]).mean()
            nilai = f"{t}: akurasi {accuracy_score(yu, p):.3f} (tebakan mayoritas {dasar:.3f})"
        else:
            nilai = f"{t}: MAE {mean_absolute_error(yu, p):.3f}, R2 {r2_score(yu, p):.3f}"
        print(nilai)
        catatan.append("   " + nilai)
        hasil[t] = m.fit(X, y).predict(Xb)

    hasil["ipk"] = hasil["ipk"].clip(0, 4).round(2)
    hasil["lama_studi_semester"] = hasil["lama_studi_semester"].round().astype(int)
    print("\n", hasil.to_string(index=False))
    simpan_csv(hasil, "T18_hasil_forecasting.csv")
    catatan += ["", hasil.to_string(index=False)]
    with open(os.path.join(FOLDER, "laporan_kesimpulan.txt"), "a", encoding="utf-8") as f:
        f.write("\n".join(catatan) + "\n")


# ============= MAIN =============
if __name__ == "__main__":
    np.random.seed(SEED)
    jalur = os.path.join(FOLDER, "perilaku_mahasiswa.csv")
    if not os.path.exists(jalur):
        raise SystemExit("Letakkan perilaku_mahasiswa.csv di folder yang sama dengan skrip.")
    df = pd.read_csv(jalur, low_memory=False)
    df = cleaning(df)
    RINGKASAN["korelasi"] = df[PERILAKU + TARGET].corr()
    df = clustering(df)
    asosiasi(df)
    model = prediksi(df)
    skenario(df, model)
    laporan()
    forecasting(df)
    print("Selesai. Semua hasil ada di folder:", HASIL)
